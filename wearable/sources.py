"""Data sources: bring the physiological signals in from whatever the export looks like.

Each source hides one export format behind two functions, so the ingest stage — and
therefore everything downstream — is identical whatever the input was:

    patients()   -> [pid, ...]          which patients this source offers
    load(pid)    -> PatientData         that patient's readings, and labels if it has any

`PatientData.readings` carries `createdTime` plus one column per channel the export
actually holds, named as `config.CHANNELS` says — unsorted and ungapped, since ingest
applies the shared H8 gap rule per channel. A source that only has HRV returns only
`hrvValue`, and nothing downstream cares. `PatientData.labels` is optional day-level
ground truth and is `None` for sources that have none.

Adding a format (a new device, a new study export) is one `patients`/`load` pair plus one
`Source(...)` line at the bottom. Nothing else in the pipeline changes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from wearable import cleaning
from wearable.config import (AIIMS_EXPORT_DIR, AIIMS_LABEL_CUTOFF, CHANNELS, PASS1_DIR,
                             RAW_DIR)

SPARK_DIR = RAW_DIR / "spark"

# Day-level ground truth; see data/raw/pass1/README.md §3. These repeat on
# every minute of a day, so they are collapsed to one row per patient-day.
LABEL_COLS = ["exac_day", "episode", "sample", "label",
              "onset_valid", "onset_label", "onset_id"]
_STR_COLS = {"episode": str, "onset_id": str, "p_id": str}


@dataclass
class PatientData:
    pid: str
    readings: pd.DataFrame            # createdTime + one column per available channel
    labels: pd.DataFrame | None = None  # p_id, date, <LABEL_COLS>
    note: str = ""                    # why readings is empty, when it is

    def channels(self) -> list[str]:
        """The channels this patient actually has at least one reading of."""
        return [c for c, col in CHANNELS.items()
                if col in self.readings.columns
                and pd.to_numeric(self.readings[col], errors="coerce").notna().any()]


# ---------------------------------------------------------------------------
# pass1 — the labelled minute-grid cohort (AIIMS a/p + COPD)
# ---------------------------------------------------------------------------
def _pass1_index() -> pd.DataFrame:
    """The 221 `in_models` patients: AIIMS adults and children and COPD with readable
    exacerbation dates. ACHE has no exacerbation record, and four patients (c005, c032,
    c037, p025) have unreadable dates, so none of them are in the models."""
    idx = pd.read_csv(PASS1_DIR / "patients.csv", dtype=_STR_COLS)
    return idx[idx["in_models"] == 1]


def pass1_patients() -> list[str]:
    return _pass1_index()["p_id"].tolist()


def pass1_load(pid: str) -> PatientData:
    row = _pass1_index().set_index("p_id").loc[pid]
    df = pd.read_csv(PASS1_DIR / row["file"], parse_dates=["time"], dtype=_STR_COLS)
    if df.empty:
        return PatientData(pid, pd.DataFrame(columns=["createdTime", "hrvValue"]),
                           note="empty file")

    # Collapse labels BEFORE filtering on HRV, so an exacerbation day that happens to
    # carry no HRV reading is still on record.
    labels = (df.assign(date=df["time"].dt.normalize())
                .groupby("date", as_index=False)[LABEL_COLS].first())
    labels.insert(0, "p_id", pid)
    # Which channels each day actually holds a reading of. The study's own `sample`
    # column means "the day has at least one HRV reading" (raw README §3), which bakes
    # an HRV-only pipeline into the ground truth — a day with 710 heart-rate readings
    # and no HRV is marked unscoreable. Storing the FACTS here lets `join` choose the
    # rule (`join.VALIDITY`) without re-ingesting, and lets the wider rule be measured
    # against the study's own before anything is changed.
    day = df.assign(date=df["time"].dt.normalize()).groupby("date")
    for ch, col in CHANNELS.items():
        raw_name = {"hrv": "hrv"}.get(ch, ch)
        labels[f"has_{ch}"] = (
            day[raw_name].apply(lambda v: int(v.notna().any())).reindex(
                labels["date"]).fillna(0).astype(int).to_numpy()
            if raw_name in df.columns else 0)
    # The cohort group (aiims_adult / aiims_paed / copd) lives in the patient index, not
    # in the minute file. Scores are reported per group and the split is stratified by
    # it, so it travels with the labels.
    labels["group"] = row["group"]

    # Every channel the export holds, on the raw timestamps. Rows are NOT filtered on
    # any one channel: ingest builds each channel's own grid from its own observations,
    # so keeping a row that has heart rate but no HRV is what lets the 30 patients with
    # no surviving HRV into the pipeline at all.
    have = {col: raw for ch, col in CHANNELS.items()
            if (raw := {"hrv": "hrv"}.get(ch, ch)) in df.columns}
    readings = df[["time", *have.values()]].rename(
        columns={"time": "createdTime", **{raw: col for col, raw in have.items()}})
    present = [c for c, col in CHANNELS.items()
               if col in readings.columns and readings[col].notna().any()]
    note = "" if present else "no readings in any channel"
    return PatientData(pid, readings, labels, note)


# ---------------------------------------------------------------------------
# spark — the older per-vital Spark-partition export (unlabelled)
# ---------------------------------------------------------------------------
def spark_patients() -> list[str]:
    listing = SPARK_DIR / "processed_users.txt"
    if not listing.exists():
        return []
    return [l.strip().strip('"') for l in listing.read_text().splitlines() if l.strip()]


def spark_load(pid: str) -> PatientData:
    # Raw folder names are sometimes quoted on disk (`"0010"`); accept either.
    quoted = SPARK_DIR / f'"{pid}"'
    patient_dir = quoted if quoted.exists() else SPARK_DIR / pid
    empty = pd.DataFrame(columns=["createdTime", "hrvValue"])
    if not patient_dir.exists():
        return PatientData(pid, empty, note="patient directory not found")

    frames = []
    for path in patient_dir.glob("hrv/*.csv"):
        if path.name.startswith((".", "_")):
            continue
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            continue
        df.rename(columns=lambda c: c.strip(), inplace=True)
        if {"createdTime", "hrvValue"}.issubset(df.columns):
            frames.append(df[["createdTime", "hrvValue"]])

    if not frames:
        return PatientData(pid, empty, note="no HRV CSVs found")
    return PatientData(pid, pd.concat(frames, ignore_index=True))


# ---------------------------------------------------------------------------
# aiims_adult — pass1's adults, extended with the newer per-vital export
# ---------------------------------------------------------------------------
# The export is NOT a superset of pass1: for 39 of the 126 earlier adults it holds only a
# few recent days and none of the minutes pass1 has. Where the two overlap they agree on
# every HR and HRV minute. So a patient's raw record is the export plus whatever pass1
# alone still holds, and `wearable/cleaning.py` then runs over that one record.
#
# pass1 wrote steps 5 h 30 min late against heart rate (the +05:30 offset applied twice):
# moved back by that, they equal the export on every one of 4.1M shared minutes. Its sleep
# is late too, but only for part of the study and with no clean boundary, so it cannot be
# repaired. On the export's clock HR is 15.6 bpm lower inside sleep blocks, in every
# month. So steps from pass1 are moved back, and sleep comes from the export alone.
_LEVELS = {"hr": ("heartrate", "logDateTime", "lastRate"),
           "hrv": ("hrv", "createdTime", "hrvValue"),
           "temp": ("temperature", "createdTime", "temperature"),
           "spo2": ("spo2", "createdTime", "spo2Value")}
_STAGES = {"deep_sleep": "deepSleep", "light_sleep": "lightSleep",
           "almost_awake": "almostAwake"}
_PASS1_ACTIVITY_LAG = pd.Timedelta(minutes=330)
_STEP_CHUNK = pd.Timedelta(minutes=10)     # every chunk in the export is exactly this long


def _canonical_id(folder: str) -> str:
    """The export writes `a38` where every other record says `a038`."""
    return f"a{int(folder[1:]):03d}"


def _export_folders() -> dict[str, str]:
    if not AIIMS_EXPORT_DIR.exists():
        return {}
    names = [d.name for d in AIIMS_EXPORT_DIR.iterdir()
             if d.is_dir() and re.fullmatch(r"a\d+", d.name)]
    out = {_canonical_id(n): n for n in names}
    if len(out) != len(names):
        raise ValueError("two export folders map to one patient id")
    return out


def _export_table(folder: str, vital: str) -> pd.DataFrame | None:
    path = AIIMS_EXPORT_DIR / folder / vital / f"{folder}_{vital}.csv"
    return pd.read_csv(path, dtype=str) if path.exists() else None


def _minute(s: pd.Series) -> pd.Series:
    # The offset is +05:30 on every row; pass1 keeps the clock as exported.
    return pd.to_datetime(s.str.slice(0, 19), errors="coerce").dt.floor("min")


def _chunks(d: pd.DataFrame | None, cols: dict[str, str]) -> pd.DataFrame:
    """A chunk file -> start, end, values. A re-uploaded chunk keeps its largest report."""
    if d is None:
        return pd.DataFrame(columns=["start", "end", *cols])
    out = pd.DataFrame({"start": _minute(d["logDateTime"]), "end": _minute(d["logEndTime"]),
                        **{k: pd.to_numeric(d[v], errors="coerce") for k, v in cols.items()}})
    out = out.dropna().query("end >= start")
    return out.groupby(["start", "end"], as_index=False).max()


def aiims_day_labels(days: pd.Series, has_hrv: pd.Series, episodes: pd.DataFrame,
                     cutoff=AIIMS_LABEL_CUTOFF) -> pd.DataFrame:
    """pass1's day-level ground truth (README §3) for one patient's recorded days.

    Days after `cutoff` have no sheet behind them, so they are unmarked (`exac_day` NaN,
    never scored) rather than negative, and the last three labelled days cannot be onset
    days because the sheet cannot say what followed them.
    """
    d = pd.DataFrame({"date": pd.to_datetime(days).to_numpy(),
                      "hrv_day": np.asarray(has_hrv, dtype=int)}).sort_values("date")
    last_seen = d["date"].max()
    known_until = min(last_seen, pd.Timestamp(cutoff)) if cutoff is not None else last_seen
    known = d["date"] <= known_until
    spans = episodes.sort_values("start")

    def episode_of(day):
        hit = spans[(spans["start"] <= day) & (spans["end"] >= day)]
        return hit["episode"].iloc[0] if len(hit) else None

    def next_onset(day):
        ahead = spans[(spans["start"] > day) & (spans["start"] <= day + pd.Timedelta(days=3))]
        return ahead["episode"].iloc[0] if len(ahead) else None

    d["episode"] = [episode_of(x) for x in d["date"]]
    d["exac_day"] = d["episode"].notna().astype(float).where(known)
    d["episode"] = d["episode"].where(known)
    d["sample"] = (d["hrv_day"].eq(1) & known).astype(int)
    d["label"] = (d["sample"].eq(1) & d["exac_day"].eq(1)).astype(int)
    d["onset_valid"] = (d["sample"].eq(1) & d["exac_day"].eq(0)
                        & (d["date"] <= known_until - pd.Timedelta(days=3))).astype(int)
    d["onset_id"] = [next_onset(x) if v else None
                     for x, v in zip(d["date"], d["onset_valid"])]
    d["onset_label"] = d["onset_id"].notna().astype(int)
    return d[["date", *LABEL_COLS]]


def _adult_episodes(pid: str) -> pd.DataFrame:
    e = pd.read_csv(PASS1_DIR / "episodes.csv", dtype=str)
    e = e[(e["source"] == "adult") & (e["pid"] == pid)].copy()
    e["start"], e["end"] = pd.to_datetime(e["start"]), pd.to_datetime(e["end"])
    return e


def aiims_patients() -> list[str]:
    idx = _pass1_index()
    earlier = idx.loc[idx["group"] == "aiims_adult", "p_id"]
    return sorted(set(earlier) | set(_export_folders()))


def aiims_stages(pid: str) -> dict:
    """One patient through cleaning Steps 1, 2 and 3, with the raw record counts."""
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    levels, n_raw = {ch: empty for ch in _LEVELS}, {ch: 0 for ch in [*_LEVELS, "steps", "sleep"]}
    steps, sleep = _chunks(None, {"count": "steps"}), _chunks(None, _STAGES)
    folder = _export_folders().get(pid)
    if folder:
        for ch, (vital, t, v) in _LEVELS.items():
            d = _export_table(folder, vital)
            if d is not None:
                n_raw[ch] = len(d)
                levels[ch] = pd.to_numeric(d[v], errors="coerce").groupby(_minute(d[t])).mean().dropna()
        raw_steps, raw_sleep = _export_table(folder, "steps"), _export_table(folder, "sleep")
        n_raw["steps"] = 0 if raw_steps is None else len(raw_steps)
        n_raw["sleep"] = 0 if raw_sleep is None else len(raw_sleep)
        steps, sleep = _chunks(raw_steps, {"count": "steps"}), _chunks(raw_sleep, _STAGES)
    span = lambda c: (c["start"].min(), c["end"].max()) if len(c) else None
    step_span, sleep_span = span(steps), span(sleep)

    known_active, pass1_only = None, 0
    idx = _pass1_index().set_index("p_id")
    if pid in idx.index:
        p = pd.read_csv(PASS1_DIR / idx.loc[pid, "file"], parse_dates=["time"],
                        usecols=["time", *_LEVELS, "steps", "steps_active"]).set_index("time")
        pass1_only = int((~p.index.isin(levels["hr"].index)).sum())
        for ch in _LEVELS:
            old = p[ch].dropna()
            n_raw[ch] += int((~old.index.isin(levels[ch].index)).sum())
            levels[ch] = levels[ch].combine_first(old)
        moved = p.index - _PASS1_ACTIVITY_LAG
        known_active = pd.Series(p["steps_active"].to_numpy(), index=moved).dropna()
        counted = p["steps"].notna().to_numpy()
        old = pd.DataFrame({"start": moved[counted], "end": moved[counted] + _STEP_CHUNK,
                            "count": p["steps"].to_numpy()[counted]})
        have = set(zip(steps["start"], steps["end"]))
        n_raw["steps"] += sum((a, b) not in have for a, b in zip(old["start"], old["end"]))
        steps = pd.concat([steps, old], ignore_index=True).groupby(
            ["start", "end"], as_index=False).max()

    step1 = cleaning.one_minute(levels, steps, sleep, step_span, sleep_span, known_active)
    step2 = cleaning.apply_thresholds(step1, steps)
    step3 = cleaning.hr_filter(step2)
    return {"raw": n_raw, "steps": steps, "sleep": sleep, "pass1_only_minutes": pass1_only,
            "step1": step1, "step2": step2, "step3": step3}


def aiims_load(pid: str) -> PatientData:
    df = aiims_stages(pid)["step3"].rename_axis("time").reset_index()
    if df.empty:
        return PatientData(pid, pd.DataFrame(columns=["createdTime", "hrvValue"]),
                           note="no minute with a valid heart-rate reading")

    day = df.assign(date=df["time"].dt.normalize()).groupby("date")
    facts = {ch: day[ch].apply(lambda v: int(v.notna().any()))
             for ch in CHANNELS if ch != "hrv" and ch in df.columns}
    has_hrv = day["hrv"].apply(lambda v: int(v.notna().any()))
    labels = aiims_day_labels(has_hrv.index, has_hrv.to_numpy(), _adult_episodes(pid))
    labels.insert(0, "p_id", pid)
    labels["has_hrv"] = has_hrv.reindex(labels["date"]).to_numpy()
    for ch, v in facts.items():
        labels[f"has_{ch}"] = v.reindex(labels["date"]).to_numpy()
    labels["group"] = "aiims_adult"

    readings = df.rename(columns={"time": "createdTime", "hrv": "hrvValue"})
    return PatientData(pid, readings, labels)


# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Source:
    key: str
    label: str
    patients: Callable[[], list[str]]
    load: Callable[[str], PatientData]
    has_labels: bool


REGISTRY: dict[str, Source] = {
    s.key: s for s in [
        Source("pass1", "pass1 minute grid (221 labelled patients)",
               pass1_patients, pass1_load, has_labels=True),
        Source("spark", "spark export (109 patients, unlabelled)",
               spark_patients, spark_load, has_labels=False),
        Source("aiims_adult", "AIIMS adults: pass1 + the newer per-vital export",
               aiims_patients, aiims_load, has_labels=True),
    ]
}

DEFAULT_SOURCE = "pass1"


def get(key: str) -> Source:
    if key not in REGISTRY:
        raise KeyError(f"unknown source {key!r}; available: {sorted(REGISTRY)}")
    return REGISTRY[key]
