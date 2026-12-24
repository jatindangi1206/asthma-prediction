"""Raw watch export -> one clean 1-minute sheet per patient, every count, and the HTML report.

    python pipeline.py <export folder>                      # writes <export folder>_clean/
    python pipeline.py <export folder> --out <folder> --patients <text file, one id per line> --since <date>

The rules, in order (README.md explains them in plain words):

    1 grid      every variable on 1-minute rows
    2 has_both  a patient with no HR or no HRV           -> dropped, no sheet
    3 hr_range  HR outside HR_KEEP                       -> the whole minute is removed
    4 hr_stuck  one HR value for HR_STUCK_MIN+ minutes   -> every minute of the run is removed
    5 temp      temperature outside TEMP_KEEP            -> that temperature becomes missing
    6 steps     10-minute record under STEPS_MIN steps   -> its steps become missing
    7 hrv       no HR left within HRV_HR_WINDOW minutes  -> that HRV becomes missing

Stuck HR goes before the HRV rule so that a frozen HR value cannot vouch for an HRV reading.
`check()` runs these rules on made-up data before every run and stops if any of them changed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

# ---- the locked rules ------------------------------------------------------------
HR_KEEP = (48.0, 210.0)       # bpm, both ends kept
HR_STUCK_MIN = 60             # minutes in a row on one exact value
TEMP_KEEP = (95.0, 105.0)     # deg F, both ends kept
STEPS_MIN = 100               # steps in one 10-minute record
HRV_HR_WINDOW = 10            # minutes before or after, inclusive

# ---- the export: <patient>/<folder>/*.csv ----------------------------------------
# variable: (folder, start column, end column or None, value columns)
FILES = {"hr": ("heartrate", "logDateTime", None, ["lastRate"]),
         "hrv": ("hrv", "createdTime", None, ["hrvValue"]),
         "temp": ("temperature", "createdTime", None, ["temperature"]),
         "spo2": ("spo2", "createdTime", None, ["spo2Value"]),
         "steps": ("steps", "logDateTime", "logEndTime", ["steps"]),
         "sleep": ("sleep", "logDateTime", "logEndTime", ["deepSleep", "lightSleep", "almostAwake"])}
LEVELS = ("hr", "hrv", "temp", "spo2")                       # one value at one moment
STAGES = ["deep_sleep", "light_sleep", "almost_awake"]       # sleep's value columns, renamed
STEPS = ("1_grid", "2_has_both", "3_hr_range", "4_hr_stuck", "5_temp", "6_steps", "7_hrv")
WINDOWS = (0, 5, 10, 15, 30)                                 # HRV windows shown for comparison
HERE = Path(__file__).resolve().parent


# ---- reading ---------------------------------------------------------------------
def patient_id(name: str) -> str:
    """a38 and a038 are one patient: a letter and a number becomes the letter and 3 digits."""
    m = re.fullmatch(r"([A-Za-z])(\d+)", name)
    return f"{m[1].lower()}{int(m[2]):03d}" if m else name


def patient_folders(export: Path) -> dict[str, Path]:
    names = {f[0] for f in FILES.values()}
    found = [d for d in sorted(export.iterdir()) if d.is_dir()
             and (re.fullmatch(r"[A-Za-z]\d+", d.name) or any((d / n).is_dir() for n in names))]
    out = {patient_id(d.name): d for d in found}
    if len(out) != len(found):
        raise SystemExit("Two folders in the export are the same patient (for example a38 and a038). Merge them first.")
    return out


def minute(s: pd.Series) -> pd.Series:
    """The clock time as written (its time zone is not used), cut to the minute."""
    return pd.to_datetime(s.astype(str).str.slice(0, 19), errors="coerce").dt.floor("min")


def read(folder: Path, var: str, since: pd.Timestamp = pd.Timestamp.min) -> pd.DataFrame:
    """One variable's raw records: start, end, value columns, and ok = readable and not dated before `since`."""
    name, a, b, values = FILES[var]
    cols = STAGES if var == "sleep" else [var]
    files = sorted(f for f in (folder / name).glob("*.csv") if not f.name.startswith("."))
    if not files:
        return pd.DataFrame({"start": pd.Series(dtype="datetime64[ns]"), "end": pd.Series(dtype="datetime64[ns]"),
                             **{c: pd.Series(dtype=float) for c in cols}, "ok": pd.Series(dtype=bool)})
    d = pd.concat([pd.read_csv(f, dtype=str, encoding="utf-8-sig") for f in files], ignore_index=True)
    missing = {a, b or a, *values} - set(d.columns)
    if missing:
        raise ValueError(f"{files[0]}: missing column(s) {sorted(missing)}; it has {list(d.columns)}")
    out = pd.DataFrame({"start": minute(d[a]), "end": minute(d[b or a]),
                        **{c: pd.to_numeric(d[v], errors="coerce") for c, v in zip(cols, values)}})
    out["ok"] = out.notna().all(axis=1) & (out["end"] >= out["start"])
    if len(out) >= 20 and out["ok"].mean() < 0.5:            # a changed format must not pass as missing data
        raise ValueError(f"{files[0]}: most rows cannot be read. Expected times like 2026-05-01T06:17:00 in {a} "
                         f"and numbers in {values}. First row: {d.iloc[0].to_dict()}")
    out["ok"] &= out["start"] >= since                      # a watch clock set wrong
    return out


def periods(r: pd.DataFrame) -> pd.DataFrame:
    """Step or sleep records; one reported twice for the same period keeps its larger values."""
    return r[r["ok"]].drop(columns="ok").groupby(["start", "end"], as_index=False).max()


def length(r: pd.DataFrame) -> np.ndarray:
    """Minutes a record covers: [start, end), and at least its own minute."""
    return np.maximum(((r["end"] - r["start"]).dt.total_seconds() / 60).to_numpy().astype(int), 1)


def spread(r: pd.DataFrame, col: str | None = None) -> pd.Series:
    """One entry per covered minute: `col` divided evenly over the record. Where two records
    overlap, a minute takes the larger value, never the sum."""
    n = length(r)
    offset = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    t = np.repeat(r["start"].to_numpy("datetime64[m]"), n) + offset.astype("timedelta64[m]")
    v = np.repeat((r[col].to_numpy(float) if col else np.ones(len(r))) / n, n)
    return pd.Series(v, index=pd.DatetimeIndex(t.astype("datetime64[ns]"), name="time")).groupby(level=0).max()


# ---- the seven steps -------------------------------------------------------------
def make_grid(raw: dict[str, pd.DataFrame], steps: pd.DataFrame, sleep: pd.DataFrame) -> pd.DataFrame:
    """Step 1. A row for every minute that holds anything. The two flags are 1 inside a record,
    0 elsewhere between the first and the last record, and empty (unknown) outside that."""
    level = {v: r[r["ok"]].groupby("start")[v].mean() for v, r in raw.items() if v in LEVELS}
    walk, rest = spread(steps, "steps"), spread(sleep)
    index = walk.index.union(rest.index)
    for s in level.values():
        index = index.union(s.index)
    d = pd.DataFrame({v: s.reindex(index) for v, s in level.items()}, index=index.rename("time"))
    d["steps"] = walk.reindex(index)
    for flag, on, r in (("steps_active", walk, steps), ("sleep_active", rest, sleep)):
        d[flag] = np.nan
        if len(r):
            d.loc[(index >= r["start"].min()) & (index < r["end"].max()), flag] = 0.0
            d.loc[index.isin(on.index), flag] = 1.0
    return d


def holds_data(d: pd.DataFrame) -> pd.Series:
    """A row exists only for a minute holding a reading, steps or sleep."""
    return d[[*LEVELS, "steps"]].notna().any(axis=1) | d["sleep_active"].eq(1)


def same_value_runs(hr: pd.Series) -> np.ndarray:
    """For each HR reading: how many consecutive minutes hold that same value around it."""
    t = hr.index.to_numpy("datetime64[m]").astype("int64")
    run = np.cumsum(np.r_[True, (np.diff(t) != 1) | (np.diff(hr.to_numpy()) != 0)][:len(hr)])
    return np.bincount(run)[run] if len(hr) else np.array([], int)


def minutes_to_hr(d: pd.DataFrame) -> pd.Series:
    """For each HRV reading: minutes to the nearest HR reading (infinite when there is none)."""
    v = d["hrv"].dropna()
    t, h = (x.index.to_numpy("datetime64[m]").astype("int64") for x in (v, d["hr"].dropna()))
    if not len(h):
        return pd.Series(np.inf, index=v.index)
    j = np.searchsorted(h, t)
    return pd.Series(np.minimum(np.abs(t - h[np.maximum(j - 1, 0)]), np.abs(h[np.minimum(j, len(h) - 1)] - t)), index=v.index)


def clean(grid: pd.DataFrame, steps: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Steps 2 to 7: the sheet as it stands after each one."""
    out = {"1_grid": grid}
    if grid["hr"].isna().all() or grid["hrv"].isna().all():
        return {**out, **dict.fromkeys(STEPS[1:], grid.iloc[:0])}
    out["2_has_both"] = d = grid
    out["3_hr_range"] = d = d[d["hr"].isna() | d["hr"].between(*HR_KEEP)]

    hr = d["hr"].dropna()
    stuck = hr.index[same_value_runs(hr) >= HR_STUCK_MIN]
    out["4_hr_stuck"] = d = d[~d.index.isin(stuck)]

    d = d.assign(temp=d["temp"].where(d["temp"].between(*TEMP_KEEP)))
    out["5_temp"] = d = d[holds_data(d)]

    low = steps["steps"] < STEPS_MIN
    artifact, real = spread(steps[low]), spread(steps[~low], "steps")
    d = d.copy()
    d.loc[d.index.isin(artifact.index), ["steps", "steps_active"]] = np.nan
    both = d.index.isin(real.index)                          # an overlapping real record wins
    d.loc[both, "steps"], d.loc[both, "steps_active"] = real.reindex(d.index[both]).to_numpy(), 1.0
    out["6_steps"] = d = d[holds_data(d)]

    near = minutes_to_hr(d)
    d = d.assign(hrv=d["hrv"].where(d.index.isin(near.index[near <= HRV_HR_WINDOW])))
    out["7_hrv"] = d[holds_data(d)]
    return out


def add_rem(sleep: pd.DataFrame) -> pd.DataFrame:
    """Each sleep record with its total and REM, in minutes. The watch gives no REM: it is what
    is left of the total, and only when all three stages are above 0 (0 = not scored)."""
    d = sleep.sort_values(["start", "end"]).reset_index(drop=True)
    d["sleep_total"] = (d["end"] - d["start"]).dt.total_seconds() / 60
    left = d["sleep_total"] - d[STAGES].sum(axis=1)
    d["rem_sleep"] = left.where(d[STAGES].gt(0).all(axis=1) & left.ge(0))
    return d


def write_sleep(d: pd.DataFrame, nights: pd.DataFrame) -> pd.DataFrame:
    """Every sleep record's minutes, once, on its first minute still in the sheet. Where two
    records overlap the second takes the next free minute, so column sums stay right."""
    cols = ["sleep_total", *STAGES, "rem_sleep"]
    d = d.assign(**dict.fromkeys(cols, np.nan))
    row, rec, free = [], [], 0
    for i, (a, b) in enumerate(zip(d.index.searchsorted(nights["start"]), d.index.searchsorted(nights["end"]))):
        a = max(a, free)
        if a < b:
            row.append(a)
            rec.append(i)
            free = a + 1
    d.iloc[row, [d.columns.get_loc(c) for c in cols]] = nights.iloc[rec][cols].to_numpy(float)
    return d


# ---- the counts ------------------------------------------------------------------
def count(d: pd.DataFrame) -> dict:
    return {"minutes": len(d), **{c: int(d[c].notna().sum()) for c in (*LEVELS, "steps")},
            "sleep": int(d["sleep_active"].eq(1).sum())}


def repeats(raw: dict[str, pd.DataFrame], grid: pd.DataFrame) -> list[dict]:
    """Readings that fall on a minute another reading already has. A step or sleep record is a
    repeat only of one with the same start and end; `minutes_twice` also counts overlaps."""
    out, have = [], count(grid)
    for var, r in raw.items():
        if r.empty:
            continue
        x = r[r["ok"]]
        n = length(x)
        t = np.repeat(x["start"].to_numpy("datetime64[m]").astype("int64"), n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        reading = x.groupby(STAGES if var == "sleep" else [var]).ngroup().to_numpy()
        g = pd.Series(np.repeat(reading, n)).groupby(t)
        size = g.size()
        assert len(size) == have[var], f"{var}: the grid lost a minute"
        out.append({"variable": var, "readings": len(r), "unreadable": int((~r["ok"]).sum()),
                    "repeats": int(x.duplicated(["start", "end"]).sum()), "minutes_twice": int((size > 1).sum()),
                    "values_differ": int((g.max() != g.min()).sum())})
    return out


def facts(s: dict, steps: pd.DataFrame, nights: pd.DataFrame, sheet: pd.DataFrame) -> dict[str, Counter]:
    """Cohort totals the report quotes, and the spread each threshold is applied to."""
    listed = lambda x: Counter(np.asarray(x, dtype=float).tolist())
    hr, temp = s["3_hr_range"]["hr"].dropna(), s["4_hr_stuck"]["temp"].dropna()
    into, runs, near = s["2_has_both"]["hr"], same_value_runs(hr), minutes_to_hr(s["6_steps"])
    long, kept, three = runs[runs >= HR_STUCK_MIN], len(s["2_has_both"]) > 0, nights[STAGES].gt(0).all(axis=1)
    rem = nights["rem_sleep"]
    return {"hr_value": listed(into.dropna()), "temp_value": listed(temp), "step_count": listed(steps["steps"]),
            "hrv_near": listed(near.clip(upper=61)),         # 61 = more than 60
            "hr_run": Counter({float(k): round(n / k) for k, n in Counter(runs.tolist()).items()}),
            "hrv_window": Counter({w: int((near <= w).sum()) for w in WINDOWS}),
            "facts": Counter(
                hr_below=int((into < HR_KEEP[0]).sum()), hr_above=int((into > HR_KEEP[1]).sum()),
                stuck_parts=round(sum(1 / long)) if len(long) else 0, stuck_patients=int(len(long) > 0),
                temp_below=int((temp < TEMP_KEEP[0]).sum()), temp_above=int((temp > TEMP_KEEP[1]).sum()),
                step_records=len(steps), step_minutes=int(length(steps).sum()), step_ten=int((length(steps) == 10).sum()),
                step_records_kept=len(steps) if kept else 0,
                step_records_artifact=int((steps["steps"] < STEPS_MIN).sum()) if kept else 0,
                nights=len(nights), night_minutes=int(length(nights).sum()), nights_three=int(three.sum()),
                nights_rem=int((rem > 0).sum()), nights_full=int((rem == 0).sum()), nights_over=int((three & rem.isna()).sum()),
                sheet_nights=int(sheet["sleep_total"].notna().sum()), sheet_rem=int((sheet["rem_sleep"] > 0).sum()),
                sheet_rem_patients=int((sheet["rem_sleep"] > 0).any()))}


def one(job: tuple) -> tuple:
    """One patient, start to end. -> id, counts per step, repeats, facts, first and last day."""
    pid, folder, out, since = job
    raw = {v: read(folder, v, since) for v in FILES} if folder else {}
    counts = {"0_raw": {"minutes": 0, **{v: len(raw[v]) if raw else 0 for v in FILES}}}
    if not any(r["ok"].any() for r in raw.values()):
        return pid, counts, [], {}, None
    steps, sleep = periods(raw["steps"]), periods(raw["sleep"])
    s = clean(make_grid(raw, steps, sleep), steps)
    nights = add_rem(sleep)
    sheet = write_sleep(s["7_hrv"], nights)
    if len(sheet):
        assert sheet["hr"].dropna().between(*HR_KEEP).all() and sheet["temp"].dropna().between(*TEMP_KEEP).all()
        assert sheet.index.is_unique and sheet.index.is_monotonic_increasing
        sheet.to_csv(out / "final" / f"{pid}.csv", float_format="%.6g")
    days = (str(sheet.index[0].date()), str(sheet.index[-1].date())) if len(sheet) else None
    return (pid, {**counts, **{k: count(v) for k, v in s.items()}}, repeats(raw, s["1_grid"]),
            {**facts(s, steps, nights, sheet), "early": Counter({v: int((r["start"] < since).sum()) for v, r in raw.items()})}, days)


# ---- the lock --------------------------------------------------------------------
def check() -> None:
    """Every rule at its edge, on made-up data. Fails if a rule or its order is changed."""
    i = pd.date_range("2026-01-01", periods=300, freq="min", name="time")
    records = lambda a, b, **v: pd.DataFrame({"start": i[a], "end": i[b], **v})
    g = pd.DataFrame(np.nan, index=i, columns=[*LEVELS, "steps", "steps_active", "sleep_active"])
    g["temp"] = 98.0
    put = lambda rows, col, v: g.isetitem(g.columns.get_loc(col), g[col].mask(np.isin(np.arange(300), rows), v))
    g.loc[i[:200], "hr"] = 70.0 + np.arange(200) % 5
    for rows, col, v in (([5], "hr", 47.9), ([6], "hr", 48), ([7], "hr", 210), ([8], "hr", 210.1),
                         (range(50, 110), "hr", 88), (range(120, 179), "hr", 99),       # 60 in a row; 59 in a row
                         ([60, 209, 210], "hrv", 40),                                   # last HR is at 199
                         ([220], "temp", 94.9), ([221], "temp", 95), ([222], "temp", 105), ([223], "temp", 105.1),
                         (range(250, 260), "steps", 9.9), (range(270, 280), "steps", 10)):
        put(list(rows), col, v)
    steps = records([250, 270], [260, 280], steps=[99.0, 100.0])
    f = clean(g, steps)["7_hrv"]
    gone = [5, 8, *range(50, 110), 220, 223]
    assert f.index.equals(i.delete(gone)), "HR range, stuck HR or temperature rule"
    assert f["hrv"].dropna().index.tolist() == [i[209]], "HRV rule"
    assert f["steps"].dropna().index.tolist() == list(i[270:280]), "steps rule"
    for col in ("hr", "hrv"):
        assert clean(g.assign(**{col: np.nan}), steps)["7_hrv"].empty, "patients without HR or HRV"
    w = spread(records([0, 5], [10, 15], steps=[100.0, 200.0]), "steps")
    assert w.tolist() == [10.0] * 5 + [20.0] * 10, "spreading steps"
    n = add_rem(records([0, 59, 100, 200], [60, 90, 120, 205], deep_sleep=[20, 10, 15, 0], light_sleep=[20, 11, 15, 0],
                        almost_awake=[5, 10, 5, 0]))
    assert n["sleep_total"].tolist() == [60, 31, 20, 5] and n["rem_sleep"].fillna(-1).tolist() == [15, 0, -1, -1], "REM"
    w = write_sleep(g.drop(i[:3]), n)                        # the first record's first minutes were filtered out
    assert w["sleep_total"].dropna().to_dict() == {i[3]: 60, i[59]: 31, i[100]: 20, i[200]: 5}, "sleep once per record"
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "heartrate").mkdir()
        (Path(tmp) / "heartrate" / "x.csv").write_text("logDateTime,lastRate\n2024-12-31T23:59:59,70\n2025-01-01T00:00:00,70\n")
        assert read(Path(tmp), "hr", pd.Timestamp("2025-01-01"))["ok"].tolist() == [False, True], "records before --since"


def main() -> None:
    ap = argparse.ArgumentParser(description="Raw watch export -> clean 1-minute sheets, counts and report.")
    ap.add_argument("export", type=Path, help="folder with one folder per patient")
    ap.add_argument("--out", type=Path, help="new folder to write (default: <export>_clean)")
    ap.add_argument("--patients", type=Path, help="text file, one id per line, to also count patients who have no folder")
    ap.add_argument("--since", type=pd.Timestamp, default=pd.Timestamp.min, help="ignore records dated before this day, e.g. 2025-01-01")
    a = ap.parse_args()
    import report                                            # here, because report imports this file
    check()
    if not a.export.is_dir():
        raise SystemExit(f"No such folder: {a.export}")
    export = a.export.resolve()
    out = (a.out or export.with_name(export.name + "_clean")).resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists. Delete or rename it, or choose another --out.")
    folders = patient_folders(export)
    if not folders:
        raise SystemExit(f"No patient folders in {export}. Expected <patient>/heartrate/*.csv and so on.")
    listed = {patient_id(x.strip().strip('"')) for x in a.patients.read_text(encoding="utf-8-sig").splitlines() if x.strip()} if a.patients else set()
    pids = sorted(listed | set(folders))

    # built beside the target and renamed at the end, so a half-finished run never looks finished
    tmp = out.with_name(out.name + "_unfinished")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "final").mkdir(parents=True)
    rows, again, days, total = [], [], {}, {}
    with ProcessPoolExecutor(min(8, max(1, (os.cpu_count() or 2) - 1))) as pool:
        done = pool.map(one, [(p, folders.get(p), tmp, a.since) for p in pids])
        for k in range(1, len(pids) + 1):
            try:
                pid, counts, rep, fact, day = next(done)
            except ValueError as e:                          # a file this code cannot read: say which, and stop
                pool.shutdown(cancel_futures=True)
                raise SystemExit(f"\nStopped. {e}")
            rows += [{"p_id": pid, "step": s, **c} for s, c in counts.items()]
            again += [{"p_id": pid, **r} for r in rep]
            days[pid] = day
            for name, c in fact.items():
                total.setdefault(name, Counter()).update(c)
            print(f"\r{k} of {len(pids)} patients", end="", flush=True)
    print()
    if not any(days.values()):
        raise SystemExit("No patient has both HR and HRV, so there is nothing to write.")
    pd.DataFrame(rows).to_csv(tmp / "counts_by_patient.csv", index=False)
    pd.DataFrame(again).to_csv(tmp / "repeats_by_patient.csv", index=False)
    numbers = {"export": export.name, "days": days, "since": str(a.since.date()), **{k: dict(sorted(c.items())) for k, c in total.items()}}
    (tmp / "counts.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")

    report.write(tmp)
    (tmp / "code").mkdir()
    for f in ("pipeline.py", "report.py", "requirements.txt"):
        shutil.copy(HERE / f, tmp / "code" / f)
    readme = next(p for p in (HERE / "README.md", HERE.parent / "README.md") if p.exists())   # beside the code, or one up in a shared folder
    shutil.copy(readme, tmp / "README.md")
    tmp.rename(out)
    print(f"{sum(map(bool, days.values()))} final sheets, from {len(pids)} patients.\nOpen {out / 'report.html'}")


if __name__ == "__main__":
    main()
