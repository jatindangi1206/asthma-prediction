"""One patient followed from aiims-exports/ to every model's input and prediction, so each
step can be checked by hand.

    WEARABLE_DATA=data/aiims PYTHONNOUSERSITE=1 .venv/bin/python scripts/pipeline_trace.py [--pid a019]

Writes, all under data/ (local only, never committed, never published — patient rows):

    <data>/trace/index.html                       the page (template: scripts/pipeline_trace_page.html)
    <data>/trace/<pid>/1_cleaning/                raw export -> steps 1-3 -> ingest -> labels
    <data>/trace/<pid>/2_steps/                   this patient's rows of every smooth / detect /
                                                  forecast / encode result a model used, and the
                                                  exact numbers each foundation model was handed
    <data>/trace/<pid>/3_model_inputs/<path>/     this patient's rows of each train/test table
    <data>/trace/<pid>/4_predictions/<path>/      this patient's predicted probabilities

Every step is compared with its input on this patient's rows: rows removed / added, columns
added / removed / renamed, and for every kept column how many values changed — so "nothing
changed" is a measured statement, not an assumption. Nothing is recomputed except cleaning
steps 1-3 (never stored; re-run with ingest's own functions) and the foundation models'
input matrices (rebuilt with the same functions their steps call, up to the model itself).
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from wearable import cleaning, clinical, config, registry, sources, splits, windowing  # noqa: E402
from wearable.chunking import assign_chunks  # noqa: E402
from wearable.config import CHANNELS, DATA, LABELS_CSV, processed_path  # noqa: E402
from wearable.encoders._resample import fit_length, standardise  # noqa: E402
from wearable.forecasting import _base as fbase  # noqa: E402
from wearable.steps import daily, detect, encode, evaluate, forecast, ingest, join, model, smooth  # noqa: E402

RUNS = Path(DATA) / "runs"
OUT = Path(DATA) / "trace"
INPUTS = Path(DATA) / "model_inputs" / "by_path"
XL_ROWS, XL_COLS, COLINFO_MAX, PREVIEW_ROWS = 1_048_576, 16_384, 3000, 40
VITALS = ("heartrate", "hrv", "temperature", "spo2", "steps", "sleep")
SIG_COL = {"hrv": "hrvValue"}


# ---------------------------------------------------------------- helpers
def rel(p) -> str:
    return os.path.relpath(Path(p).resolve(), OUT.resolve())


def code(obj, label=None) -> dict:
    obj = inspect.unwrap(obj)
    f = Path(inspect.getsourcefile(obj)).resolve()
    line = 1 if inspect.ismodule(obj) else inspect.getsourcelines(obj)[1]
    name = f.name if inspect.ismodule(obj) else f"{f.name}:{obj.__name__}"
    return {"label": label or name, "href": rel(f) + (f"#L{line}" if line > 1 else ""),
            "where": f"{f.relative_to(ROOT)}:{line}"}


def const(name: str) -> dict:
    txt = (ROOT / "wearable/config.py").read_text().splitlines()
    line = next(i for i, t in enumerate(txt, 1) if re.match(rf"{name}\s*=", t))
    return {"label": f"config.{name} = {getattr(config, name)!r}",
            "href": rel(ROOT / "wearable/config.py") + f"#L{line}", "where": f"wearable/config.py:{line}"}


POOL = {"smooth": "smoothing", "forecast": "forecasting", "encode": "encoders", "model": "models",
        "detect": "cpd"}


def method_files(step: str, method: str) -> list[dict]:
    """The method's own module(s): a detect ensemble lists each detector."""
    pool = POOL.get(step)
    if not pool:
        return []
    names = method.split("@")[0].split("+") if step == "detect" else [method.split("@")[0]]
    out = []
    for n in names + (["_whiten"] if step == "detect" else []):
        f = ROOT / "wearable" / pool / f"{n}.py"
        if f.exists():
            out.append({"label": str(f.relative_to(ROOT)), "href": rel(f), "where": str(f.relative_to(ROOT))})
    return out


def method_label(step: str, method: str) -> str:
    try:
        return registry.get(POOL[step], method.split("@")[0]).label
    except Exception:
        return ""


def describe(path: Path, info=True, preview=False) -> dict:
    path = Path(path)
    d = {"path": rel(path), "name": path.name, "size": path.stat().st_size if path.exists() else 0}
    if not path.exists():
        return {**d, "missing": True}
    if path.suffix != ".csv":
        return d
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split(",")
    d["cols"] = len(header)
    if info and len(header) <= COLINFO_MAX:
        t = pd.read_csv(path, dtype=str, low_memory=False)
        d["rows"] = len(t)
        d["colinfo"] = [[c, (str(t[c].dropna().iloc[0])[:40] if t[c].notna().any() else None),
                         int(t[c].notna().sum())] for c in t.columns]
        if preview and len(t) <= PREVIEW_ROWS:
            d["preview"] = t.fillna("").values.tolist()
    elif info:
        d["rows"] = sum(1 for _ in open(path)) - 1
        d["colinfo"] = [[c, None, None] for c in header[:COLINFO_MAX]]
        d["colinfo_cut"] = len(header)
    if "rows" in d:
        d["excel"] = d["rows"] + 1 <= XL_ROWS and d["cols"] <= XL_COLS
    return d


def cohort(src: Path) -> dict:
    return {"path": rel(src), "name": Path(src).name, "size": Path(src).stat().st_size if Path(src).exists() else 0}


def cut(src: Path, pid: str, dst: Path) -> Path:
    """This patient's rows of a cohort-wide table (p_id is the first column)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".parquet":
        pd.read_parquet(src, filters=[("p_id", "==", pid)]).to_csv(dst, index=False)
        return dst
    with open(dst, "w") as out:
        out.write(open(src).readline())
        out.flush()
        subprocess.run(["grep", "-E", f"^{pid},", str(src)], stdout=out)
    return dst


def link(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        dst.write_bytes(Path(src).read_bytes())
    return dst


def transpose_if_wide(p: Path) -> Path | None:
    with open(p) as fh:
        if len(fh.readline().split(",")) <= XL_COLS:
            return None
    q = p.with_name(p.stem + "_transposed.csv")
    pd.read_csv(p, dtype=str).set_index("date").T.to_csv(q, index_label="column")
    return q


def same(a: pd.Series, b: pd.Series) -> np.ndarray:
    """Equal values, or both blank; numbers compared to 1e-9 relative."""
    na, nb = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
    num = na.notna() & nb.notna()
    eq = (a.isna() & b.isna()) | (a.astype(str) == b.astype(str))
    eq |= num & np.isclose(na.fillna(0), nb.fillna(0), rtol=1e-9, atol=1e-12)
    return eq.to_numpy()


def compare(before: pd.DataFrame, after: pd.DataFrame, key, rename=None, note=None) -> dict:
    """What a step did to this patient's rows: the measured difference, column by column."""
    rename = rename or {}
    b = before.rename(columns=rename)
    ca, cb = list(b.columns), list(after.columns)
    out = {"rows_before": len(before), "rows_after": len(after),
           "added": [c for c in cb if c not in ca], "removed": [c for c in ca if c not in cb],
           "renamed": [[o, n] for o, n in rename.items()], "changed": [], "unchanged": []}
    if note:
        out["note"] = note
    if key in b and key in after:
        m = b.merge(after, on=key, how="outer", indicator=True, suffixes=("\0a", "\0b"))
        out["rows_removed"] = int((m["_merge"] == "left_only").sum())
        out["rows_added"] = int((m["_merge"] == "right_only").sum())
        both = m[m["_merge"] == "both"]
        out["rows_matched"] = len(both)
        for c in (c for c in cb if c in ca and c != key):
            x, y = both[f"{c}\0a"], both[f"{c}\0b"]
            diff = ~same(x, y)
            n = int(diff.sum())
            if n:
                blanked = int((x.notna() & y.isna())[diff].sum())
                filled = int((x.isna() & y.notna())[diff].sum())
                out["changed"].append([c, n, blanked, filled, n - blanked - filled])
            else:
                out["unchanged"].append([c, int(x.notna().sum())])
    return out


def read(p) -> pd.DataFrame:
    return pd.read_csv(p, dtype=str, low_memory=False)


# ---------------------------------------------------------------- what each column means
DETECTORS = {"bocpd": "BOCPD (Bayesian online change point)", "kcpd": "kernel change point",
             "kalman": "Kalman-filter checks", "hmm": "hidden Markov model", "drift": "nightly drift",
             "tda": "topology (shape) detector"}
STATS = {"mean": "average", "std": "spread (standard deviation)", "min": "lowest", "max": "highest",
         "minutes": "total minutes", "bouts": "number of separate runs (bouts)", "count": "number of flagged readings"}
GLOSSARY = {
    "exact": {
        # raw export
        "logDateTime": "Start time as exported. Heart rate: the reading's time. Steps and sleep: the start of the chunk.",
        "logEndTime": "End time of a steps or sleep chunk, as exported.",
        "lastRate": "Heart rate, beats per minute, as exported. Becomes `hr` in step 1.",
        "temperature": "Skin temperature, °F, as exported. Becomes `temp` in step 1.",
        "spo2Value": "Blood oxygen %, as exported. Becomes `spo2` in step 1.",
        "distance": "Distance walked in the steps chunk. Not read by the pipeline: dropped in step 1.",
        "lightSleep": "Minutes of light sleep in the sleep chunk, as exported. Becomes `light_sleep` in step 1.",
        "deepSleep": "Minutes of deep sleep in the sleep chunk, as exported. Becomes `deep_sleep` in step 1.",
        "almostAwake": "Minutes almost awake in the sleep chunk, as exported. Becomes `almost_awake` in step 1.",
        "p_id": "Patient id.",
        # cleaned minutes
        "time": "The minute (timestamp cut to the minute; the +05:30 text dropped, clock kept).",
        "createdTime": "Time of the reading (raw HRV/temperature/SpO2 file: as exported; from ingest on: to the minute).",
        "hr": "Heart rate, bpm (average of the readings in that minute).",
        "hrv": "HRV, ms: SDNN over about 10 min (the watch caps it at 129). Called `hrvValue` again from ingest on.",
        "hrvValue": "HRV, ms: SDNN over about 10 min as the watch reports it (capped at 129).",
        "temp": "Skin temperature, °F.",
        "spo2": "Blood oxygen, %.",
        "steps": "Raw file: steps in the whole chunk. After step 1: the chunk's steps divided evenly over its minutes, "
                 "so a day's sum is the day's steps.",
        "steps_active": "1 = walking minute (inside a steps chunk), 0 = inside the period the steps file covers but no "
                        "chunk, blank = outside it (unknown).",
        "sleep_active": "1 = asleep (inside a sleep chunk), 0 = inside the period the sleep file covers but no chunk, "
                        "blank = unknown.",
        "deep_sleep": "Deep-sleep minutes of the sleep chunk divided evenly over its minutes (a day's sum = minutes of deep sleep).",
        "light_sleep": "Light-sleep minutes of the sleep chunk divided evenly over its minutes.",
        "almost_awake": "Almost-awake minutes of the sleep chunk divided evenly over its minutes.",
        "minute_diff": "Minutes since the previous row of this file (filler rows count as rows).",
        # labels
        "date": "The calendar day.",
        "exac_day": "1 = the day is inside an exacerbation episode in the patient sheet, 0 = not, blank = after the "
                    "sheet's cutoff (unknown, never scored).",
        "episode": "The episode the day is inside: <patient>_<episode's first day YYYYMMDD>. Blank otherwise.",
        "sample": "1 = the day can be scored: it has a valid heart-rate minute and is on or before the sheet's cutoff.",
        "label": "DETECTION target. 1 = a sample day inside an episode.",
        "onset_valid": "1 = the day can be scored for ONSET: a sample day, not inside an episode, at least 3 days "
                       "before the cutoff / last recorded day.",
        "onset_label": "ONSET target. 1 = an episode starts 1-3 days after this day.",
        "onset_id": "The episode that starts within the next 3 days (id as in `episode`).",
        "group": "aiims_adult or aiims_paed (from the id's first letter).",
        # model tables
        "y": "The answer the model learns: `label` in a detection table, `onset_label` in an onset table.",
        "event": "Episode id (`episode` for detection, `onset_id` for onset); blank on negative days. Used to score "
                 "per episode, never a feature.",
        "y_prob": "The model's probability that y = 1 on this day.",
        "split": "train / val / external: which patient set the patient is in.",
        "exacerbator": "1 = the patient has a scoreable exacerbation day (used to balance the split).",
        # smooth / forecast
        "chunk_id": "Unbroken piece number, from 1. A new piece starts after a gap of 180 min or more; methods "
                    "restart there.",
        "gap_flag": "1 = this row has no reading (an ingest filler row inside a long gap). join turns it into "
                    "_mean/_std/_min/_max = the share of the day spent in long gaps, i.e. wear, not the body; the "
                    "wear filter (join.WEAR) does not catch these columns.",
        # detect
        "noise_z": "The reading through the noise model: centred and scaled for hour of day and sleep/rest/walking, "
                   "then a robust Kalman innovation — how unusual it is, in standard deviations.",
        "noise_scale": "The patient's noise scale the model used.",
        "reentry_jump_z": "Level jump across a gap (z), recorded once the settle window after the gap has passed.",
        "reentry_gap_min": "Length of that gap, minutes.",
        "armed": "1 = detectors may alarm (after the patient's first 1,440 worn minutes and outside settle windows).",
        "anomaly_present": "1 = at least one detector flagged this reading.",
        "primary_phenotype": "The kind of change the strongest detector saw.",
        "magnitude": "How large that change was.",
        "from": "First time this row's settings apply from.", "calibration": "Calibration method (shuffle or sts).",
        "recal": "Recalibration number.", "null_worn_days": "Worn days in the no-change copy used to set thresholds.",
        "fallback_reason": "Why a fallback was used, if one was.", "occupancy_cap": "Upper limit on the share of "
        "armed readings a threshold may flag on the no-change copy.",
        "null_union_rate": "All detectors together: alarms per worn day on the no-change copy.",
        "null_union_occupancy": "All detectors together: share of armed readings flagged on the no-change copy.",
        "reason": "Why (a failure, a fallback, a status).", "exposure_unit": "Unit the rates are measured in.",
        "status": "Outcome for this patient / fit.", "n_history": "Readings of history the fit used.",
        "hour_center": "Noise model: centre by hour of day.", "hour_scale": "Noise model: scale by hour of day.",
        "state_offset": "Noise model: centre offset per sleep/rest/walking state.",
        "state_ratio": "Noise model: scale ratio per state.", "ou_a": "Noise model: persistence between readings.",
        "ou_tau": "Noise model: correlation time, minutes.", "tail_nu": "Noise model: tail heaviness.",
        "tail_scale": "Noise model: tail scale.",
        # evaluate
        "metric": "Score name (file name in wearable/metrics/).", "kind": "model = scored per day at the fixed "
        "threshold; event = scored per episode.", "value": "The score.", "lo": "Lower end of the 95 % interval "
        "(resampling test patients).", "hi": "Upper end of the 95 % interval.",
        "higher_is_better": "True = a larger value is better.", "band": "Predicted-probability band.",
        "n_days": "Test days.", "n_pos_days": "Test days with y = 1.", "predicted": "Mean predicted probability.",
        "observed": "Share of those days that were truly y = 1.", "n_events": "Episodes.", "n_patients": "Patients.",
        # join extras
        "watch_hours": "Hours that day with a valid heart-rate minute (how long the watch was worn).",
        "watch_hrv_n": "Number of HRV readings that day.",
        "watch_sleep_min": "Minutes that day with a sleep flag recorded.",
        "st_age": "Age, years (patient sheet).", "st_sex": "Sex: 1 male, 0 female (patient sheet).",
        "st_fev1_pct": "FEV1 before the reliever, % of predicted (lung-function test).",
        "st_fev1fvc": "FEV1/FVC before the reliever, %.", "st_fev1_rev": "% change in FEV1 after the reliever.",
        "st_prior_episodes": "Children: attacks in the past 12 months (capped at 3).",
        "st_prior_hosp": "Children: hospital stays (capped at 2).",
        "st_control": "Children: asthma control (0 controlled, 1 partly, 2 uncontrolled).",
        "st_log_feno": "log FeNO.", "st_ics_ug_day": "Inhaled-steroid dose, µg/day.", "st_bmi": "BMI.",
        "st_upper_airway": "Children: nose/sinus problems.",
        "steps_total": "Steps that day.", "walking_minutes": "Walking minutes that day.",
        "walks": "Separate walks that day (runs of consecutive walking minutes).",
        "n_rows": "Real readings that day.",
    },
    "patterns": [
        [r"^has_(\w+)$", "1 = the day has at least one $1 value after cleaning."],
        [r"^smoothed_(\w+)$", "The smoother's estimate of the $1 level at this time (from this and earlier readings)."],
        [r"^residual_(\w+)$", "Reading minus the smoothed level ($1)."],
        [r"^predicted_(\w+)$", "What the frozen forecaster expected the $1 reading to be (from earlier readings only)."],
        [r"^surprise_(\w+)$", "Reading minus the forecast ($1), in its own units."],
        [r"^tail_(\w+)$", "Where the reading fell in the forecast's distribution, 0-1 (near 0 or 1 = surprising)."],
        [r"^(\w+?)_available$", "1 = detector `$1` had enough history to score this reading."],
        [r"^(\w+?)_score_(\w+)$", "Detector `$1`'s score for its `$2` statistic (alarm when above the threshold)."],
        [r"^(\w+?)_threshold_(\w+)$", "Detector `$1`'s threshold for `$2` at this time (set on the no-change copy)."],
        [r"^(\w+?)_anomaly_event_start$", "1 = first reading of a run of `$1` flags (counts events)."],
        [r"^(\w+?)_anomaly$", "1 = detector `$1` flagged a change at this reading."],
        [r"^(\w+?)_phenotype$", "The kind of change detector `$1` saw."],
        [r"^(\w+?)_magnitude$", "How large the change detector `$1` saw was."],
        [r"^thr_(\w+)$", "Threshold for `$1` from this recalibration."],
        [r"^null_occupancy_(\w+)$", "Share of armed readings `$1` flagged on the no-change copy."],
        [r"^null_rate_(\w+)$", "`$1` alarms per worn day on the no-change copy."],
        [r"^status_(\w+)$", "Calibration outcome for `$1`."],
        [r"^e(\d+)$", "Embedding number $1: one of the numbers the frozen encoder outputs for the window (no single meaning)."],
        [r"^c(\d+)$", "Context slot $1 of 512 (oldest first): the reading in that 10-min slot, blank = no reading."],
        [r"^s(\d+)$", "Window slot $1 (oldest first): the mean reading in that slot, blank = no reading."],
        [r"^x(\d+)$", "Model input point $1: the window after resizing to 512 points and standardising (mean 0, sd 1)."],
        [r"^shape_(hrv?)_(\w+)$", "Average $1 that day while $2 (asleep / rest = awake not walking / walking / night "
                                  "= before 06:00 / day = 10:00-17:59)."],
    ],
    "detectors": DETECTORS, "stats": STATS,
}

FILE_DOCS = {
    ("evaluate", "metrics.csv"): "Every score for this model over all test days, one row each. kind model = per day "
        "at the fixed threshold; event = per episode (caught if any of its days was flagged). lo/hi = 95 % interval "
        "from resampling test patients, only for some scores.",
    ("evaluate", "calibration.csv"): "Test days grouped by predicted probability: how many, how many truly y = 1, the "
        "mean predicted probability and the share observed. Calibrated = predicted close to observed.",
    ("evaluate", "metrics_by_group.csv"): "metrics.csv again for adults and children separately, with their days, "
        "positive days, episodes and patients.",
    ("model", "predictions.csv"): "One row per test day: the model's probability (y_prob) that y = 1, next to the true y.",
    ("detect", "detected.csv"): "One row per reading: the noise model's value, each detector's score, threshold and "
        "flag, and the ensemble's verdict.",
    ("detect", "calibration.csv"): "One row per patient per recalibration: the threshold set for each detector "
        "statistic on a no-change copy of the patient's own past days, and how often it fired there.",
    ("detect", "noise_fits.csv"): "The noise model fitted for each patient at arming and every midnight.",
    ("detect", "patient_status.csv"): "Whether detection ran for each patient, and why not.",
    ("any", "failures.csv"): "Patients the method could not process, and why. Empty for this patient = it worked.",
    ("smooth", "smoothed.csv"): "One row per row of the ingest file (filler rows included), with the smoothed level "
        "and the residual.",
    ("forecast", "forecasted.csv"): "One row per row of the ingest file, with the forecast, the surprise and the tail.",
    ("encode", "embedded.csv"): "One row per patient-day: the encoder's output numbers for the window ending that day.",
    ("join", "train.csv"): "Training rows: one per scoreable day of a training patient.",
    ("join", "test.csv"): "Validation rows: one per scoreable day of a validation patient (what the scores are on).",
}


def doc(step, name):
    return FILE_DOCS.get((step, name)) or FILE_DOCS.get(("any", name), "")


# ---------------------------------------------------------------- method notes (plain words, from each module)
SMOOTHERS = {
    "anrewma": "Turns each reading into a z-score against a running average and spread built from past readings "
               "only, smooths that with an exponentially weighted average that gives outliers less weight, then "
               "turns it back into the signal's units.",
    "ctimm": "Several Kalman filters run side by side on the log values, each allowing a different amount of change "
             "per minute (calm to volatile). At each reading their estimates are mixed by how likely each mode is; "
             "modes can switch. Uses the real minutes between readings.",
    "gammadglm": "Treats each reading as drawn from a Gamma distribution around a slowly moving level plus a 24-hour "
                 "rhythm. The discount settings (0.99) set how fast level and rhythm may move. Positive by design.",
    "gpssm": "Learns, per patient, how the log value carries over from one reading to the next (a Gaussian process "
             "fits that), then runs a Kalman filter forward with it.",
    "hrkf": "A Kalman filter on log values with a level and a 24-hour rhythm; a reading far from the prediction is "
            "down-weighted (Huber loss) so one spike cannot drag the estimate.",
    "kim": "Two regimes, each a level the log value returns to with its own noise. The filter keeps a probability for "
           "each regime and mixes their estimates, forward only.",
    "krlst": "An online kernel regression on the log values against real elapsed minutes; it keeps at most 100 past "
             "points and slowly forgets old ones (λ 0.995).",
    "logmhw": "Holt-Winters on log values: a level, a damped trend and a time-of-day pattern by clock time, each "
              "updated at a fixed rate; the rates are first fitted to the patient's series.",
    "ossa": "At each reading, the last (up to 144) log readings are arranged in a trajectory matrix; its two leading "
            "components are kept and the newest point is rebuilt from them.",
    "rspf": "500 simulated paths of the log value, each in one of 3 regimes (levels from the patient's own quantiles) "
            "that switch by a sticky Markov chain; the estimate is their weighted average.",
}
# CLAUDE.md H9: how far a value at time t moves when later rows arrive (0 = never)
LOOKAHEAD = {"rspf": 3.16, "logmhw": 1.73, "ossa": 0.739, "hrkf": 0.357, "gpssm": 0.326, "krlst": 0.270,
             "gammadglm": 0.127, "kim": 0.115, "ctimm": 0.097, "anrewma": 0.0}
DETECTOR_NOTES = {
    "bocpd": "the probability that a new segment (a new level) has just begun",
    "kcpd": "whether the recent readings' distribution differs from the window before",
    "kalman": "a single reading far off (spike), a slow move away (drift), readings becoming more correlated (acf)",
    "hmm": "the probability of being in a volatile state, filtered forward",
    "drift": "each night's sleep level (18:00-12:00) against the patient's recent nights; flags the reading where "
             "the nightly verdict arrives",
    "tda": "the shape of the last 24 h of readings against the 24 h before (clusters and loops)",
}
STEP_RULES = {
    "smooth": ["Reads one channel's ingest file. Only rows with a reading are smoothed; filler rows stay and get no "
               "estimate (gap_flag = 1).",
               f"chunk_id: a new piece after every gap of {config.GAP_THRESHOLD_MIN:g} min or more; the method "
               "restarts there with fresh state.",
               "Adds smoothed_<sig> (the level), residual_<sig> = reading − level, gap_flag, chunk_id. The reading "
               "and minute_diff are passed through unchanged (checked below).",
               "Patients it cannot smooth are in failures.csv and have no rows."],
    "detect": ["Reads the column chosen by --on (raw, smoothed, residual, surprise or tail) through a per-patient "
               "noise model (cpd/_whiten.py) -> noise_z.",
               "Nothing alarms before the patient's first worn day (armed = 0). Each detector's threshold is set on a "
               "no-change copy of the patient's own past days (calibration.csv), no labels.",
               "Adds, per detector: _anomaly (1 = change flagged), _phenotype, _magnitude, scores, thresholds, "
               "_available; plus anomaly_present (any detector), _event_start (first reading of a run).",
               "join later keeps only the flags (as counts and events) and magnitudes; scores, thresholds, "
               "_available, armed, noise_scale and reentry_gap_min never become features."],
    "forecast": [f"The channel's readings are laid on a {fbase.CADENCE_MIN:g}-min grid per unbroken piece (blank where "
                 "there is no reading; two readings in one slot: the later one is kept).",
                 f"Each block of {fbase.STRIDE} slots is predicted from the {fbase.CONTEXT} slots before it (blank "
                 f"slots stay blank). First prediction after {fbase.MIN_CONTEXT} readings in the piece.",
                 "The model is frozen: nothing is fitted. The prediction is clipped to the patient's own range.",
                 "Adds predicted_<sig>, surprise_<sig> = reading − predicted, tail_<sig> (0-1), gap_flag, chunk_id."],
    "encode": ["For each day: the channel's readings over the window (the day and the days before it) binned into "
               "time-of-day slots (mean of the readings in a slot; blank = none), oldest first.",
               "That window is resized to the model's 512 points and standardised (mean 0, sd 1 over the real slots), "
               "then the frozen encoder turns it into one vector. One row per patient-day, columns e0000….",
               "No reduction here; any PCA happens inside the model on training rows only."],
}
JOIN_RULES = [
    "Every input table -> one row per patient-day. Every numeric column -> _mean _std _min _max.",
    "0/1 states (sleep_active, steps_active) and detector flags (*_anomaly) are counted: _minutes / _count and _bouts "
    "(separate runs). Sleep stages -> _minutes (sum) and _bouts (rows with a value). Steps -> _steps_total, "
    "_walking_minutes, _walks.",
    "Column name = <block prefix>_<source column>_<statistic>[_rel][_p<slot>][_d<day>]. Block prefix = first 2 letters "
    "of the step + its result name (de_ detect, sm_ smooth, fo_ forecast, en_ encode); raw_ = raw HRV, "
    "raw_<channel>_ = that raw channel.",
    "Every channel of the run that no input already covers goes in raw.",
    "Wear: minute_diff_* and n_rows are dropped; watch_hours, watch_hrv_n, watch_sleep_min go in instead "
    "(path 1 'no watch use' drops them too).",
    "--baseline 28 -> <col>_rel: the day against the patient's own previous 28 days, as a z-score (not for watch_*).",
    "--days N -> _d0 (the day classified) … _d<N-1>; a missing day stays blank. --profile S -> S time-of-day slots "
    "per channel, _p<slot>.",
    "--static core -> st_* (age, sex, lung function, children's history), only from the day each became known.",
    "Rows = the days the task can score (detection: sample = 1; onset: onset_valid = 1). y, event, group come from "
    "the labels.",
    "Train patients -> train.csv, validation patients -> test.csv; external patients in neither.",
]
MODEL_RULES = [
    "X = exactly the columns in the join manifest's feature_cols (= columns.txt), as numbers (_xy); anything not a "
    "number becomes blank. y = the y column. p_id, date, y, event, group are never in X.",
    "An embedding block wider than the model's limit is cut to principal components fitted on training rows only.",
    "Fit on train.csv, predict every row of test.csv -> predictions.csv (p_id, date, y, y_prob, event, group).",
]


def method_note(step, method):
    base = method.split("@")[0]
    if step == "smooth":
        return [f"{method_label(step, method)}. {SMOOTHERS.get(base, '')}",
                f"Looks ahead: {LOOKAHEAD.get(base, '?')} (how far a past value moves when later readings arrive; "
                "0 = never, i.e. strictly causal). Per-patient settings are fitted on the patient's whole series."]
    if step == "detect":
        return [f"Detectors in this ensemble: " + "; ".join(f"{d} — {DETECTOR_NOTES.get(d, '')}" for d in base.split("+"))]
    if step in ("forecast", "encode"):
        return [method_label(step, method)]
    return []


# ---------------------------------------------------------------- Part 1: cleaning
def trunk(pid: str):
    d = OUT / pid / "1_cleaning"
    folder = sources._export_folders().get(pid)
    st = sources.aiims_stages(pid)
    steps = []

    raw_files = []
    for v in VITALS:
        src = config.AIIMS_EXPORT_DIR / folder / v / f"{folder}_{v}.csv"
        if src.exists():
            f = describe(link(src, d / f"00_raw_{v}.csv"))
            f["cohort"] = cohort(src)
            raw_files.append(f)
    steps.append({
        "id": "raw", "n": "0", "title": "The raw export, as the watch app wrote it",
        "code": [code(sources._export_folders), code(sources._canonical_id), code(sources._export_table)],
        "rule": [f"One folder per patient in {config.AIIMS_EXPORT_DIR}/, one CSV per vital. Read as text; "
                 "nothing is changed. The 00_raw files here are the same files (hard links).",
                 f"The folder name is made 3-digit (a38 -> a038). This patient's folder: {folder}/."],
        "counts": {f"{k} records": n for k, n in st["raw"].items()},
        "files": raw_files})

    s1 = st["step1"].rename_axis("time").reset_index()
    s1.to_csv(p1 := d / "01_step1_one_minute.csv", index=False)
    mapping = [["heartrate: logDateTime, lastRate", "time, hr", "averaged per minute"],
               ["hrv: createdTime, hrvValue", "time, hrv", "averaged per minute"],
               ["temperature: createdTime, temperature", "time, temp", "averaged per minute"],
               ["spo2: createdTime, spo2Value", "time, spo2", "averaged per minute"],
               ["steps: logDateTime, logEndTime, steps", "time, steps, steps_active",
                "spread over the chunk's minutes; flag 1 inside a chunk"],
               ["sleep: logDateTime, logEndTime, deepSleep, lightSleep, almostAwake",
                "time, deep_sleep, light_sleep, almost_awake, sleep_active",
                "spread over the chunk's minutes; flag 1 inside a chunk"],
               ["steps: distance · every file: p_id", "(dropped)", "not read"]]
    n_raw = st["raw"]
    steps.append({
        "id": "step1", "n": "1", "title": "Step 1 · everything on one row per minute",
        "code": [code(sources.aiims_stages), code(sources._minute), code(sources._chunks),
                 code(cleaning.one_minute), code(cleaning.expand)],
        "rule": ["Each timestamp is cut to its minute (the +05:30 offset text is dropped, the clock is kept).",
                 "Several readings of one vital in the same minute -> their average.",
                 "A re-uploaded steps/sleep chunk (same start and end) keeps its largest value.",
                 "A chunk covers [start, end): its count is split evenly over its minutes (the total is kept). "
                 "Two overlapping chunks: a minute takes the larger value, not the sum.",
                 "steps_active / sleep_active: 1 in a minute inside a chunk, 0 inside the period the file covers "
                 "but in no chunk, blank outside that period.",
                 "A row exists for every minute that holds anything."],
        "mapping": mapping,
        "counts": {"minute rows": len(s1), **{f"{c} filled": int(s1[c].notna().sum()) for c in cleaning.COLUMNS}},
        "change": {"rows_before": sum(n_raw.values()), "rows_after": len(s1),
                   "note": "Six files become one table, so rows are not matched one to one. Readings fewer than "
                           f"records: hr {n_raw['hr']:,} records -> {int(s1['hr'].notna().sum()):,} minutes, hrv "
                           f"{n_raw['hrv']:,} -> {int(s1['hrv'].notna().sum()):,}, temp {n_raw['temp']:,} -> "
                           f"{int(s1['temp'].notna().sum()):,} (same-minute readings averaged; unreadable times "
                           "dropped). Steps and sleep grow: one chunk becomes one row per minute it covers.",
                   "added": [], "removed": [], "renamed": [], "changed": [], "unchanged": []},
        "files": [describe(p1)]})

    s2 = st["step2"].rename_axis("time").reset_index()
    s2.to_csv(p2 := d / "02_step2_thresholds.csv", index=False)
    steps.append({
        "id": "step2", "n": "2", "title": "Step 2 · impossible values go blank",
        "code": [code(cleaning.apply_thresholds), const("HR_VALID"), const("TEMP_VALID"), const("STEP_GHOST_BELOW")],
        "rule": [f"Heart rate outside {config.HR_VALID[0]:g}-{config.HR_VALID[1]:g} bpm -> blank.",
                 f"Temperature outside {config.TEMP_VALID[0]:g}-{config.TEMP_VALID[1]:g} °F -> blank.",
                 f"A steps chunk counting fewer than {config.STEP_GHOST_BELOW} steps is ghost data: its minutes' "
                 "steps and steps_active -> blank (a real chunk overlapping it wins).",
                 "HRV, SpO2 and sleep are not touched. No row is removed here."],
        "counts": {"minute rows": len(s2)},
        "change": compare(s1, s2, "time"),
        "files": [describe(p2)]})

    s3 = st["step3"].rename_axis("time").reset_index()
    s3.to_csv(p3 := d / "03_step3_hr_filter.csv", index=False)
    lost = {c: int(s2.loc[s2["hr"].isna(), c].notna().sum()) for c in cleaning.COLUMNS if c != "hr"}
    steps.append({
        "id": "step3", "n": "3", "title": "Step 3 · no valid heart rate, no minute",
        "code": [code(cleaning.hr_filter)],
        "rule": ["A minute with no valid heart rate means the watch was not worn: the whole row goes, HRV and "
                 "everything else in it included."],
        "counts": {f"{c} values in the removed rows": n for c, n in lost.items() if n},
        "change": compare(s2, s3, "time"),
        "files": [describe(p3)]})

    files, ing_changes, ing_counts = [], [], {}
    for ch, col in CHANNELS.items():
        src = processed_path(pid, ch)
        if not src.exists():
            continue
        f = describe(link(src, d / f"04_processed_{ch}.csv"))
        f["cohort"] = {"path": rel(config.PROCESSED_DIR), "name": "data/aiims/processed/ (every patient)", "size": 0}
        files.append(f)
        t = read(src)
        b = s3[["time", ch]].dropna().astype({ch: str}).assign(time=lambda x: x["time"].astype(str))
        c = compare(b, t.rename(columns={"createdTime": "time"})[lambda x: x[col].notna()], "time",
                    rename={ch: col} if ch != col else None)
        c["channel"] = ch
        c["fillers"] = int(t[col].isna().sum())
        ing_changes.append(c)
        ing_counts[f"{ch}: readings / filler rows"] = f"{int(t[col].notna().sum()):,} / {c['fillers']:,}"
    steps.append({
        "id": "ingest", "n": "4", "title": "Ingest · one file per channel",
        "code": [code(sources.aiims_load), code(ingest._ingest_one), code(ingest.fill_gaps),
                 code(config.processed_path), const("GAP_THRESHOLD_MIN"), const("FILL_INTERVAL_MIN")],
        "rule": ["The step-3 table is split by channel: each file keeps only the minutes where THAT channel has a "
                 "value: createdTime, the value, minute_diff. HRV's column is hrvValue, file <pid>_processed.csv.",
                 f"Inside a gap longer than {config.GAP_THRESHOLD_MIN:g} min a blank row is added every "
                 f"{config.FILL_INTERVAL_MIN:g} min, so the hole stays visible. No reading is invented.",
                 "minute_diff = minutes since the previous row (filler rows included)."],
        "counts": ing_counts, "per_channel": ing_changes, "files": files})

    lab = pd.read_csv(LABELS_CSV, dtype={"p_id": str})
    mine = lab[lab["p_id"] == pid]
    mine.to_csv(p5 := d / "05_labels.csv", index=False)
    lf = describe(p5)
    lf["cohort"] = cohort(LABELS_CSV)
    days3 = pd.to_datetime(s3["time"]).dt.normalize().nunique()
    steps.append({
        "id": "labels", "n": "5", "title": "Labels · one row per day the watch was worn",
        "code": [code(sources.aiims_sheet), code(sources.aiims_day_labels), code(sources.aiims_load),
                 const("AIIMS_LABEL_CUTOFF"), const("AIIMS_SHEET")],
        "rule": [f"Episodes come from {config.AIIMS_SHEET.name} (adults: Start-End; children: Onset-Visit; from the "
                 "earlier date to the later one). Each column is explained in the list below.",
                 "One row per day that has at least one minute left after step 3."],
        "counts": {"days": len(mine), "sample days": int(mine["sample"].sum()),
                   "exacerbation days (label = 1)": int(mine["label"].sum()),
                   "onset days (onset_label = 1)": int(mine["onset_label"].sum()),
                   "onset-scoreable days (onset_valid = 1)": int(mine["onset_valid"].sum()),
                   "episodes": int(mine["episode"].nunique())},
        "change": {"rows_before": days3, "rows_after": len(mine),
                   "note": f"Built, not edited: one row per day of step 3 ({days3} days) -> {len(mine)} label rows. "
                           "Every column is new; the minute values are not carried over.",
                   "added": list(mine.columns), "removed": [], "renamed": [], "changed": [], "unchanged": []},
        "files": [lf], "open_cols": True})
    return steps


# ---------------------------------------------------------------- Part 2: results, from manifests
def manifest(step, method, key):
    p = RUNS / step / method / key[:12] / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else None


def signal_of(m) -> str:
    return (m.get("stats") or {}).get("signal") or m["params"].get("signal") \
        or (m["method"].split("@")[1] if "@" in m["method"] else "hrv")


def fm_forecast_input(pid, sig):
    """The exact context windows a forecaster is handed for this patient (all three share them)."""
    dst = OUT / pid / "2_steps" / f"fm_forecast_input_{sig}.csv"
    if dst.exists():
        return dst
    col = CHANNELS[sig]
    df = pd.read_csv(processed_path(pid, sig), parse_dates=["createdTime"]).assign(p_id=pid)
    work = assign_chunks(df, "createdTime", "p_id", config.GAP_THRESHOLD_MIN)
    t_min = (work["createdTime"] - work["createdTime"].iloc[0]).dt.total_seconds().to_numpy() / 60
    v = pd.to_numeric(work[col], errors="coerce").to_numpy(float)
    ok = np.isfinite(v) & (v > 0)
    rows = []
    for c in np.unique(work["chunk_id"]):
        idx = np.flatnonzero((work["chunk_id"].to_numpy() == c) & ok)
        if len(idx) < fbase.MIN_SEGMENT_ROWS:
            continue
        grid, _ = fbase._grid(t_min[idx], v[idx], fbase.CADENCE_MIN)
        t0 = work["createdTime"].iloc[idx[0]]
        for start, ctx in fbase._blocks(grid, fbase.CONTEXT, fbase.STRIDE, fbase.MIN_CONTEXT):
            pad = np.full(fbase.CONTEXT, np.nan)
            pad[fbase.CONTEXT - len(ctx):] = ctx
            rows.append([int(c), str(t0 + pd.Timedelta(minutes=start * fbase.CADENCE_MIN)),
                         int(np.isfinite(ctx).sum()), *pad])
    cols = ["chunk_id", "predicts_from", "readings_in_context"] + [f"c{i:03d}" for i in range(1, fbase.CONTEXT + 1)]
    pd.DataFrame(rows, columns=cols).to_csv(dst, index=False)
    return dst


def fm_encode_input(pid, m):
    """The window an encoder embeds for each of this patient's days, before and after resizing."""
    p, sig = m["params"], signal_of(m)
    safe = re.sub(r"[^A-Za-z0-9]+", "_", m["method"])
    w_dst = OUT / pid / "2_steps" / f"fm_{safe}__{p['days']}d_x{p['profile']}__window.csv"
    x_dst = w_dst.with_name(w_dst.name.replace("__window", "__model_input"))
    if "mode" not in p:                                # tda: no resizing, reads one day's points
        return []
    if not w_dst.exists():
        t = pd.read_csv(processed_path(pid, sig)).assign(p_id=pid)
        t["createdTime"] = pd.to_datetime(t["createdTime"])
        t["date"] = t["createdTime"].dt.normalize()
        prof = windowing.day_profile(t, f"raw_{sig}", int(p["profile"]))
        win = windowing.lag_window(prof.reset_index(), int(p["days"]))
        s = windowing.ordered_series(win)
        idx = win[["p_id", "date"]].reset_index(drop=True)
        pd.concat([idx, pd.DataFrame(s, columns=[f"s{i:04d}" for i in range(1, s.shape[1] + 1)])], axis=1
                  ).to_csv(w_dst, index=False)
        x, mask = fit_length(s, 512, p["mode"])
        x = standardise(x, mask)
        pd.concat([idx.assign(real_slots_in_window=np.isfinite(s).sum(1), slots_marked_real=mask.sum(1)),
                   pd.DataFrame(x, columns=[f"x{i:03d}" for i in range(1, 513)])], axis=1).to_csv(x_dst, index=False)
    return [w_dst, x_dst]


def artifact_node(step, method, key, pid, nodes, trunk_files):
    nid = f"{step}:{method}:{key[:12]}"
    if nid in nodes:
        return nid
    m = manifest(step, method, key)
    if m is None:
        nodes[nid] = {"id": nid, "title": f"{step} {method} (manifest missing)", "files": []}
        return nid
    d = RUNS / step / method / key[:12]
    ext = m.get("format", "csv")
    parents = []
    for i in m.get("inputs", []):
        if i["step"] == "ingest":
            parents.append(f"ingest:{signal_of(m)}")
        else:
            parents.append(artifact_node(i["step"], i["method"], i["key"], pid, nodes, trunk_files))
    safe = re.sub(r"[^A-Za-z0-9]+", "_", method).strip("_")
    files, main_path = [], None
    for t in m.get("tables", []):
        src = d / f"{t}.{ext}"
        if not src.exists():
            continue
        if ext == "parquet" or open(src).readline().startswith("p_id,"):
            p = cut(src, pid, OUT / pid / "2_steps" / f"{step}__{safe}__{key[:8]}__{t}.csv")
            f = describe(p, preview=True)
            main_path = main_path or p
        else:
            f = {"name": f"{t}.{ext} (whole cohort)", "path": rel(src), "size": src.stat().st_size}
        f["cohort"] = cohort(src)
        f["doc"] = doc(step, f"{t}.csv")
        files.append(f)

    # the measured change against its input, on this patient's rows
    change = None
    par = parents[0] if parents else None
    par_path = trunk_files.get(par) if par and par.startswith("ingest:") else nodes.get(par, {}).get("main")
    if main_path and par_path and Path(par_path).exists():
        a, b = read(par_path), read(main_path)
        if "createdTime" in b:
            change = compare(a.assign(p_id=pid) if "p_id" not in a else a, b, "createdTime")
        else:
            change = {"rows_before": len(a), "rows_after": len(b), "added": [c for c in b.columns if c not in a],
                      "removed": [c for c in a.columns if c not in b], "renamed": [], "changed": [], "unchanged": [],
                      "note": f"Readings -> one row per day: {len(a):,} input rows -> {len(b):,} days."}
    fm = []
    if step == "forecast":
        fm = [fm_forecast_input(pid, signal_of(m))]
    elif step == "encode":
        fm = fm_encode_input(pid, m)
    fm_files = [describe(p) for p in fm]
    for f in fm_files:
        f["doc"] = ("Exactly what the frozen forecaster is handed: one row per block it predicts. c001…c512 = the "
                    "512 ten-minute slots before the block, oldest first (blank = no reading). The same windows go "
                    "to Chronos, TimesFM and Timestral.") if step == "forecast" else (
                    "The window for each day before the model: the days × slots, oldest first (blank = no reading)."
                    if f["name"].endswith("__window.csv") else
                    "What the encoder is handed: the window resized to 512 points (mode: "
                    f"{m['params'].get('mode')}) and standardised. slots_marked_real = how many of the 512 the model "
                    "is told are real readings; real_slots_in_window = how many slots really had one.")
    nodes[nid] = {
        "id": nid, "step": step, "method": method, "key": key[:12],
        "title": f"{step} · {method}", "settings": m.get("params", {}), "inputs": parents,
        "code": [code(f) for f in {"smooth": [smooth.run], "detect": [detect.run], "forecast": [forecast.run,
                 fbase._grid, fbase._blocks], "encode": [encode.run, encode._windows, fit_length],
                 "daily": [daily.run]}.get(step, [])] + method_files(step, method),
        "rule": STEP_RULES.get(step, []) + method_note(step, method),
        "counts": {"this patient's rows": next((f.get("rows") for f in files if "rows" in f), None),
                   **{k: v for k, v in (m.get("stats") or {}).items() if isinstance(v, (int, float, str))}},
        "files": files, "fm": fm_files, "change": change, "store": rel(d),
        "main": str(main_path) if main_path else None,
        "prefix": f"{step[:2]}_{method}".replace("+", "_")}
    return nid


def families(cols, ups, nodes):
    """Each model column -> the block it came from, so a table can be traced back."""
    pre = sorted(((nodes[u]["prefix"], u) for u in ups if nodes.get(u, {}).get("prefix")), key=lambda x: -len(x[0]))
    chans = sorted((c for c in CHANNELS if c != "hrv"), key=len, reverse=True)
    fam = {}
    for c in cols:
        base = re.sub(r"_d\d+$", "", c)
        if base.startswith("st_"):
            k, src, what = "st_*", "clinical", "who the patient is (clinical sheets)"
        elif base.startswith("watch_"):
            k, src, what = "watch_*", "ingest:hr", "watch numbers, from the hr, hrv and sleep_active files"
        elif base.startswith("shape_"):
            k, src, what = "shape_*", "ingest:hr", "day shape: HR/HRV asleep, at rest, walking, night, day"
        else:
            hit = next(((p, u) for p, u in pre if base.startswith(p + "_")), None)
            if hit:
                k, src, what = hit[0] + "_*", hit[1], nodes[hit[1]]["title"]
            else:
                ch = next((x for x in chans if base.startswith(f"raw_{x}_")), "hrv" if base.startswith("raw_") else None)
                k = f"raw_{ch}_*" if ch and ch != "hrv" else "raw_* (HRV)"
                src, what = (f"ingest:{ch}", f"raw {ch}, straight from the ingest file") if ch else (None, "?")
        kind = ("time-of-day slots" if re.search(r"_p\d+$", re.sub(r"_rel(_p\d+)$", r"\1", base)) else
                "own-normal z-score" if "_rel" in base else "day numbers")
        f = fam.setdefault((k, kind), {"family": k, "kind": kind, "source": src, "what": what, "n": 0, "examples": []})
        f["n"] += 1
        if len(f["examples"]) < 3:
            f["examples"].append(c)
    return list(fam.values())


def paths(pid, nodes, trunk_files):
    by_join, evals = {}, {}
    for mm in RUNS.glob("model/*/*/manifest.json"):
        try:
            m = json.loads(mm.read_text())
        except json.JSONDecodeError:
            continue
        j = next((i for i in m.get("inputs", []) if i["step"] == "join"), None)
        if j:
            by_join.setdefault(j["key"], []).append((m["method"], m["key"], mm.parent))
    for em in RUNS.glob("evaluate/*/*/manifest.json"):
        for i in json.loads(em.read_text()).get("inputs", []):
            if i["step"] == "model":
                evals[i["key"]] = em.parent
    labels_path = OUT / pid / "1_cleaning" / "05_labels.csv"
    lab = read(labels_path)

    out = []
    for leaf in sorted(INPUTS.glob("*/*/manifest.json")) + sorted(INPUTS.glob("tda_study/*/*/manifest.json")):
        jm = json.loads(leaf.read_text())
        if jm.get("step") != "join":
            continue
        name, cell = str(leaf.parent.parent.relative_to(INPUTS)), leaf.parent.name
        ups = [artifact_node(i["step"], i["method"], i["key"], pid, nodes, trunk_files) for i in jm["inputs"]]
        jd = RUNS / "join" / jm["method"] / jm["key"][:12]
        files, rows_file = [], None
        for t in ("train", "test"):
            src = jd / f"{t}.csv"
            if not src.exists():
                continue
            p = cut(src, pid, OUT / pid / "3_model_inputs" / name / f"{cell}__{t}_rows.csv")
            f = describe(p)
            f["doc"] = doc("join", f"{t}.csv") + " This file: this patient's rows only."
            if not f.get("rows"):
                f.pop("colinfo", None)
                f["doc"] += " Empty: the patient is not in this set."
            else:
                rows_file = p
                tp = transpose_if_wide(p)
                if tp:
                    f["transposed"] = describe(tp, info=False)
            f["cohort"] = cohort(src)
            files.append(f)
        target = jm["params"]["target"]
        y_col, valid_col, ev_col = join.TARGETS[target]
        change = None
        if rows_file:
            r = read(rows_file)
            want = lab[lab[valid_col] == "1"]
            mm_ = want.merge(r[["date", "y", "event"]], on="date", how="outer", indicator=True)
            both = mm_[mm_["_merge"] == "both"]
            y_bad = int((~same(both[y_col], both["y"])).sum())
            change = {"rows_before": len(lab), "rows_after": len(r),
                      "rows_removed": len(lab) - len(want), "rows_added": int((mm_["_merge"] == "right_only").sum()),
                      "note": f"Label days {len(lab)} -> kept the {len(want)} with {valid_col} = 1 -> {len(r)} rows. "
                              f"y checked against {y_col}: {y_bad} differ"
                              + (" (the 3-day onset label narrowed to the run's horizon)" if target == "onset" and y_bad else "")
                              + f". Days missing from the table: {int((mm_['_merge'] == 'left_only').sum())}.",
                      "added": [], "removed": [], "renamed": [[y_col, "y"], [ev_col, "event"]],
                      "changed": [], "unchanged": []}
        models = []
        for mname, mkey, mdir in sorted(by_join.get(jm["key"], [])):
            pred = mdir / "predictions.csv"
            pf = None
            if pred.exists():
                pp = cut(pred, pid, OUT / pid / "4_predictions" / name / f"{cell}__{mname}.csv")
                pf = describe(pp)
                pf["cohort"] = cohort(pred)
                pf["doc"] = doc("model", "predictions.csv") + " This file: this patient's days only."
                pch = None
                if rows_file and pf.get("rows"):
                    a, b = read(rows_file), read(pp)
                    pch = compare(a, b, "date", note=f"Every feature column is used and dropped; only the "
                                  "identifiers, y and the new y_prob are written.")
                    pch["removed"] = [f"{len(pch['removed'])} feature columns (see the join's list)"]
                pf["change"] = pch
            ed = evals.get(mkey)
            mets = []
            for f in sorted(ed.glob("*.csv")) if ed else []:
                x = describe(f, preview=True)
                x["doc"] = doc("evaluate", f.name)
                mets.append(x)
            mm2 = json.loads((mdir / "manifest.json").read_text())
            models.append({"model": mname, "label": method_label("model", mname), "key": mkey[:12],
                           "store": rel(mdir), "pred": pf, "metrics": mets, "settings": mm2.get("params", {}),
                           "n_features": (mm2.get("stats") or {}).get("n_features"),
                           "code": [code(model._xy), code(model.run)] + method_files("model", mname)})
        fm = None
        if rows_file and any(m["model"] == "mantis_clf" for m in models):
            fm = mantis_clf_input(pid, rows_file, name, cell)
        out.append({
            "path": name, "cell": cell, "task": target, "days": jm["params"]["days"],
            "slots": jm["params"].get("profile", 0), "settings": jm["params"], "stats": jm.get("stats", {}),
            "families": families(jm.get("feature_cols", []), ups, nodes),
            "join": {"key": jm["key"][:12], "method": jm["method"], "store": rel(jd), "files": files,
                     "role": next((f["name"].split("__")[1].split("_")[0] for f in files if f.get("rows")), None),
                     "inputs": ups, "change": change, "rows_file": rel(rows_file) if rows_file else None,
                     "code": [code(join.run), code(join._features), code(join._day_features), code(join._watch),
                              code(join._baseline), code(join._labels), code(windowing.lag_window),
                              code(windowing.day_profile), code(clinical.block), code(splits.nested_split)],
                     "rule": JOIN_RULES, "n_features": len(jm.get("feature_cols", [])),
                     "columns_txt": rel(leaf.parent / "columns.txt"), "folder": rel(leaf.parent)},
            "models": models, "fm": fm})
    return out


def mantis_clf_input(pid, rows_file, name, cell):
    """What mantis_clf is handed: one 512-point series per channel per day."""
    from wearable.models import mantis_clf
    dst = OUT / pid / "4_predictions" / name / f"{cell}__mantis_clf_model_input.csv"
    t = read(rows_file)
    names, v = windowing.channel_series(t)
    out = []
    for j, ch in enumerate(names):
        x, mask = fit_length(v[:, j, :], mantis_clf.CONTEXT, mantis_clf.DEFAULTS["mode"])
        x = standardise(x, mask)
        out.append(pd.concat([t[["date"]].assign(channel=ch, real_points=np.isfinite(v[:, j, :]).sum(1),
                                                  points_marked_real=mask.sum(1)),
                              pd.DataFrame(x, columns=[f"x{i:03d}" for i in range(1, x.shape[1] + 1)])], axis=1))
    pd.concat(out).sort_values(["date", "channel"]).to_csv(dst, index=False)
    f = describe(dst)
    f["doc"] = (f"What MantisV2 is handed for each day: {len(names)} series ({', '.join(names)}), each the "
                f"{v.shape[2]} recorded slots oldest first, resized to {mantis_clf.CONTEXT} points "
                f"({mantis_clf.DEFAULTS['mode']}) and standardised. real_points = slots that held a reading; "
                "points_marked_real = what the model is told.")
    return f


def smoother_table(pid, nodes):
    rows = []
    for nid, n in sorted(nodes.items()):
        if n.get("step") != "smooth" or not n.get("main"):
            continue
        t = read(n["main"])
        sig = signal_of({"params": n["settings"], "method": n["method"]})
        val, sm = CHANNELS[sig], f"smoothed_{sig}"
        x, y = pd.to_numeric(t[val], errors="coerce"), pd.to_numeric(t[sm], errors="coerce")
        ok = x.notna() & y.notna()
        rows.append({"node": nid, "method": n["method"].split("@")[0], "signal": sig,
                     "label": method_label("smooth", n["method"]), "note": SMOOTHERS.get(n["method"].split("@")[0], ""),
                     "lookahead": LOOKAHEAD.get(n["method"].split("@")[0]), "settings": n["settings"],
                     "readings": int(x.notna().sum()), "smoothed": int(ok.sum()),
                     "mean_abs_residual": round(float((x - y)[ok].abs().mean()), 3) if ok.any() else None,
                     "corr": round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 3) if ok.sum() > 2 else None,
                     "failed": n["files"][1].get("rows", 0) > 0 if len(n["files"]) > 1 else False,
                     "file": n["files"][0] if n["files"] else None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", default="a019")
    a = ap.parse_args()
    pid = a.pid.lower()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"tracing {pid} -> {OUT / pid}")
    trunk_steps = trunk(pid)
    trunk_files = {f"ingest:{ch}": str(OUT / pid / "1_cleaning" / f"04_processed_{ch}.csv") for ch in CHANNELS
                   if processed_path(pid, ch).exists()}
    nodes = {}
    ps = paths(pid, nodes, trunk_files)
    print(f"{len(ps)} model-input tables, {len(nodes)} upstream results")
    lab = pd.read_csv(LABELS_CSV, dtype={"p_id": str})
    data = {"pid": pid, "role": splits.nested_split(lab, 0).set_index("p_id")["split"].get(pid),
            "group": sources._GROUPS.get(pid[0]), "built": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "out": rel(OUT / pid), "trunk": trunk_steps, "nodes": nodes, "paths": ps,
            "smoothers": smoother_table(pid, nodes), "model_rules": MODEL_RULES, "eval_code": [code(evaluate.run)],
            "glossary": GLOSSARY, "trunk_files": {k: rel(v) for k, v in trunk_files.items()},
            "clinical": [cohort(p) for p in (config.AIIMS_SHEET, config.AIIMS_CLINICAL_CHILD, config.AIIMS_CLINICAL_ADULT)],
            "limits": {"rows": XL_ROWS, "cols": XL_COLS}}
    for n in nodes.values():
        n.pop("main", None)
    page = (ROOT / "scripts" / "pipeline_trace_page.html").read_text()
    (OUT / "index.html").write_text(page.replace("/*__DATA__*/null", json.dumps(data, default=str)))
    print(f"wrote {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
