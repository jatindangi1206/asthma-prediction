"""Step: daily. The 13 daily variables (`wearable/markers.py`) in five forms, one row per
patient-day.

    output  table `daily`: p_id, date, <variable>[_z|_z3|_z7|_slope7]
    python -m wearable daily [--select all|dev|sleep|compact]

    value    the day's number
    _z       against the patient's own normal (`wearable/baseline.py`: previous 28 days,
             median, spread pooled with the cohort group's, |z| > 3 kept out of later days)
    _z3      mean z over D-2 .. D (>= 1 day)     the recent level, Garmin/Oura-style
    _z7      mean z over D-6 .. D (>= 2 days)    the slow drift
    _slope7  least-squares slope of the value per day over D-6 .. D (>= 3 days)

Every form reads day D and earlier only. A missing day stays blank, never filled.

select   all      13 x 5 = 65 columns
         dev      13 x 4 (no raw value) — "different from your normal" only
         sleep     7 x 5 — the night alone
         compact  13 x 2 (_z, _z7)

GRAIN: one row per patient-day (`grain="day"`), so `join` passes the columns through and
does not lag them — the 3- and 7-day forms already cover the week.
"""
from __future__ import annotations

import hashlib
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from wearable import baseline, markers, store
from wearable.config import LABELS_CSV

STEP = "daily"
FORMS = {"all": ["", "_z", "_z3", "_z7", "_slope7"], "dev": ["_z", "_z3", "_z7", "_slope7"],
         "sleep": ["", "_z", "_z3", "_z7", "_slope7"], "compact": ["_z", "_z7"]}
SOURCES = [Path(markers.__file__), Path(baseline.__file__), Path(__file__)]


def _code_hash() -> str:
    return hashlib.sha256(b"".join(p.read_bytes() for p in SOURCES)).hexdigest()[:16]


def _rolling(a: np.ndarray, k: int, min_n: int) -> np.ndarray:
    """Mean over the last k rows (inclusive) with at least min_n finite values."""
    pad = np.vstack([np.full((k - 1, a.shape[1]), np.nan), a])
    w = np.lib.stride_tricks.sliding_window_view(pad, k, axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.where(np.isfinite(w).sum(-1) >= min_n, np.nanmean(w, -1), np.nan)


def _slope(a: np.ndarray, k: int = 7, min_n: int = 3) -> np.ndarray:
    pad = np.vstack([np.full((k - 1, a.shape[1]), np.nan), a])
    w = np.lib.stride_tricks.sliding_window_view(pad, k, axis=0)      # (T, C, k)
    t = np.arange(k, dtype=float)
    ok = np.isfinite(w)
    n = ok.sum(-1)
    with np.errstate(all="ignore"):
        tm = (t * ok).sum(-1) / n
        ym = np.where(ok, w, 0).sum(-1) / n
        cov = np.where(ok, (t - tm[..., None]) * (w - ym[..., None]), 0).sum(-1)
        var = np.where(ok, (t - tm[..., None]) ** 2, 0).sum(-1)
        return np.where((n >= min_n) & (var > 0), cov / var, np.nan)


def forms(day: pd.DataFrame, group_of: dict) -> pd.DataFrame:
    """Markers (p_id, date, VARIABLES) -> the five forms of every variable."""
    v = markers.VARIABLES
    z = baseline.per_patient(day, v, group_of, suffix="_z")
    day = day.merge(z, on=["p_id", "date"], how="left")
    out = []
    for pid, f in day.groupby("p_id", sort=False):
        f = f.set_index("date").sort_index()
        g = f.reindex(pd.date_range(f.index.min(), f.index.max()))
        zz = g[[f"{c}_z" for c in v]].to_numpy(float)
        x = g[v].to_numpy(float)
        extra = pd.DataFrame(np.hstack([_rolling(zz, 3, 1), _rolling(zz, 7, 2), _slope(x)]),
                             index=g.index,
                             columns=[f"{c}_z3" for c in v] + [f"{c}_z7" for c in v] + [f"{c}_slope7" for c in v])
        out.append(pd.concat([g[v + [f"{c}_z" for c in v]], extra], axis=1)
                   .loc[f.index].assign(p_id=pid).rename_axis("date").reset_index())
    return pd.concat(out, ignore_index=True)


def columns(select: str) -> list[str]:
    vars_ = markers.SLEEP if select == "sleep" else markers.VARIABLES
    return [f"{c}{s}" for c in vars_ for s in FORMS[select]]


def run(select: str = "all", force: bool = False):
    if select not in FORMS:
        raise ValueError(f"select must be one of {list(FORMS)}, got {select!r}")
    params = {"select": select}
    inputs = [{"step": "ingest", "method": "processed_dir", "key": str(LABELS_CSV.parent)}]
    code = _code_hash()
    if not force:
        hit = store.find(STEP, select, params, inputs, code)
        if hit is not None:
            print(f"[daily/{select}] reusing {hit.key[:12]}")
            return hit
    lab = pd.read_csv(LABELS_CSV, usecols=["p_id", "group"], dtype=str)
    group_of = lab.groupby("p_id")["group"].first().to_dict()
    pids = sorted(group_of)
    print(f"\n[daily/{select}] {len(pids)} patients")
    with ProcessPoolExecutor(max(1, min(len(pids), 30))) as ex:
        parts = [p for p in ex.map(markers.daily, pids) if p is not None]
    day = pd.concat(parts, ignore_index=True)
    day["date"] = pd.to_datetime(day["date"]).dt.normalize()
    for c in markers.VARIABLES:
        if c not in day:
            day[c] = np.nan
    table = forms(day[["p_id", "date", *markers.VARIABLES]], group_of)[["p_id", "date", *columns(select)]]
    art = store.open_artifact(STEP, select, params, inputs, code, label=f"daily variables ({select})")
    art.write_table("daily", table)
    art.manifest["grain"] = "day"
    art.complete(grain="day", select=select, n_rows=len(table), n_cols=len(table.columns) - 2,
                 n_patients=int(table["p_id"].nunique()))
    print(f"  -> {len(table):,} patient-days x {len(table.columns) - 2} columns (key {art.key[:12]})")
    return art
