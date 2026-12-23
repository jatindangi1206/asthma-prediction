"""Native full-time-series inputs: one shared observation store, four model adapters.

Not a step. `scripts/native_inputs.py` builds the store from the raw export; this module
only reads it, so training code can import it without touching the pipeline.

THE STORE (per patient, sorted by time then variable)
    t      int64    minutes since 1970-01-01 on the local wall clock (+05:30, as exported)
    var    int8     index into VARS
    value  float32  the reading, in its own unit. Never normalised, never filled.

A point reading (hr, hrv, temp) sits on the minute it was taken (the minute's mean when
the device wrote two rows in one minute, the existing cleaning rule). An interval
(a step chunk, a sleep block) is known only once it has ended, so its values sit on its
LAST covered minute, `max(start, end - 1)`, and `sleep_dur` carries a sleep block's length so
its start is recoverable (a step chunk is always 10 min). A token at minute m means "known by the end of minute m".

THE WINDOW (the existing rule, `windowing.lag_window`): the classified calendar day plus
the `days - 1` before it, whole days, [anchor - (days-1) d 00:00, anchor + 1 d 00:00).
A token is in the window iff start <= t < end, so an interval that ends after midnight
of the anchor day is never in it: nothing from after the window reaches a model.

Each adapter returns the RAW values with an explicit mask. Normalisation is applied only
when `stats` (from the training patients of one seed) is passed, never stored.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VARS = ("hr", "hrv", "temp", "steps",            # a step chunk is always 10 min, so no steps_dur
        "sleep_light", "sleep_deep", "sleep_awake", "sleep_dur")
UNITS = {"hr": "bpm", "hrv": "device SDNN (no unit; nominally ms)", "temp": "degF",
         "steps": "steps per 10-min chunk", "sleep_light": "min",
         "sleep_deep": "min", "sleep_awake": "min", "sleep_dur": "min"}
V = len(VARS)
DAY = 1440


def minutes(ts) -> np.ndarray:
    """Timestamps (naive local) -> int64 minutes since epoch."""
    return pd.to_datetime(ts).to_numpy().astype("datetime64[m]").astype(np.int64)


def bounds(anchor, days: int = 7) -> tuple[int, int]:
    """[start, end) of the window ending with the whole anchor day, in epoch minutes."""
    a = int(minutes([pd.Timestamp(anchor).normalize()])[0])
    return a - (days - 1) * DAY, a + DAY


def window(p: dict, anchor, days: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """One patient's store `p` (t, var, value) -> the window's tokens, t relative to its start."""
    s, e = bounds(anchor, days)
    i0, i1 = np.searchsorted(p["t"], [s, e], side="left")
    return p["t"][i0:i1] - s, p["var"][i0:i1], p["value"][i0:i1], days * DAY


def _norm(var, value, stats):
    if stats is None:
        return value.astype(np.float32)
    mu = np.array([stats[v]["mean"] for v in VARS], np.float32)
    sd = np.array([stats[v]["std"] or 1.0 for v in VARS], np.float32)
    return ((value - mu[var]) / sd[var]).astype(np.float32)


def strats(p, anchor, days=7, stats=None) -> dict:
    """STraTS (Tipirneni & Reddy 2022): one token per observation, no grid.
    `minute` is minutes since the window start (their unit: minutes since admission);
    `times` is their normalisation, minute / max_minute * 2 - 1, with max_minute the window.
    `day` (0 = oldest) lets a model encode each day separately and then the days in order."""
    t, var, val, L = window(p, anchor, days)
    return {"minute": t.astype(np.int32), "day": (t // DAY).astype(np.int8),
            "times": (t / L * 2 - 1).astype(np.float32),
            "varis": var.astype(np.int64), "values": _norm(var, val, stats),
            "obs_mask": np.ones(len(t), np.int64)}


def _rows(t, var, val):
    """Tokens -> the union of observation minutes: (minutes, X [T, V] NaN = not observed)."""
    rows, at = np.unique(t, return_inverse=True)
    X = np.full((len(rows), V), np.nan, np.float32)
    X[at, var] = val
    return rows, X


def raindrop(p, anchor, days=7, stats=None) -> dict:
    """Raindrop (Zhang et al. 2022): rows = the minutes when any sensor reported (sparse time
    axis), X with NaN where unobserved plus the mask, time in hours (their minutes / 60).
    Raindrop itself zero-fills after normalising and pads to a fixed max_len; that is the
    model's job, done at batch time, because a real 0 (0 min awake) must stay observed."""
    t, var, val, _ = window(p, anchor, days)
    rows, X = _rows(t, var, _norm(var, val, stats))
    return {"time_h": (rows / 60).astype(np.float32), "day": (rows // DAY).astype(np.int8),
            "X": X, "M": (~np.isnan(X)).astype(np.uint8)}


def grud(p, anchor, days=7, stats=None) -> dict:
    """GRU-D (Che et al. 2018) on the 1-minute grid: X, M and Delta, each [days*1440, V].
    Delta follows the paper: delta_1 = 0; delta_t = s_t - s_{t-1} (+ delta_{t-1} if the
    variable was missing at t-1) = minutes since its last observation strictly before t,
    counted from the window start. Nothing before the window is used."""
    t, var, val, L = window(p, anchor, days)
    X = np.full((L, V), np.nan, np.float32)
    X[t, var] = _norm(var, val, stats)
    M = (~np.isnan(X)).astype(np.uint8)
    s = np.arange(L)
    last = np.where(M, s[:, None], 0)                 # last observation index at or before t
    last = np.maximum.accumulate(last, axis=0)
    before = np.vstack([np.zeros((1, V), np.int64), last[:-1]])   # strictly before t
    return {"X": X, "M": M, "Delta": (s[:, None] - before).astype(np.float32)}


def ncde(p, anchor, days=7, stats=None) -> dict:
    """Neural CDE (torchcde): x [L, 1 + V + V] = time | values (NaN = not observed) |
    cumulative observation count per variable, as torchcde's irregular_data example builds
    it. Time = minutes since window start / window length, so 0 <= time < 1. The spline
    (Hermite with backward differences, or rectilinear) is fitted at training time on
    this window only, so it can never read past the window end."""
    t, var, val, L = window(p, anchor, days)
    rows, X = _rows(t, var, _norm(var, val, stats))
    count = np.cumsum(~np.isnan(X), axis=0).astype(np.float32)
    return {"x": np.hstack([(rows / L)[:, None].astype(np.float32), X, count])}


if __name__ == "__main__":          # self-check on a synthetic patient, no data needed
    a = pd.Timestamp("2026-06-10")
    s, e = bounds(a, 7)
    toks = [(s - 5, 0, 70.0),       # before the window: never in it
            (s, 0, 80.0), (s + 1, 0, 81.0), (s + 10, 1, 42.0), (s + 11, 0, 82.0),
            (s + 20, 1, 39.0), (e - 1, 7, 0.0),   # a real 0 on the last minute stays observed
            (e, 0, 99.0)]           # the next day: never in it
    p = {k: np.array(v) for k, v in zip(("t", "var", "value"), zip(*toks))}
    p["var"] = p["var"].astype(np.int8)
    st = strats(p, a)
    assert list(st["minute"]) == [0, 1, 10, 11, 20, 7 * DAY - 1] and st["times"].min() == -1
    assert list(st["day"]) == [0, 0, 0, 0, 0, 6]
    r = raindrop(p, a)
    assert r["X"].shape == (6, V) and r["M"].sum() == 6 and r["M"][-1, 7] == 1 and r["day"][-1] == 6
    g = grud(p, a)
    assert g["X"].shape == (7 * DAY, V) and g["M"].sum() == 6
    assert g["Delta"][0, 1] == 0 and g["Delta"][10, 1] == 10 and g["Delta"][11, 1] == 1
    assert g["Delta"][20, 1] == 10 and g["Delta"][21, 1] == 1 and g["Delta"][2, 0] == 1
    n = ncde(p, a)["x"]
    assert n.shape == (6, 1 + 2 * V) and n[-1, 1 + V + 0] == 3 and n[-1, 1 + V + 1] == 2
    assert grud(p, a, days=1)["M"].sum() == 1   # 1-day window: only the anchor day's 0
    print("native adapters: ok")
