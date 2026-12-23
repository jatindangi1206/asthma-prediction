"""The cleaning rules, as three functions that must run in this order.

    one_minute        every variable on 1-minute rows; step and sleep chunks spread
    apply_thresholds  invalid values become missing
    hr_filter         a minute with no valid HR is removed, with everything in it

The order matters: a minute whose HR fails the threshold in step 2 is what step 3 removes.

A chunk covers [start, end): the device writes back-to-back chunks whose end is the next
one's start, so an inclusive end would count that minute twice. Spreading divides a
chunk's count evenly over its minutes and so conserves the total. Where two chunks
overlap, a minute takes the larger value rather than their sum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wearable.config import HR_STUCK_MIN, HR_VALID, STEP_GHOST_BELOW, TEMP_VALID

LEVELS = ("hr", "hrv", "temp", "spo2")
STAGES = ("deep_sleep", "light_sleep", "almost_awake")
COLUMNS = [*LEVELS, "steps", "steps_active", "sleep_active", *STAGES]


def expand(chunks: pd.DataFrame, values=()) -> pd.DataFrame:
    """Chunks (start, end, values...) -> one row per covered minute, values spread."""
    values = list(values)
    if chunks.empty:
        return pd.DataFrame(columns=values, dtype=float,
                            index=pd.DatetimeIndex([], name="time"))
    a = chunks["start"].to_numpy("datetime64[m]")
    b = chunks["end"].to_numpy("datetime64[m]")
    n = np.maximum((b - a).astype(int), 1)      # a zero-length chunk still has its minute
    offset = np.arange(n.sum()) - np.repeat(np.r_[0, n.cumsum()[:-1]], n)
    t = np.repeat(a, n) + offset.astype("timedelta64[m]")
    out = pd.DataFrame({v: np.repeat(chunks[v].to_numpy(float) / n, n) for v in values},
                       index=pd.DatetimeIndex(t.astype("datetime64[ns]"), name="time"))
    return out.groupby(level=0).max() if values else out[~out.index.duplicated()].sort_index()


def _within(index: pd.DatetimeIndex, span) -> np.ndarray:
    return np.zeros(len(index), bool) if span is None else (index >= span[0]) & (index < span[1])


def one_minute(levels: dict, steps: pd.DataFrame, sleep: pd.DataFrame, step_span=None,
               sleep_span=None) -> pd.DataFrame:
    """Step 1. A row for every minute holding anything.

    `*_span` is the period a chunk file covers: inside it, a minute in no chunk is a real
    0 for the state flag; outside it, the state is unknown.
    """
    walk, rest = expand(steps, ["count"]), expand(sleep, STAGES)
    index = walk.index.union(rest.index)
    for s in levels.values():
        index = index.union(s.index)
    d = pd.DataFrame(index=index.rename("time"), columns=COLUMNS, dtype=float)
    for ch, s in levels.items():
        d[ch] = s.reindex(d.index)
    d["steps"] = walk["count"].reindex(d.index)
    d.loc[_within(d.index, step_span), "steps_active"] = 0.0
    d.loc[d.index.isin(walk.index), "steps_active"] = 1.0
    d.loc[_within(d.index, sleep_span), "sleep_active"] = 0.0
    d.loc[d.index.isin(rest.index), "sleep_active"] = 1.0
    for ch in STAGES:
        d[ch] = rest[ch].reindex(d.index)
    return d


def apply_thresholds(d: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    """Step 2. HRV and sleep are untouched. A step chunk under the ghost count goes missing."""
    d = d.copy()
    d["hr"] = d["hr"].where(d["hr"].between(*HR_VALID))
    d["temp"] = d["temp"].where(d["temp"].between(*TEMP_VALID))
    if len(steps):
        ghost = expand(steps[steps["count"] < STEP_GHOST_BELOW])
        real = expand(steps[steps["count"] >= STEP_GHOST_BELOW], ["count"])
        d.loc[d.index.isin(ghost.index), ["steps", "steps_active"]] = np.nan
        hit = d.index.isin(real.index)      # an overlapping real chunk outranks a ghost
        d.loc[hit, "steps"] = real["count"].reindex(d.index[hit]).to_numpy()
        d.loc[hit, "steps_active"] = 1.0
    return d


def stuck_hr(time: pd.Series, hr: pd.Series, min_run: int = HR_STUCK_MIN) -> pd.Series:
    """Step 4, after the labels are taken. HR holding one exact value for >= `min_run`
    consecutive clock minutes -> missing. Only `hr` changes; the rows stay."""
    t, x = time.to_numpy("datetime64[m]"), hr.to_numpy(float)
    new = np.r_[True, (np.diff(t) != np.timedelta64(1, "m")) | (np.diff(x) != 0) | np.isnan(x[1:])]
    rid = np.cumsum(new)
    size = np.bincount(rid)[rid]
    return hr.where(~((size >= min_run) & ~np.isnan(x)))


def hr_filter(d: pd.DataFrame) -> pd.DataFrame:
    """Step 3. No valid HR means the watch was not worn: the whole minute goes."""
    return d[d["hr"].notna()].copy()
