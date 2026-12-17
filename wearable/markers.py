"""The 13 daily variables — one implementation, used by the `daily` step and by the
prodrome study (`scripts/prodrome.py`).

Each is measured under a fixed condition with a minimum-data rule, otherwise blank, so a
value means the same thing on a well-worn day and a sparse one:

    night_hr / night_hrv   asleep with no steps (10th percentile HR over >= 2 h; median
                           HRV over >= 6 readings) — Stanford's night-HR alert, Oura, Apple
    sleep_hr / sleep_hrv   median while asleep (>= 60 min / >= 3 readings)
    rest_hr / rest_hrv     median while awake and not walking (>= 60 min / >= 3 readings);
                           a minute with no sleep or step flag is unknown and dropped
    walk_cost              HR while walking minus rest_hr (>= 10 walking minutes)
    walk_recovery          HR 10-20 min after a walk of >= 5 min ends, minus rest_hr
    coupling               Spearman r of each HRV reading with the HR of its 10 minutes (>= 8)
    sleep_min              minutes asleep, on a night with >= 10 h of sleep flags
    frag / deep_min        mean almost-awake / deep share of the night's sleep (>= 2 h asleep)
    active_min             walking minutes, on a day with >= 8 h of step flags

A night is 18:00 on D-1 to 12:00 on D and belongs to D. Readings only; no labels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from wearable.config import processed_path

VARIABLES = ["night_hr", "night_hrv", "sleep_hr", "sleep_hrv", "rest_hr", "rest_hrv",
             "walk_recovery", "walk_cost", "coupling", "sleep_min", "frag", "deep_min",
             "active_min"]
SLEEP = ["night_hr", "night_hrv", "sleep_hr", "sleep_hrv", "sleep_min", "frag", "deep_min"]


def read(pid, ch, col=None):
    f = processed_path(pid, ch)
    if not f.exists():
        return None
    col = col or ch
    d = pd.read_csv(f, usecols=["createdTime", col]).dropna()
    d["createdTime"] = pd.to_datetime(d.createdTime)
    return d.sort_values("createdTime").drop_duplicates("createdTime").set_index("createdTime")[col]


def night(t):                               # 18:00 D-1 .. 12:00 D -> D (NaT outside)
    s = pd.DatetimeIndex(t) + pd.Timedelta(hours=6)
    return pd.Series(s.normalize().where(s.hour < 18), index=t)


def walks(walk: pd.Series):
    """(start, end) of runs of steps_active = 1 lasting >= 5 min, breaks of <= 2 min joined."""
    on = walk[walk == 1].index
    if len(on) == 0:
        return []
    br = np.flatnonzero(np.diff(on.values) > np.timedelta64(2, "m"))
    st, en = np.r_[0, br + 1], np.r_[br, len(on) - 1]
    return [(on[a], on[b]) for a, b in zip(st, en) if on[b] - on[a] >= pd.Timedelta(minutes=4)]


def daily(pid: str):
    """One patient's markers, one row per day that has any: VARIABLES plus worn_h."""
    hr, hrv = read(pid, "hr"), read(pid, "hrv", "hrvValue")
    sl, st = read(pid, "sleep_active"), read(pid, "steps_active")
    out = {}

    def put(day_series, name):
        for d, v in day_series.dropna().items():
            out.setdefault(pd.Timestamp(d), {})[name] = v

    if hr is not None and len(hr):
        hr = hr[hr > 0]
        put(hr.groupby(hr.index.normalize()).size() / 60, "worn_h")
        state = pd.Series(np.nan, index=hr.index)          # 1 sleep, 2 walk, 3 rest, NaN unknown
        if sl is not None and st is not None:
            s, w = sl.reindex(hr.index), st.reindex(hr.index)
            state[s == 1] = 1
            state[(s == 0) & (w == 1)] = 2
            state[(s == 0) & (w == 0)] = 3
        nt = night(hr.index)
        a = hr[state == 1]
        g = a.groupby(nt[state == 1])
        put(g.median().where(g.size() >= 60), "sleep_hr")
        if sl is not None and st is not None:                # NightSignal-style: asleep, no steps, >= 2 h
            q = (s == 1) & (w == 0)
            a = hr[q]
            g = a.groupby(nt[q])
            put(g.quantile(.1).where(g.size() >= 120), "night_hr")
        r = hr[state == 3]
        g = r.groupby(r.index.normalize())
        rest = g.median().where(g.size() >= 60)
        put(rest, "rest_hr")
        w = hr[state == 2]
        g = w.groupby(w.index.normalize())
        put(g.median().where(g.size() >= 10) - rest, "walk_cost")
        if st is not None:
            rec = {}
            for _, e in walks(st):
                a, b = e + pd.Timedelta(minutes=10), e + pd.Timedelta(minutes=20)
                if (st[a - pd.Timedelta(minutes=9):b] == 1).any():   # walked again: not a recovery
                    continue
                x = hr[a:b]
                if len(x) >= 5:
                    rec.setdefault(e.normalize(), []).append(x.mean())
            put(pd.Series({d: np.median(v) for d, v in rec.items()}, dtype=float) - rest, "walk_recovery")
        if hrv is not None and len(hrv):
            hv = hrv[hrv > 0]
            m10 = hr.rolling("10min").mean().reindex(hv.index, method="ffill", tolerance=pd.Timedelta("1min"))
            pr = pd.DataFrame({"v": hv, "h": m10}).dropna()
            put(pd.Series({d: spearmanr(x.v, x.h)[0] for d, x in pr.groupby(pr.index.normalize())
                           if len(x) >= 8 and x.v.nunique() > 1 and x.h.nunique() > 1}, dtype=float), "coupling")
            sv = state.reindex(hv.index, method="ffill", tolerance=pd.Timedelta("1min"))
            if sl is not None and st is not None:
                wv = st.reindex(hv.index, method="ffill", tolerance=pd.Timedelta("1min"))
                a = hv[(sv == 1) & (wv == 0)]
                g = a.groupby(night(a.index))
                put(g.median().where(g.size() >= 6), "night_hrv")    # ~1 h of 10-min readings
            a = hv[sv == 1]
            g = a.groupby(night(a.index))
            put(g.median().where(g.size() >= 3), "sleep_hrv")
            a = hv[sv == 3]
            g = a.groupby(a.index.normalize())
            put(g.median().where(g.size() >= 3), "rest_hrv")
    if st is not None and len(st):
        g = st.groupby(st.index.normalize())
        put(g.sum().where(g.size() >= 480), "active_min")   # walking minutes on a day with >= 8 h worn
    if sl is not None and len(sl):
        nt = night(sl.index)
        g = sl.groupby(nt)
        worn = g.size()                                     # 1-minute grid: rows = minutes worn
        smin = g.sum().where(worn >= 600)
        put(smin, "sleep_min")
        for ch, name in (("almost_awake", "frag"), ("deep_sleep", "deep_min")):
            x = read(pid, ch)                               # a bout's stage share, repeated on its minutes
            if x is None or not len(x):
                continue
            x = x[x.index.isin(sl[sl == 1].index)]          # only inside recorded sleep
            put(x.groupby(night(x.index)).mean().where(smin >= 120), name)
    df = pd.DataFrame.from_dict(out, orient="index")
    return df.rename_axis("date").reset_index().assign(p_id=pid) if len(df) else None
