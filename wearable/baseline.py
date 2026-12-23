"""Own normal: each day against the patient's own previous days — the one implementation,
shared by `join` (every path's `_rel` columns) and the `daily` step.

Built from how wearable makers and illness-detection studies form a personal baseline
(Polar Nightly Recharge, Oura, Garmin HRV status, Stanford's night-HR alerts) and from
personalised reference intervals in lab medicine:

    level    median of the valid days in the previous `days` days (D-days .. D-1)
    spread   the patient's 1.4826·MAD, pooled with the cohort group's typical spread:
             log s² = (k·log s²_pop + (n-1)·log s²_own) / (k + n - 1)
             so a patient with few days leans on the cohort and one with many on themselves
    z        (x - level) / (s · √(1 + 1/n))   — widened when the baseline is thin

Gaps: a missing day is NaN, never filled, and never counts; days need not be consecutive;
fewer than `min_days` valid days -> NaN; after a gap longer than `days` the window is
empty and the baseline restarts by itself. A day with |z| > `outlier_z` is kept out of
every later window, so an attack does not become the new normal. Causal: day D's z reads
only days before D. No labels are used.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from wearable.config import OWN_NORMAL


def cohort_spread(frame: pd.DataFrame, cols, group_of: dict) -> pd.DataFrame:
    """patient x column: the cohort's typical spread FOR that patient — the median, over the
    OTHER patients of the same group, of each one's whole-record 1.4826·MAD. Leaving the
    patient out keeps their own later days out of their earlier z (no lookahead). Label-free;
    NaN where no other patient has a spread (then the patient's own spread only)."""
    f = frame[["p_id", *cols]].copy()
    mad = f.groupby("p_id")[list(cols)].agg(
        lambda v: 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))) if v.notna().any() else np.nan)
    mad = mad.where(mad > 0)
    grp = pd.Series({p: group_of.get(p, "") for p in mad.index})
    out = pd.DataFrame(np.nan, index=mad.index, columns=mad.columns)
    for g, members in grp.groupby(grp).groups.items():
        m = mad.loc[members]
        for p in members:
            if len(members) > 1:
                out.loc[p] = m.drop(index=p).median()
    return out


def own_normal(a, s_pop=None, days: int = OWN_NORMAL["days"],
               min_days: int = OWN_NORMAL["min_days"], k_pool: float = OWN_NORMAL["k_pool"],
               outlier_z: float = OWN_NORMAL["outlier_z"]) -> np.ndarray:
    """(T days, C columns) on a calendar grid, NaN = no value that day -> z of the same shape."""
    a = np.asarray(a, dtype=float)
    T, C = a.shape
    keep = a.copy()                                   # what later windows may read
    z = np.full((T, C), np.nan)
    sp = np.full(C, np.nan) if s_pop is None else np.asarray(s_pop, dtype=float)
    lpop = np.where(np.isfinite(sp) & (sp > 0), np.log(np.where(sp > 0, sp, 1.0) ** 2), np.nan)
    has_pop = np.isfinite(lpop)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for t in range(1, T):
            w = keep[max(0, t - days):t]
            n = np.isfinite(w).sum(axis=0)
            if not (n >= min_days).any():
                continue
            med = np.nanmedian(w, axis=0)
            mad = 1.4826 * np.nanmedian(np.abs(w - med), axis=0)
            lown = np.where(mad > 0, np.log(np.where(mad > 0, mad, 1.0) ** 2), np.nan)
            wo = np.where(np.isfinite(lown), np.maximum(n - 1, 0), 0)
            num = np.where(has_pop, k_pool * lpop, 0.0) + wo * np.nan_to_num(lown)
            den = np.where(has_pop, k_pool, 0.0) + wo
            s = np.sqrt(np.exp(num / np.where(den > 0, den, np.nan)))
            zt = (a[t] - med) / (s * np.sqrt(1 + 1 / np.maximum(n, 1)))
            zt[n < min_days] = np.nan
            z[t] = zt
            keep[t, np.abs(zt) > outlier_z] = np.nan
    return z


def per_patient(frame: pd.DataFrame, cols, group_of: dict, suffix: str = "_rel",
                rename=None, **kw) -> pd.DataFrame:
    """Every patient's own-normal z for `cols` of a (p_id, date) frame, on a calendar grid.
    -> p_id, date, <col><suffix> (or `rename[col]`) for the rows of `frame`."""
    cols = list(cols)
    pop = cohort_spread(frame, cols, group_of)
    names = [rename[c] if rename else f"{c}{suffix}" for c in cols]
    out = []
    for pid, f in frame.groupby("p_id", sort=False):
        f = f.set_index("date").sort_index()
        grid = f[cols].reindex(pd.date_range(f.index.min(), f.index.max()))
        sp = pop.loc[pid, cols].to_numpy(float) if pid in pop.index else None
        z = pd.DataFrame(own_normal(grid.to_numpy(float), sp, **kw), index=grid.index, columns=names)
        out.append(z.loc[f.index].assign(p_id=pid).rename_axis("date").reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["p_id", "date", *names])


def selfcheck() -> None:
    """Causal, blank under 3 days, restarts after a gap, a shift stands out and stays out."""
    rng = np.random.default_rng(0)
    x = 60 + rng.normal(0, 2, (120, 3))
    x[40:80, 1] = np.nan                              # a 40-day gap in column 1
    x[100:, 2] += 12                                  # a shift in column 2
    z = own_normal(x, s_pop=np.array([2.0, 2.0, 2.0]))
    assert np.allclose(own_normal(x[:90], np.array([2.0] * 3)), z[:90], equal_nan=True), "not causal"
    assert np.isnan(z[:3]).all(), "fewer than 3 days must be blank"
    assert np.isnan(z[80:83, 1]).all() and np.isfinite(z[83, 1]), "the baseline must restart after a gap"
    assert z[100:103, 2].min() > 3, "a shift must stand out"
    assert np.nanmedian(z[104:110, 2]) > 3, "the shifted days must stay out of the baseline"
    assert 0.5 < np.nanstd(z[30:100, 0]) < 1.6, "z must be on the unit scale"


if __name__ == "__main__":
    selfcheck()
    print("baseline OK")
