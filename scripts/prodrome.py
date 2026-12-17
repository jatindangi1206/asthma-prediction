"""Prodrome study: do slow body signals move away from a person's own normal before an attack?

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/prodrome.py [daily|study|sensitivity|check] [--full]

No model is trained. Internal patients by default; --full adds the external patients, writing
*_full files. A feature chosen from a --full result has seen the external set's labels.

1. daily  — one number per patient-day per marker, from real readings only (no filler):
     sleep_hr / sleep_hrv   median while asleep, night = 18:00 D-1 .. 12:00 D, belongs to D
     rest_hr / rest_hrv     median while awake and not walking (unknown state is dropped)
     walk_recovery          HR 10-20 min after a walk (>=5 min of steps) ends, minus rest_hr
     walk_cost              HR while walking minus rest_hr
     coupling               Spearman r of each HRV reading with the HR of its 10 minutes
     sleep_min · frag · deep_min  (frag, deep_min: the night's mean almost-awake / deep share
                            of sleep; the export gives each bout's stage share, not minutes)
     worn_h                 hours with heart rate: a check on wearing, not physiology
   night_hr (10th pct of HR) / night_hrv (median): asleep with no steps, >= 2 h / >= 6 readings
     active_min             walking minutes, days with >= 8 h of step flags
2. study — for every anchor day A (an episode's onset, or a pseudo-onset of the same patient
   with no exacerbation day in A-42 .. A+7), each marker becomes z against the FROZEN reference
   A-42 .. A-15 (median, 1.4826*MAD, >= 7 days, exacerbation days dropped), over A-14 .. A+3.
   Statistic per anchor: mean z over A-7 .. A-1 (>= 3 days). Plus carry_over: within-person
   slope of rest_hr z on the previous night's sleep_min z over A-14 .. A-1 (>= 5 pairs).
   Effect = patient-weighted mean over episodes; null = the same with each episode's anchor
   swapped for a random pseudo-onset of its patient (permutation); CI by resampling patients;
   Holm over the primary markers. Pass: Holm p < 0.05, same sign in >= 60 % of patients.
   Windows (LEADS): early -10..-4, onset -3..+3 (positive control), registered -7..-1 — the
   true start can be up to 3 days before the labelled one (recall at the clinic visit).
   sensitivity — labelled, not the pass rule: reference = every day <= A-15 or >= A+14 (own
   normal from both sides of the episode). Admits episodes with no history.
   --pooled (round 2, from the baseline review): the spread is pooled with the cohort group's
   typical within-person spread (K = 5 days of prior weight, empirical Bayes), so 3 reference days
   suffice; z is predictive (× √(1 + 1/n)). calib = share of pseudo-onset days with |z| > 2
   (about 5 % if z behaves). composite = mean of signed z's of night HR, night HRV, walking,
   sleep minutes and fragmentation (>= 2). Window "week" = -7 .. 0.
3. check — plants a shift before every onset in the daily table and confirms it is found,
   and confirms an unshifted pseudo "episode" set is not.

Writes <reports>/prodrome/: daily.parquet (patient ids — stays local), summary.csv and
curves.json (aggregates only).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import PROCESSED_DIR, REPORTS_DIR, SEEDS  # noqa: E402
from wearable.splits import nested_split  # noqa: E402

OUT = REPORTS_DIR / "prodrome"
MARKERS = ["sleep_hr", "sleep_hrv", "rest_hr", "rest_hrv", "walk_recovery", "walk_cost",
           "coupling", "sleep_min", "frag", "deep_min",
           "night_hr", "night_hrv", "active_min", "composite"]        # round 2: from the baseline review
DAILY = [m for m in MARKERS if m != "composite"]
# composite (Al Rajeh-style): mean of the available signed z's, >= 2 of them; + means "worse"
COMPOSITE = {"night_hr": 1, "night_hrv": -1, "active_min": -1, "sleep_min": -1, "frag": 1}
CHECKS = ["worn_h"]                        # reported, not tested as physiology
REF, WIN, LEAD = (-42, -15), (-14, 3), (-7, -1)
# Onset labels are fuzzy: the clinic records day 0 when the patient visits and recalls "yesterday or
# the day before", so the true start may be up to 3 days earlier. Three windows, each its own Holm family:
LEADS = {"early": (-10, -4),               # a prodrome, before any possible true start
         "onset": (-3, 3),                 # the attack itself: positive control — do markers move at all?
         "registered": (-7, -1),           # the window fixed before the fuzzy-onset point, kept for the record
         "week": (-7, 0)}                  # Garmin/Oura-style: the last week against the reference band           # the window fixed before the fuzzy-onset point, kept for the record
CLEAR = (-42, 7)                           # a pseudo-onset has no exacerbation day here
NAME = "registered"
FULL = "--full" in sys.argv                # all patients, external included (spends the external set's independence)
POOLED = "--pooled" in sys.argv            # spread pooled with the cohort's (empirical Bayes), >= 3 reference days
K_POOL, MIN_REF = 5, 7                     # prior weight in days; MIN_REF drops to 3 when pooled
TWO = False                                # sensitivity: reference also from days A+14 on
N_PERM, N_BOOT = 5000, 2000
D = pd.Timedelta(days=1)


def labels(full=None):
    lab = pd.read_csv(PROCESSED_DIR / "labels_pass1.csv", parse_dates=["date"])
    if FULL if full is None else full:
        return lab
    keep = nested_split(lab, SEEDS[0]).query("split != 'external'").p_id.unique()
    return lab[lab.p_id.isin(keep)]


from wearable.markers import daily, night, read, walks  # noqa: E402,F401  (one implementation)


def build_daily():
    pids = sorted(labels(full=True).p_id.unique())          # every patient; study() picks the set
    with ProcessPoolExecutor(min(len(pids), 30)) as ex:
        parts = [p for p in ex.map(daily, pids) if p is not None]
    d = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "daily.parquet")
    print(f"daily: {len(d)} patient-days, {d.p_id.nunique()} patients")
    print(d[DAILY + CHECKS].notna().sum().to_string())
    return d


# ---------------------------------------------------------------- study

def anchors(lab):
    """episode onsets and pseudo-onsets, per patient with at least one episode."""
    exac = lab[(lab.exac_day == 1) | (lab.label == 1)].groupby("p_id").date.apply(lambda s: np.sort(s.values))
    on = lab[lab.episode.notna()].groupby("episode").agg(p_id=("p_id", "first"), A=("date", "min"),
                                                         group=("group", "first")).reset_index()
    ps = []
    for pid, days in lab[lab.p_id.isin(on.p_id)].groupby("p_id").date:
        ex = exac.get(pid, np.array([], "datetime64[ns]"))
        for A in days:
            lo, hi = np.datetime64(A + CLEAR[0] * D), np.datetime64(A + CLEAR[1] * D)
            if not ((ex >= lo) & (ex <= hi)).any():
                ps.append((pid, A))
    return on, pd.DataFrame(ps, columns=["p_id", "A"]), exac


def curves_for(dd, A, exac_days, cols, spop=None):
    """z of each marker over WIN against the frozen reference; NaN where not computable.
    Pooled: log s² = (K·log s²_pop + (n-1)·log s²_own) / (K + n - 1), z = (x - median) / (s·√(1 + 1/n))."""
    off = ((dd.index - A) / D).astype(int)
    bad = np.isin(dd.index.values, exac_days)
    inref = (off <= REF[1]) | (off >= 14) if TWO else (off >= REF[0]) & (off <= REF[1])
    ref = dd[inref & ~bad]
    med = ref.median()
    mad = 1.4826 * (ref - med).abs().median()
    n = ref.notna().sum()
    if POOLED:
        own = np.log(mad.where(mad > 0) ** 2)
        wo = (n - 1).clip(lower=0).where(own.notna(), 0)
        mad = np.sqrt(np.exp((K_POOL * np.log(spop[cols] ** 2) + wo * own.fillna(0)) / (K_POOL + wo))) * np.sqrt(1 + 1 / n.clip(lower=1))
        ok = n >= 3
    else:
        ok = (n >= MIN_REF) & (mad > 0)
    z = pd.DataFrame(np.nan, index=range(WIN[0], WIN[1] + 1), columns=cols)
    w = dd[(off >= WIN[0]) & (off <= WIN[1]) & ~(bad & (off < 0))]
    zz = ((w - med) / mad).clip(-10, 10)
    zz.index = ((w.index - A) / D).astype(int)
    z.loc[zz.index, :] = zz.values
    z.loc[:, ~ok.reindex(cols).fillna(False).values] = np.nan
    sz = pd.concat([z[m] * sg for m, sg in COMPOSITE.items()], axis=1)
    z["composite"] = sz.mean(axis=1).where(sz.notna().sum(axis=1) >= 2)
    return z


def stats_of(z):
    lead = z.loc[LEAD[0]:LEAD[1]]
    s = lead.mean().where(lead.notna().sum() >= 3)
    pre = z.loc[WIN[0]:-4]                                     # before any possible true start
    x, y = pre["sleep_min"].shift(0), pre["rest_hr"]          # night D's sleep -> day D's rest HR
    m = x.notna() & y.notna()
    s["carry_over"] = (x[m] * y[m]).sum() / (x[m] ** 2).sum() if m.sum() >= 5 and (x[m] ** 2).sum() > 0 else np.nan
    return s


def compute(d, lab):
    on, ps, exac = anchors(lab)
    cols = DAILY + CHECKS
    by = {pid: x.set_index("date")[cols].sort_index() for pid, x in d.groupby("p_id")}
    # the cohort's typical within-person spread, per group: median of each patient's whole-record MAD
    grp = lab.groupby("p_id").group.first()
    mads = d.groupby("p_id")[cols].agg(lambda v: 1.4826 * (v - v.median()).abs().median()).replace(0, np.nan)
    spop = mads.groupby(grp.reindex(mads.index).values).median()
    rows, curves = [], []
    for kind, tab in (("episode", on), ("pseudo", ps)):
        for r in tab.itertuples():
            dd = by.get(r.p_id)
            if dd is None:
                continue
            z = curves_for(dd, r.A, exac.get(r.p_id, np.array([], "datetime64[ns]")), cols, spop.loc[grp[r.p_id]])
            z = z[MARKERS + CHECKS]
            s = stats_of(z)
            rows.append(dict(kind=kind, p_id=r.p_id, A=r.A, group=getattr(r, "group", None), **s.to_dict()))
            curves.append(z.values)
    return pd.DataFrame(rows), np.stack(curves)


def pweight(v, code):
    """patient-weighted mean: average within patient, then across patients (code = patient index)."""
    v = np.asarray(v, float)
    m = np.isfinite(v)
    n = np.bincount(code[m], minlength=code.max() + 1)
    t = np.bincount(code[m], v[m], minlength=code.max() + 1)
    return (t[n > 0] / n[n > 0]).mean() if (n > 0).any() else np.nan


def test(S, C, names, rng, n_perm=N_PERM, n_boot=N_BOOT, ep_mask=None):
    ep = (S.kind == "episode").values if ep_mask is None else ep_mask
    psd = (S.kind == "pseudo").values
    pidx = {pid: np.flatnonzero(psd & (S.p_id.values == pid)) for pid in S.p_id[ep].unique()}
    E = np.flatnonzero(ep)
    res, band = [], {}
    for m in names:
        v = S[m].values
        e = [i for i in E if np.isfinite(v[i]) and np.isfinite(v[pidx[S.p_id.values[i]]]).sum() >= 5]
        if len(e) < 5:
            res.append(dict(marker=m, n_episodes=len(e)))
            continue
        pids = pd.factorize(S.p_id.values[e])[0]
        pool = [pidx[p][np.isfinite(v[pidx[p]])] for p in S.p_id.values[e]]
        T = pweight(v[e], pids)
        null = np.empty(n_perm)
        for b in range(n_perm):
            null[b] = pweight(v[[rng.choice(q) for q in pool]], pids)
        mu = null.mean()
        p = (1 + (np.abs(null - mu) >= abs(T - mu)).sum()) / (n_perm + 1)
        pm = pd.Series(v[e]).groupby(S.p_id.values[e]).mean()                     # patient effect vs own pseudo mean
        own = pd.Series({q: np.nanmean(v[pidx[q]]) for q in pm.index})
        dif = pm - own
        up = np.sign(T - mu)
        up_pat = pm.index.values
        boot = []
        for _ in range(n_boot):
            pick = rng.choice(up_pat, len(up_pat))
            boot.append(dif.loc[pick].mean())
        res.append(dict(marker=m, n_episodes=len(e), n_patients=len(up_pat), effect=T - mu,
                        lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5), p=p,
                        same_sign=float((np.sign(dif) == up).mean()),
                        calib=float(np.mean(np.abs(cp[np.isfinite(cp)]) > 2)) if m in C["cols"] and np.isfinite(cp := C["z"][psd, :, C["cols"].index(m)]).any() else np.nan))
        if m in C["cols"]:
            j = C["cols"].index(m)
            cz = C["z"][:, :, j]
            ce = np.array([pweight(cz[e, k], pids) for k in range(cz.shape[1])])
            cpool = [pidx[p][np.isfinite(cz[pidx[p]]).any(1)] for p in S.p_id.values[e]]
            nb = []
            for _ in range(min(n_perm, 1000)):
                pick = [rng.choice(q) for q in cpool]
                nb.append([pweight(cz[pick, k], pids) for k in range(cz.shape[1])])
            nb = np.array(nb)
            band[m] = dict(ep=np.round(ce, 3).tolist(), lo=np.round(np.nanpercentile(nb, 2.5, 0), 3).tolist(),
                           mid=np.round(np.nanmean(nb, 0), 3).tolist(),
                           hi=np.round(np.nanpercentile(nb, 97.5, 0), 3).tolist(),
                           n=[int(np.isfinite(cz[e, k]).sum()) for k in range(cz.shape[1])])
    R = pd.DataFrame(res).reindex(columns=["marker", "n_episodes", "n_patients", "effect", "lo", "hi", "p", "same_sign", "calib"])
    prim = R.marker.isin(MARKERS) & R.p.notna()
    R["p_holm"] = np.nan
    if prim.any():
        o = R[prim].sort_values("p")
        k = len(o)
        adj = np.maximum.accumulate([(k - i) * p for i, p in enumerate(o.p)])
        R.loc[o.index, "p_holm"] = np.minimum(adj, 1)
    R["pass"] = (R.p_holm < 0.05) & (R.same_sign >= 0.6)
    return R, band


def study(d=None, quiet=False, n_perm=N_PERM):
    lab = labels()
    d = pd.read_parquet(OUT / "daily.parquet") if d is None else d
    S, Z = compute(d, lab)
    C = {"cols": MARKERS + CHECKS, "z": Z}           # same order as compute() stacks them
    rng = np.random.default_rng(0)
    names = MARKERS + CHECKS + ["carry_over"]
    R, band = test(S, C, names, rng, n_perm=n_perm)
    out = [R.assign(group="all")]
    for g in ("aiims_adult", "aiims_paed"):
        Rg, _ = test(S, C, MARKERS, rng, n_perm=min(n_perm, 2000), n_boot=500,
                     ep_mask=((S.kind == "episode") & (S.group == g)).values)
        out.append(Rg.assign(group=g))
    R = pd.concat(out, ignore_index=True)
    if not quiet:
        OUT.mkdir(parents=True, exist_ok=True)
        tag = f"_{NAME}" + ("_sensitivity" if TWO else "") + ("_full" if FULL else "") + ("_pooled" if POOLED else "")
        R.to_csv(OUT / f"summary{tag}.csv", index=False)
        n_ep = int((S.kind == "episode").sum())
        json.dump(dict(offsets=list(range(WIN[0], WIN[1] + 1)), curves=band, n_anchor_episodes=n_ep,
                       n_pseudo=int((S.kind == "pseudo").sum()), ref=REF, lead=LEAD),
                  open(OUT / f"curves{tag}.json", "w"))
        pd.set_option("display.width", 200)
        print(f"episodes with data: {n_ep}, pseudo-onsets: {int((S.kind == 'pseudo').sum())}")
        print(R.round(3).to_string(index=False))
    return R


def check():
    """plant a +1.5 reference-sd shift in rest_hr over A-7..A-1 before each onset; it must be found."""
    lab = labels()
    d = pd.read_parquet(OUT / "daily.parquet")
    on, _, _ = anchors(lab)
    x = d.copy()
    sd = x.groupby("p_id").rest_hr.transform(lambda s: 1.4826 * (s - s.median()).abs().median())
    for r in on.itertuples():
        m = (x.p_id == r.p_id) & (x.date >= r.A + LEAD[0] * D) & (x.date <= r.A + LEAD[1] * D)
        x.loc[m, "rest_hr"] += 1.5 * sd[m]
    R = study(x, quiet=True, n_perm=1000)
    a = R[(R.group == "all")].set_index("marker")
    print("planted rest_hr:", a.loc["rest_hr", ["effect", "p", "pass"]].to_dict())
    assert a.loc["rest_hr", "p"] < 0.01 and a.loc["rest_hr", "effect"] > 0.5, "planted shift not found"
    print("check OK")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "study"
    if what == "daily":
        build_daily()
    elif what in ("study", "sensitivity"):
        TWO = what == "sensitivity"
        for NAME, LEAD in LEADS.items():
            print(f"\n=== {NAME}: days {LEAD[0]}..{LEAD[1]}", "(two-sided reference)" if TWO else "")
            study()
    elif what == "check":
        check()
