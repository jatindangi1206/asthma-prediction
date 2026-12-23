"""Why does this watch report higher HRV (SDNN) walking than asleep? A measurement question,
answered on patients, not on readings. Reads the canonical events (valid rows only).

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/hrv_measurement.py

The export has no beat-to-beat intervals, no accelerometer, no signal quality, no posture
and no respiration, so movement artefacts and physiology can only be separated indirectly.

Experiments (the independent unit is the PATIENT; a patient's value is the median of their
readings in that condition, and needs >= MIN_PER readings there):
  A  per-patient walking - sleep (and walking - rest, rest - sleep); share positive; median with
     a patient bootstrap 95 % interval; without the 10 % of patients with the highest HRV
  B  the full integer distribution per state; share exactly 129 and 120-129; the difference
     again on readings <= 110 and <= 120, and at the 10th / 25th percentile, which a ceiling
     at 129 cannot move
  C  walking phases: just before walking, its first 10 minutes, sustained, just after;
     and HRV across every step count (deciles of the chunk count)
  D  heart-rate trajectory in the window (slope, range, largest minute-to-minute change,
     number of changes >= JUMP bpm, second half minus first half): does it shrink the state
     difference left after HR mean and HR SD? (within-patient regression)
  E  missing HR minutes in the window as a contact proxy, per patient
  +  A repeated by group (adults / children), exacerbator or not, and adult age above or below
     the adult median.

Fixed choices: window = the 10 minutes before the reading's stamp (fits HR slightly better
than after); HR statistics need >= 8 of the 10 minutes; walking = >= 5 minutes inside a step
chunk of >= 100 steps (the ghost rule); sleep = all 10 minutes in a sleep block; rest = awake,
no step chunk at all; MIN_PER = 10; JUMP = 5 bpm; 2,000 bootstrap draws, seed 0.
Writes <data>/reports/hrv_check/{windows.parquet, summary.txt, results.json}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from wearable.config import DATA, LABELS_CSV
from wearable.sources import aiims_sheet
from wearable.splits import exacerbators

OUT = DATA / "reports" / "hrv_check"
W, MIN_HR, MIN_PER, JUMP, BOOT = 10, 8, 10, 5.0, 2000


def minute(ts):
    return ts.dt.floor("min").to_numpy().astype("datetime64[m]").astype(np.int64)


def patient(c: pd.DataFrame) -> pd.DataFrame:
    hr, hv = c[c["signal"] == "hr"], c[c["signal"] == "hrv"]
    if hv.empty or hr.empty:
        return pd.DataFrame()
    t0 = min(minute(hr["time"]).min(), minute(hv["time"]).min()) - 4 * W
    t1 = max(minute(hr["time"]).max(), minute(hv["time"]).max()) + 2 * W
    n = t1 - t0
    H = np.full(n, np.nan)
    m = pd.Series(hr["value"].to_numpy(), index=minute(hr["time"]) - t0).groupby(level=0).mean()
    H[m.index] = m.to_numpy()
    sleep, steps, stepped, walk = (np.zeros(n, bool), np.zeros(n), np.zeros(n, bool), np.zeros(n, bool))
    for sig in ("sleep_light", "steps"):
        iv = c[c["signal"] == sig]
        for a, b, v in zip(minute(iv["time"]) - t0, minute(iv["end"]) - t0, iv["value"].to_numpy()):
            a, b = max(a, 0), min(max(b, a + 1), n)
            if sig == "sleep_light":
                sleep[a:b] = True
            else:
                steps[a:b] = np.maximum(steps[a:b], v)
                stepped[a:b] = True
                walk[a:b] |= v >= 100
    T = minute(hv["time"]) - t0
    r = {"t": T + t0, "sdnn": hv["value"].to_numpy()}     # t: epoch minute, local clock
    for side, off in (("before", -W), ("after", 0)):           # which 10 minutes is a reading?
        h = H[T[:, None] + off + np.arange(W)]
        with np.errstate(all="ignore"):
            r[f"{side}_hr_n"] = (~np.isnan(h)).sum(1)
            r[f"{side}_hr_sd"] = np.nanstd(h, 1, ddof=1)
    idx = T[:, None] - W + np.arange(W)                         # the window used from here on
    h = H[idx]
    x = np.where(np.isnan(h), np.nan, np.arange(W))
    with np.errstate(all="ignore"):
        r["hr_n"] = (~np.isnan(h)).sum(1)
        r["hr_mean"], r["hr_sd"] = np.nanmean(h, 1), np.nanstd(h, 1, ddof=1)
        r["nn_sd"] = np.nanstd(60000 / h, 1, ddof=1)
        xc, hc = x - np.nanmean(x, 1, keepdims=True), h - np.nanmean(h, 1, keepdims=True)
        r["hr_slope"] = np.nansum(xc * hc, 1) / np.nansum(xc ** 2, 1)
        r["hr_range"] = np.nanmax(h, 1) - np.nanmin(h, 1)
        d = np.abs(np.diff(h, axis=1))
        r["hr_maxjump"] = np.nanmax(d, 1)
        r["hr_jumps"] = (d >= JUMP).sum(1)
        r["hr_half"] = np.nanmean(h[:, 5:], 1) - np.nanmean(h[:, :5], 1)
    r["sleep"] = sleep[idx].mean(1)
    r["step_min"] = stepped[idx].sum(1)
    r["steps"] = steps[idx].max(1)
    for k, off in (("walk_m30", -3 * W), ("walk_m20", -2 * W), ("walk_now", -W), ("walk_next", 0)):
        r[k] = walk[T[:, None] + off + np.arange(W)].sum(1)
    r["any_step_m30_next"] = stepped[T[:, None] - 3 * W + np.arange(4 * W)].sum(1)
    out = pd.DataFrame(r)
    out.insert(0, "p_id", c["p_id"].iloc[0])
    return out


def states(d):
    sl, sm, st = d["sleep"], d["step_min"], d["steps"]
    d["state"] = np.select([(sl == 1) & (sm == 0), (sl == 0) & (sm >= 5) & (st >= 100),
                            (sl == 0) & (sm >= 5) & (st < 100), (sl == 0) & (sm == 0)],
                           ["sleep", "walking", "light", "rest"], "mixed")
    wn, wp, wpp, wx = d["walk_now"] >= 5, d["walk_m20"] >= 5, d["walk_m30"] >= 5, d["walk_next"] >= 5
    quiet = (d["step_min"] == 0) & (d["sleep"] == 0)
    d["phase"] = np.select([quiet & wx, wn & ~wp, wn & wp & wpp, quiet & wp,
                            quiet & (d["any_step_m30_next"] == 0)],
                           ["before walking", "first 10 min", "sustained (30+ min)", "just after",
                            "rest, no steps 30 min either side"], "")
    return d


# ---------------------------------------------------------------------------
def per_patient(d, a, b, col="sdnn", stat=np.median, keep=None):
    """pid -> stat(a) - stat(b), over patients with >= MIN_PER readings in both."""
    x = d if keep is None else d[keep]
    g = x[x["state"].isin([a, b])].groupby(["p_id", "state"])[col]
    n, v = g.size().unstack(), g.agg(stat).unstack()
    ok = (n.get(a, 0) >= MIN_PER) & (n.get(b, 0) >= MIN_PER)
    return (v[a] - v[b])[ok].dropna()


def boot(v, rng):
    v = np.asarray(v)
    if len(v) < 3:
        return [np.nan, np.nan]
    m = np.median(rng.choice(v, (BOOT, len(v))), axis=1)
    return np.percentile(m, [2.5, 97.5]).round(1).tolist()


def describe(delta, rng):
    v = delta.to_numpy()
    return {"patients": int(len(v)), "median": round(float(np.median(v)), 1) if len(v) else None,
            "ci": boot(v, rng), "pct_positive": round(100 * float((v > 0).mean()), 1) if len(v) else None}


def line(name, s):
    return (f"   {name:44s} {s['patients']:3d} patients  median {s['median']:+6.1f}  "
            f"95% CI {s['ci'][0]:+.1f} to {s['ci'][1]:+.1f}  positive in {s['pct_positive']:.0f} %")


def within_fit(d, cols):
    """Within-patient least squares of SDNN on cols; -> (coefs, within R^2)."""
    x = d.dropna(subset=cols + ["sdnn"])
    Z = x[cols + ["sdnn"]].astype(float)
    Z = Z - Z.groupby(x["p_id"]).transform("mean")
    beta, *_ = np.linalg.lstsq(Z[cols].to_numpy(), Z["sdnn"].to_numpy(), rcond=None)
    res = Z["sdnn"].to_numpy() - Z[cols].to_numpy() @ beta
    return dict(zip(cols, beta)), 1 - res.var() / Z["sdnn"].var()


def main():
    rng = np.random.default_rng(0)
    c = pd.read_parquet(DATA / "model_inputs" / "native" / "canonical" / "events.parquet",
                        columns=["p_id", "signal", "time", "end", "value", "valid", "reason"],
                        filters=[("signal", "in", ["hr", "hrv", "steps", "sleep_light"])])
    c["signal"] = c["signal"].astype(str)
    c = c[c["valid"] | ((c["signal"] == "steps") & (c["reason"] == "ghost_steps"))]
    d = pd.concat([patient(g) for _, g in c.groupby("p_id", observed=True)], ignore_index=True)
    d["p_id"] = d["p_id"].astype(str)
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_parquet(OUT / "windows.parquet", index=False)
    d = states(d)
    e = d[d["hr_n"] >= MIN_HR].copy()
    R, L = {}, [f"{len(d):,} valid HRV readings, {d['p_id'].nunique()} patients. Unit = patient "
                f"(median of their readings; >= {MIN_PER} readings per condition)."]

    # --- which window -----------------------------------------------------
    rho = {s: d[d[f"{s}_hr_n"] >= MIN_HR].groupby("p_id").filter(lambda g: len(g) >= 50).groupby("p_id")
           .apply(lambda g: g[["sdnn", f"{s}_hr_sd"]].rank().corr().iloc[0, 1]).median() for s in ("before", "after")}
    L.append(f"Window: SDNN ~ HR SD, median within-patient Spearman: 10 min before {rho['before']:+.2f}, "
             f"after {rho['after']:+.2f} -> before used.")

    # --- A ----------------------------------------------------------------
    L += ["", "A. IS IT COHORT-WIDE? per-patient difference of medians"]
    A = {}
    for a, b in (("walking", "sleep"), ("walking", "rest"), ("rest", "sleep"), ("light", "rest")):
        A[f"{a}-{b}"] = describe(per_patient(d, a, b), rng)
        L.append(line(f"{a} - {b}", A[f"{a}-{b}"]))
    ws = per_patient(d, "walking", "sleep")
    top = d.groupby("p_id")["sdnn"].median()
    drop = set(top[top >= top.quantile(0.9)].index)
    A["walking-sleep, without top-10% HRV patients"] = describe(ws[~ws.index.isin(drop)], rng)
    L.append(line("walking - sleep, top 10 % HRV patients removed", A["walking-sleep, without top-10% HRV patients"]))
    loo = [np.median(ws.drop(p)) for p in ws.index]
    L.append(f"   leave one patient out: median walking - sleep stays between {min(loo):+.1f} and {max(loo):+.1f}")
    R["A"] = {"summary": A, "walking_sleep": ws.round(1).to_dict(), "walking_rest": per_patient(d, "walking", "rest").round(1).to_dict(),
              "rest_sleep": per_patient(d, "rest", "sleep").round(1).to_dict()}

    # --- B ----------------------------------------------------------------
    L += ["", "B. THE CEILING (all valid readings, by state)"]
    B = {"hist": {}, "table": []}
    for st in ("sleep", "rest", "light", "walking"):
        v = d.loc[d["state"] == st, "sdnn"]
        h = v.round().astype(int).value_counts(normalize=True).sort_index()
        B["hist"][st] = [[int(k), round(float(p), 5)] for k, p in h.items()]
        row = {"state": st, "readings": int(len(v)), "exactly_129": round(100 * (v == 129).mean(), 1),
               "at_120_129": round(100 * v.between(120, 129).mean(), 1), "at_128_129": round(100 * v.between(128, 129).mean(), 1)}
        B["table"].append(row)
        L.append(f"   {st:8s} {row['readings']:7,d} readings  exactly 129: {row['exactly_129']:4.1f} %  "
                 f"120-129: {row['at_120_129']:4.1f} %  128-129: {row['at_128_129']:4.1f} %")
    # heaping: share in each value 110..129 for walking against its neighbours
    wv = d.loc[d["state"] == "walking", "sdnn"].round().astype(int).value_counts(normalize=True)
    L.append("   walking, share at each value 115-129 (%): " + " ".join(f"{k}:{100 * wv.get(k, 0):.1f}" for k in range(115, 130)))
    # does a value inside 120-129 remember the reading 10 minutes before it, as a measurement would?
    tok = pd.read_parquet(DATA / "model_inputs" / "native" / "store" / "tokens.parquet")
    x = tok[tok["var"] == 1].copy()
    x["prev"] = x.groupby("p_id", observed=True)["value"].shift()
    x = x[x.groupby("p_id", observed=True)["t"].diff() == 10]
    B["memory"] = []
    for lo, hi in ((40, 49), (90, 99), (105, 114), (120, 129)):
        y = x[x["value"].between(lo, hi) & x["prev"].between(lo, hi)]
        B["memory"].append({"band": f"{lo}-{hi}", "pairs": int(len(y)),
                            "spearman": round(float(y[["value", "prev"]].rank().corr().iloc[0, 1]), 3),
                            "p_same": round(float((y["value"] == y["prev"]).mean()), 3)})
        L.append(f"   consecutive readings both in {lo}-{hi}: {len(y):,} pairs, Spearman with the previous "
                 f"{B['memory'][-1]['spearman']:+.3f}, same value {B['memory'][-1]['p_same']:.3f} (chance 0.100)")
    big = d.groupby("p_id").filter(lambda g: len(g) >= 200).groupby("p_id")["sdnn"]
    ratio = big.agg(lambda s: s.between(120, 129).mean() / max(s.between(110, 119).mean(), 1e-9))
    B["step_ratio"] = {"patients": int(len(ratio)), "median": round(float(ratio.median()), 2),
                       "pct_over_2": round(100 * float((ratio > 2).mean()), 1)}
    L.append(f"   share in 120-129 / share in 110-119, per patient (>= 200 readings): median {ratio.median():.2f}, "
             f"> 2 in {100 * (ratio > 2).mean():.0f} % of {len(ratio)} patients")
    B["diff"] = {}
    for name, keep, stat in (("all readings", None, np.median), ("readings <= 120", d["sdnn"] <= 120, np.median),
                             ("readings <= 110", d["sdnn"] <= 110, np.median),
                             ("10th percentile", None, lambda s: np.percentile(s, 10)),
                             ("25th percentile", None, lambda s: np.percentile(s, 25))):
        B["diff"][name] = describe(per_patient(d, "walking", "sleep", stat=stat, keep=keep), rng)
        L.append(line(f"walking - sleep, {name}", B["diff"][name]))
    R["B"] = B

    # --- C ----------------------------------------------------------------
    L += ["", "C. MOVEMENT OR ITS ONSET? per patient: median in the phase minus their own rest (no steps 30 min either side)"]
    C = {}
    rest = d[d["phase"] == "rest, no steps 30 min either side"].groupby("p_id")["sdnn"]
    rmed, rn = rest.median(), rest.size()
    for ph in ("before walking", "first 10 min", "sustained (30+ min)", "just after"):
        g = d[d["phase"] == ph].groupby("p_id")["sdnn"]
        ok = (g.size() >= MIN_PER) & (rn.reindex(g.size().index).fillna(0) >= MIN_PER)
        diff = (g.median() - rmed.reindex(g.median().index))[ok].dropna()
        C[ph] = {**describe(diff, rng), "median_sdnn": round(float(d.loc[d["phase"] == ph, "sdnn"].median()), 1),
                 "readings": int((d["phase"] == ph).sum())}
        L.append(line(f"{ph} - rest", C[ph]) + f"   (pooled median {C[ph]['median_sdnn']})")
    aw = d[d["state"].isin(["rest", "light", "walking"])].copy()
    aw["steps_c"] = np.where(aw["step_min"] == 0, 0, aw["steps"])
    moving = aw[aw["steps_c"] > 0]
    edges = np.unique(np.percentile(moving["steps_c"], np.arange(0, 101, 10)))
    aw["band"] = pd.cut(aw["steps_c"], np.r_[-1, 0, edges[1:]], include_lowest=True)
    curve = aw.groupby("band", observed=True).agg(steps=("steps_c", "median"), sdnn=("sdnn", "median"),
                                                  at_cap=("sdnn", lambda s: 100 * (s >= 120).mean()), n=("sdnn", "size"))
    C["curve"] = [[float(r.steps), float(r.sdnn), round(float(r.at_cap), 1), int(r.n)] for r in curve.itertuples()]
    L.append("   by steps in the chunk (0, then deciles of the moving chunks): " + "  ".join(
        f"{r.steps:.0f} steps -> {r.sdnn:.0f} ({r.at_cap:.0f}% >=120)" for r in curve.itertuples()))
    R["C"] = C

    # --- D ----------------------------------------------------------------
    L += ["", "D. DOES THE HEART-RATE TRAJECTORY EXPLAIN THE REST? within-patient regression, rest = reference"]
    x = e[e["state"].isin(["sleep", "rest", "light", "walking"])].copy()
    for st in ("sleep", "light", "walking"):
        x[st] = (x["state"] == st).astype(float)
    traj = ["hr_slope", "hr_range", "hr_maxjump", "hr_jumps", "hr_half"]
    x["hr_slope_abs"], x["hr_half_abs"] = x["hr_slope"].abs(), x["hr_half"].abs()
    traj = ["hr_slope_abs", "hr_range", "hr_maxjump", "hr_jumps", "hr_half_abs"]
    D = {}
    for name, cols in (("state only", ["sleep", "light", "walking"]),
                       ("+ HR mean, HR SD", ["sleep", "light", "walking", "hr_mean", "hr_sd"]),
                       ("+ trajectory", ["sleep", "light", "walking", "hr_mean", "hr_sd", *traj]),
                       ("HR only, no state", ["hr_mean", "hr_sd", *traj])):
        b, r2 = within_fit(x, cols)
        D[name] = {"walking": round(b.get("walking", np.nan), 1), "sleep": round(b.get("sleep", np.nan), 1),
                   "r2": round(r2, 3), "coefs": {k: round(v, 2) for k, v in b.items()}}
        L.append(f"   {name:20s} walking {D[name]['walking']:+6.1f}  sleep {D[name]['sleep']:+6.1f}  within R2 {r2:.3f}"
                 + ("   " + " ".join(f"{k} {v:+.2f}" for k, v in b.items() if k in traj) if "trajectory" in name or "no state" in name else ""))
    R["D"] = D

    # --- E ----------------------------------------------------------------
    L += ["", "E. CONTACT PROXY: missing HR minutes in the window"]
    d["missing"] = W - d["hr_n"]
    E = {}
    for st in ("sleep", "rest", "walking"):
        x = d[d["state"] == st]
        per = x.groupby("p_id")["missing"].apply(lambda s: 100 * (s > 0).mean())
        E[st] = round(float(per.median()), 1)
    gap = d[d["state"] == "walking"].assign(m=lambda z: z["missing"] > 0)
    g = gap.groupby(["p_id", "m"])["sdnn"].agg(["median", "size"]).unstack()
    ok = (g["size"][True] >= MIN_PER) & (g["size"][False] >= MIN_PER)
    E["walking: missing - complete"] = describe((g["median"][True] - g["median"][False])[ok].dropna(), rng)
    L.append(f"   readings with >= 1 missing HR minute, median patient: sleep {E['sleep']} %, rest {E['rest']} %, walking {E['walking']} %")
    L.append(line("walking: with a missing minute - complete", E["walking: missing - complete"]))
    R["E"] = E

    # --- subgroups ---------------------------------------------------------
    L += ["", "SUBGROUPS: walking - sleep per patient (COPD is not in this cohort)"]
    lab = pd.read_csv(LABELS_CSV, dtype={"p_id": str})
    ex = exacerbators(lab)
    people = aiims_sheet()[0].drop_duplicates("p_id").set_index("p_id")
    age = people["age"]
    adult_med = age[age.index.str.startswith("a")].median()
    S = {}
    groups = {"adults": lambda p: p.startswith("a"), "children": lambda p: p.startswith("p"),
              "exacerbator": lambda p: ex.get(p, 0) == 1, "never exacerbated": lambda p: ex.get(p, 0) == 0,
              f"adults under {adult_med:.0f}": lambda p: p.startswith("a") and age.get(p, np.nan) < adult_med,
              f"adults {adult_med:.0f}+": lambda p: p.startswith("a") and age.get(p, np.nan) >= adult_med}
    for name, f in groups.items():
        S[name] = describe(ws[[f(p) for p in ws.index]], rng)
        L.append(line(name, S[name]))
    R["S"] = S
    R["n"] = {"readings": int(len(d)), "patients": int(d["p_id"].nunique())}
    text = "\n".join(L)
    (OUT / "summary.txt").write_text(text + "\n")
    (OUT / "results.json").write_text(json.dumps(R, default=float))
    print(text)


if __name__ == "__main__":
    main()
