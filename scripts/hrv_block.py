"""What is the 120-129 block in the watch's HRV? Three questions, decision rules fixed in advance.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/hrv_measurement.py   # windows.parquet (with t)
    WEARABLE_DATA=data/aiims .venv/bin/python scripts/hrv_block.py

1. THE BLOCK ITSELF. Integers or decimals (raw export values); the exact count at every value
   100-140 by state; the same step at 120 across patients, calendar months and hours of the day
   (the export has no device or firmware id); transitions between consecutive readings 10 min
   apart: P(next in block | this value), run lengths against independence, where entries come from.
     Device-category signs: integers, a sharp step at 120 with a flat top, the same in every
     patient / month / hour, no memory inside the block, entries from anywhere.
     Physiological signs: a smooth tail, entries mostly from 110-119, value-to-value memory.

2. ONE PROCESS OR TWO? Per patient (>= 30 rest and >= 30 walking readings):
     continuous shift: walking = rest + delta. delta is set so that the shifted rest reaches
       walking's block share; it then PREDICTS how far walking's below-120 readings move.
     two regimes: walking = rest's ordinary readings (nearly unchanged) + more block readings.
   Decision rule, fixed before running: two regimes are favoured if, in most patients, the
   observed below-120 shift is under half the shift the continuous model needs, and walking's
   below-120 readings sit closer (Kolmogorov-Smirnov distance) to rest's than to shifted rest's.

3. THE BELOW-110 DIFFERENCE. Readings <= 110 only. (a) per patient: walking, before and after
   walking, each minus the patient's quiet rest (no steps 30 min either side); (b) rest readings
   by the state of the reading 10 minutes earlier; (c) the phases again, matched to quiet rest in
   the same patient and the same clock hour (all of these are awake: sleep/wake is matched by
   construction). Not called physiological here, whatever it shows.

Unit = patient; >= 10 readings per condition (>= 2 per matched cell, >= 3 cells per patient);
2,000 patient resamples, seed 0. Writes <data>/reports/hrv_check/{block.txt, block.json}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from hrv_measurement import OUT, MIN_PER, describe, line, states
from wearable.config import DATA

QUIET = "rest, no steps 30 min either side"


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    g = np.r_[a, b]
    return float(np.max(np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b))))


def main():
    rng = np.random.default_rng(0)
    d = states(pd.read_parquet(OUT / "windows.parquet")).sort_values(["p_id", "t"]).reset_index(drop=True)
    d["v"] = d["sdnn"].round().astype(int)
    d["block"] = d["sdnn"] >= 120
    d["hour"] = (d["t"] % 1440) // 60
    d["month"] = pd.to_datetime(d["t"] * 60, unit="s").dt.strftime("%Y-%m")
    prev = d.groupby("p_id")[["sdnn", "block", "state", "t"]].shift()
    d["prev_v"], d["prev_block"], d["prev_state"] = prev["sdnn"], prev["block"], prev["state"]
    d["consec"] = (d["t"] - prev["t"]) == 10
    R, L = {}, [f"{len(d):,} valid HRV readings, {d['p_id'].nunique()} patients", ""]

    # ---- 1. the block itself ----------------------------------------------------
    raw = pd.read_parquet(DATA / "model_inputs" / "native" / "canonical" / "events.parquet",
                          columns=["value", "valid"], filters=[("signal", "==", "hrv")])
    frac = (raw["value"] % 1 != 0)
    R["decimals"] = {"raw_rows": int(len(raw)), "non_integer": int(frac.sum()),
                     "valid_non_integer": int((frac & raw["valid"]).sum()),
                     "minute_means_non_integer": int((d["sdnn"] % 1 != 0).sum())}
    L.append(f"1a. VALUES: {R['decimals']['non_integer']} of {len(raw):,} raw export values are not whole numbers; "
             f"{R['decimals']['minute_means_non_integer']} valid readings are not (two rows in one minute, averaged)")
    tab = d[d["v"].between(100, 140)].pivot_table(index="v", columns="state", values="sdnn", aggfunc="size", fill_value=0)
    tab = tab.reindex(range(100, 141), fill_value=0)[["sleep", "rest", "light", "walking", "mixed"]]
    R["dist_100_140"] = {"values": list(range(100, 141)), **{s: tab[s].astype(int).tolist() for s in tab.columns}}
    L.append("1b. COUNT AT EACH VALUE 100-140 (rows) BY STATE:")
    L.append(tab.loc[[*range(100, 131), 135, 140]].to_string())
    step = lambda s: (s.between(120, 129).mean() / 10) / max(s.between(110, 119).mean() / 10, 1e-12)
    top = lambda s: s.eq(120).mean() / max(s.eq(129).mean(), 1e-12)
    per_p = d.groupby("p_id").filter(lambda g: len(g) >= 200).groupby("p_id")["sdnn"]
    per_m = d.groupby("month").filter(lambda g: len(g) >= 2000).groupby("month")["sdnn"]
    per_h = d.groupby("hour")["sdnn"]
    R["consistency"] = {
        "patients": per_p.agg(step).describe(percentiles=[.05, .5, .95]).round(2).to_dict(),
        "months": per_m.agg(step).round(2).to_dict(), "hours": per_h.agg(step).round(2).to_dict(),
        "flat_top_120_over_129": round(float(top(d["sdnn"])), 2)}
    c = R["consistency"]
    L.append(f"1c. STEP AT 120 (density 120-129 / density 110-119): per patient (>= 200 readings, n={c['patients']['count']:.0f}) "
             f"5th pct {c['patients']['5%']}, median {c['patients']['50%']}, 95th {c['patients']['95%']}, min {c['patients']['min']}")
    L.append(f"    per month: " + "  ".join(f"{k} {v}" for k, v in c["months"].items()))
    L.append(f"    per hour of day: min {min(c['hours'].values())}, max {max(c['hours'].values())}; "
             f"inside the block, count at 120 / count at 129 = {c['flat_top_120_over_129']}")
    L.append("    devices: the export has no device or firmware id, so this cannot be split by device")

    x = d[d["consec"]].copy()
    x["prev_bin"] = pd.cut(x["prev_v"], [0, 39, 59, 79, 99, 109, 114, 119, 129],
                           labels=["<40", "40-59", "60-79", "80-99", "100-109", "110-114", "115-119", "120-129"])
    pn = x.groupby("prev_bin", observed=True)["block"].agg(["mean", "size"])
    R["p_next_block"] = [[str(k), round(100 * float(r["mean"]), 1), int(r["size"])] for k, r in pn.iterrows()]
    L.append("1d. P(next reading in block | this reading), consecutive readings 10 min apart:")
    L.append("    " + "  ".join(f"{k}: {p} % (n={n:,})" for k, p, n in R["p_next_block"]))
    # the same curve inside one state, so activity cannot drive both ends
    R["p_next_block_by_state"] = {}
    for st in ("sleep", "rest", "walking"):
        y = x[(x["state"] == st) & (x["prev_state"] == st)]
        pn = y.groupby("prev_bin", observed=True)["block"].agg(["mean", "size"])
        R["p_next_block_by_state"][st] = [[str(k), round(100 * float(r["mean"]), 1), int(r["size"])] for k, r in pn.iterrows()]
        L.append(f"    {st:8s} -> {st:8s}: " + "  ".join(f"{k}: {p} %" for k, p, n in R["p_next_block_by_state"][st] if n >= 100))
    # within each state, against what independence would give
    for st in ("sleep", "rest", "walking"):
        y = x[(x["state"] == st) & (x["prev_state"] == st)]
        p_after_block = y.loc[y["prev_block"] == True, "block"].mean()
        p_after_other = y.loc[y["prev_block"] == False, "block"].mean()
        L.append(f"    {st:8s} (both readings in it): P(block | block before) {100 * p_after_block:.1f} %, "
                 f"P(block | not before) {100 * p_after_other:.1f} %")
        R.setdefault("persistence", {})[st] = [round(100 * p_after_block, 1), round(100 * p_after_other, 1)]
    ent = x[(x["block"]) & (x["prev_block"] == False)]
    non = d.loc[~d["block"], "sdnn"]
    R["entries"] = {"from_110_119_pct": round(100 * float(ent["prev_v"].between(110, 119).mean()), 1),
                    "all_nonblock_110_119_pct": round(100 * float(non.between(110, 119).mean()), 1),
                    "entry_from_median": float(ent["prev_v"].median()), "nonblock_median": float(non.median())}
    e = R["entries"]
    L.append(f"    entries into the block: {e['from_110_119_pct']} % come from 110-119 (that band is "
             f"{e['all_nonblock_110_119_pct']} % of non-block readings); median value before entry {e['entry_from_median']:.0f} "
             f"vs non-block median {e['nonblock_median']:.0f}")

    # ---- 2. one process or two ---------------------------------------------------
    rows = []
    for pid, g in d[d["state"].isin(["rest", "walking"])].groupby("p_id"):
        r, w = g.loc[g["state"] == "rest", "sdnn"].to_numpy(), g.loc[g["state"] == "walking", "sdnn"].to_numpy()
        if len(r) < 30 or len(w) < 30:
            continue
        pr, pw = (r >= 120).mean(), (w >= 120).mean()
        rn, wn = r[r < 120], w[w < 120]
        if pw <= pr or len(rn) < 10 or len(wn) < 10:
            rows.append([pid, pr, pw, np.nan, np.nan, np.median(wn) - np.median(rn), np.nan, np.nan])
            continue
        need = (pw - pr) / (1 - pr)                     # share of rest's ordinary readings to push over 120
        delta = 120 - np.quantile(rn, 1 - need) if need < 1 else np.inf
        shifted = rn + delta
        sn = shifted[shifted < 120]
        pred = np.median(sn) - np.median(rn) if len(sn) else np.nan
        rows.append([pid, pr, pw, delta, pred, np.median(wn) - np.median(rn), ks(wn, rn),
                     ks(wn, sn) if len(sn) >= 10 else np.nan])
    t2 = pd.DataFrame(rows, columns=["p_id", "p_block_rest", "p_block_walk", "delta_needed", "pred_shift_below120",
                                     "obs_shift_below120", "ks_walk_vs_rest", "ks_walk_vs_shifted"])
    ok = t2.dropna()
    favour = (ok["obs_shift_below120"] < 0.5 * ok["pred_shift_below120"]) & (ok["ks_walk_vs_rest"] < ok["ks_walk_vs_shifted"])
    R["two_regime"] = {"patients": int(len(t2)), "testable": int(len(ok)),
                       "block_rest_pct": round(100 * float(t2["p_block_rest"].median()), 1),
                       "block_walk_pct": round(100 * float(t2["p_block_walk"].median()), 1),
                       "delta_needed": round(float(ok["delta_needed"].median()), 1),
                       "pred_shift": round(float(ok["pred_shift_below120"].median()), 1),
                       "obs_shift": round(float(ok["obs_shift_below120"].median()), 1),
                       "ks_rest": round(float(ok["ks_walk_vs_rest"].median()), 3),
                       "ks_shifted": round(float(ok["ks_walk_vs_shifted"].median()), 3),
                       "favour_two_regime_pct": round(100 * float(favour.mean()), 1),
                       "per_patient": ok[["pred_shift_below120", "obs_shift_below120"]].round(1).values.tolist()}
    T = R["two_regime"]
    L += ["", f"2. ONE PROCESS OR TWO? {T['patients']} patients with >= 30 rest and >= 30 walking readings ({T['testable']} testable)",
          f"   block share: rest {T['block_rest_pct']} %, walking {T['block_walk_pct']} % (median patient)",
          f"   continuous shift needed to reach walking's block share: +{T['delta_needed']} (median); it predicts walking's "
          f"below-120 median moves +{T['pred_shift']}; observed +{T['obs_shift']}",
          f"   KS distance, walking below 120 vs rest below 120: {T['ks_rest']}; vs shifted rest: {T['ks_shifted']}",
          f"   decision rule met in {T['favour_two_regime_pct']} % of testable patients -> "
          f"{'TWO REGIMES favoured' if T['favour_two_regime_pct'] > 50 else 'continuous shift not rejected'}"]

    # ---- 3. the below-110 difference --------------------------------------------
    lo = d[d["sdnn"] <= 110]
    q = lo[lo["phase"] == QUIET].groupby("p_id")["sdnn"]
    qm, qn = q.median(), q.size()
    L += ["", "3a. BELOW 110, PER PATIENT: phase minus the same patient's quiet rest"]
    R["below110"] = {}
    sel = {"walking (any)": lo["state"] == "walking", "before walking": lo["phase"] == "before walking",
           "first 10 min": lo["phase"] == "first 10 min", "sustained (30+ min)": lo["phase"] == "sustained (30+ min)",
           "just after": lo["phase"] == "just after", "light (< 100 steps)": lo["state"] == "light"}
    for name, m in sel.items():
        g = lo[m].groupby("p_id")["sdnn"]
        okp = (g.size() >= MIN_PER) & (qn.reindex(g.size().index).fillna(0) >= MIN_PER)
        diff = (g.median() - qm.reindex(g.median().index))[okp].dropna()
        R["below110"][name] = describe(diff, rng)
        L.append(line(name, R["below110"][name]))

    L.append("3b. REST READINGS (<= 110) BY THE STATE 10 MINUTES EARLIER, minus rest after rest, per patient")
    rr = lo[(lo["state"] == "rest") & lo["consec"]]
    base = rr[rr["prev_state"] == "rest"].groupby("p_id")["sdnn"]
    R["prior"] = {}
    for st in ("sleep", "light", "walking", "mixed"):
        g = rr[rr["prev_state"] == st].groupby("p_id")["sdnn"]
        okp = (g.size() >= MIN_PER) & (base.size().reindex(g.size().index).fillna(0) >= MIN_PER)
        diff = (g.median() - base.median().reindex(g.median().index))[okp].dropna()
        R["prior"][st] = describe(diff, rng)
        L.append(line(f"after {st}", R["prior"][st]) if len(diff) else f"   after {st}: too few patients")

    L.append("3c. SAME PATIENT AND SAME CLOCK HOUR: phase minus quiet rest (cells >= 2 each, >= 3 cells per patient)")
    R["hour_matched"] = {}
    qq = lo[lo["phase"] == QUIET].groupby(["p_id", "hour"])["sdnn"].agg(["median", "size"])
    for name, m in sel.items():
        g = lo[m].groupby(["p_id", "hour"])["sdnn"].agg(["median", "size"])
        j = g.join(qq, lsuffix="_x", rsuffix="_q", how="inner")
        j = j[(j["size_x"] >= 2) & (j["size_q"] >= 2)]
        per = (j["median_x"] - j["median_q"]).groupby(level="p_id").agg(["median", "size"])
        R["hour_matched"][name] = describe(per.loc[per["size"] >= 3, "median"], rng)
        L.append(line(name, R["hour_matched"][name]))
    L.append("   quiet rest by hour, pooled median (<= 110): " + " ".join(
        f"{h}:{v:.0f}" for h, v in lo[lo["phase"] == QUIET].groupby("hour")["sdnn"].median().items()))

    text = "\n".join(L)
    (OUT / "block.txt").write_text(text + "\n")
    (OUT / "block.json").write_text(json.dumps(R, default=float))
    print(text)


if __name__ == "__main__":
    main()
