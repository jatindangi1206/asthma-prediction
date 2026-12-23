"""The walking effect on the watch's HRV, with everything available held fixed at once.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/hrv_walking_effect.py      (after hrv_measurement.py)

Question: is there a walking-vs-rest HRV difference in the same patient, at the same heart rate
and heart-rate trajectory, below the 120-129 block, and does it differ between the first
10 minutes of walking and sustained walking? Two independent estimators:

  REGRESSION  within patient: SDNN ~ onset + sustained + other walking + HR mean + HR SD +
              |slope| + range + largest minute change + changes >= 5 bpm + |2nd half - 1st|;
              rest = reference; 95 % interval from 2,000 resamples of patients.
  MATCHING    within patient, coarsened exact matching: cells of HR mean (5 bpm), HR SD (2 bpm),
              changes >= 5 bpm (0, 1, 2, 3+) and |slope| (< 0.5, 0.5-1.5, >= 1.5 bpm/min); a cell
              needs >= 2 walking and >= 2 rest readings; patient effect = median over cells of
              (median walking - median rest); patients with >= 3 cells; median over patients.

Cut-offs <= 100 / 110 / 120 and all readings. Truncating both states at the same value pulls
the higher one (walking) down more, so a difference that survives is if anything understated.
Onset = first 10 minutes (chunks are 10 min; finer is not resolvable). Mechanism test: in
each phase, the patient's HR and HRV minus their rest, side by side.
Writes <data>/reports/hrv_check/{walking_effect.txt, walking_effect.json}.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from hrv_measurement import OUT, MIN_HR, MIN_PER, BOOT, describe, line, states, exacerbators
from wearable.config import LABELS_CSV

TRAJ = ["hr_mean", "hr_sd", "abs_slope", "hr_range", "hr_maxjump", "hr_jumps", "abs_half"]
CUTS = {"all readings": 130, "<= 120": 120, "<= 110": 110, "<= 100": 100}
PH = {"first 10 min": "onset", "sustained (30+ min)": "sustained"}


def load():
    d = states(pd.read_parquet(OUT / "windows.parquet"))
    d = d[(d["hr_n"] >= MIN_HR)].copy()
    d["abs_slope"], d["abs_half"] = d["hr_slope"].abs(), d["hr_half"].abs()
    d["walk_kind"] = np.where(d["state"] != "walking", "", d["phase"].map(PH).fillna("other walking"))
    return d.dropna(subset=TRAJ)


def regression(x, rng, terms, y="sdnn"):
    """Within-patient OLS; patient-bootstrap by summing per-patient X'X and X'y."""
    cols = terms + TRAJ
    Z = x[cols + [y]].astype(float)
    Z = Z - Z.groupby(x["p_id"]).transform("mean")
    A = Z[cols].to_numpy()
    y = Z[y].to_numpy()
    pids = x["p_id"].to_numpy()
    order = np.unique(pids, return_inverse=True)[1]
    k = len(cols)
    XX = np.zeros((order.max() + 1, k, k))
    Xy = np.zeros((order.max() + 1, k))
    np.add.at(XX, order, A[:, :, None] * A[:, None, :])
    np.add.at(Xy, order, A * y[:, None])
    beta = np.linalg.solve(XX.sum(0), Xy.sum(0))
    bs = []
    for _ in range(BOOT):
        i = rng.integers(0, len(XX), len(XX))
        bs.append(np.linalg.solve(XX[i].sum(0), Xy[i].sum(0)))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    return {c: [round(float(b), 1), round(float(l), 1), round(float(h), 1)]
            for c, b, l, h in zip(cols, beta, lo, hi) if c in terms}


def cells(x):
    return pd.DataFrame({"p_id": x["p_id"], "a": (x["hr_mean"] // 5).astype(int), "b": (x["hr_sd"] // 2).clip(upper=10).astype(int),
                         "c": x["hr_jumps"].clip(upper=3).astype(int),
                         "s": np.digitize(x["abs_slope"], [0.5, 1.5])}, index=x.index)


def matched(x, walk_mask):
    """pid -> median over matched cells of (median walking - median rest)."""
    w, r = x[walk_mask], x[x["state"] == "rest"]
    key = ["p_id", "a", "b", "c", "s"]
    gw = pd.concat([cells(w), w["sdnn"]], axis=1).groupby(key)["sdnn"].agg(["median", "size"])
    gr = pd.concat([cells(r), r["sdnn"]], axis=1).groupby(key)["sdnn"].agg(["median", "size"])
    j = gw.join(gr, lsuffix="_w", rsuffix="_r", how="inner")
    j = j[(j["size_w"] >= 2) & (j["size_r"] >= 2)]
    j["diff"] = j["median_w"] - j["median_r"]
    per = j.groupby(level="p_id")["diff"].agg(["median", "size"])
    return per.loc[per["size"] >= 3, "median"]


def main():
    rng = np.random.default_rng(0)
    d = load()
    awake = d[d["state"].isin(["rest", "walking"])]
    R, L = {"cuts": {}}, ["THE WALKING EFFECT, everything available held fixed (rest = reference, same patient)", ""]
    for name, cut in CUTS.items():
        x = awake[awake["sdnn"] <= cut].copy()
        for k in ("onset", "sustained", "other walking"):
            x[k] = (x["walk_kind"] == k).astype(float)
        x["walking"] = (x["state"] == "walking").astype(float)
        reg_any = regression(x, rng, ["walking"])["walking"]
        reg_ph = regression(x, rng, ["onset", "sustained", "other walking"])
        m_any = describe(matched(x, x["state"] == "walking"), rng)
        m_on = describe(matched(x, x["walk_kind"] == "onset"), rng)
        m_su = describe(matched(x, x["walk_kind"] == "sustained"), rng)
        R["cuts"][name] = {"readings": int(len(x)), "regression": {"walking": reg_any, **reg_ph},
                           "matched": {"walking": m_any, "onset": m_on, "sustained": m_su}}
        L.append(f"[{name}]  {len(x):,} awake readings")
        L.append(f"   regression  walking {reg_any[0]:+.1f} ({reg_any[1]:+.1f} to {reg_any[2]:+.1f})   "
                 f"onset {reg_ph['onset'][0]:+.1f} ({reg_ph['onset'][1]:+.1f} to {reg_ph['onset'][2]:+.1f})   "
                 f"sustained {reg_ph['sustained'][0]:+.1f} ({reg_ph['sustained'][1]:+.1f} to {reg_ph['sustained'][2]:+.1f})")
        for nm, s in (("matched, any walking", m_any), ("matched, first 10 min", m_on), ("matched, sustained", m_su)):
            L.append(line(nm, s))

    # does walking move readings INTO the block, at the same heart rate? (linear probability, x 100 = points)
    x = awake.copy()
    x["in_block"] = (x["sdnn"] >= 120).astype(float) * 100
    for k in ("onset", "sustained", "other walking"):
        x[k] = (x["walk_kind"] == k).astype(float)
    x["walking"] = (x["state"] == "walking").astype(float)
    base = x.loc[x["state"] == "rest", "in_block"].mean()
    R["block"] = {"rest_pct": round(float(base), 1), **regression(x, rng, ["walking"], "in_block"),
                  **regression(x, rng, ["onset", "sustained", "other walking"], "in_block")}
    b = R["block"]
    L += ["", f"BLOCK: share of readings in 120-129 at rest {base:.1f} %; walking adds {b['walking'][0]:+.1f} points "
              f"({b['walking'][1]:+.1f} to {b['walking'][2]:+.1f}) at the same HR and trajectory "
              f"(onset {b['onset'][0]:+.1f}, sustained {b['sustained'][0]:+.1f})"]

    # the headline: <= 110, matched, any walking -- consistency across patient groups
    x = awake[awake["sdnn"] <= 110]
    per = matched(x, x["state"] == "walking")
    lab = pd.read_csv(LABELS_CSV, dtype={"p_id": str})
    ex = exacerbators(lab)
    groups = {"adults": per.index.str.startswith("a"), "children": per.index.str.startswith("p"),
              "exacerbator": per.index.map(lambda p: ex.get(p, 0) == 1).to_numpy(bool),
              "never exacerbated": per.index.map(lambda p: ex.get(p, 0) == 0).to_numpy(bool)}
    hrlev = awake.groupby("p_id")["hr_mean"].median()
    lowhr = per.index.map(lambda p: hrlev.get(p, np.nan) < hrlev.median()).to_numpy(bool)
    groups.update({"resting HR below median": lowhr, "resting HR above median": ~lowhr})
    R["groups"] = {k: describe(per[m], rng) for k, m in groups.items()}
    R["headline_per_patient"] = sorted(round(float(v), 1) for v in per)
    L += ["", "CONSISTENCY of the headline (matched, any walking, readings <= 110)"]
    L += [line(k, s) for k, s in R["groups"].items()]

    # dose: does it grow with step count? (walking readings <= 110, HR features regressed out within patient)
    w = d[(d["state"] == "walking") & (d["sdnn"] <= 110)].copy()
    Z = w[TRAJ + ["sdnn"]] - w[TRAJ + ["sdnn"]].groupby(w["p_id"]).transform("mean")
    b, *_ = np.linalg.lstsq(Z[TRAJ].to_numpy(), Z["sdnn"].to_numpy(), rcond=None)
    w["resid"] = Z["sdnn"].to_numpy() - Z[TRAJ].to_numpy() @ b
    rho = w.groupby("p_id").filter(lambda g: len(g) >= 50).groupby("p_id").apply(
        lambda g: g[["resid", "steps"]].rank().corr().iloc[0, 1]).dropna()
    R["dose"] = {"patients": int(len(rho)), "median_spearman": round(float(rho.median()), 3),
                 "iqr": np.percentile(rho, [25, 75]).round(3).tolist()}
    L += ["", f"DOSE: within walking (<= 110, HR features removed), HRV vs steps in the chunk: Spearman median "
              f"{rho.median():+.3f} (IQR {R['dose']['iqr'][0]:+.3f} to {R['dose']['iqr'][1]:+.3f}), {len(rho)} patients"]

    # kinetics: HR and HRV, each phase minus the patient's strict rest
    L += ["", "MECHANISM TEST: each phase minus the same patient's rest (no steps 30 min either side)"]
    allr = states(pd.read_parquet(OUT / "windows.parquet"))
    allr = allr[allr["hr_n"] >= MIN_HR]
    rest = allr[allr["phase"] == "rest, no steps 30 min either side"].groupby("p_id")
    R["kinetics"] = {}
    for ph in ("before walking", "first 10 min", "sustained (30+ min)", "just after"):
        g = allr[allr["phase"] == ph].groupby("p_id")
        ok = (g.size() >= MIN_PER) & (rest.size().reindex(g.size().index).fillna(0) >= MIN_PER)
        row = {}
        for col, keep in (("hr_mean", None), ("sdnn", None), ("sdnn_le110", 110)):
            src, rsrc = (allr, rest) if keep is None else (allr[allr["sdnn"] <= keep], allr[(allr["phase"] == "rest, no steps 30 min either side") & (allr["sdnn"] <= keep)].groupby("p_id"))
            c = "sdnn" if col.startswith("sdnn") else col
            gg = src[src["phase"] == ph].groupby("p_id")[c].median()
            diff = (gg - rsrc[c].median().reindex(gg.index))[ok.reindex(gg.index).fillna(False)].dropna()
            row[col] = describe(diff, rng)
        R["kinetics"][ph] = row
        L.append(f"   {ph:22s} HR {row['hr_mean']['median']:+5.1f} bpm ({row['hr_mean']['ci'][0]:+.1f} to {row['hr_mean']['ci'][1]:+.1f})"
                 f"   HRV {row['sdnn']['median']:+5.1f} ({row['sdnn']['ci'][0]:+.1f} to {row['sdnn']['ci'][1]:+.1f})"
                 f"   HRV <= 110 {row['sdnn_le110']['median']:+5.1f} ({row['sdnn_le110']['ci'][0]:+.1f} to {row['sdnn_le110']['ci'][1]:+.1f})"
                 f"   {row['hr_mean']['patients']} patients")
    text = "\n".join(L)
    (OUT / "walking_effect.txt").write_text(text + "\n")
    (OUT / "walking_effect.json").write_text(json.dumps(R))
    print(text)


if __name__ == "__main__":
    main()
