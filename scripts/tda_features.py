"""The TDA page's feature numbers: coverage and each of the 44 numbers per setting and channel
(medians, single-number AUROC, level and change), plus one worked example day pair. No ids, no
dates. Reads the cached encode artifacts; rerun after re-encoding, then scripts/build_tda_report.py.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/tda_features.py
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from wearable import experiment as x
from wearable.steps import encode, join
from wearable.encoders import tda
from wearable.config import LABELS_CSV, PROFILE_BINS, REPORTS_DIR

OUT = REPORTS_DIR / "tda" / "features.json"
STAT = ["bars", "total length", "longest bar", "mean length", "spread", "entropy"] + [f"alive at {r:.2g}" for r in tda.RADII]
NAMES = [f"H{h} {s}" for h in (0, 1) for s in STAT]
lab = pd.read_csv(LABELS_CSV, parse_dates=["date"]); lab["p_id"] = lab["p_id"].astype(str)
SET = [("embed@tda", "10-min · 3-D"), ("embed@tda-2d", "10-min · 2-D"), ("embed@tda-1m", "1-min · 3-D"), ("embed@tda-2d-1m", "1-min · 2-D")]

def auc(df, task, c):
    m = (df["sample"] == 1) if task == "detection" else (df["onset_valid"] == 1)
    y = df.loc[m, "label" if task == "detection" else "onset_label"]; v = df.loc[m, c]; ok = v.notna()
    if y[ok].sum() < 30:
        return None
    return round(float(roc_auc_score(y[ok], v[ok])), 3)

out = {"names": NAMES, "radii": [round(float(r), 3) for r in tda.RADII], "settings": []}
for v, label in SET:
    p = x.INPUTS[v].get("encode_params") or {}
    arts = {s: encode.run("tda", signal=s, days=7, profile=PROFILE_BINS, **p) for s in ("hrv", "hr")}
    feat = join._features(list(arts.values()), channels=[], days=1, blocks="none", baseline=7)
    df = lab.merge(feat, on=["p_id", "date"], how="left")
    S = {"name": v, "label": label, "ch": {}}
    for ch, a in arts.items():
        col = lambda i, rel=False: f"en_{a.method}_e{i:04d}" + ("_rel" if rel else "")
        s, e = df["sample"] == 1, (df["sample"] == 1) & (df["label"] == 1)
        o = (df["onset_valid"] == 1) & (df["onset_label"] == 1)
        has = df[col(0)].notna()
        c = {"days": int(s.sum()), "with": int((has & s).sum()), "exac": int(e.sum()), "exac_with": int((has & e).sum()),
             "onset": int(o.sum()), "onset_with": int((has & o).sum()), "rows": []}
        for i in range(44):
            lv = df.loc[s & has, [col(i), "label"]]
            c["rows"].append({
                "med0": round(float(lv.loc[lv.label == 0, col(i)].median()), 3),
                "med1": round(float(lv.loc[lv.label == 1, col(i)].median()), 3),
                "det": auc(df, "detection", col(i)), "ons": auc(df, "onset", col(i)),
                "det_c": auc(df, "detection", col(i, True)), "ons_c": auc(df, "onset", col(i, True))})
        S["ch"][ch] = c
        best = max((r[k], NAMES[i], k) for i, r in enumerate(c["rows"]) for k in ("det", "ons", "det_c", "ons_c")
                   if r[k] is not None and abs(r[k] - .5) == max(abs(q[k] - .5) for q in c["rows"] if q[k] is not None))
        print(f"{label:13s} {ch:3s} shape {c['with']/c['days']:.1%} exac {c['exac_with']}/{c['exac']}  "
              f"max|AUROC-.5| per kind:", {k: max((r[k] for r in c["rows"] if r[k] is not None), key=lambda q: abs(q - .5)) for k in ("det", "ons", "det_c", "ons_c")})
    out["settings"].append(S)
    if v == "embed@tda":                        # the worked example: 10-min, 3-D heart rate
        ex = df[(df["sample"] == 1) & df[f"en_{arts['hr'].method}_e0000"].notna()]
        hcol = f"en_{arts['hr'].method}_e0000"
        pid = ex[ex.label == 1].groupby("p_id").size().idxmax()   # most exacerbation days with a shape
        pf = df[df.p_id == pid].sort_values("date").reset_index(drop=True)
        d_exac = pf.loc[(pf.label == 1) & pf[hcol].notna(), "date"].iloc[0]
        d_norm = pf.loc[(pf.date <= d_exac - pd.Timedelta(days=7)) & pf[hcol].notna() & (pf.label == 0), "date"].iloc[-1]
        idx, series = encode._windows("hr", 1, 144, stat=tda.DEFAULTS["slot_stat"])
        def day(d):
            xs = series[((idx.p_id == pid) & (idx.date == d)).to_numpy()][0]
            h0, h1 = tda.diagrams(tda.cloud(xs, tda.DEFAULTS["points"], tda.min_points(tda.DEFAULTS, len(xs))))
            fin = lambda h: [[round(float(a), 3), round(float(b), 3)] for a, b in h if np.isfinite(b) and b > a]
            return {"x": [None if not np.isfinite(q) else round(float(q), 1) for q in xs], "h0": fin(h0), "h1": fin(h1)}
        out["example"] = {"gap_days": int((d_exac - d_norm).days), "normal": day(d_norm), "exac": day(d_exac)}
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(OUT, "w"))
