"""One patient followed through the Betti study: raw export -> processed minutes -> one day ->
point cloud -> persistence diagram -> Betti vector -> model input row -> prediction -> result.

    WEARABLE_DATA=data/aiims PYTHONNOUSERSITE=1 .venv/bin/python scripts/tda_trace.py [pid]

Writes <data>/reports/tda/trace.json for the TDA page (no ids or dates: days are numbered from
the patient's first day). Run: Betti 1-min HR, 3-D, RNN, 7-day window, detection, validation
folds (the best Betti row). Read from the saved artifacts; the cloud, diagram and Betti vector
are recomputed with the encoder's own functions and asserted equal to the saved input files.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from wearable import config, sources
from wearable.config import AIIMS_EXPORT_DIR, PROCESSED_DIR, REPORTS_DIR, RUNS_DIR
from wearable.encoders import betti, tda
from wearable.windowing import day_profile, lag_window, ordered_series

PID = sys.argv[1] if len(sys.argv) > 1 else "p011"   # own AUROC 0.52 = the median exacerbator; shape on 8 of 10 exacerbation days
JOIN = RUNS_DIR / "join" / "encode:betti+encode:betti@hr"
# the betti-1m HR encode run at the current settings: alpha, 3-D, 1-min heart rate, no thinning
WANT = {"slot_min": {"hr": 1}, "complex": "alpha", "dim": 3, "points": None, "min_minutes": 240}
HR1M = {m["key"] for m in (json.loads(f.read_text()) for f in (RUNS_DIR / "encode" / "betti@hr").glob("*/manifest.json"))
        if all({**betti.DEFAULTS, **m["params"]}.get(k) == v for k, v in WANT.items())}
assert len(HR1M) == 1, HR1M


def folds():
    """The 5 (seed, join manifest, predictions) of Betti 1-min, RNN, 7 days, detection."""
    joins = {}
    for f in JOIN.glob("*/manifest.json"):
        m = json.loads(f.read_text()); p = m["params"]
        if p["days"] == 7 and p["target"] == "detection" and m["inputs"][1]["key"] in HR1M:
            joins[m["key"]] = (f.parent, m)
    out = {}
    for f in (RUNS_DIR / "model" / "rnn").glob("*/manifest.json"):
        m = json.loads(f.read_text())
        if m["inputs"][0]["key"] in joins:
            jd, jm = joins[m["inputs"][0]["key"]]
            out[jm["params"]["seed"]] = (jd, jm, pd.read_csv(f.parent / "predictions.csv", dtype={"p_id": str}, parse_dates=["date"]))
    return dict(sorted(out.items()))


def tod(row, col):   # keep the time of day only
    row = {k: (None if pd.isna(v) else v) for k, v in dict(row).items()}   # NaN is not JSON
    row[col] = str(row[col])[11:19]; row.pop("p_id", None); return row


F = folds()
seed = next(s for s, (_, _, p) in F.items() if (p.p_id == PID).any())
jd, jm, pr = F[seed]
mine = pr[pr.p_id == PID].sort_values("date").reset_index(drop=True)
d0 = mine.date.min()
dayno = lambda d: int((d - d0).days)

# 0 raw export, 1 processed minutes
folder = sources._export_folders()[PID]
raw = pd.read_csv(AIIMS_EXPORT_DIR / folder / "heartrate" / f"{folder}_heartrate.csv", dtype=str)
proc = pd.read_csv(PROCESSED_DIR / f"{PID}__hr_processed.csv")

# 2 one exacerbation day, through the encoder's own window rule (1-min slots)
t = proc.assign(p_id=PID, createdTime=pd.to_datetime(proc.createdTime))
t["date"] = t.createdTime.dt.normalize()
w = lag_window(day_profile(t, "raw_hr", 1440).reset_index(), 1)
series, idx = ordered_series(w), w[["p_id", "date"]].reset_index(drop=True)
inp = pd.read_csv(REPORTS_DIR / "tda" / "inputs" / "betti-1m__hr.csv.gz", dtype={"p_id": str}, parse_dates=["date"])
inp = inp[inp.p_id == PID]
row_of = lambda d: series[int(np.flatnonzero(idx.date == d)[0])]
cand = mine[(mine.y == 1) & mine.date.isin(inp.loc[inp.iloc[:, 6].notna(), "date"])].date
day = max(cand, key=lambda d: np.isfinite(row_of(d)).sum())   # the best-recorded exacerbation day
x = row_of(day)

# 3-5 cloud -> diagram -> Betti, recomputed and checked against the saved input file
p = {**tda.DEFAULTS, **tda.SETTINGS["1m"]}
emb = np.lib.stride_tricks.sliding_window_view(x, p["dim"]); emb = emb[np.isfinite(emb).all(1)]
pts = tda.cloud(x, p["points"], tda.min_points(p, len(x)), p["dim"])
h0, h1 = tda.diagrams(pts)
vec = np.concatenate([betti.betti(h0), betti.betti(h1)])
saved = inp.loc[inp.date == day].iloc[0, 6:].to_numpy(float)
assert np.allclose(vec, saved), "Betti vector differs from the saved input file"

# 6 the model's input row: 2 signals x 7 days x 2 * len(betti.RADII)
test = pd.read_csv(jd / "test.csv", dtype={"p_id": str}, parse_dates=["date"])
row = test[(test.p_id == PID) & (test.date == day)].iloc[0]
cols = [c for c in test.columns if c.startswith("en_")]
mat = [[None if pd.isna(row[f"en_{s}_e{e:04d}_d{k}"]) else float(row[f"en_{s}_e{e:04d}_d{k}"]) for e in range(2 * len(betti.RADII))]
       for s in ("betti", "betti@hr") for k in range(7)]
assert np.allclose(mat[7], saved), "join's HR d0 block differs from the Betti vector"

# 7-9 predictions and results
pat = lambda q: roc_auc_score(q.y, q.y_prob) if q.y.nunique() > 1 else None
strip = [{"auc": round(a, 3), "me": s == seed and pid == PID, "pos": int(q.y.sum())}
         for s, (_, _, pp) in F.items() for pid, q in pp.groupby("p_id") if (a := pat(q)) is not None]
fold = {s: round(roc_auc_score(pp.y, pp.y_prob), 3) for s, (_, _, pp) in F.items()}
st = jm["stats"]
prob = float(mine.loc[mine.date == day, "y_prob"].iloc[0])
out = {
    "group": mine.group.iloc[0], "seed": seed, "day": dayno(day),
    "raw": {"path": f"aiims-exports/<patient>/heartrate/<patient>_heartrate.csv", "cols": [c for c in raw.columns if c != "p_id"],
            "n": len(raw), "first": tod(raw.iloc[0], "logDateTime")},
    "proc": {"path": f"{PROCESSED_DIR}/<patient>__hr_processed.csv", "cols": list(proc.columns), "n": len(proc),
             "first": tod(proc.iloc[0], "createdTime"), "n_days": int(t.date.nunique())},
    "series": [None if np.isnan(v) else round(float(v), 1) for v in x], "n_read": int(np.isfinite(x).sum()),
    "cloud": {"n": len(emb), "pts": np.round(pts, 1).tolist()},
    "diag": {"h0": np.round(h0[np.isfinite(h0[:, 1])], 3).tolist(), "h1": np.round(h1, 3).tolist()},
    "betti": vec.tolist(), "radii": [round(r, 3) for r in betti.RADII],
    "input": {"n_cols": len(cols), "first": cols[0], "last": cols[-1], "mat": mat, "y": int(row.y)},
    "model": {"name": "rnn", "n_train": st["n_train"], "n_train_patients": st["n_train_patients"],
              "train_positives": st["train_positives"], "n_test": st["n_test"], "n_test_patients": st["n_test_patients"]},
    "prob": round(prob, 3), "rank": int((mine.y_prob > prob).sum()) + 1, "n_mine": len(mine),
    "timeline": [[dayno(d), int(y), round(float(q), 3)] for d, y, q in zip(mine.date, mine.y, mine.y_prob)],
    "auc_me": round(pat(mine), 3), "fold": fold, "mean": round(float(np.mean(list(fold.values()))), 3), "strip": strip,
}
(REPORTS_DIR / "tda" / "trace.json").write_text(json.dumps(out, separators=(",", ":")))
print(f"{PID}: fold seed {seed}, day {out['day']}, p={prob:.3f} (rank {out['rank']} of {len(mine)}), "
      f"patient AUROC {out['auc_me']}, fold {fold[seed]}, mean {out['mean']}; checks passed")
