"""Precision against recall for every recorded model, path and window — the report's PR chart.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/pr_curves.py

Reads each validation fold's per-day predictions (runs/model/<model>/<key>/predictions.csv,
found through `model_key` in runs_<task>.csv) and writes reports/experiments/pr_curves.json.
Each fold gives its own curve; precision is read at fixed recall levels (the best precision
at that recall or more, the usual interpolation) and averaged over the 5 folds, so a model
whose fold scores sit on different scales is not mixed into one ranking. Every internal
patient is validated in exactly one fold, so the 5 folds together cover them all.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import REPORTS_DIR, RUNS_DIR  # noqa: E402

GRID = np.round(np.linspace(0, 1, 41), 3)               # recall 0, 0.025 … 1
CELL = ["input", "profile", "wear", "daily", "blocks", "static", "days", "model"]
OUT = REPORTS_DIR / "experiments" / "pr_curves.json"


def fold(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Precision and threshold at each GRID recall, and average precision, for one fold."""
    prec, rec, thr = precision_recall_curve(y, p)
    thr = np.append(thr, 1.0)                           # the (recall 0, precision 1) end
    P, Tq = np.empty(len(GRID)), np.empty(len(GRID))
    for i, r in enumerate(GRID):
        ok = rec >= r - 1e-12
        j = np.flatnonzero(ok)[np.argmax(prec[ok])]
        P[i], Tq[i] = prec[j], thr[j]
    return P, Tq, average_precision_score(y, p)


def curve(job: tuple) -> dict | None:
    (task, *cell), keys = job
    P, Tq, ap, prev = [], [], [], []
    for model, key in keys:
        f = RUNS_DIR / "model" / model / key / "predictions"       # .csv, or .parquet (path 10)
        if f.with_suffix(".csv").exists():
            d = pd.read_csv(f.with_suffix(".csv"), usecols=["y", "y_prob"])
        elif f.with_suffix(".parquet").exists():
            d = pd.read_parquet(f.with_suffix(".parquet"), columns=["y", "y_prob"])
        else:
            continue
        d = d.dropna()
        if d.y.nunique() < 2:
            continue
        a, b, c = fold(d.y.to_numpy(), d.y_prob.to_numpy())
        P.append(a), Tq.append(b), ap.append(c), prev.append(d.y.mean())
    if not P:
        return None
    P, Tq = np.array(P), np.array(Tq)
    return {"task": task, **dict(zip(CELL, cell)), "folds": len(P),
            "ap": round(float(np.mean(ap)), 3), "apsd": round(float(np.std(ap)), 3),
            "prev": round(float(np.mean(prev)), 4),
            "p": P.mean(0).round(3).tolist(), "psd": P.std(0).round(3).tolist(),
            "t": Tq.mean(0).round(3).tolist()}


def jobs():
    for task in ("detection", "onset"):
        f = REPORTS_DIR / "experiments" / f"runs_{task}.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        r = r[(r.group == "all") & (r.model != "always_no")].copy()
        r["wear"] = r.get("wear", pd.Series(index=r.index, dtype=object)).astype(str)
        for k in ("daily", "blocks", "static"):        # the input experiments' switches
            r[k] = r.get(k, pd.Series(index=r.index, dtype=object)).fillna("").astype(str)
        for cell, g in r.groupby(CELL):
            yield (task, *cell), list(zip(g.model, g.model_key))


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        out = [c for c in ex.map(curve, jobs(), chunksize=8) if c]
    for c in out:                                        # json wants plain types
        c["profile"], c["days"] = int(c["profile"]), int(c["days"])
    OUT.write_text(json.dumps({"recall": GRID.tolist(), "curves": out}))
    print(f"{OUT}: {len(out)} curves, {OUT.stat().st_size / 1e6:.1f} MB")

    # self-check: a perfect ranker is precision 1 at every recall; a random one ~ prevalence
    y = np.r_[np.zeros(990), np.ones(10)]
    assert np.allclose(fold(y, y)[0], 1)
    assert abs(fold(y, np.full(1000, .5))[0][-1] - .01) < 1e-9
