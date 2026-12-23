"""Build the TDA page (<data>/reports/tda_foundation_models.html) from the current numbers.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/build_tda_report.py

Template: `scripts/tda_page.html` (edit that, not the output); numbers go in at the
`/*__DATA__*/null` placeholder, as `build_report.py` does. Two sources:
  <data>/reports/tda/features.json        `scripts/tda_features.py` (coverage, the 44 numbers)
  <data>/reports/experiments/summary_*.csv  the runs of `scripts/run_tda.sh`, beside path 1
  <data>/reports/tda/diagrams.json          `scripts/tda_diagrams.py summary` (example and averaged diagrams)
The output holds one patient's day curve with no id or date: it stays under data/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import REPORTS_DIR  # noqa: E402

PAGE = Path(__file__).with_name("tda_page.html")
OUT = REPORTS_DIR / "tda_foundation_models.html"
from wearable.config import RUNS_DIR
EXP = REPORTS_DIR / "experiments"
SETTING = {"embed@tda": "10-min · 3-D", "embed@tda-2d": "10-min · 2-D",
           "embed@tda-1m": "1-min · 3-D", "embed@tda-2d-1m": "1-min · 2-D",
           "embed@betti": "Betti · 10-min · 3-D", "embed@betti-2d": "Betti · 10-min · 2-D",
           "embed@betti-1m": "Betti · 1-min · 3-D", "embed@betti-2d-1m": "Betti · 1-min · 2-D"}
SETTING |= {f"{k}-rips": f"{v} · Rips" for k, v in SETTING.items()}     # 22 Dec: Vietoris-Rips beside alpha
P1 = "day numbers (path 1)"
KEEP = {"auroc_mean": "auc", "auroc_sd": "sd", "within_auroc_mean": "win", "within_auroc_sd": "wsd"}


def _s(d: pd.DataFrame, c: str) -> pd.Series:
    return d[c].astype(str).replace({"nan": "", "None": ""}) if c in d else pd.Series("", index=d.index)


def results() -> tuple[dict, list[str]]:
    """TDA cells (A: blocks none, B: blocks rel) and path 1, validation folds, per task."""
    out, order = {}, list(SETTING.values())
    for t in ("detection", "onset"):
        f = EXP / f"summary_{t}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, low_memory=False)
        d = d[_s(d, "eval_set") == "val"]
        if t == "onset":
            d = d[d["horizon"] == 3]
        tda = d[d["input"].isin(SETTING) & (_s(d, "static") == "none")]
        p1 = d[(d["input"] == "raw") & (d["profile"] == 0) & (d["baseline"] == 28)
               & (_s(d, "daily") == "") & (_s(d, "blocks") == "") & (_s(d, "static") == "")
               & (_s(d, "shape") != "True") & (_s(d, "wear") != "False")]
        rows = []
        for _, r in pd.concat([tda, p1]).iterrows():
            if r["input"] == "raw":
                name = P1
            elif str(r.get("blocks")) == "rel":
                name = f"B · N={int(r['baseline'])} · {SETTING[r['input']]}"
            else:
                name = SETTING[r["input"]]
            if name not in order and name != P1:
                order.append(name)
            rows.append({"set": name, "model": r["model"], "days": int(r["days"]), "group": r["group"],
                         "seeds": int(r["seeds"]),
                         **{k: (None if pd.isna(r[c]) else round(float(r[c]), 3)) for c, k in KEEP.items() if c in d}})
        out[t] = rows
    return out, order


data = json.loads((REPORTS_DIR / "tda" / "features.json").read_text())
data["results"], data["set_order"] = results()
dg = REPORTS_DIR / "tda" / "diagrams.json"          # scripts/tda_diagrams.py summary
data["diag"] = json.loads(dg.read_text()) if dg.exists() else {}
# the page fetches one file per complex x setting x signal (an artifact holds at most 511 files):
# <data>/reports/tda/diag/<method>/<setting>__<signal>.json = [patient 0, patient 1, ...]
for m, sets in data["diag"].items():
    for k, v in sets.items():
        d = REPORTS_DIR / "tda" / "diag" / m / k.replace("|", "__")
        (d.parent / f"{d.name}.json").write_text("[" + ",".join((d / f"{i}.json").read_text() for i in range(len(v["pats"]))) + "]")
tr = REPORTS_DIR / "tda" / "trace.json"              # scripts/tda_trace.py: one patient, start to finish
data["trace"] = json.loads(tr.read_text()) if tr.exists() else None
pp = REPORTS_DIR / "tda" / "perpoint.json"            # scripts/tda_diagrams.py perpoint
data["perpoint"] = json.loads(pp.read_text()) if pp.exists() else None
data["inputs"] = {}                                  # scripts/tda_diagrams.py inputs: columns + first row
for f in sorted((REPORTS_DIR / "tda" / "inputs").glob("*.csv.gz")):
    t = pd.read_csv(f, dtype={"p_id": str})
    row = json.loads(t.iloc[:1].to_json(orient="values"))[0]
    row[:2] = ["(patient id)", "(date)"]             # no ids or dates leave
    data["inputs"][f.name] = {"cols": list(t.columns), "row": row, "n": len(t), "n_vec": int(t.iloc[:, 6].notna().sum())}
def pm2() -> dict | None:
    """The next run (scripts/run_tda.sh pm2): the 1-day input file (all columns, 6 example rows,
    3 exacerbation and 3 not, ids and dates hidden) and the window ablation, validation folds."""
    name = "encode:betti_norm+encode:betti_norm@hr"
    for f in (RUNS_DIR / "join" / name).glob("*/manifest.json"):
        m = json.loads(f.read_text()); p = m["params"]
        if m.get("status", "complete") == "complete" and p["days"] == 1 and p["target"] == "detection_pm2" and p.get("seed") == 0 and p.get("static") == "lft":
            break
    else:
        return None
    t = pd.read_csv(f.parent / "train.csv", dtype={"p_id": str})
    fc = m["feature_cols"]
    ok = t[t[fc[64]].notna() & t[fc[0]].notna() & t["st_fev1_pct"].notna()]
    ex = pd.concat([ok[ok.y == 1].drop_duplicates("p_id").head(3), ok[ok.y == 0].drop_duplicates("p_id").head(3)])
    rows = [[int(r.y), *[None if pd.isna(r[c]) else round(float(r[c]), 3) for c in fc]] for _, r in ex.iterrows()]
    res = []
    sf = EXP / "summary_detection_pm2.csv"
    if sf.exists():
        d = pd.read_csv(sf, low_memory=False)
        d = d[(d["input"] == "embed@betti_norm-1m") & (_s(d, "eval_set") == "val") & (_s(d, "static") == "lft") & (d["group"] == "all")]
        res = [{"model": r["model"], "days": int(r["days"]), "seeds": int(r["seeds"]),
                **{k: (None if pd.isna(r[c]) else round(float(r[c]), 3)) for c, k in KEEP.items() if c in d}} for _, r in d.iterrows()]
    return {"cols": fc, "rows": rows, "n_train": m["stats"]["n_train"], "n_test": m["stats"]["n_test"],
            "pos": m["stats"]["train_positives"] + m["stats"]["test_positives"], "res": res}


data["pm2"] = pm2()

JD = ["jepa_day", "day_level", "day_raw48", "jepa_day_untrained"]


def jd() -> dict | None:
    """The time-JEPA run (scripts/run_tda.sh jd, 5-min MEDIAN slots): 6 example rows of the 1-day
    HR file, two real 15-day windows for the explainer (one y = 1, one y = 0; values only), and
    per arm x days the within-patient AUROC pooled over the 5 validation folds (every internal
    patient once), as the MEAN over patients (AUROC is averaged with the mean, as the within_auroc
    metric does), with a patient-bootstrap interval on the mean per-patient difference J - C1."""
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from wearable import store
    joins, wide = {}, None
    for f in (RUNS_DIR / "join" / "raw_only").glob("*/manifest.json"):
        m = json.loads(f.read_text()); p = m["params"]
        if (m.get("status") == "complete" and p["target"] == "detection_pm2" and p["profile"] == 288
                and p.get("slot_stat") == "median" and p.get("evaluate_on") == "val"):
            if p["days"] == 1:
                joins[p["seed"]] = store.load("join", "raw_only", f.parent.name)
            elif p["days"] == 15 and p["seed"] == 0:
                wide = store.load("join", "raw_only", f.parent.name)
    if 0 not in joins:
        return None
    t = joins[0].read_table("train")
    fc = [c for c in t.columns if "_p" in c]
    ok = t[t[fc].notna().sum(1) >= 200]
    ex = pd.concat([ok[ok.y == 1].drop_duplicates("p_id").head(3), ok[ok.y == 0].drop_duplicates("p_id").head(3)])
    rows = [[int(r.y), *[None if pd.isna(r[c]) else int(round(float(r[c]))) for c in fc]] for _, r in ex.iterrows()]
    st = joins[0].manifest["stats"]
    out = {"cols": fc, "rows": rows, "n": int(len(t) + st["n_test"]), "pos": st["train_positives"] + st["test_positives"],
           "windows": [], "res": [], "diff": []}
    if wide is not None:                              # two real 15-day windows, oldest day first
        w = wide.read_table("train")
        cols = [[f"raw_hr_p{s:03d}_d{k}" for s in range(288)] for k in range(14, -1, -1)]
        days_worn = sum((w[c].notna().sum(1) >= 48).astype(int) for c in cols)
        for yy in (1, 0):
            r = w[(w.y == yy) & (days_worn >= 13) & (w[cols[-1]].notna().sum(1) >= 200)].head(1)
            if len(r):
                r = r.iloc[0]
                out["windows"].append({"y": yy, "days": [[None if pd.isna(r[c]) else int(round(float(r[c]))) for c in cs] for cs in cols]})
    rf = EXP / "runs_detection_pm2.csv"
    if not rf.exists():
        return out
    r = pd.read_csv(rf, low_memory=False, dtype={"model_key": str})
    r = r[r["model"].isin(JD) & (r["profile"] == 288) & (_s(r, "eval_set") == "val") & (r["group"] == "all")]
    wear = pd.concat([j.read_table("test").assign(n_worn=lambda d: d[fc].notna().sum(1))[["p_id", "date", "n_worn"]]
                      for j in joins.values()]).drop_duplicates(["p_id", "date"])
    pred = {}
    for (mo, d), g in r.groupby(["model", "days"]):
        ps = [a.read_table("predictions") for k in g["model_key"].unique() if (a := store.load("model", mo, k))]
        if ps:
            pred[mo, int(d)] = pd.concat(ps)

    def per_patient(p):
        return pd.Series({i: roc_auc_score(q.y, q.y_prob) for i, q in p.groupby("p_id") if q.y.nunique() == 2})

    import warnings
    warnings.filterwarnings("ignore", message="An input array is constant")   # a patient whose wear never varies
    rng = np.random.default_rng(0)
    for (mo, d), p in sorted(pred.items()):
        w = p.merge(wear, on=["p_id", "date"], how="left")
        cw = w.groupby("p_id").apply(lambda q: q.y_prob.corr(q.n_worn, method="spearman") if q.n_worn.nunique() > 2 else np.nan)
        pp = per_patient(p)
        out["res"].append({"model": mo, "days": d, "seeds": int(r[(r.model == mo) & (r.days == d)]["seed"].nunique()),
                           "win": round(float(pp.mean()), 3), "win_median": round(float(pp.median()), 3),
                           "auc": round(float(roc_auc_score(p.y, p.y_prob)), 3),
                           "wear": round(float(cw.median()), 2), "n_pat": int(pp.size)})
    for d in sorted({d for _, d in pred}):
        if ("jepa_day", d) in pred and ("day_level", d) in pred:
            x = (per_patient(pred["jepa_day", d]) - per_patient(pred["day_level", d])).dropna().to_numpy()
            bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
            out["diff"].append({"days": d, "diff": round(float(x.mean()), 3),
                                "lo": round(float(np.percentile(bs, 2.5)), 3), "hi": round(float(np.percentile(bs, 97.5)), 3)})
    return out


data["jd"] = jd()
html = PAGE.read_text()
assert "/*__DATA__*/null" in html
OUT.write_text(html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":"), allow_nan=False)))
n = {t: sum(r["set"] != P1 and r["group"] == "all" for r in v) for t, v in data["results"].items()}
print(f"wrote {OUT} · TDA result cells (all patients): {n}")
