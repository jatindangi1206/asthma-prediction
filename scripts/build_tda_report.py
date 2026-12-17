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
EXP = REPORTS_DIR / "experiments"
SETTING = {"embed@tda": "10-min · 3-D", "embed@tda-2d": "10-min · 2-D",
           "embed@tda-1m": "1-min · 3-D", "embed@tda-2d-1m": "1-min · 2-D",
           "embed@betti": "Betti · 10-min · 3-D", "embed@betti-2d": "Betti · 10-min · 2-D",
           "embed@betti-1m": "Betti · 1-min · 3-D", "embed@betti-2d-1m": "Betti · 1-min · 2-D"}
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
html = PAGE.read_text()
assert "/*__DATA__*/null" in html
OUT.write_text(html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":"))))
n = {t: sum(r["set"] != P1 and r["group"] == "all" for r in v) for t, v in data["results"].items()}
print(f"wrote {OUT} · TDA result cells (all patients): {n}")
