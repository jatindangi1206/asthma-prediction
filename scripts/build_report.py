"""Build `Asthma Prediction Report.html` from the current numbers.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/build_report.py

The page is `scripts/report_page.html`; this script puts the numbers into it at the
`/*__DATA__*/null` placeholder (the smoothing_methods.html pattern). Numbers come from
<data>/reports/eda/ (`scripts/aiims_eda.py`). `model_inputs.json` holds the columns each
path hands to the models, counted on real `join` tables; it was written once by hand and no
script regenerates it, so redo it after a change to `join`. Edit the template, not the output.
The output goes to a public repository: it must hold no patient id.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import REPORTS_DIR  # noqa: E402
from wearable.steps.join import WEAR  # noqa: E402

EDA = REPORTS_DIR / "eda"
PAGE = Path(__file__).with_name("report_page.html")
OUT = Path("Asthma Prediction Report.html")
SLOT = re.compile(r"_p\d{3}(_d\d+)?$")


def block(c: str) -> str:
    """Which part of the input a column is, for the 'what each path hands over' chart."""
    if c.startswith("en_"):
        return "embedding"
    if SLOT.search(c):
        return "baseline" if "_rel_p" in c else "series"
    if re.search(r"_rel(_d\d+)?$", c):
        return "baseline"
    if c.startswith("shape_"):
        return "shape"
    if WEAR.search(c):
        return "wear"
    return {"sm_": "smoothed", "de_": "change", "fo_": "surprise"}.get(c[:3], "body")


cols = json.loads((EDA / "model_inputs.json").read_text())
paths = []
for key, cs in cols.items():
    path, rest = key.split(" ", 1)
    blocks: dict[str, int] = {}
    for c in cs:
        blocks[block(c)] = blocks.get(block(c), 0) + 1
    paths.append({"path": int(path), "variant": rest.split("|")[0],
                  "days": int(key.rsplit("=", 1)[1]), "n": len(cs), "blocks": blocks})

base = cols["1 raw|days=1"]
p9, p10 = cols["9 shape|days=1"], cols["10 series|days=7"]
body = [c for c in base if not WEAR.search(c)]
ladder = {"wear": len(base) - len(body), "body": len(body),
          "baseline": len(body) + sum(c[:-4] in body for c in p9 if c.endswith("_rel")),
          "shape": sum(not WEAR.search(c) for c in p9),
          "series": sum(bool(SLOT.search(c)) for c in p10)}

exp = REPORTS_DIR / "experiments"
DATA = {
    "R": json.loads((EDA / "report_numbers.json").read_text()),
    "seeds": pd.read_csv(EDA / "split_seeds.csv").to_dict("records"),
    "hold": pd.read_csv(EDA / "holdouts.csv").to_dict("records"),
    "cmp": pd.read_csv(EDA / "group_comparison.csv").to_dict("records"),
    "within": pd.read_csv(EDA / "within_exacerbators.csv").to_dict("records"),
    "base": base, "wear_re": WEAR.pattern, "paths": paths, "ladder": ladder,
    "results": {t: pd.read_csv(f).to_dict("records")
                for t in ("detection", "onset") if (f := exp / f"summary_{t}.csv").exists()},
}

page = PAGE.read_text(encoding="utf-8")
assert page.count("/*__DATA__*/null") == 1, "the template lost its data placeholder"
out = page.replace("/*__DATA__*/null", json.dumps(DATA, default=str).replace("</", "<\\/"))
assert not re.search(r"\b[AaPp]\d{3}\b", out), "a patient id reached the public report"
OUT.write_text("<!doctype html>\n" + out, encoding="utf-8")
print(f"{OUT}: {len(out) / 1e3:.0f} kB · ladder {ladder}")
