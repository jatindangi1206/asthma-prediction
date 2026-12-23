"""Write <reports>/eda/model_inputs.json: the columns each path hands the models, read off
the xgboost models the current results came from (so it follows every change to `join`).

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/model_inputs.py
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import DATA, REPORTS_DIR  # noqa: E402
from build_report import path_of  # noqa: E402  (importing it also rebuilds the page, harmlessly)

NAME = {8: "mantis input", 9: "shape", 10: "series"}
out = {}
for task in ("detection", "onset"):
    r = pd.read_csv(REPORTS_DIR / "experiments" / f"runs_{task}.csv")
    r = r[(r.model == "xgboost") & (r.wear.astype(str) != "False")]
    for _, x in r.iterrows():
        p, m = path_of(x)
        if p == 0:                                   # an input experiment, not a path
            continue
        v = NAME.get(p, x["input"])
        key = f"{p} {v}|days={int(x['days'])}"
        if key in out or (p != 7 and any(k.startswith(f"{p} ") and k.endswith(f"={int(x['days'])}") for k in out)):
            continue                                   # one variant per path (every encoder on path 7)
        f = Path(DATA) / "runs" / "model" / "xgboost" / str(x["model_key"])[:12] / "model.joblib"
        if f.exists():
            out[key] = list(joblib.load(f)["features"])
out = dict(sorted(out.items(), key=lambda kv: (int(kv[0].split()[0]), kv[0])))
(REPORTS_DIR / "eda" / "model_inputs.json").write_text(json.dumps(out, indent=1))
print({k: len(v) for k, v in out.items()})
