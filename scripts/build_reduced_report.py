"""scripts/reduced_page.html + data/aiims_reduced/balance.json -> Fewer Variables Report.html (aggregates only)."""
import json
from pathlib import Path

import pandas as pd

html = Path(__file__).with_name("reduced_page.html").read_text(encoding="utf-8")
data = json.loads(Path("data/aiims_reduced/balance.json").read_text())
html = html.replace("/*__DATA__*/null", json.dumps(data))
ids = pd.read_parquet("data/aiims_reduced/day.parquet", columns=["p_id"])["p_id"].unique()
assert not [p for p in ids if str(p) in html], "patient id in the page"
Path("Fewer Variables Report.html").write_text("<!doctype html>\n" + html, encoding="utf-8")
print("Fewer Variables Report.html", len(html) // 1000, "kB")
