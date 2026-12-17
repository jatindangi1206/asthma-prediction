"""Every model's input table, for every path, in one folder you can open.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/export_model_inputs.py [--days 1,7] [--seed 0]

Reads the results tables (runs_<task>.csv), follows each result to the join artifact
its model was trained on, rebuilds any join whose tables were dropped after scoring
(same params and inputs, so the same key), and hard-links its files into

    <data>/model_inputs/
      README.md                                       index of every table
      by_path/<NN_path>/<task>_<days>d/                train.csv test.csv split.csv
                                                      manifest.json columns.txt models.txt
      by_model/<model>/<NN_path>/<task>_<days>d  ->   the by_path folder (symlink)

Hard links, so a later `--drop_joins` cannot delete them. Patient ids inside: local only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import DATA, REPORTS_DIR  # noqa: E402

RUNS = Path(DATA) / "runs"
OUT = Path(DATA) / "model_inputs"
PATHS = {1: "day_numbers", 2: "smoothed", 3: "raw_cpd", 4: "smoothed_cpd", 5: "residual_cpd",
         6: "surprise_cpd", 7: "embedding", 8: "mantis_series", 9: "shape", 10: "series"}
FILES = ("train.csv", "test.csv", "split.csv", "manifest.json")


def path_of(r) -> tuple[int, str]:
    from build_report import path_of as p   # importing build_report also rebuilds the page
    return p(r)


def path_name(r, p: int, m: str) -> str:
    if p == 0:                                         # the TDA-only study
        b = r["blocks"] if isinstance(r["blocks"], str) else "all"
        n = f"_baseline{int(r['baseline'])}" if b == "rel" and pd.notna(r.get("baseline")) else ""
        return f"tda_study/{r['input'].split('@')[-1]}_{b}{n}"
    if p == 1:
        return "01_day_numbers" + ("_no_watch_use" if m.startswith("without") else "")
    return f"{p:02d}_{PATHS[p]}" + (f"_{m}" if m else "")


def rebuild(job: tuple[str, str]) -> tuple[str, str, str]:
    """(join method, full key) -> (method, key, status). Rebuilds a dropped join in place."""
    method, key = job
    d = RUNS / "join" / method / key[:12]
    if all((d / f).exists() for f in FILES):
        return method, key, "kept"
    from wearable import store
    from wearable.steps import join
    j = json.loads((d / "manifest.json").read_text())
    p = {k: v for k, v in j["params"].items() if k != "n_inputs"}
    if "channels" in p:
        p["channels"] = tuple(p["channels"])
    arts = [store.load(i["step"], i["method"], i["key"]) for i in j["inputs"]]
    a = join.run(artifacts=arts, name=method, force=True, **p)
    return method, key, "rebuilt" if a.key == key else f"KEY CHANGED -> {a.key[:12]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", default="1,7")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    days = {int(x) for x in a.days.split(",")}

    cells = {}                                         # (join method, key) -> info
    for task in ("detection", "onset"):
        r = pd.read_csv(REPORTS_DIR / "experiments" / f"runs_{task}.csv", low_memory=False)
        r = r[(r["seed"] == a.seed) & r["days"].isin(days)].drop_duplicates(["model", "model_key"])
        for _, x in r.iterrows():
            p, m = path_of(x)
            if p == 0 and m != "tda":                  # input experiments E1..E10, P+daily
                continue
            mm = RUNS / "model" / x["model"] / str(x["model_key"])[:12] / "manifest.json"
            if not mm.exists():
                print("no model manifest:", x["model"], x["model_key"]); continue
            jk = next(i for i in json.loads(mm.read_text())["inputs"] if i["step"] == "join")
            c = cells.setdefault((jk["method"], jk["key"]), {
                "path": path_name(x, p, m), "task": task, "days": int(x["days"]),
                "slots": int(x["profile"]), "models": set()})
            c["models"].add(x["model"])
    print(f"{len(cells)} input tables")

    with ProcessPoolExecutor(a.workers) as ex:
        for method, key, status in ex.map(rebuild, list(cells)):
            cells[(method, key)]["status"] = status
            print(f"{status:>8}  {cells[(method, key)]['path']}  {cells[(method, key)]['task']} "
                  f"{cells[(method, key)]['days']}d  {method[:60]} {key[:12]}", flush=True)

    rows = []
    for (method, key), c in sorted(cells.items(), key=lambda kv: (kv[1]["path"], kv[1]["task"], kv[1]["days"])):
        src = RUNS / "join" / method / key[:12]
        leaf = f"{c['task']}_{c['days']}d" + (f"_{c['slots']}slots" if c["slots"] else "")
        dst = OUT / "by_path" / c["path"] / leaf
        dst.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            (dst / f).unlink(missing_ok=True)
            if (src / f).exists():
                os.link(src / f, dst / f)
        feats = json.loads((src / "manifest.json").read_text()).get("feature_cols", [])
        (dst / "columns.txt").write_text("\n".join(feats) + "\n")
        (dst / "models.txt").write_text("\n".join(sorted(c["models"])) + "\n")
        for m in c["models"]:
            link = OUT / "by_model" / m / c["path"] / leaf
            link.parent.mkdir(parents=True, exist_ok=True)
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(os.path.relpath(dst, link.parent))
        rows.append(f"| {c['path']} | {c['task']} | {c['days']} | {c['slots'] or '—'} | {len(feats):,} | "
                    f"{', '.join(sorted(c['models']))} | `by_path/{c['path']}/{leaf}` | `runs/join/{method}/{key[:12]}` |")

    (OUT / "README.md").write_text(
        "# Model inputs\n\nOne folder per input table: the exact rows and columns a model was "
        f"trained (`train.csv`) and scored (`test.csv`) on, seed {a.seed}, validation patients.\n\n"
        "- `p_id, date, y, event, group` are never features; `columns.txt` lists the ones that are.\n"
        "- `_d0` = the day classified, `_d6` = six days before · `_p<slot>` = one time-of-day slot · "
        "`_rel` = change from the patient's own 28-day normal · `st_` = age, sex, lung function.\n"
        "- `by_model/<model>/…` links to the same folders. Patient ids inside: never commit, never share.\n\n"
        "| path | task | days | slots/day | features | models | folder | source |\n|---|---|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n")
    bad = [c for c in cells.values() if c["status"].startswith("KEY")]
    print(f"wrote {OUT} · {len(rows)} tables" + (f" · {len(bad)} KEY CHANGED" if bad else ""))


if __name__ == "__main__":
    main()
