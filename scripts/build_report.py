"""Build `Asthma Prediction Report.html` from the current numbers.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/build_report.py

The page is `scripts/report_page.html`; this script puts the numbers into it at the
`/*__DATA__*/null` placeholder (the smoothing_methods.html pattern). Numbers come from
<data>/reports/eda/ (`scripts/aiims_eda.py`). `model_inputs.json` holds the columns each
path hands to the models, read off the trained models by `scripts/model_inputs.py`; rerun
that after a change to `join`. Edit the template, not the output.
The output goes to a public repository: it must hold no patient id.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import REPORTS_DIR  # noqa: E402
from wearable.steps.join import WEAR  # noqa: E402

EDA = REPORTS_DIR / "eda"
PAGE = Path(__file__).with_name("report_page.html")
OUT = Path("Asthma Prediction Report.html")
PLAN, PLAN_OUT = Path(__file__).with_name("gap_plan_page.html"), Path("Gap Filling Plan.html")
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
body = [c for c in base if not WEAR.search(c) and not c.endswith("_rel")]
ladder = {"wear": sum(bool(WEAR.search(c)) for c in base), "body": len(body),
          "baseline": len(body) + sum(c[:-4] in body for c in p9 if c.endswith("_rel")),
          "shape": sum(not WEAR.search(c) for c in p9),
          "series": sum(bool(SLOT.search(c)) for c in p10)}

exp = REPORTS_DIR / "experiments"


EXPERIMENTS = {  # (daily, blocks, static, wear False, grid) -> name; see scripts/run_aiims.sh inputs
    ("all", "", "", False): "E1", ("all", "none", "", False): "E2", ("dev", "none", "", False): "E3",
    ("sleep", "none", "", False): "E4", ("all", "", "", True): "E5", ("compact", "none", "", False): "E6",
    ("", "grid", "", False): "E7", ("all", "grid", "", False): "E8", ("all", "", "agesex", False): "E9",
    ("all", "", "full", False): "E10"}


def _s(r, k) -> str:
    v = r.get(k) if hasattr(r, "get") else None
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def path_of(r) -> tuple[int, str]:
    """A results row -> (path, method), the way the report names them. Paths 1, 8, 9
    and 10 all feed `raw`; join's settings tell them apart. An input experiment (a
    `daily`, `blocks` or `static` switch set) -> (0, "E1" .. "E10"), or (0, "P<n>+daily")
    for the follow-up on another path; the path charts leave those out."""
    sw = tuple(_s(r, k) for k in ("daily", "blocks", "static"))
    if str(r["input"]).startswith(("embed@tda", "embed@betti")) and _s(r, "static") == "none":
        return 0, "tda"                     # the TDA-only study: its own page, not this one
    if any(sw):
        if r["input"] == "raw" and _s(r, "shape") != "True" and (
                int(r["profile"]) == 0 or _s(r, "blocks") == "grid"):
            return 0, EXPERIMENTS.get((*sw, _s(r, "wear") == "False"), "+".join(filter(None, sw)))
        r2 = {k: r[k] for k in ("input", "profile")}
        return 0, f"P{path_of({**r2, 'wear': ''})[0]}+daily"
    v, method = r["input"], r["input"].split("@")[-1] if "@" in r["input"] else ""
    if v == "raw":
        p = {0: 1, 55: 8, 24: 9, 288: 10}[int(r["profile"])]
        return p, ("without watch-use numbers" if str(r.get("wear")) == "False" else
                   "with watch-use numbers") if p == 1 else ""
    return {"raw+cpd": 3, "smoothed+cpd": 4, "residual+cpd": 5}.get(v) or \
        {"smoothed": 2, "surprise+cpd": 6, "embed": 7}[v.split("@")[0]], method


def results(f: Path) -> list[dict]:
    """The validation summary, cut to what the results chart reads."""
    d = pd.read_csv(f)
    keep = {"auroc_mean": "auc", "auroc_sd": "sd", "auroc_lo": "lo", "auroc_hi": "hi",
            "sensitivity_mean": "sens", "specificity_mean": "spec", "ppv_mean": "ppv",
            "n_test_patients_mean": "pts", "test_positives_mean": "pos", "n_test_mean": "n",
            "within_auroc_mean": "win", "within_auroc_sd": "wsd"}
    out = []
    for _, r in d.iterrows():
        p, m = path_of(r)
        if p == 0:                                      # an input experiment: `experiments()`
            continue
        out.append({"path": p, "method": m, "model": r["model"], "days": int(r["days"]),
                    "group": r["group"], **{k: (None if pd.isna(r[c]) else round(float(r[c]), 3))
                                             for c, k in keep.items() if c in d}})
    return out


def pr() -> dict:
    """Precision–recall curves (scripts/pr_curves.py), named by path and method like the results."""
    f = exp / "pr_curves.json"
    if not f.exists():
        return {}
    d = json.loads(f.read_text())
    out = {"recall": d["recall"]}
    for c in d["curves"]:
        c["path"], c["method"] = path_of(c)
        if c["path"] == 0:
            continue
        for k in ("input", "profile", "wear", "daily", "blocks", "static"):
            c.pop(k, None)
        out.setdefault(c.pop("task"), []).append(c)
    return out


def gapdist() -> dict | None:
    """Every patient's gap-filling error, cut to what the distribution charts draw: per signal,
    mode, k, statistic and method, quantiles and a histogram of (a) the error ÷ the same patient's
    straight-line error and (b) the error itself. No patient id leaves this function."""
    f = REPORTS_DIR / "gapfill" / "per_patient.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f)
    q = [5, 25, 50, 75, 95]
    RB = np.linspace(-.5, .5, 33)                       # log2 of the ratio: 0.71× … 1.41×, 32 bins; beyond lands in the end bins
    rows = []
    for (sig, k, stat), g in d.groupby(["signal", "k", "stat"]):
        hi = float(np.nanpercentile(g.tuned, 97))
        EB = np.linspace(0, hi, 33)
        for (m, mode), h in g.groupby(["method", "mode"]):
            r, e = (h.tuned / h.line).to_numpy(float), h.tuned.to_numpy(float)
            r, e = r[np.isfinite(r) & (r > 0)], e[np.isfinite(e)]
            rows.append({"s": sig, "k": int(k), "st": stat, "m": m, "mo": mode, "n": int(len(e)), "eh": round(hi, 3),
                         "rq": np.round(np.percentile(r, q), 3).tolist(), "eq": np.round(np.percentile(e, q), 3).tolist(),
                         "rh": np.histogram(np.clip(np.log2(r), -.5, .5), RB)[0].tolist(),
                         "ehh": np.histogram(np.clip(e, 0, hi), EB)[0].tolist(), "beat": round(float(np.mean(r < 1)), 3)})
    return {"rows": rows}


def prodrome() -> dict | None:
    """scripts/prodrome.py: per window × reference, the summary rows (all, adults) and the curves.
    Both files are aggregates; daily.parquet (patient ids) is never read here."""
    d = REPORTS_DIR / "prodrome"
    if not (d / "summary_early.csv").exists():
        return None
    out = {}
    for w in ("early", "onset", "registered", "week"):
        for (ref, tag), (who, ft), (base, bt) in itertools.product((("main", ""), ("both", "_sensitivity")), (("int", ""), ("full", "_full")),
                                                                   (("frozen", ""), ("pooled", "_pooled"))):
            if not (d / f"summary_{w}{tag}{ft}{bt}.csv").exists():
                continue
            s = pd.read_csv(d / f"summary_{w}{tag}{ft}{bt}.csv")
            c = json.loads((d / f"curves_{w}{tag}{ft}{bt}.json").read_text())
            out[f"{w}|{ref}|{who}|{base}"] = {"n": c["n_anchor_episodes"], "rows": s[s.group.isin(["all", "aiims_adult"])].to_dict("records"),
                                 "curves": c["curves"], "offsets": c["offsets"], "lead": c["lead"]}
    return out


def experiments() -> dict:
    """The input experiments: E0 (path 1) .. E10 per model and window, and every path's median
    AUROC with and without the 13 daily variables. All patients' group only; aggregates."""
    out = {"e": {}, "p": {}}
    for t in ("detection", "onset"):
        f = exp / f"summary_{t}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, low_memory=False)
        d = d[(d["group"] == "all") & (d["model"] != "always_no")]
        rows, cells = [], []
        for _, r in d.iterrows():
            p, m = path_of(r)
            e = m if p == 0 and m.startswith("E") else \
                {"with watch-use numbers": "E0", "without watch-use numbers": "E0w"}.get(m) if p == 1 else None
            if e:
                rows.append({"exp": e, "model": r["model"], "days": int(r["days"]),
                             **{k: (None if pd.isna(r[c]) else round(float(r[c]), 3))
                                for c, k in (("auroc_mean", "auc"), ("auroc_sd", "sd"), ("within_auroc_mean", "win"),
                                             ("ppv_mean", "ppv"), ("sensitivity_mean", "sens"),
                                             ("n_features_mean", "nf"), ("test_positives_mean", "pos"), ("n_test_mean", "n"))}})
            if p == 0 and m.startswith("P"):
                cells.append((int(m[1:].split("+")[0]), "all", r["auroc_mean"]))
            elif p == 0 and m == "E1":
                cells.append((1, "all", r["auroc_mean"]))
            elif p > 0 and m != "without watch-use numbers":
                cells.append((p, "no", r["auroc_mean"]))
        c = pd.DataFrame(cells, columns=["path", "d", "auc"]).groupby(["path", "d"]).auc
        out["e"][t] = rows
        out["p"][t] = [{"path": int(k[0]), "d": k[1], "med": round(float(v), 3), "best": round(float(c.max()[k]), 3),
                        "cells": int(c.size()[k])} for k, v in c.median().items()]
    return out


def model_inputs() -> list[dict]:
    """The table each model is handed, read off its own run: model manifest -> join manifest.
    One row per input table; a model's row is its main path (1, 8, 10, or the TDA study) at
    the longest window. Column names collapse to patterns, so no value or id is read."""
    runs = Path(REPORTS_DIR).parent / "runs"
    f = exp / "runs_detection.csv"
    if not f.exists():
        return []
    r = pd.read_csv(f, low_memory=False, usecols=lambda c: c in {
        "input", "model", "days", "profile", "model_key", "wear", "shape", "daily", "blocks", "static", "seed"})
    r = r[r["seed"] == 0].copy()
    r["path"] = [path_of(x)[0] for _, x in r.iterrows()]
    r["meth"] = [path_of(x)[1] for _, x in r.iterrows()]
    r = r[r["path"].isin([1, 8, 10]) & (r["meth"] != "without watch-use numbers") | (r["meth"] == "tda")]
    r.loc[r["meth"] == "tda", "path"] = 99             # the TDA study only for a model that has nothing else
    out = {}
    for m, g in r.sort_values(["path", "days"]).groupby("model"):
        x = g[g["path"] == g["path"].min()].iloc[-1]
        mm = runs / "model" / m / str(x["model_key"])[:12] / "manifest.json"
        if not mm.exists():
            continue
        jk = next(i for i in json.loads(mm.read_text())["inputs"] if i["step"] == "join")
        jm = runs / "join" / jk["method"] / jk["key"][:12] / "manifest.json"
        if not jm.exists():
            continue
        j = json.loads(jm.read_text())
        key = (jk["method"], jk["key"][:12])
        if key not in out:
            pats: dict[str, int] = {}
            for c in j.get("feature_cols", []):
                p = re.sub(r"_d\d+$", "_d<k>", re.sub(r"_p\d{3}", "_p<slot>", re.sub(r"_e\d{4}", "_e<n>", c)))
                pats[p] = pats.get(p, 0) + 1
            pr_ = j["params"]
            out[key] = {"models": [], "path": "TDA study" if x["meth"] == "tda" else int(x["path"]),
                        "folder": f"runs/join/{jk['method']}/{jk['key'][:12]}/", "days": pr_.get("days"),
                        "slots": pr_.get("profile", 0), "channels": pr_.get("channels"),
                        "n": len(j.get("feature_cols", [])), "pats": pats}
        out[key]["models"].append(m)
    return list(out.values())


def input_files() -> list[dict]:
    """The exported tables (scripts/export_model_inputs.py): one entry per folder, paths
    relative to the repo root so a local copy of the page links straight to them."""
    root = Path(REPORTS_DIR).parent / "model_inputs" / "by_path"
    out = []
    for c in sorted(root.glob("**/columns.txt")):
        d = c.parent
        head = {f: (d / f).open().readline().strip() for f in ("train.csv", "test.csv") if (d / f).exists()}
        h = hashlib.md5(head.get("train.csv", "").encode()).hexdigest()[:10]
        COLSETS[h] = head.get("train.csv", "")
        task, days = re.match(r"(\w+?)_(\d+)d", d.name).groups()
        out.append({"path": str(d.parent.relative_to(root)), "task": task, "days": int(days),
                    "slots": int(m[1]) if (m := re.search(r"_(\d+)slots", d.name)) else 0,
                    "n": sum(1 for _ in c.open()), "models": (d / "models.txt").read_text().split(),
                    "dir": str(d.relative_to(Path.cwd())) if d.is_absolute() else str(d),
                    "files": {f.name: f.stat().st_size for f in sorted(d.iterdir()) if f.is_file()},
                    "cols": h, "same": len(set(head.values())) == 1})
    return out


COLSETS: dict[str, str] = {}   # header line -> shared by every table with the same columns


def colvals(files: list[dict]) -> dict[str, list]:
    """One example value per column of each column set: the MEDIAN over the training days
    (a cohort figure, never one patient's row); ids are not shown. Cached beside the export."""
    cache = Path(REPORTS_DIR).parent / "model_inputs" / "medians.json"
    got = json.loads(cache.read_text()) if cache.exists() else {}
    for f in files:
        if f["cols"] in got:
            continue
        t = pd.read_csv(Path(f["dir"]) / "train.csv", engine="pyarrow")
        v = []
        for c in t.columns:
            if c in ("p_id", "event"):
                v.append("id")
            elif c == "date":
                v.append("date")
            elif c == "group":
                v.append(str(t[c].mode().iloc[0]))
            else:
                m = pd.to_numeric(t[c], errors="coerce").median()
                v.append(None if pd.isna(m) else float(f"{m:.4g}"))
        got[f["cols"]] = v
        cache.write_text(json.dumps(got))
    return {k: got[k] for k in {f["cols"] for f in files}}


MEASURE = {"mean": "average", "std": "spread", "min": "lowest", "max": "highest", "total": "total",
           "count": "count", "minutes": "minutes", "bouts": "bouts", "walks": "walks"}
INNER = {"hrvValue": "reading", "hr": "reading", "gap_flag": "gap share", "noise_z": "noise z-score",
         "reentry_jump_z": "jump after a gap", "magnitude": "change strength, any detector",
         "anomaly_present": "any detector flagged"}
ENS = "_".join(__import__("wearable.cpd", fromlist=["x"]).DEFAULT_ENSEMBLE) + "_"


def blk(c: str) -> tuple[tuple, str, bool]:
    """A per-day feature column -> (box, what it measures, own-normal?). Names only."""
    rel = "_rel" in c
    c = c.replace("_rel", "")
    if c.startswith("st_"):
        return ("st",), c[3:], False
    if c.startswith("watch_"):
        return ("watch",), {"hours": "hours worn", "hrv_n": "HRV readings", "sleep_min": "sleep minutes"}.get(c[6:], c[6:]), rel
    if m := re.match(r"en_([a-z0-9-]+)(@hr)?_e\d+$", c):
        return ("en", m[1], "hr" if m[2] else "hrv"), "embedding", rel
    if m := re.match(r"raw(?:_([a-z_]+?))?_p(\d{3})$", c):
        ch = m[1] or "hrv"
        return ("slots", "sleep" if "sleep" in ch or "awake" in ch else ch), ch.replace("_", " "), rel
    if m := re.match(r"shape_(hrv|hr)_(.+)$", c):
        return ("shape", m[1]), m[2].replace("_", " "), rel
    if c[:3] in ("sm_", "fo_", "de_"):
        src, rest = c[:2], c[3:]
        ch = "hr" if "@hr_" in rest else "hrv"
        meth, rest = (rest.split("@hr_", 1) if "@hr_" in rest else
                      (ENS[:-1], rest[len(ENS):]) if rest.startswith(ENS) else rest.split("_", 1))
        inner, _, stat = rest.rpartition("_")
        inner = inner or stat
        det = re.match(r"(bocpd|kcpd|kalman|hmm|drift|tda)_(anomaly|magnitude)$", inner)
        what = (f"{det[1]} {'flags' if det[2] == 'anomaly' else 'strength'}" if det else
                INNER.get(inner) or {"smoothed": "level", "residual": "residual", "predicted": "forecast",
                                     "surprise": "surprise", "tail": "tail"}.get(inner.split("_")[0], inner))
        return (src, meth.replace("+", "_"), ch), what, rel
    m = re.match(r"raw_(hrvValue|hr_hr|temp_temp|steps|sleep_active|deep_sleep|light_sleep|almost_awake)_(.+)$", c)
    if m:
        ch = {"hrvValue": "hrv", "hr_hr": "hr", "temp_temp": "temp", "steps": "steps"}.get(m[1], "sleep")
        stat = m[2]
        what = MEASURE.get(stat.rsplit("_", 1)[-1], stat)
        if ch == "sleep":
            what = f"{m[1].replace('_', ' ')} {what}"
        elif ch == "steps" and stat in ("walking_minutes", "walks", "steps_total"):
            what = {"walking_minutes": "walking minutes", "walks": "walks", "steps_total": "total"}[stat]
        return ("raw", ch), what, rel
    return ("other",), c, rel


def flows() -> list[dict]:
    """One entry per exported model input (scripts/export_model_inputs.py): the boxes a model is
    handed for ONE day, what made each, which models read it, and the size at every window.
    Read from column names and manifests only: no value, no patient id."""
    root = Path(REPORTS_DIR).parent / "model_inputs" / "by_path"
    runs = Path(REPORTS_DIR).parent / "runs"
    nf: dict[tuple, dict] = {}
    if (f := exp / "summary_detection.csv").exists():
        s = pd.read_csv(f, low_memory=False)
        for _, r in s.iterrows():
            p, m = path_of(r)
            if p and pd.notna(r.get("n_features_mean")):
                nf.setdefault((p, m), {})[int(r["days"])] = int(round(r["n_features_mean"]))
    out = []
    for d in sorted(root.glob("[0-9]*")):
        tabs = sorted(d.iterdir(), key=lambda t: int(re.search(r"_(\d+)d", t.name)[1]))
        t = next(x for x in tabs if x.name.startswith("detection"))
        days = int(re.search(r"_(\d+)d", t.name)[1])
        cols = (t / "columns.txt").read_text().split()
        if days > 1:                                   # per-day columns: the classified day's lag only
            cols = [c[:-3] for c in cols if c.endswith("_d0")] + [c for c in cols if not re.search(r"_d\d+$", c)]
        boxes: dict[tuple, dict] = {}
        for c in cols:
            k, what, rel = blk(c)
            b = boxes.setdefault(k, {"key": list(k), "n": 0, "rel": 0, "what": {}, "cols": []})
            b["rel" if rel else "n"] += 1
            if not rel:
                b["what"][what] = b["what"].get(what, 0) + 1
                b["cols"].append(c)
        for b in boxes.values():                       # a run of numbered columns -> "first … last"
            seq: dict[str, list] = {}
            for c in b["cols"]:
                seq.setdefault(re.sub(r"(_[pe])\d{3,4}$", r"\1#", c), []).append(c)
            b["cols"] = [v[0] if len(v) == 1 else f"{v[0]} … {v[-1]} ({len(v)})" for v in seq.values()]
        j = json.loads((t / "manifest.json").read_text())
        chain = []
        for i in j["inputs"]:
            mm = runs / i["step"] / i["method"] / i["key"][:12] / "manifest.json"
            p_ = json.loads(mm.read_text())["params"] if mm.exists() else {}
            keep = {k: v for k, v in p_.items() if k not in ("detect", "settings", "device", "batch", "logic")}
            chain.append({"step": i["step"], "method": i["method"], "params": keep})
        p = int(d.name[:2])
        m = d.name[3:]
        meth = ("without watch-use numbers" if m.endswith("no_watch_use") else "with watch-use numbers") if p == 1 else \
            m.split("_")[-1] if p in (2, 6, 7) else ""
        models = sorted({x for tb in tabs for x in (tb / "models.txt").read_text().split()})
        split = pd.read_csv(t / "split.csv")["split"].value_counts().to_dict()
        out.append({"path": p, "method": meth, "dir": d.name, "boxes": list(boxes.values()), "models": models,
                    "chain": chain, "params": {k: j["params"].get(k) for k in ("baseline", "static", "profile", "channels")},
                    "windows": nf.get((p, meth), {}), "split": split})
    return out


def answer_keys() -> dict:
    """Positive days in the training + validation tables (path 1, one day): the answer key's size."""
    root = Path(REPORTS_DIR).parent / "model_inputs" / "by_path" / "01_day_numbers"
    return {t: int(sum(pd.read_csv(root / f"{t}_1d" / f"{f}.csv", usecols=["y"]).y.sum() for f in ("train", "test")))
            for t in ("detection", "onset") if (root / f"{t}_1d").exists()}


def method_notes() -> dict:
    """Plain-language notes for the smoothers and detectors (kept in pipeline_trace.py), and each
    pool method's label and settings, for the smoother / foundation-model flows."""
    sys.path.insert(0, str(Path(__file__).parent))
    from pipeline_trace import DETECTOR_NOTES, GLOSSARY, LOOKAHEAD, SMOOTHERS
    from wearable import registry
    pools = {}
    for pool in ("smoothing", "forecasting", "encoders"):
        for name, mth in registry.registry(pool).items():
            pools.setdefault(pool, {})[name] = {"label": mth.label, "defaults": {
                k: v for k, v in mth.defaults.items() if k not in ("device", "batch")}}
    return {"smoothers": SMOOTHERS, "lookahead": LOOKAHEAD, "detectors": DETECTOR_NOTES, "pools": pools,
            "static": {k[3:]: v for k, v in GLOSSARY["exact"].items() if k.startswith("st_")}}


DATA = {
    "flows": flows(),
    "answer": answer_keys(),
    "notes": method_notes(),
    "inputs": model_inputs(),
    "files": (_files := input_files()),
    "colsets": COLSETS,
    "colvals": colvals(_files),
    "R": json.loads((EDA / "report_numbers.json").read_text()),
    "seeds": pd.read_csv(EDA / "split_seeds.csv").to_dict("records"),
    "hold": pd.read_csv(EDA / "holdouts.csv").to_dict("records"),
    "hold2": [{k: ("inf" if v == np.inf else None if pd.isna(v) else v) for k, v in r.items()}   # inf = never settles
              for r in pd.read_csv(f).to_dict("records")] if (f := exp / "holdout_summary.csv").exists() else [],
    "cmp": pd.read_csv(EDA / "group_comparison.csv").to_dict("records"),
    "within": pd.read_csv(EDA / "within_exacerbators.csv").to_dict("records"),
    "base": base, "wear_re": WEAR.pattern, "paths": paths, "ladder": ladder,
    "results": {t: results(f) for t in ("detection", "onset")
                if (f := exp / f"summary_{t}.csv").exists()},
    "pr": pr(),
    # the gap-filling test: chunk rule (scripts/chunk_stats.py), then its scores once run
    "chunks": json.loads(f.read_text()) if (f := EDA / "chunks.json").exists() else None,
    "gap": pd.read_csv(f).to_dict("records") if (f := REPORTS_DIR / "gapfill" / "summary.csv").exists() else [],
    "gapdist": gapdist(),
    "prodrome": prodrome(),
    "experiments": experiments(),
    "fc": pd.read_csv(f).to_dict("records") if (f := REPORTS_DIR / "forecast" / "summary.csv").exists() else [],
}

page = PAGE.read_text(encoding="utf-8")
assert page.count("/*__DATA__*/null") == 1, "the template lost its data placeholder"
out = page.replace("/*__DATA__*/null", json.dumps(DATA, default=str).replace("</", "<\\/"))
assert not re.search(r"\b[AaPp]\d{3}\b", out), "a patient id reached the public report"
OUT.write_text("<!doctype html>\n" + out, encoding="utf-8")
print(f"{OUT}: {len(out) / 1e3:.0f} kB · ladder {ladder}")

# the standalone gap-filling plan: the same chunk numbers and, once run, its scores
gap = PLAN.read_text(encoding="utf-8")
assert gap.count("/*__DATA__*/null") == 1, "the plan template lost its data placeholder"
gap = gap.replace("/*__DATA__*/null", json.dumps({"chunks": DATA["chunks"], "gap": DATA["gap"], "gapdist": DATA["gapdist"]}, default=str))
assert not re.search(r"\b[AaPp]\d{3}\b", gap), "a patient id reached the plan page"
PLAN_OUT.write_text(gap, encoding="utf-8")
print(f"{PLAN_OUT}: {len(gap) / 1e3:.0f} kB")
