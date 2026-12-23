"""Train and score STraTS, Raindrop, GRU-D, Neural CDE and the gap-aware SSM (S5) on the native inputs, plus the current
day-summary baselines on the same 80:20 split.

    WEARABLE_DATA=data/aiims taskset -c 2-39 .venv/bin/python scripts/native_train.py \
        [--models strats,raindrop,grud,ncde,ssm] [--tasks detection,onset] [--versions as_is,no_hrv_block]
        [--seed 0] [--days 7] [--steps 600] [--workers 4] [--baselines]

Split: windows.parquet `split_seed<s>` (all 198 patients, 80:20 by patient, stratified). Train on
`train`, score every `test` window. Value and static normalisation: the seed's training patients
(shared/norm_stats*.json). Scoring: the evaluate step's own functions (day metrics, episode
metrics, 95 % intervals from 200 resamples of test patients, per-group rows).
Writes <data>/reports/native_results/<model>/<task>_<version>_days<d>_seed<s>/
  predictions.parquet (patient ids: local only) · metrics.csv · by_group.csv · model.pt · log.txt
and rewrites <data>/reports/native_results/summary.csv from every metrics.csv present.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch

from wearable import clinical, native_models as nm
from wearable.config import DATA, STATIC
from wearable.steps import evaluate

IN = DATA / "model_inputs" / "native"
OUT = DATA / "reports" / "native_results"
VERSIONS = {"as_is": "", "no_hrv_block": "_no_hrv_block"}
BOOT = 200
BASE_MODELS = ("always_no", "xgboost", "catboost", "rnn", "lstm")


def load_store(suffix):
    t = pd.read_parquet(IN / "store" / f"tokens{suffix}.parquet")
    return {p: {"t": g["t"].to_numpy(), "var": g["var"].to_numpy(), "value": g["value"].to_numpy()}
            for p, g in t.groupby("p_id", sort=False, observed=True)}


def score(table):
    rows = pd.DataFrame(evaluate._prediction_rows(table))
    iv = evaluate._intervals(table, BOOT)
    rows["lo"] = rows["metric"].map(lambda m: iv.get(m, (np.nan, np.nan))[0])
    rows["hi"] = rows["metric"].map(lambda m: iv.get(m, (np.nan, np.nan))[1])
    return rows, evaluate._by_group(table)


def task_frame(win, task, seed):
    w = win[win[f"{task}_valid"]].copy()
    w["y"] = w[f"y_{task}"].astype(int)
    w["event"] = w[f"event_{task}"].fillna("").astype(str)
    w["split"] = w[f"split_seed{seed}"]
    return w


def run_one(kind, task, version, seed, days, win, store, ns, args):
    d = OUT / kind / f"{task}_{version}_days{days}_seed{seed}"
    if (d / "metrics.csv").exists() and not args.force:
        print(f"[{kind} {task} {version}] done already: {d}")
        return
    d.mkdir(parents=True, exist_ok=True)
    logf = open(d / "log.txt", "w", encoding="utf-8")
    log = lambda s: (print(f"[{kind} {task} {version}] {s}", flush=True), logf.write(s + "\n"), logf.flush())
    w = task_frame(win, task, seed)
    cols = clinical.STATIC[STATIC]
    S = nm.static_matrix(w, cols, ns["static"])
    stats = ns["vars"]
    tr, te = (w["split"] == "train").to_numpy(), (w["split"] == "test").to_numpy()
    mk = lambda m: nm.Windows(kind, store, w["p_id"][m], w["anchor"][m], w["y"][m], S[m], stats, days)
    t0 = time.time()
    log(f"train {tr.sum():,} windows ({int(w['y'][tr].sum())} positive), test {te.sum():,} ({int(w['y'][te].sum())})")
    net = nm.fit(kind, mk(tr), S.shape[1], seed=seed, workers=args.workers, log=log, steps=args.steps)
    log(f"trained in {time.time() - t0:.0f} s")
    p = nm.predict(kind, net, mk(te), workers=args.workers)
    table = w.loc[te, ["p_id", "anchor", "y", "event", "group"]].rename(columns={"anchor": "date"}).assign(y_prob=p)
    table.to_parquet(d / "predictions.parquet", index=False)
    m, g = score(table)
    m.to_csv(d / "metrics.csv", index=False)
    g.to_csv(d / "by_group.csv", index=False)
    torch.save(net.state_dict(), d / "model.pt")
    a = m.set_index("metric")
    log(f"done in {time.time() - t0:.0f} s · AUROC {a.loc['auroc', 'value']:.3f} "
        f"({a.loc['auroc', 'lo']:.3f}-{a.loc['auroc', 'hi']:.3f}) · within-patient {a.loc['within_auroc', 'value']:.3f}")
    json.dump({"model": kind, "task": task, "version": version, "seed": seed, "days": days,
               "settings": {**nm.DEFAULTS, "steps": args.steps}, "seconds": round(time.time() - t0)},
              open(d / "run.json", "w"), indent=1)
    logf.close()


def baselines(tasks, seed, win):
    """Path 1 (raw day numbers, own 28-day normal, core static) on the same 80:20 split."""
    from wearable.steps import join, model
    for task in tasks:
        ja = join.run(artifacts=[], target=task, seed=seed, days=7, baseline=28)
        sp = ja.read_table("split").set_index("p_id")["split"]
        mine = win.groupby("p_id")[f"split_seed{seed}"].first()
        assert (sp.reindex(mine.index) == mine).all(), "baseline split differs from the native split"
        for name in BASE_MODELS:
            d = OUT / f"baseline_{name}" / f"{task}_as_is_days7_seed{seed}"
            if (d / "metrics.csv").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            ma = model.run(ja, name, seed=seed)
            table = ma.read_table("predictions")
            m, g = score(table)
            m.to_csv(d / "metrics.csv", index=False)
            g.to_csv(d / "by_group.csv", index=False)
            a = m.set_index("metric")
            print(f"[baseline {name} {task}] AUROC {a.loc['auroc', 'value']:.3f} · within-patient {a.loc['within_auroc', 'value']:.3f}", flush=True)


def summary():
    rows = []
    for f in sorted(OUT.glob("*/*/metrics.csv")):
        name = f.parent.name
        parts = dict(task=name.split("_")[0], version="no_hrv_block" if "no_hrv_block" in name else "as_is",
                     days=int(name.split("days")[1].split("_")[0]), seed=int(name.split("seed")[1]), model=f.parent.parent.name)
        m = pd.read_csv(f)
        rows.append({**parts, **{f"{r.metric}": r.value for r in m.itertuples()},
                     **{f"{r.metric}_lo": r.lo for r in m.itertuples() if pd.notna(r.lo)},
                     **{f"{r.metric}_hi": r.hi for r in m.itertuples() if pd.notna(r.hi)}})
    s = pd.DataFrame(rows)
    if len(s):
        s.to_csv(OUT / "summary.csv", index=False)
        print(s[["model", "task", "version", "auroc", "within_auroc", "sensitivity", "specificity", "ppv"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="strats,raindrop,grud,ncde")
    ap.add_argument("--tasks", default="detection,onset")
    ap.add_argument("--versions", default="as_is,no_hrv_block")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--steps", type=int, default=nm.DEFAULTS["steps"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--baselines", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    win = pd.read_parquet(IN / "shared" / "windows.parquet")
    tasks = args.tasks.split(",")
    if args.summary:
        return summary()
    if args.baselines:
        baselines(tasks, args.seed, win)
    for version in [v for v in args.versions.split(",") if v and args.models]:
        sfx = VERSIONS[version]
        store = load_store(sfx)
        ns = json.loads((IN / "shared" / f"norm_stats{sfx}.json").read_text())[f"seed{args.seed}"]
        for kind in [k for k in args.models.split(",") if k]:
            for task in tasks:
                run_one(kind, task, version, args.seed, args.days, win, store, ns, args)
    summary()


if __name__ == "__main__":
    main()
