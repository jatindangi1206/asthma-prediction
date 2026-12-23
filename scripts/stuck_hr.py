"""Heart rate repeating one exact value for a long time, counted in the RAW AIIMS export (21 Dec 2026).

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/stuck_hr.py [min_run_minutes=60]

Reads <export>/<folder>/heartrate/<folder>_heartrate.csv exactly as the loader does (lastRate,
one value per clock minute = the mean of that minute's rows). A RUN is consecutive clock minutes
(no missing minute between them) with the identical value. Nothing is filtered or cleaned.
Writes, under <data>/reports/stuck_hr/ (patient ids: local only, never publish):
  runs.csv         every run >= min_run minutes: p_id, start, end, minutes, bpm, raw_rows, file
  per_patient.csv  p_id, hr minutes, minutes in such runs, %, longest run
  run_lengths.csv  share of all minutes by run length, cohort-wide (what "normal" repetition looks like)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from wearable.config import AIIMS_EXPORT_DIR, REPORTS_DIR
from wearable import sources

MIN_RUN = int(sys.argv[1]) if len(sys.argv) > 1 else 60
OUT = REPORTS_DIR / "stuck_hr"
BINS = [1, 2, 6, 16, 30, 60, 180, 10**9]          # run-length classes, minutes


def one(item):
    pid, folder = item
    path = AIIMS_EXPORT_DIR / folder / "heartrate" / f"{folder}_heartrate.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path, dtype=str)
    t = sources._minute(d["logDateTime"])
    v = pd.to_numeric(d["lastRate"], errors="coerce")
    ok = t.notna() & v.notna()
    rows = t[ok].value_counts().sort_index()                 # raw rows per minute
    s = v[ok].groupby(t[ok]).mean().sort_index()
    if s.empty:
        return None
    tm, x = s.index.to_numpy(), s.to_numpy()
    new = np.r_[True, (np.diff(tm) != np.timedelta64(1, "m")) | (np.diff(x) != 0)]
    rid = np.cumsum(new)
    runs = pd.DataFrame({"rid": rid, "t": tm, "x": x}).groupby("rid").agg(
        start=("t", "first"), end=("t", "last"), minutes=("t", "size"), bpm=("x", "first"))
    hist = np.histogram(runs.minutes, BINS, weights=runs.minutes)[0]
    long = runs[runs.minutes >= MIN_RUN].copy()
    long["raw_rows"] = [int(rows.loc[a:b].sum()) for a, b in zip(long.start, long.end)]
    long.insert(0, "p_id", pid)
    long["file"] = str(path)
    top = runs.loc[runs.minutes.idxmax()]
    pp = {"p_id": pid, "hr_minutes": len(s), "stuck_minutes": int(long.minutes.sum()),
          "stuck_pct": round(100 * long.minutes.sum() / len(s), 2), "n_runs": len(long),
          "longest_min": int(top.minutes), "longest_start": top.start, "longest_end": top.end,
          "longest_bpm": top.bpm}
    return pp, long.drop(columns="rid", errors="ignore"), hist


if __name__ == "__main__":
    folders = sources._export_folders()
    with ProcessPoolExecutor() as ex:
        got = [g for g in ex.map(one, sorted(folders.items())) if g]
    pp = pd.DataFrame([g[0] for g in got]).sort_values("stuck_pct", ascending=False)
    runs = pd.concat([g[1] for g in got]).sort_values("minutes", ascending=False)
    hist = np.sum([g[2] for g in got], axis=0)
    OUT.mkdir(parents=True, exist_ok=True)
    pp.to_csv(OUT / "per_patient.csv", index=False)
    runs.to_csv(OUT / "runs.csv", index=False)
    labels = [f"{a}-{b - 1}" if b < 10**9 else f"{a}+" for a, b in zip(BINS[:-1], BINS[1:])]
    pd.DataFrame({"run_minutes": labels, "share_of_minutes_pct": (100 * hist / hist.sum()).round(2)}).to_csv(OUT / "run_lengths.csv", index=False)

    hit = pp[pp.n_runs > 0]
    print(f"Raw export, runs of >= {MIN_RUN} identical consecutive minutes")
    print(f"patients with heart rate: {len(pp)}   with at least one such run: {len(hit)} ({len(hit) / len(pp):.0%})")
    print(f"all minutes: {pp.hr_minutes.sum():,}   in such runs: {pp.stuck_minutes.sum():,} ({pp.stuck_minutes.sum() / pp.hr_minutes.sum():.2%})")
    q = hit.stuck_pct.quantile([.25, .5, .75]).round(1).tolist()
    print(f"among affected patients, % of their minutes stuck: median {q[1]}  (IQR {q[0]}-{q[2]})  max {hit.stuck_pct.max()}")
    for c in (1, 5, 10, 20):
        print(f"  patients with > {c}% of minutes stuck: {(pp.stuck_pct > c).sum()}")
    print("\nshare of all minutes by run length (minutes):")
    print(pd.read_csv(OUT / "run_lengths.csv").to_string(index=False))
    print("\nlongest runs:")
    print(runs.head(10)[["p_id", "start", "end", "minutes", "bpm", "raw_rows"]].to_string(index=False))
    print(f"\nwritten: {OUT}")
