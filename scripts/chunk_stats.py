"""When does the next reading come? The numbers behind the gap-filling plan.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/chunk_stats.py

For HRV and heart rate, on the training patients of seed 0 only: the minutes from each
reading to the next, and, for each candidate cut-off, what the chunks look like. A chunk
is a run of readings where each next reading comes within the cut-off; walking a
patient's timeline from the first reading, a longer wait ends one chunk and starts the
next. A chunk is usable when the longest hidden run (K) fits with K/2 readings each side.
Writes <data>/reports/eda/chunks.json: cohort totals only, no patient id.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import PROCESSED_DIR, REPORTS_DIR  # noqa: E402
from wearable.splits import nested_split  # noqa: E402

K = 12                                      # longest hidden run, in readings
MIN_LEN = 2 * K                             # usable chunk: K hidden + K/2 each side
SIGNALS = {"hrv": ("{}_processed.csv", "hrvValue", range(10, 31), 20, 60),
           "hr": ("{}__hr_processed.csv", "hr", range(1, 6), 2, 10)}


def waits(path: Path, col: str) -> np.ndarray:
    """Minutes from each of one patient's readings to the next."""
    d = pd.read_csv(path, usecols=["createdTime", col]).dropna(subset=[col])
    t = pd.to_datetime(d["createdTime"]).sort_values()
    return np.diff(t.values).astype("timedelta64[s]").astype(float) / 60


def chunks(w: np.ndarray, cut: float) -> np.ndarray:
    """Chunk lengths in readings: a wait over the cut-off starts a new chunk."""
    breaks = np.flatnonzero(w > cut)
    edges = np.concatenate([[0], breaks + 1, [len(w) + 1]])
    return np.diff(edges)


def main() -> None:
    lab = pd.read_csv(PROCESSED_DIR / "labels_pass1.csv")
    train = sorted(nested_split(lab, 0).query("split == 'train'")["p_id"])
    out = {"patients": len(train), "K": K, "min_len": MIN_LEN, "signals": {}}
    for sig, (pat, col, cuts, pick, top) in SIGNALS.items():
        per = {p: waits(f, col) for p in train if (f := PROCESSED_DIR / pat.format(p)).exists()}
        per = {p: w for p, w in per.items() if len(w)}
        allw = np.concatenate(list(per.values()))
        hist = [int((np.round(allw) == m).sum()) for m in range(1, top + 1)]
        rows = []
        for c in cuts:
            L = [chunks(w, c) for w in per.values()]
            use = [l[l >= MIN_LEN] for l in L]
            n_read = sum(len(w) + 1 for w in per.values())
            gaps = np.concatenate([w[w > c] for w in per.values()])
            ul = np.concatenate(use)
            rows.append({"cut": c, "within": float((allw <= c).mean()),
                         "chunks": int(sum(len(l) for l in L)), "usable": int(len(ul)),
                         "patients": int(sum(len(u) > 0 for u in use)),
                         "readings_in_usable": float(ul.sum() / n_read),
                         "median_len": float(np.median(ul)) if len(ul) else None,
                         "median_gap_min": float(np.median(gaps)) if len(gaps) else None,
                         "per_patient_median": float(np.median([len(u) for u in use]))})
        out["signals"][sig] = {"patients": len(per), "waits": int(len(allw)), "hist": hist,
                               "over": int((np.round(allw) > top).sum()), "pick": pick,
                               "cuts": rows}
    f = REPORTS_DIR / "eda" / "chunks.json"
    f.write_text(json.dumps(out, indent=1))
    for s, v in out["signals"].items():
        r = next(x for x in v["cuts"] if x["cut"] == v["pick"])
        print(f"{s}: {v['patients']} patients, {v['waits']:,} waits; cut {r['cut']} min -> "
              f"{r['within']:.1%} within, {r['usable']:,} usable chunks in {r['patients']} patients, "
              f"{r['readings_in_usable']:.1%} of readings, median {r['median_len']:.0f} readings")


if __name__ == "__main__":
    main()
