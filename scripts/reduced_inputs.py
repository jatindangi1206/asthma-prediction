"""Reduced-variable experiments: the day numbers, the four path-7 vectors and their balancing.

    WEARABLE_DATA=data/aiims python -m scripts.reduced_inputs          # build + balance
    python -m scripts.reduced_inputs check                             # self-check, no data

Writes data/aiims_reduced/ (day.parquet, vectors_<encoder>.npz, balance.json). Trains nothing.
Balancing: each vector is divided by ONE number, the median distance between two days of the
TRAINING patients, so its direction never changes. Dividing by the median length instead was
tried and is reported beside it: embeddings of any two days are nearly parallel, so equal
lengths left sleep and steps with 5-7x the say of heart rate and HRV.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("data/aiims_reduced")
STAGES = ("light_sleep", "deep_sleep", "almost_awake")
SEEDS, TEST = range(5), 0.20


def sleep_vector(stages, total):
    """Direction = mix of (light, deep, almost awake); length = total sleep minutes."""
    s, t = np.asarray(stages, float), np.asarray(total, float)
    n = np.linalg.norm(s, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = s / n[:, None] * t[:, None]
    v[t == 0] = 0.0                       # worn, no sleep seen
    return v                              # sleep without stages, or no record: blank


def rem_minutes(stages, total):
    """REM = total sleep - (light + deep + almost awake): the sleep no stage explains.

    The export writes 0, never a blank, for a stage it did not record, so 0 means "not
    present". Two or more stages not present -> blank. Stages adding up to more than the
    total -> blank (overlapping records). No sleep at all -> 0.
    """
    s, t = np.asarray(stages, float), np.asarray(total, float)
    r = np.round(t - s.sum(axis=1), 6)
    r[((s == 0).sum(axis=1) >= 2) | (r < 0)] = np.nan
    r[t == 0] = 0.0
    return r


def gap(v, rows, seed=0, pairs=20000):
    """Typical (median) distance between two different days drawn from `rows`."""
    ok = np.flatnonzero(rows & np.isfinite(v).all(axis=1))
    a, b = np.random.default_rng(seed).choice(ok, (2, pairs))
    keep = a != b
    return float(np.median(np.linalg.norm(v[a[keep]] - v[b[keep]], axis=1)))


def length(v, rows):
    """Typical (median) length, all-zero days left out."""
    n = np.linalg.norm(v[rows], axis=1)
    return float(np.median(n[np.isfinite(n) & (n > 0)]))


def check():
    v = sleep_vector([[180, 110, 10], [0, 0, 0], [0, 0, 0], [np.nan] * 3], [400, 0, 50, np.nan])
    assert np.allclose(np.linalg.norm(v[0]), 400) and np.allclose(v[0] / v[0][0], [1, 110 / 180, 10 / 180])
    assert (v[1] == 0).all() and np.isnan(v[2:]).all()
    rem = rem_minutes([[180, 110, 10], [180, 110, 0], [180, 0, 0], [30, 30, 5], [30, 20, 10], [0, 0, 0],
                       [np.nan] * 3], [400, 400, 400, 60, 60, 0, np.nan])
    assert np.array_equal(rem, [100, 110, np.nan, np.nan, 0, 0, np.nan], equal_nan=True)
    x = np.array([[3., 4.], [6., 8.], [0., 0.], [300., 400.]])
    tr = np.array([1, 1, 1, 0], bool)
    assert length(x, tr) == 7.5           # test row and zero row ignored
    g = gap(x, tr)
    assert g in (5.0, 10.0) and np.isclose(gap(x / g, tr), 1.0)   # test row never drawn
    print("reduced_inputs self-check: PASS")


def load(ch):
    from wearable.config import processed_files, processed_pid
    fs = []
    for f in processed_files(ch):
        d = pd.read_csv(f, encoding="utf-8-sig", parse_dates=["createdTime"])
        d["p_id"] = str(processed_pid(f))
        fs.append(d)
    d = pd.concat(fs, ignore_index=True)
    d["date"] = d["createdTime"].dt.normalize()
    return d


def main():
    from wearable.config import CHANNELS
    from wearable.steps import join
    from wearable.steps.encode import _windows
    from wearable import registry
    from wearable.splits import patient_split
    OUT.mkdir(parents=True, exist_ok=True)
    ID = ["p_id", "date"]
    lab = join._read_labels()
    y = join._labels("detection", lab, "any")
    on = join._labels("onset", lab, "any")
    y = y.merge(on[[*ID, "y"]].rename(columns={"y": "onset"}), on=ID, how="left")
    day = y[[*ID, "y", "onset", "event", "group"]].copy()

    def add(s):
        nonlocal day
        day = day.merge(s.reset_index(), on=ID, how="left", validate="1:1")

    for ch in ("hr", "hrv"):
        g = load(ch).groupby(ID)[CHANNELS[ch]].agg(["median", "mean", "count"])
        g = g[g["count"] > 0]
        g["norm"] = g["mean"] / g["count"]
        add(g.add_prefix(f"{ch}_"))
    add(load("sleep_active").groupby(ID)["sleep_active"].sum(min_count=1).rename("sleep_total"))
    for s in STAGES:
        add(load(s).groupby(ID)[s].sum(min_count=1).rename(s))
    slept = day["sleep_total"].notna()
    for s in STAGES:                      # a recorded day with no such stage is 0, not unknown
        day.loc[slept, s] = day.loc[slept, s].fillna(0.0)
    day["rem"] = rem_minutes(day[list(STAGES)], day["sleep_total"])
    seen = load("steps_active").groupby(ID)["steps_active"].count().rename("_seen")
    add(seen[seen > 0])
    add(load("steps").groupby(ID)["steps"].sum(min_count=1).rename("steps_total"))
    w = day["_seen"].notna()
    day.loc[w, "steps_total"] = day.loc[w, "steps_total"].fillna(0.0)
    day = day.drop(columns="_seen")
    day.to_parquet(OUT / "day.parquet")

    strata = join._strata(lab)
    universe = sorted(lab["p_id"].unique())
    test = {}
    for s in SEEDS:
        sp = patient_split(universe, s, TEST, strata)
        test[s] = day["p_id"].isin(sp.loc[sp["split"] == "test", "p_id"]).to_numpy()

    base = {"sleep": sleep_vector(day[list(STAGES)], day["sleep_total"]),
            "sleep5": day[["sleep_total", *STAGES, "rem"]].to_numpy(float),      # experiment 2
            "steps": day[["steps_total"]].to_numpy(float),
            "hr_norm": day[["hr_norm"]].to_numpy(float), "hrv_norm": day[["hrv_norm"]].to_numpy(float)}
    rep = {"n_days": len(day), "n_patients": int(day.p_id.nunique()), "split": [], "enc": {}}
    for s, te in test.items():
        row = {"seed": s, "train_p": int(day.p_id[~te].nunique()), "test_p": int(day.p_id[te].nunique())}
        for t in ("y", "onset"):
            for k, m in (("train", ~te), ("test", te)):
                row[f"{t}_{k}"] = int(day.loc[m, t].sum())
        rep["split"].append(row)
    rep["blank"] = {k: float(np.isnan(v).any(axis=1).mean()) for k, v in base.items()}
    rep["zero"] = {k: float((v == 0).all(axis=1).mean()) for k, v in base.items()}
    rep["sleep_no_stage"] = int(((day.sleep_total > 0) & (day[list(STAGES)].sum(axis=1) == 0)).sum())

    for enc in ("mantis", "moment"):
        vec = dict(base)
        spec = registry.get("encoders", enc)
        for ch in ("hr", "hrv"):
            index, series = _windows(ch, 1, 512, stat="median")
            e = np.asarray(spec.entry()(series, **spec.params(), profile=512, signal=ch), np.float32)
            t = index.astype({"p_id": str}).assign(_i=range(len(index)))
            at = day[ID].merge(t, on=ID, how="left")["_i"]
            v = np.full((len(day), e.shape[1]), np.nan, np.float32)
            v[at.notna()] = e[at.dropna().astype(int)]
            vec[ch] = v
        np.savez(OUT / f"vectors_{enc}.npz", **vec)
        r = {}
        for k, v in vec.items():
            c, te = [gap(v, ~test[s]) for s in SEEDS], test[0]
            n = length(v, ~te)
            r[k] = {"dim": int(v.shape[1]), "scale": c, "length": n,
                    "blank": float(np.isnan(v).any(axis=1).mean()),
                    "gap_raw": gap(v, te), "gap_by_length": gap(v / n, te), "gap_balanced": gap(v / c[0], te)}
        rep["enc"][enc] = r
    (OUT / "balance.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    check() if sys.argv[1:] == ["check"] else main()
