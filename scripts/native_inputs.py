"""Build the native full-time-series inputs (STraTS, Raindrop, GRU-D, Neural CDE). No training.

    WEARABLE_DATA=data/aiims taskset -c 2-39 .venv/bin/python scripts/native_inputs.py

Writes under <data>/model_inputs/native/ (patient ids inside: local only, never commit):
  canonical/events.parquet  every raw export row, as recorded, with validity flags
  store/tokens.parquet      the valid observations the models get (wearable/native.py)
  shared/windows.parquet    one row per scoreable day: targets, splits per seed, static block
  shared/static.parquet     the clinical table with the date each value became known
  shared/norm_stats.json    per seed: mean/std/median/IQR of each variable, TRAINING patients only
  example/                  one real window, de-identified, in all four formats
  quality/                  per patient x signal and per window counts; checks.txt
  manifest.json             how it was made

The rules are the existing ones (wearable/cleaning.py, sources.aiims_*): HR valid in
HR_VALID, temperature in TEMP_VALID, HRV untouched, a reading in a minute without a valid
HR is not worn, a re-uploaded chunk keeps its largest report, a step chunk under
STEP_GHOST_BELOW is ghost data. Labels, splits and the static block come from the
pipeline's own functions, so they are the ones the current experiments use.
"""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from wearable import clinical, native, sources
from wearable.config import (AIIMS_EXPORT_DIR, DATA, HR_VALID, LABELS_CSV, SEEDS, STATIC,
                             STEP_GHOST_BELOW, TEMP_VALID, TEST_FRACTION)
from wearable.native import VARS, UNITS, DAY
from wearable.splits import patient_split
from wearable.steps.join import _labels, _strata      # scripts may import a step (CLAUDE.md)

OUT = DATA / "model_inputs" / "native"
NO_BLOCK = "_no_hrv_block"      # the variant without the HRV 120-129 readings
FMT = "%Y-%m-%dT%H:%M:%S"
# raw file -> (time column, end column, {signal: value column}, unit)
FILES = {"heartrate": ("logDateTime", None, {"hr": "lastRate"}),
         "hrv": ("createdTime", None, {"hrv": "hrvValue"}),
         "temperature": ("createdTime", None, {"temp": "temperature"}),
         "spo2": ("createdTime", None, {"spo2": "spo2Value"}),
         "steps": ("logDateTime", "logEndTime", {"steps": "steps"}),
         "sleep": ("logDateTime", "logEndTime", {"sleep_light": "lightSleep",
                                                 "sleep_deep": "deepSleep",
                                                 "sleep_awake": "almostAwake"})}
SIGNAL_UNIT = {**UNITS, "spo2": "%"}
POINT = ("hr", "hrv", "temp", "spo2")


def canonical(item) -> pd.DataFrame:
    """Every row of one patient's export, as recorded, plus `valid` and the reason if not."""
    pid, folder = item
    parts = []
    for vital, (tc, ec, cols) in FILES.items():
        path = AIIMS_EXPORT_DIR / folder / vital / f"{folder}_{vital}.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path, dtype=str)
        for sig, vc in cols.items():
            parts.append(pd.DataFrame({
                "signal": sig,
                "time": pd.to_datetime(d[tc].str[:19], format=FMT, errors="coerce"),
                "end": pd.to_datetime(d[ec].str[:19], format=FMT, errors="coerce") if ec else pd.NaT,
                "utc_offset": d[tc].str[23:],
                "value": pd.to_numeric(d[vc], errors="coerce"),
                "source": vital, "raw_row": np.arange(len(d), dtype=np.int32)}))
    if not parts:
        return pd.DataFrame()
    c = pd.concat(parts, ignore_index=True)
    c.insert(0, "p_id", pid)
    c["unit"] = c["signal"].map(SIGNAL_UNIT)
    c["reason"] = ""
    interval = c["end"].notna() | c["source"].isin(["steps", "sleep"])
    bad = c["time"].isna() | c["value"].isna() | (interval & c["end"].isna())
    c.loc[bad, "reason"] = "unparseable"
    c.loc[c.reason.eq("") & interval & (c["end"] < c["time"]), "reason"] = "end_before_start"

    # level signals: the minute's mean is what the cleaning thresholds
    c["minute"] = c["time"].dt.floor("min")
    for sig, (lo, hi) in (("hr", HR_VALID), ("temp", TEMP_VALID)):
        m = c.reason.eq("") & c.signal.eq(sig)
        mean = c[m].groupby("minute")["value"].transform("mean")
        c.loc[mean.index[~mean.between(lo, hi)], "reason"] = "out_of_range"
    worn = np.sort(native.minutes(c.loc[c.reason.eq("") & c.signal.eq("hr"), "minute"].unique()))

    # intervals: one report per (signal, start, end) -- the largest -- then ghost steps
    iv = c.reason.eq("") & interval
    g = c[iv].groupby(["signal", "time", "end"])["value"]
    keep = c[iv].index.isin(g.idxmax())
    c.loc[c[iv].index[~keep], "reason"] = "reupload"
    c.loc[c.reason.eq("") & c.signal.eq("steps") & (c["value"] < STEP_GHOST_BELOW), "reason"] = "ghost_steps"

    # worn: a point needs a valid HR in its minute; an interval at least one in its span
    pt = c.reason.eq("") & c.signal.isin(["hrv", "temp", "spo2"])
    if pt.any():
        off = ~np.isin(native.minutes(c.loc[pt, "minute"]), worn)
        c.loc[c[pt].index[off], "reason"] = "not_worn"
    iv = c.reason.eq("") & interval
    if iv.any():
        s = native.minutes(c.loc[iv, "time"].dt.floor("min"))
        e = np.maximum(native.minutes(c.loc[iv, "end"].dt.floor("min")), s + 1)
        n = np.searchsorted(worn, e) - np.searchsorted(worn, s)
        c.loc[c[iv].index[n == 0], "reason"] = "not_worn"
    c["valid"] = c["reason"].eq("")
    c["dup_minute"] = c.duplicated(["signal", "minute"], keep=False) & c.signal.isin(POINT)
    return c.drop(columns="minute")


def tokens(c: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Valid canonical rows -> (t, var, value), and how many interval collisions were merged."""
    v = c[c["valid"] & c["signal"].isin(VARS)]
    vid = {k: i for i, k in enumerate(VARS)}
    pts = v[v["signal"].isin(POINT)]
    p = (pts.assign(t=native.minutes(pts["time"].dt.floor("min")))
         .groupby(["t", "signal"], as_index=False)["value"].mean())
    iv = v[~v["signal"].isin(POINT)]
    s, e = native.minutes(iv["time"].dt.floor("min")), native.minutes(iv["end"].dt.floor("min"))
    tm = np.maximum(s, e - 1)
    rows = [pd.DataFrame({"t": tm, "signal": iv["signal"].to_numpy(), "value": iv["value"].to_numpy()})]
    for sig, dur in (("sleep_light", "sleep_dur"),):   # step chunks are always 10 min: no steps_dur
        m = (iv["signal"] == sig).to_numpy()
        rows.append(pd.DataFrame({"t": tm[m], "signal": dur, "value": (e - s)[m].astype(float)}))
    i = pd.concat(rows, ignore_index=True)
    collisions = int(i.duplicated(["t", "signal"]).sum())
    i = i.groupby(["t", "signal"], as_index=False)["value"].max()   # overlapping chunks: the larger
    out = pd.concat([p, i], ignore_index=True)
    out["var"] = out["signal"].map(vid).astype(np.int8)
    out = out.sort_values(["t", "var"], kind="stable")
    return out[["t", "var", "value"]].astype({"t": np.int64, "value": np.float32}), collisions


def build_patient(item):
    c = canonical(item)
    if c.empty:
        return item[0], c, pd.DataFrame(columns=["t", "var", "value"]), 0
    t, n = tokens(c)
    return item[0], c, t, n


def store_of(tok: pd.DataFrame) -> dict:
    return {pid: {"t": g["t"].to_numpy(), "var": g["var"].to_numpy(), "value": g["value"].to_numpy()}
            for pid, g in tok.groupby("p_id", sort=False)}


def window_counts(win: pd.DataFrame, store: dict, days=7) -> pd.DataFrame:
    """Per window: observations of each variable and minutes with any observation."""
    rows = []
    for pid, w in win.groupby("p_id", sort=False):
        p = store.get(pid, {"t": np.array([], np.int64), "var": np.array([], np.int8)})
        se = np.array([native.bounds(a, days) for a in w["anchor"]])
        out = {"window_id": w["window_id"].to_numpy()}
        for k, name in enumerate(VARS):
            tv = p["t"][p["var"] == k]
            out[f"n_{name}"] = np.searchsorted(tv, se[:, 1]) - np.searchsorted(tv, se[:, 0])
        u = np.unique(p["t"])
        out["n_rows"] = np.searchsorted(u, se[:, 1]) - np.searchsorted(u, se[:, 0])
        rows.append(pd.DataFrame(out))
    return pd.concat(rows, ignore_index=True)


def split80(lab: pd.DataFrame, seed: int) -> pd.DataFrame:
    """For these models (decision of 22 Dec): every patient, external set included, split 80:20 into
    train / test by the pipeline's own rule (`join`'s non-nested path: patient_split on the
    detection strata, group x has an exacerbation day, seeded)."""
    strata = _strata(lab)
    return patient_split(strata, seed, TEST_FRACTION, strata=strata)


def windows(lab: pd.DataFrame) -> pd.DataFrame:
    """One row per scoreable day, with both tasks' targets exactly as `join` builds them."""
    det = _labels("detection", lab, "hrv").rename(columns={"y": "y_detection", "event": "event_detection"})
    ons = _labels("onset", lab, "hrv").rename(columns={"y": "y_onset", "event": "event_onset"})
    w = det.merge(ons.drop(columns="group"), on=["p_id", "date"], how="outer")
    w["group"] = w["group"].fillna(w["p_id"].map(lab.groupby("p_id")["group"].first()))
    w["detection_valid"], w["onset_valid"] = w["y_detection"].notna(), w["y_onset"].notna()
    for s in SEEDS:
        w = w.merge(split80(lab, s)[["p_id", "split"]].rename(columns={"split": f"split_seed{s}"}),
                    on="p_id", how="left")
    w = w.merge(clinical.block(w[["p_id", "date"]], STATIC), on=["p_id", "date"], how="left")
    w = w.rename(columns={"date": "anchor"}).sort_values(["p_id", "anchor"]).reset_index(drop=True)
    w.insert(0, "window_id", w["p_id"] + "_" + w["anchor"].dt.strftime("%Y%m%d"))
    a = w["anchor"]
    w.insert(3, "window_start", a - pd.Timedelta(days=6))
    w.insert(4, "window_end", a + pd.Timedelta(days=1))
    return w


def stats(values: np.ndarray) -> dict:
    if len(values) == 0:
        return {"n": 0, "mean": None, "std": None, "median": None, "q25": None, "q75": None}
    q = np.percentile(values, [25, 50, 75])
    return {"n": int(len(values)), "mean": float(values.mean()), "std": float(values.std()),
            "median": float(q[1]), "q25": float(q[0]), "q75": float(q[2])}


def norm_stats(tok, win, lab):
    """Per seed, from that seed's TRAINING patients only (their whole recordings)."""
    out = {}
    static_cols = clinical.STATIC[STATIC]
    for s in SEEDS:
        roles = split80(lab, s)
        train = set(roles.loc[roles["split"] == "train", "p_id"])
        t = tok[tok["p_id"].isin(train)]
        out[f"seed{s}"] = {
            "train_patients": sorted(train),
            "vars": {v: stats(t.loc[t["var"] == k, "value"].to_numpy(float)) for k, v in enumerate(VARS)},
            "static": {c: stats(win.loc[win["p_id"].isin(train), c].dropna().to_numpy(float))
                       for c in static_cols}}
    return out


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main():
    for d in ("canonical", "store", "shared", "example", "quality"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"], dtype={"p_id": str, "episode": str,
                                                               "onset_id": str, "group": str})
    folders = sources._export_folders()
    items = sorted((p, folders[p]) for p in lab["p_id"].unique() if p in folders)
    with ProcessPoolExecutor(36) as ex:
        res = list(ex.map(build_patient, items))
    canon = pd.concat([c for _, c, _, _ in res if len(c)], ignore_index=True)
    tok = pd.concat([t.assign(p_id=p) for p, _, t, _ in res], ignore_index=True)
    tok = tok[["p_id", "t", "var", "value"]]
    collisions = {p: n for p, _, _, n in res}
    for col in ("p_id", "signal", "utc_offset", "unit", "source", "reason"):
        canon[col] = canon[col].astype("category")
    canon.to_parquet(OUT / "canonical" / "events.parquet", index=False)
    tok.to_parquet(OUT / "store" / "tokens.parquet", index=False)

    win = windows(lab)
    store = store_of(tok)
    win = win.merge(window_counts(win, store), on="window_id", how="left")
    win.to_parquet(OUT / "shared" / "windows.parquet", index=False)
    st = clinical.table()
    st.columns = [f"{a}__{b}" for a, b in st.columns]
    st.rename_axis("p_id").reset_index().to_parquet(OUT / "shared" / "static.parquet", index=False)
    ns = norm_stats(tok, win, lab)
    (OUT / "shared" / "norm_stats.json").write_text(json.dumps(ns, indent=1))
    (OUT / "shared" / "vars.json").write_text(json.dumps(
        {"vars": list(VARS), "units": UNITS, "static": clinical.STATIC[STATIC]}, indent=1))

    quality(canon, tok, win, collisions)
    checks = validate(canon, tok, win, store, lab, ns)
    example(canon, store, win, ns)

    # Variant: every HRV reading of 120-129 (the device's block) removed outright; nothing else changes.
    # Same canonical table, windows, labels and splits; its own store, counts and training statistics.
    tv = tok[~((tok["var"] == VARS.index("hrv")) & tok["value"].between(120, 129))]
    tv.to_parquet(OUT / "store" / f"tokens{NO_BLOCK}.parquet", index=False)
    sv = store_of(tv)
    counts = [f"n_{v}" for v in VARS] + ["n_rows"]
    wv = win.drop(columns=counts).merge(window_counts(win, sv), on="window_id", how="left")
    wv.to_parquet(OUT / "shared" / f"windows{NO_BLOCK}.parquet", index=False)
    nv = norm_stats(tv, wv, lab)
    (OUT / "shared" / f"norm_stats{NO_BLOCK}.json").write_text(json.dumps(nv, indent=1))
    checks_v = validate(canon, tv, wv, sv, lab, nv, drop_block=True)
    removed = len(tok) - len(tv)
    print(f"\n{NO_BLOCK[1:]}: {removed:,} HRV readings removed "
          f"({100 * removed / (tok['var'] == VARS.index('hrv')).sum():.1f} % of HRV); windows with no HRV "
          f"{100 * (win['n_hrv'] == 0).mean():.1f} % -> {100 * (wv['n_hrv'] == 0).mean():.1f} %")
    checks = {**checks, **{f"[{NO_BLOCK[1:]}] {k}": ok for k, ok in checks_v.items()}}
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (OUT / "manifest.json").write_text(json.dumps({
        "built_by": "scripts/native_inputs.py", "git_rev": rev,
        "code": {"scripts/native_inputs.py": sha(__file__), "wearable/native.py": sha(native.__file__)},
        "inputs": {"export": str(AIIMS_EXPORT_DIR), "labels": str(LABELS_CSV), "labels_sha": sha(LABELS_CSV)},
        "rules": {"HR_VALID": HR_VALID, "TEMP_VALID": TEMP_VALID, "STEP_GHOST_BELOW": STEP_GHOST_BELOW,
                  "STATIC": STATIC, "window_days": 7, "onset_horizon": 3, "validity": "hrv (= the `sample` column)"},
        "counts": {"patients": int(win["p_id"].nunique()), "windows": len(win),
                   "canonical_rows": len(canon), "tokens": len(tok), f"tokens{NO_BLOCK}": len(tv)},
        "variants": {"as_is": "store/tokens.parquet, shared/windows.parquet, shared/norm_stats.json",
                     NO_BLOCK[1:]: f"store/tokens{NO_BLOCK}.parquet, shared/windows{NO_BLOCK}.parquet, "
                                   f"shared/norm_stats{NO_BLOCK}.json: HRV readings 120-129 removed"},
        "checks_failed": [k for k, ok in checks.items() if not ok]}, indent=1))
    print(f"\n{len(canon):,} canonical rows, {len(tok):,} tokens, {len(win):,} windows -> {OUT}")


# ---------------------------------------------------------------------------
def quality(canon, tok, win, collisions):
    q = OUT / "quality"
    by = canon.groupby(["p_id", "signal"], observed=True)
    ps = pd.DataFrame({"raw_rows": by.size(), "valid_rows": by["valid"].sum()})
    reasons = canon.groupby(["p_id", "signal", "reason"], observed=True).size().unstack(fill_value=0)
    ps = ps.join(reasons.drop(columns="", errors="ignore").add_prefix("dropped_"))
    t = tok.assign(signal=tok["var"].map(dict(enumerate(VARS))))
    gap = t.groupby(["p_id", "signal"])["t"].apply(lambda x: float(np.median(np.diff(x))) if len(x) > 1 else np.nan)
    ps = ps.join(t.groupby(["p_id", "signal"]).size().rename("tokens")).join(gap.rename("median_gap_min"))
    ps = ps.reset_index()
    ps.to_csv(q / "per_patient_signal.csv", index=False)
    win.drop(columns=[c for c in win.columns if c.startswith("st_")]).to_csv(q / "per_window.csv", index=False)

    # cohort table: rows at each stage, by signal
    sig = canon.groupby("signal", observed=True)
    cohort = pd.DataFrame({"patients_with_any": sig["p_id"].nunique(), "raw_rows": sig.size(),
                           "valid_rows": sig["valid"].sum()})
    cohort = cohort.join(canon.groupby(["signal", "reason"], observed=True).size().unstack(fill_value=0)
                         .drop(columns="", errors="ignore").add_prefix("dropped_"))
    cohort = cohort.join(t.groupby("signal").size().rename("tokens"), how="outer")
    gaps = (t.sort_values(["p_id", "signal", "t"]).groupby(["p_id", "signal"])["t"].diff())
    cohort = cohort.join(gaps.groupby(t["signal"]).median().rename("median_gap_min"))
    cohort = cohort.join(gaps.groupby(t["signal"]).quantile(0.9).rename("p90_gap_min"))
    L = 7 * DAY
    for v in VARS:
        cohort.loc[v, "window_obs_median"] = win[f"n_{v}"].median()
        cohort.loc[v, "window_minutes_observed_pct"] = round(100 * (win[f"n_{v}"] / L).median(), 2) \
            if v in POINT else np.nan
        cohort.loc[v, "windows_with_none_pct"] = round(100 * (win[f"n_{v}"] == 0).mean(), 1)
    cohort.to_csv(q / "by_signal.csv")
    wl = win[["n_rows", *[f"n_{v}" for v in VARS]]].describe(percentiles=[.1, .5, .9]).T
    tot =win[[f"n_{v}" for v in VARS]].sum(axis=1)
    wl.loc["tokens_total"] = tot.describe(percentiles=[.1, .5, .9])
    wl.to_csv(q / "window_lengths.csv")
    pd.Series(collisions, name="interval_collisions_merged").to_csv(q / "collisions.csv")
    print(cohort.to_string())
    print(wl.round(1).to_string())


def validate(canon, tok, win, store, lab, ns, drop_block=False) -> dict:
    """The automatic checks. Every one is recorded, pass or fail."""
    rng = np.random.default_rng(0)
    ck, notes = {}, []
    ck["timezone: every row +05:30"] = set(canon["utc_offset"].dropna().unique()) == {"+05:30"}
    ck["tokens chronological per patient"] = bool(tok.groupby("p_id")["t"].apply(
        lambda x: (np.diff(x.to_numpy()) >= 0).all()).all())
    hv = tok[tok["var"] == VARS.index("hrv")]
    d = hv.groupby("p_id")["t"].diff()
    same = hv.groupby("p_id")["value"].diff() == 0
    # a copy-forward puts the SAME value on the following minutes: a run of 3+ on consecutive minutes
    run = (d == 1) & same
    ck["HRV: no copy-forward run (same value on 3+ consecutive minutes)"] = \
        int((run & run.groupby(hv["p_id"]).shift(fill_value=False)).sum()) == 0
    near = (d < 10) & same
    notes.append(f"HRV: {int(near.sum())} pairs of separate export rows carry the same value < 10 min apart "
                 f"(gaps {d[near].value_counts().to_dict()}); kept as recorded")
    vh_ = canon[canon["valid"] & canon["signal"].eq("hrv")]
    notes.append(f"HRV gaps between tokens: <5 min {int((d < 5).sum())} (separate raw rows with different "
                 f"values), ==10 min {100 * (d == 10).mean():.1f}%, median {d.median():.0f} min; "
                 f"{len(vh_) - len(hv)} valid raw rows have no token of their own (averaged into their minute, "
                 f"the existing per-minute rule{', or removed as 120-129' if drop_block else ''})")
    vh = canon[canon["valid"] & canon["signal"].eq("hrv")]
    hm = vh.assign(m=vh["time"].dt.floor("min")).groupby(["p_id", "m"], observed=True)["value"].mean()
    if drop_block:
        hm = hm[~hm.between(120, 129)]
        ck["no HRV reading of 120-129 left"] = not hv["value"].between(120, 129).any()
    ck["HRV tokens == valid HRV minutes" + (" outside 120-129" if drop_block else "")] = len(hv) == len(hm)
    for v in ("hr", "temp"):
        vv = canon[canon["valid"] & canon["signal"].eq(v)]
        ck[f"{v} tokens == valid {v} minutes"] = (tok["var"] == VARS.index(v)).sum() == \
            vv.assign(m=vv["time"].dt.floor("min")).drop_duplicates(["p_id", "m"]).shape[0]
    iv = canon[canon["valid"] & canon["end"].notna()]
    # windows: same targets as the existing join artifacts
    for task, path in (("detection", "detection_7d"), ("onset", "onset_7d")):
        f = DATA / "model_inputs" / "by_path" / "01_day_numbers" / path
        if not (f / "train.csv").exists():
            notes.append(f"{task}: no existing join artifact at {f} to compare")
            continue
        j = pd.concat([pd.read_csv(f / x, usecols=["p_id", "date", "y", "event"], dtype={"event": str},
                                   parse_dates=["date"]) for x in ("train.csv", "test.csv")])
        mine = win[win[f"{task}_valid"] & win["p_id"].isin(set(j["p_id"]))]
        mine = mine[["p_id", "anchor", f"y_{task}", f"event_{task}"]].set_axis(["p_id", "date", "y", "event"], axis=1)
        a = mine.assign(event=mine["event"].fillna("")).astype({"y": int}).sort_values(["p_id", "date"]).reset_index(drop=True)
        b = j.assign(event=j["event"].fillna("")).astype({"y": int}).sort_values(["p_id", "date"]).reset_index(drop=True)
        ck[f"{task}: rows, y and event identical to the existing join (its patients)"] = a.equals(b)
        notes.append(f"{task}: mine {len(a)} rows / {a['y'].sum()} positive; join {len(b)} / {b['y'].sum()}")
    # splits
    strata = pd.Series(_strata(lab), name="stratum")
    w = win.groupby("p_id")[[f"split_seed{s}" for s in SEEDS]].first().join(strata)
    ck["every patient in train or test, none held out"] = bool(w[[f"split_seed{s}" for s in SEEDS]].isin(["train", "test"]).all().all())
    ck["test = 20 % of each stratum (group x exacerbator), every seed"] = all(
        (g[f"split_seed{s}"] == "test").sum() == int(len(g) * TEST_FRACTION + 0.5)
        for s in SEEDS for _, g in w.groupby("stratum"))
    ck["each patient in exactly one set per seed"] = bool(
        (win.groupby("p_id")[[f"split_seed{s}" for s in SEEDS]].nunique() == 1).all().all())
    for s in SEEDS:
        tr = set(ns[f"seed{s}"]["train_patients"])
        other = set(win.loc[win[f"split_seed{s}"] != "train", "p_id"])
        ck[f"seed {s}: normalisation fitted on training patients only"] = not (tr & other)
    # window integrity and the four formats agree, on 400 random windows + every positive
    pick = pd.concat([win.sample(400, random_state=0),
                      win[(win["y_detection"] == 1) | (win["y_onset"] == 1)]]).drop_duplicates("window_id")
    bad_bounds = bad_fmt = bad_count = 0
    for _, r in pick.iterrows():
        p = store[r["p_id"]]
        t, var, val, L = native.window(p, r["anchor"])
        bad_bounds += int(((t < 0) | (t >= L)).any())
        cnt = np.bincount(var, minlength=native.V)
        bad_count += int(any(cnt[k] != r[f"n_{v}"] for k, v in enumerate(VARS)))
        s_, rd, g, nc = (native.strats(p, r["anchor"]), native.raindrop(p, r["anchor"]),
                         native.grud(p, r["anchor"]), native.ncde(p, r["anchor"])["x"])
        same = (np.array_equal(np.bincount(s_["varis"], minlength=native.V), cnt)
                and np.array_equal(rd["M"].sum(0), cnt) and np.array_equal(g["M"].sum(0), cnt)
                and np.array_equal((~np.isnan(nc[:, 1:1 + native.V])).sum(0), cnt)
                and np.allclose(np.sort(g["X"][g["M"] == 1]), np.sort(val))
                and np.allclose(np.sort(rd["X"][rd["M"] == 1]), np.sort(val))
                and len(rd["time_h"]) == r["n_rows"] == len(nc))
        bad_fmt += int(not same)
    ck[f"window bounds: every token inside [start, end) ({len(pick)} windows)"] = bad_bounds == 0
    ck["per-window counts match the window table"] = bad_count == 0
    ck["STraTS / Raindrop / GRU-D / NCDE carry identical observations"] = bad_fmt == 0
    # days ablation: a shorter window is the tail of the longer one
    r = pick.iloc[0]
    p = store[r["p_id"]]
    t7, _, v7, _ = native.window(p, r["anchor"], 7)
    t3, _, v3, _ = native.window(p, r["anchor"], 3)
    ck["3-day window == last 3 days of the 7-day window"] = np.array_equal(t7[t7 >= 4 * DAY] - 4 * DAY, t3)
    # leakage: intervals must have ended inside the window
    s = native.minutes(iv["time"].dt.floor("min"))
    e = native.minutes(iv["end"].dt.floor("min"))
    ck["interval token minute >= start and end <= token minute + 1"] = bool(
        ((np.maximum(s, e - 1) >= s) & (e <= np.maximum(s, e - 1) + 1)).all())
    ck["no window carries the day after its anchor"] = bool((win["window_end"] == win["anchor"] + pd.Timedelta(days=1)).all())
    lines = [f"{'PASS' if ok else 'FAIL'}  {k}" for k, ok in ck.items()] + [""] + notes
    (OUT / "quality" / f"checks{NO_BLOCK if drop_block else ''}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return ck


# ---------------------------------------------------------------------------
def pick_example(win):
    """The example window: a training patient's onset-positive day with every variable present,
    the one with the most heart-rate readings."""
    cand = win[(win["split_seed0"] == "train") & (win["y_onset"] == 1)
               & (win[[f"n_{v}" for v in VARS]] > 0).all(axis=1)]
    return cand.sort_values("n_hr", ascending=False).iloc[0]


def example(canon, store, win, ns):
    """One real window, de-identified (id EX1, dates as day -6 .. 0), in every format."""
    ex = OUT / "example"
    r = pick_example(win)
    pid, anchor = r["p_id"], r["anchor"]
    p = store[pid]
    s0, e0 = native.bounds(anchor)
    origin = pd.Timestamp(anchor) - pd.Timedelta(days=6)
    rel = lambda ts: [None if pd.isna(x) else f"day {(x - origin).days - 6:+d} {x:%H:%M:%S}" for x in ts]

    c = canon[canon["p_id"] == pid]
    inwin = ((c["time"] < origin + pd.Timedelta(days=7)) &
             (c["end"].fillna(c["time"]) >= origin))
    c = c[inwin].sort_values(["time", "signal"])
    out = pd.DataFrame({"time": rel(c["time"]), "end": rel(c["end"]), "signal": c["signal"].astype(str),
                        "value": c["value"], "unit": c["unit"].astype(str), "source_file": c["source"].astype(str),
                        "valid": c["valid"], "reason": c["reason"].astype(str), "dup_minute": c["dup_minute"]})
    out.to_csv(ex / "canonical_window.csv", index=False)

    stats7 = {v: ns["seed0"]["vars"][v] for v in VARS}
    fm = {"strats": native.strats(p, anchor), "raindrop": native.raindrop(p, anchor),
          "grud": native.grud(p, anchor), "ncde": native.ncde(p, anchor)}
    st_cols = clinical.STATIC[STATIC]
    static = {c_: (None if pd.isna(r[c_]) else float(r[c_])) for c_ in st_cols}
    for k, a in fm.items():
        np.savez_compressed(ex / f"{k}.npz", **a, demo=np.array([np.nan if v is None else v for v in static.values()], np.float32))
    np.savez_compressed(ex / "grud_normalised_seed0.npz", **native.grud(p, anchor, stats=stats7))

    vn = dict(enumerate(VARS))
    s = fm["strats"]
    pd.DataFrame({"minute": s["minute"], "time": [f"day {m // DAY - 6:+d} {m % DAY // 60:02d}:{m % 60:02d}" for m in s["minute"]],
                  "times_norm": s["times"], "variable": [vn[v] for v in s["varis"]], "varis": s["varis"],
                  "value": s["values"], "obs_mask": s["obs_mask"]}).to_csv(ex / "strats_tokens.csv", index=False)
    rd = fm["raindrop"]
    pd.DataFrame(np.column_stack([rd["time_h"], rd["X"], rd["M"]]),
                 columns=["time_h", *VARS, *[f"m_{v}" for v in VARS]]).to_csv(ex / "raindrop_rows.csv", index=False)
    g = fm["grud"]
    first_hrv = int(np.argmax(g["M"][:, 1]))
    sl = slice(max(0, first_hrv - 15), first_hrv + 30)
    pd.DataFrame(np.column_stack([np.arange(native.DAY * 7)[sl], g["X"][sl], g["M"][sl], g["Delta"][sl]]),
                 columns=["s_min", *VARS, *[f"m_{v}" for v in VARS], *[f"delta_{v}" for v in VARS]]
                 ).to_csv(ex / "grud_slice.csv", index=False)
    x = fm["ncde"]["x"]
    pd.DataFrame(x, columns=["time", *VARS, *[f"count_{v}" for v in VARS]]).to_csv(ex / "ncde_path.csv", index=False)
    targets = {"anchor": "day +0", "window": "day -6 00:00 to day +1 00:00 (exclusive)",
               "detection": {"valid": bool(r["detection_valid"]), "y": int(r["y_detection"])},
               "onset": {"valid": bool(r["onset_valid"]), "y": int(r["y_onset"]),
                         "meaning": "a new episode starts on day +1, +2 or +3",
                         "episode_starts_on": f"day +{(pd.Timestamp(r['event_onset'].rsplit('_', 1)[1]) - pd.Timestamp(anchor)).days}"},
               "split_seed0": r["split_seed0"], "group": r["group"]}
    (ex / "targets.json").write_text(json.dumps(targets, indent=1))
    (ex / "static.json").write_text(json.dumps({"columns": static, "rule": "clinical.block(): a value only from the day it became known"}, indent=1))
    counts = {"canonical rows touching the window": int(len(out)),
              "valid canonical rows": int(out["valid"].sum()),
              "per variable": {v: int(r[f"n_{v}"]) for v in VARS},
              "strats tokens": int(len(s["varis"])), "raindrop rows x vars": list(rd["X"].shape),
              "raindrop observed cells": int(rd["M"].sum()), "grud grid": list(g["X"].shape),
              "grud observed cells": int(g["M"].sum()), "ncde path": list(x.shape),
              "ncde observed cells": int((~np.isnan(x[:, 1:1 + native.V])).sum())}
    (ex / "counts.json").write_text(json.dumps(counts, indent=1))
    tokvar = {v: int(r[f"n_{v}"]) for v in VARS}
    by = out.groupby("signal").agg(rows_touching_window=("valid", "size"), valid=("valid", "sum"))
    by["dropped_by_existing_rules"] = by["rows_touching_window"] - by["valid"]
    by["tokens_in_window"] = [tokvar.get(s_, 0) for s_ in by.index]
    for d_ in ("sleep_dur",):
        by.loc[d_] = [np.nan, np.nan, np.nan, tokvar[d_]]
    for k in ("strats", "raindrop", "grud", "ncde"):
        by[f"{k}_observed"] = [tokvar.get(s_, 0) for s_ in by.index]
    by.to_csv(ex / "counts_by_signal.csv")
    plot(ex, out, fm, targets)
    page(ex, targets, static)
    print(json.dumps(counts, indent=1))


def page(ex, targets, static):
    """example/index.html: the picture, then the same window in every format (local only)."""
    t = lambda f, n=None, **k: (pd.read_csv(ex / f, **k).head(n) if n else pd.read_csv(ex / f, **k)) \
        .to_html(index=False, na_rep="·", float_format=lambda x: f"{x:.4g}", border=0)
    hrv_rows = pd.read_csv(ex / "strats_tokens.csv")
    first = hrv_rows.index[hrv_rows["variable"] == "hrv"][0]
    sec = [
        ("Targets and static block", f"<pre>{json.dumps(targets, indent=1)}</pre><pre>{json.dumps(static, indent=1)}</pre>"),
        ("Counts: raw rows touching the window → valid under the existing rules → what each model receives",
         t("counts_by_signal.csv")),
        ("A. Canonical events (first 40 rows; every raw row, with validity and reason)", t("canonical_window.csv", 40)),
        ("B. STraTS tokens around the first HRV reading (one row = one observation)",
         hrv_rows.iloc[max(0, first - 12):first + 14].to_html(index=False, border=0, float_format=lambda x: f"{x:.4g}")),
        ("C. Raindrop rows (first 30; one row = a minute when any sensor reported; · = not observed)",
         t("raindrop_rows.csv", 30)),
        ("D. GRU-D, 45 minutes of the 10,080-minute grid around the first HRV reading (X · M · Delta)",
         t("grud_slice.csv")),
        ("E. Neural CDE path (first 30 rows: time | values, NaN = not observed | cumulative counts)",
         t("ncde_path.csv", 30)),
    ]
    body = "".join(f"<h2>{h}</h2><div class=s>{b}</div>" for h, b in sec)
    (ex / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Native inputs example</title><style>"
        "body{font:13px system-ui;margin:16px;max-width:1500px;background:#fff;color:#222}"
        "table{border-collapse:collapse;font:11px ui-monospace,monospace}td,th{padding:2px 6px;"
        "border-bottom:1px solid #eee;text-align:right;white-space:nowrap}.s{overflow-x:auto}"
        "h2{font-size:14px;margin-top:28px}img{max-width:100%}</style>"
        "<h1>One real window, de-identified (EX1), in all four formats</h1>"
        "<p>Local file: real patient readings, never publish. Files beside this page: *.npz are the serialized "
        "tensors, *.csv the same numbers readable.</p><img src=sequence.png>" + body)


def plot(ex, out, fm, targets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = fm["grud"]
    h = np.arange(g["X"].shape[0]) / 60 - 144          # hours relative to the anchor day's 00:00
    fig, ax = plt.subplots(5, 1, figsize=(15, 9), sharex=True,
                           gridspec_kw={"height_ratios": [3, 2, 1.4, 1.4, 1.2]})
    for i, (v, col) in enumerate([("hr", "#c0392b"), ("hrv", "#2471a3"), ("temp", "#b9770e")]):
        k = native.VARS.index(v)
        m = g["M"][:, k] == 1
        ax[i].scatter(h[m], g["X"][m, k], s=2 if v == "hr" else 6, color=col, lw=0)
        ax[i].set_ylabel(f"{v}\n({native.UNITS[v].split(' (')[0]})")
        ax[i].text(0.002, 0.95, f"{m.sum():,} readings", transform=ax[i].transAxes, va="top", fontsize=8)
    worn = g["M"][:, 0] == 1                        # no HR minute = watch not worn / not measuring
    for a in ax[:3]:
        off = ~worn
        edges = np.flatnonzero(np.diff(np.r_[0, off.astype(int), 0]))
        for s_, e_ in zip(edges[::2], edges[1::2]):
            a.axvspan(h[s_], h[s_] + (e_ - s_) / 60, color="#ccc", alpha=.5, lw=0)
    rows = out[out["valid"] & out["signal"].isin(["steps", "sleep_light"])]
    tohour = lambda s_: (int(s_.split()[1]) * 24) + int(s_.split()[2][:2]) + int(s_.split()[2][3:5]) / 60
    for _, r in rows.iterrows():
        a, b = tohour(r["time"]), tohour(r["end"])
        if b > 24:                  # ends after the window: no model receives it
            continue
        if r["signal"] == "steps":
            ax[3].broken_barh([(a, max(b - a, .05))], (0, r["value"]), color="#1e8449")
        else:
            ax[4].broken_barh([(a, b - a)], (0, 1), color="#6c3483")
    ax[3].set_ylabel("steps\n(per chunk)")
    ax[4].set_ylabel("sleep\nblocks")
    ax[4].set_yticks([])
    for a in ax:
        for d in range(-144, 25, 24):
            a.axvline(d, color="#888", lw=.6)
    ax[4].set_xticks(range(-144, 1, 24))
    ax[4].set_xticklabels([f"day {d // 24:+d}" for d in range(-144, 1, 24)])
    ax[4].set_xlim(-144, 24)
    ax[4].set_xlabel("grey = a minute with no valid heart-rate reading (watch not worn or not measuring); "
                     "every reading drawn, axes auto-ranged")
    fig.suptitle(f"Patient EX1, days -6 to 0: every reading at its own time "
                 f"(onset target {targets['onset']['y']}; episode starts {targets['onset']['episode_starts_on']})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(ex / "sequence.png", dpi=130)


def report():
    """The report page, from the de-identified example and the cohort tables only:
    scripts/native_page.html -> <data>/reports/native_inputs/index.html."""
    ex, q = OUT / "example", OUT / "quality"
    z = {k: dict(np.load(ex / f"{k}.npz")) for k in ("strats", "raindrop", "grud", "ncde")}
    clean = lambda a: [None if (isinstance(x, float) and np.isnan(x)) else x
                       for x in np.round(np.asarray(a, float), 4).tolist()]
    s = z["strats"]
    series = {v: np.column_stack([s["minute"][s["varis"] == k], s["values"][s["varis"] == k]]).tolist()
              for k, v in enumerate(VARS) if v in ("hr", "hrv", "temp")}

    def rel(x):
        if not isinstance(x, str):
            return None
        _, d, c = x.split()
        return (int(d) + 6) * DAY + int(c[:2]) * 60 + int(c[3:5])
    cw = pd.read_csv(ex / "canonical_window.csv")
    cw = cw[cw["valid"]].assign(a=lambda d: d["time"].map(rel), b=lambda d: d["end"].map(rel))
    steps = cw[cw["signal"] == "steps"][["a", "b", "value"]]
    sl = cw[cw["signal"].str.startswith("sleep")].pivot_table(index=["a", "b"], columns="signal", values="value").reset_index()
    L = 7 * DAY
    intervals = {"steps": [[int(a), int(b), float(v), int(b <= L)] for a, b, v in steps.to_numpy()],
                 "sleep": [[int(r.a), int(r.b), r.sleep_light, r.sleep_deep, r.sleep_awake, int(r.b <= L)]
                           for r in sl.itertuples()]}

    # one 20-minute stretch holding HR, HRV, temperature and a step chunk's end
    m, v = s["minute"], s["varis"]
    for h in m[v == 1]:
        lo, hi = h - 10, h + 10
        got = set(v[(m >= lo) & (m < hi)].tolist())
        if {0, 1, 2, 3} <= got:
            break
    sel = (m >= lo) & (m < hi)
    names = list(VARS)
    rd, g, nc = z["raindrop"], z["grud"], z["ncde"]["x"]
    rsel = (rd["time_h"] * 60 >= lo - 1e-3) & (rd["time_h"] * 60 < hi - 1e-3)
    nsel = (nc[:, 0] * L >= lo - 1e-3) & (nc[:, 0] * L < hi - 1e-3)
    formats = {
        "strats": [[int(a), float(b), names[c], float(d), 1] for a, b, c, d in
                   zip(m[sel], s["times"][sel], v[sel], s["values"][sel])],
        "raindrop": [[float(t), *clean(x), "".join(map(str, mm))] for t, x, mm in
                     zip(rd["time_h"][rsel], rd["X"][rsel], rd["M"][rsel])],
        "grud": [[int(i), *clean(g["X"][i]), "".join(map(str, g["M"][i])), *clean(g["Delta"][i])]
                 for i in range(lo, hi)],
        "ncde": [clean(r) for r in nc[nsel]],
    }
    # the gap-aware SSM's rows (native_models.collate "ssm"): minutes with any reading, Δt to the previous
    obs = np.flatnonzero(g["M"].any(1))
    dt = np.diff(np.r_[0, obs + 1])
    formats["ssm"] = [[int(i), int(d), *clean(g["X"][i]), "".join(map(str, g["M"][i]))]
                      for i, d in zip(obs, dt) if lo <= i < hi]
    shapes = {"strats": int(len(m)), "raindrop": list(rd["X"].shape), "grud": list(g["X"].shape),
              "ncde": list(nc.shape), "ssm": [len(obs) + 1, 2 * len(names)]}
    sig = pd.read_csv(q / "by_signal.csv").rename(columns={"Unnamed: 0": "signal"})
    wl = pd.read_csv(q / "window_lengths.csv", index_col=0)
    checks = [l.split("  ", 1) for l in (q / "checks.txt").read_text().splitlines() if l[:4] in ("PASS", "FAIL")]
    win = pd.read_parquet(OUT / "shared" / "windows.parquet", columns=["detection_valid", "onset_valid",
                                                                       "y_detection", "y_onset", "p_id"])
    data = {"series": series, "intervals": intervals, "stretch": [int(lo), int(hi)], "formats": formats,
            "shapes": shapes, "vars": names,
            "signals": json.loads(sig.to_json(orient="records")),
            "window": json.loads(wl.loc[["tokens_total", "n_rows", "n_hr", "n_hrv"]].reset_index().to_json(orient="records")),
            "counts": json.loads(pd.read_csv(ex / "counts_by_signal.csv").to_json(orient="records")),
            "checks": checks, "targets": json.loads((ex / "targets.json").read_text()),
            "static": json.loads((ex / "static.json").read_text())["columns"],
            "cohort": {"patients": int(win["p_id"].nunique()), "windows": len(win),
                       "det_pos": int(win["y_detection"].sum()), "ons_valid": int(win["onset_valid"].sum()),
                       "ons_pos": int(win["y_onset"].sum())}}
    # ---- the input files: what every column holds, from the real files (no ids, no dates) ----
    W = pd.read_parquet(OUT / "shared" / "windows.parquet")
    WV = pd.read_parquet(OUT / "shared" / f"windows{NO_BLOCK}.parquet", columns=["n_hrv"])
    T = pd.read_parquet(OUT / "store" / "tokens.parquet", columns=["var", "value"])
    TV = pd.read_parquet(OUT / "store" / f"tokens{NO_BLOCK}.parquet", columns=["var"])
    hv = VARS.index("hrv")
    data["variants"] = {"hrv_all": int((T["var"] == hv).sum()), "hrv_kept": int((TV["var"] == hv).sum()),
                        "no_hrv_windows": [round(100 * float((W["n_hrv"] == 0).mean()), 1),
                                           round(100 * float((WV["n_hrv"] == 0).mean()), 1)],
                        "checks": [len(checks), sum(1 for l in (q / f"checks{NO_BLOCK}.txt").read_text().splitlines()
                                                    if l.startswith("PASS"))]}
    data["varstats"] = {v: [int((T["var"] == k).sum()), *np.percentile(T.loc[T["var"] == k, "value"], [0, 50, 100]).round(1).tolist()]
                        for k, v in enumerate(VARS)}

    def values(s):
        if s.dtype == bool:
            return {"kind": "bool", "true": int(s.sum()), "n": int(len(s))}
        if pd.api.types.is_numeric_dtype(s):
            x = s.dropna()
            return {"kind": "num", "n": int(len(x)), "min": float(x.min()), "median": float(x.median()), "max": float(x.max()),
                    "counts": {str(k): int(n) for k, n in x.value_counts().sort_index().items()} if x.nunique() <= 6 else None}
        if pd.api.types.is_datetime64_any_dtype(s):
            return {"kind": "date"}
        x = s.replace("", np.nan).dropna()
        return {"kind": "text", "n": int(len(x)), "counts": {str(k): int(n) for k, n in x.value_counts().head(6).items()}
                if x.nunique() <= 6 else None}
    data["wincols"] = {c: values(W[c]) for c in W.columns}
    data["splits"] = {s: W.groupby(f"split_seed{s}")["p_id"].nunique().to_dict() for s in SEEDS}
    r = pick_example(W)
    pid, a0 = r["p_id"], pd.Timestamp(r["anchor"])
    day = lambda ts: f"day {(pd.Timestamp(ts) - a0).days:+d}"
    ep = lambda e: "" if not isinstance(e, str) or not e else f"EX1 episode starting {day(pd.Timestamp(e.rsplit('_', 1)[1]))}"
    rows = W[(W["p_id"] == pid) & W["anchor"].between(a0 - pd.Timedelta(days=2), a0)].copy()
    for c in ("anchor", "window_start", "window_end"):
        rows[c] = rows[c].map(day)
    rows["window_id"] = "EX1_" + rows["anchor"].str.replace(" ", "")
    rows["p_id"] = "EX1"
    rows["event_detection"], rows["event_onset"] = rows["event_detection"].map(ep), rows["event_onset"].map(ep)
    data["winrows"] = json.loads(rows.to_json(orient="records"))
    data["canon"] = {"reasons": json.loads(pd.read_parquet(OUT / "canonical" / "events.parquet", columns=["reason"])
                                           ["reason"].astype(str).replace("", "(valid)").value_counts().to_json())}
    data["canonrows"] = json.loads(pd.read_csv(ex / "canonical_window.csv").assign(a=lambda d: d["time"].map(rel))
                                   .query("@lo <= a < @hi").drop(columns="a").head(14).to_json(orient="records"))
    data["tokrows"] = [[int(a), names[c], float(b)] for a, c, b in zip(m[sel], v[sel], s["values"][sel])]
    res = DATA / "reports" / "native_results" / "summary.csv"      # scripts/native_train.py; no patient ids
    if res.exists():
        r = pd.read_csv(res)
        mets = ["auroc", "within_auroc", "sensitivity", "specificity", "ppv", "brier", "lead_days"]
        keep = ["model", "task", "version", "seed", *[f"{m}{x}" for m in mets for x in ("", "_lo", "_hi")]]
        data["results"] = json.loads(r[[c for c in keep if c in r]].round(4).to_json(orient="records"))
    html = (Path(__file__).parent / "native_page.html").read_text()
    assert "/*__DATA__*/null" in html
    out = DATA / "reports" / "native_inputs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(html.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":"), allow_nan=False)))
    print(f"wrote {out / 'index.html'}")


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else main()
