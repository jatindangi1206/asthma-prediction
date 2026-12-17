"""Every day's persistence diagram, saved: one row per bar.

    WEARABLE_DATA=data/aiims taskset -c 2-39 .venv/bin/python scripts/tda_diagrams.py [tda tda-2d tda-1m tda-2d-1m]
    WEARABLE_DATA=data/aiims .venv/bin/python scripts/tda_diagrams.py summary   # -> tda/diagrams.json for the page
    WEARABLE_DATA=data/aiims taskset -c 2-39 .venv/bin/python scripts/tda_diagrams.py inputs  # Betti vectors the models get

Same cloud, same GUDHI call as the encoder (`wearable/encoders/tda.py`: `cloud`, `diagrams`), so
the 44 numbers in the encode artifacts are summaries of exactly these bars. Writes
<data>/reports/tda/diagrams/<setting>__<signal>.csv.gz with columns
  p_id, date, label, h (0 = cluster, 1 = loop), birth, death   (radii, in ms / bpm)
death = inf is the one cluster that never dies. A day under `min_points` points has no rows.
Patient-level data: stays under data/, never committed.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from wearable.config import LABELS_CSV, PROFILE_BINS, REPORTS_DIR
from wearable.encoders import tda
from wearable.steps import encode

OUT = REPORTS_DIR / "tda" / "diagrams"
SETTINGS = {"tda": {}, **{f"tda-{k}": v for k, v in tda.SETTINGS.items()}}


def _bars(args):
    x, p = args
    pts = tda.cloud(x, p["points"], p["min_points"], p["dim"])
    if pts is None:
        return np.zeros((0, 3))
    return np.vstack([np.zeros((0, 3))] + [np.column_stack([np.full(len(d), h), d]) for h, d in enumerate(tda.diagrams(pts)) if len(d)])


def run(name: str):
    p = {**tda.DEFAULTS, **SETTINGS[name]}
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"], usecols=["p_id", "date", "label"], dtype={"p_id": str})
    for sig in ("hrv", "hr"):
        slot = (p["slot_min"] or {}).get(sig)
        idx, series = encode._windows(sig, 1, 1440 // slot if slot else PROFILE_BINS)
        with ProcessPoolExecutor() as ex:
            bars = list(ex.map(_bars, [(row, p) for row in series], chunksize=64))
        n = np.array([len(b) for b in bars])
        df = idx.loc[idx.index.repeat(n)].reset_index(drop=True)
        df[["h", "birth", "death"]] = np.vstack(bars)
        df["h"] = df["h"].astype(int)
        df = df.merge(lab, on=["p_id", "date"], how="left")[["p_id", "date", "label", "h", "birth", "death"]]
        OUT.mkdir(parents=True, exist_ok=True)
        f = OUT / f"{name}__{sig}.csv.gz"
        df.to_csv(f, index=False, float_format="%.4g")
        print(f"{f.name}: {int((n > 0).sum()):,} of {len(n):,} days have a diagram, {len(df):,} bars")


def _pairs(d, days, n=6):
    """Up to n exacerbators (most exacerbation days with a diagram first): the first exacerbation
    day against the latest normal day at least 7 days before it. No ids or dates leave."""
    out = []
    for pid in days[days.label == 1].groupby("p_id").size().sort_values(ascending=False, kind="stable").index:
        pd_ = days[days.p_id == pid].sort_values("date")
        de = pd_.loc[pd_.label == 1, "date"].iloc[0]
        dn = pd_.loc[(pd_.label == 0) & (pd_.date <= de - pd.Timedelta(days=7)), "date"]
        if dn.empty:
            continue
        g = lambda dt: {f"h{h}": d.loc[(d.p_id == pid) & (d.date == dt) & (d.h == h), ["birth", "death"]].round(3).values.tolist() for h in (0, 1)}
        out.append({"gap": int((de - dn.iloc[-1]).days), "normal": g(dn.iloc[-1]), "exac": g(de)})
        if len(out) == n:
            break
    return out


def _paired(d, days, n0=40, n1=24):
    """Mean diagram per day (loops as birth x lifetime), normal vs exacerbation, within each exacerbator, then averaged over
    them, so every patient counts once and a patient never compares against someone else."""
    one = d[d.h == 1]
    hi0 = float(d.loc[d.h == 0, "death"].quantile(.99))
    hb, hl = float(one.birth.quantile(.99)), float((one.death - one.birth).quantile(.99))   # loops: birth x lifetime
    e0, eb, el = np.linspace(0, hi0, n0 + 1), np.linspace(0, hb, n1 + 1), np.linspace(0, hl, n1 + 1)
    clip = lambda v, hi: np.minimum(v, hi * .9999)
    acc, n_days = {0: [], 1: []}, [0, 0]
    for pid, dd in days.groupby("p_id"):
        if set(dd.label) != {0, 1}:
            continue
        g = d[d.p_id == pid]
        for lab in (0, 1):
            gg, nd = g[g.label == lab], int((dd.label == lab).sum())
            a, b = gg[gg.h == 0], gg[gg.h == 1]
            acc[lab].append((np.histogram(a.death, e0)[0] / nd,
                             np.histogram2d(clip(b.birth, hb), clip(b.death - b.birth, hl), [eb, el])[0] / nd))
            n_days[lab] += nd
    m = lambda lab, k: np.round(np.mean([x[k] for x in acc[lab]], axis=0), 4).tolist()
    return {"n_pat": len(acc[1]), "n_days": n_days, "hi0": hi0, "hb": hb, "hl": hl,
            "h0": [m(0, 0), m(1, 0)], "h1": [m(0, 1), m(1, 1)]}


def summary():
    import json
    res = {}
    for name in SETTINGS:
        for sig in ("hrv", "hr"):
            f = OUT / f"{name}__{sig}.csv.gz"
            if not f.exists():
                continue
            d = pd.read_csv(f, parse_dates=["date"], dtype={"p_id": str})
            d = d[np.isfinite(d.death) & (d.death > d.birth) & d.label.notna()]
            days = d[["p_id", "date", "label"]].drop_duplicates()
            res[f"{name}|{sig}"] = {"pairs": _pairs(d, days), **_paired(d, days)}
            r = res[f"{name}|{sig}"]
            print(f"{name}|{sig}: {len(r['pairs'])} pairs, {r['n_pat']} exacerbators, days {r['n_days']}")
    (REPORTS_DIR / "tda" / "diagrams.json").write_text(json.dumps(res, separators=(",", ":")))


def inputs():
    """The Betti vectors the models get (encoder `betti`, computed or reused from the cache), one
    file per setting x signal with the labels: <data>/reports/tda/inputs/<setting>__<signal>.csv.gz,
    columns p_id, date, sample, label, onset_valid, onset_label, h0_r<radius>.., h1_r<radius>..
    (Betti numbers; NaN = no shape that day)."""
    from wearable import experiment as x
    from wearable.encoders import betti
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"], dtype={"p_id": str},
                      usecols=["p_id", "date", "sample", "label", "onset_valid", "onset_label"])
    names = [f"h{h}_r{r:.3g}" for h in (0, 1) for r in betti.RADII]
    out = REPORTS_DIR / "tda" / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    for v in [k for k in x.INPUTS if k.startswith("embed@betti")]:
        for sig in ("hrv", "hr"):
            a = encode.run("betti", signal=sig, days=7, profile=PROFILE_BINS, **(x.INPUTS[v].get("encode_params") or {}))
            t = a.read_table(a.manifest["tables"][0])
            t.columns = ["p_id", "date", *names]
            t["date"] = pd.to_datetime(t["date"])
            t = lab.merge(t.astype({"p_id": str}), on=["p_id", "date"], how="left")
            f = out / f"{v.split('@')[1]}__{sig}.csv.gz"
            t.to_csv(f, index=False, float_format="%.4g")
            print(f"{f.name}: {t[names[0]].notna().sum():,} of {len(t):,} labelled days have a Betti vector")


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary()
    elif sys.argv[1:] == ["inputs"]:
        inputs()
    else:
        for s in sys.argv[1:] or SETTINGS:
            run(s)
