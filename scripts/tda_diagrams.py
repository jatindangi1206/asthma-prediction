"""Every day's persistence diagram, saved: one row per bar.

    WEARABLE_DATA=data/aiims taskset -c 2-39 .venv/bin/python scripts/tda_diagrams.py [alpha|rips] [tda tda-2d tda-1m tda-2d-1m]
    WEARABLE_DATA=data/aiims .venv/bin/python scripts/tda_diagrams.py summary   # -> tda/diagrams.json for the page
    WEARABLE_DATA=data/aiims taskset -c 2-39 .venv/bin/python scripts/tda_diagrams.py inputs  # Betti vectors the models get
    WEARABLE_DATA=data/aiims .venv/bin/python scripts/tda_diagrams.py perpoint  # Betti per point, day classes -> tda/perpoint.json

Same cloud, same GUDHI call as the encoder (`wearable/encoders/tda.py`: `cloud`, `diagrams`), but on
EVERY embedded point, no thinning (21 Dec 2026, the user: see the data in its truest form). Since
22 Dec the encoder does not thin either (`points=None`), so these bars are exactly the ones the
encoder's 44 numbers and Betti vector are read from.
Two filtrations of the same cloud, both GUDHI:
  alpha  AlphaComplex; birth/death = BALL RADIUS (ms / bpm). Repeated points are merged first.
  rips   Vietoris-Rips (gudhi.sklearn RipsPersistence); birth/death = EDGE LENGTH, the distance
         between two points = 2 x the ball radius at which their balls touch. A repeated point's zero-length bar is not reported.
Writes, per method, <data>/reports/tda/diagrams/<method>/<setting>__<signal>.csv.gz (all patients) and
<method>/<setting>__<signal>/<p_id>.csv (one text file per patient), columns
  [p_id,] date, label, h (0 = cluster, 1 = loop), birth, death     (6 significant digits)
exactly what GUDHI returns. death = inf is the one cluster that never dies. A day under `min_points`
points has no rows.
Patient-level data: stays under data/, never committed.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from wearable.config import LABELS_CSV, PROFILE_BINS, REPORTS_DIR
from wearable.encoders import tda
from wearable.steps import encode

OUT = REPORTS_DIR / "tda" / "diagrams"
SETTINGS = {"tda": {}, **{f"tda-{k}": v for k, v in tda.SETTINGS.items() if "complex" not in v}}   # the method is the CLI arg


def _bars(args):
    x, p, method = args
    pts = tda.cloud(x, p["points"], tda.min_points(p, len(x)), p["dim"])
    if pts is None:
        return np.zeros((0, 3))
    dg = [d * (2 if method == "rips" else 1) for d in tda.diagrams(pts, method)]   # Rips files keep edge length
    return np.vstack([np.zeros((0, 3))] + [np.column_stack([np.full(len(d), h), d]) for h, d in enumerate(dg) if len(d)])


def run(name: str, method: str = "alpha"):
    p = {**tda.DEFAULTS, **SETTINGS[name]}      # every embedded point (no thinning), median slots
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"], usecols=["p_id", "date", "label"], dtype={"p_id": str})
    for sig in ("hrv", "hr"):
        slot = (p["slot_min"] or {}).get(sig)
        idx, series = encode._windows(sig, 1, 1440 // slot if slot else PROFILE_BINS, stat=p["slot_stat"])
        with ProcessPoolExecutor() as ex:
            bars = list(ex.map(_bars, [(row, p, method) for row in series], chunksize=16))
        n = np.array([len(b) for b in bars])
        df = idx.loc[idx.index.repeat(n)].reset_index(drop=True)
        df[["h", "birth", "death"]] = np.vstack(bars)
        df["h"] = df["h"].astype(int)
        df = df.merge(lab, on=["p_id", "date"], how="left")[["p_id", "date", "label", "h", "birth", "death"]]
        f = OUT / method / f"{name}__{sig}.csv.gz"
        (OUT / method / f"{name}__{sig}").mkdir(parents=True, exist_ok=True)
        df.to_csv(f, index=False, float_format="%.6g")
        for pid, g in df.groupby("p_id"):
            g.drop(columns="p_id").to_csv(OUT / method / f"{name}__{sig}" / f"{pid}.csv", index=False, float_format="%.6g")
        print(f"{method}/{f.name}: {int((n > 0).sum()):,} of {len(n):,} days have a diagram, {len(df):,} bars, {df.p_id.nunique()} patient files")


def _series(sig, p, _c={}):
    """-> (index, slot matrix) of one channel at the setting's slot size and slot statistic, cached."""
    slot = (p["slot_min"] or {}).get(sig)
    k = (sig, slot, p["slot_stat"])
    if k not in _c:
        idx, x = encode._windows(sig, 1, 1440 // slot if slot else PROFILE_BINS, stat=p["slot_stat"])
        _c[k] = (idx.astype({"p_id": str}).reset_index(drop=True), x)
    return _c[k]


def _allpts(sig, p):
    """-> points per (p_id, date), every embedded point: runs of `dim` consecutive filled slots."""
    idx, x = _series(sig, p)
    ok = np.isfinite(x)
    run = np.ones_like(ok[:, :x.shape[1] - p["dim"] + 1])
    for j in range(p["dim"]):
        run &= ok[:, j:j + run.shape[1]]
    return pd.Series(run.sum(1), index=pd.MultiIndex.from_frame(idx[["p_id", "date"]]))


def _enc(h0, h1, n, n_all):
    """Radii x100 as integers: H0 = deaths (every cluster is born at 0), H1 = flat birth, death pairs."""
    return {"n": int(n), "n_all": int(n_all), "h0": np.round(np.asarray(h0) * 100).astype(int).tolist(),
            "h1": np.round(np.asarray(h1).reshape(-1, 2) * 100).astype(int).ravel().tolist()}


def _patients(d, days, npts, nall, p, sig, out_dir, method="alpha"):
    """Every patient: one exacerbation day against the NORMAL days in the 7 days before it.
    Exacerbation day = the first flagged day (`label`) with a shape whose 7 days before hold at least
    one normal day with a shape (else the first flagged day, with no normal days). Normal = outside
    every flag's +-2-day window (`label_pm2` == 0, join's detection_pm2 labelling), so days -1 and -2
    are never normal. A patient with no flagged day: their last day with a shape, same rule.
    The normal days are kept one by one (row / overlay) and POOLED: every day's own points (no point
    across a day boundary) in one cloud, one alpha diagram. One JSON per patient in `out_dir`
    (k.json, no ids or dates); returns the list of patients' metadata."""
    idx, x = _series(sig, p)
    row = {k: i for i, k in enumerate(zip(idx.p_id, idx.date))}
    ne = days[days.label == 1].groupby("p_id").size()
    order = sorted(days.p_id.unique(), key=lambda q: (-ne.get(q, 0), q))
    bars = {k: g for k, g in d.groupby(["p_id", "date"])}
    def day(pid, dt):
        g = bars[pid, dt]
        a, b = g[g.h == 0], g[g.h == 1]
        return _enc(a.death, b[["birth", "death"]].to_numpy(), npts[pid, dt], nall.get((pid, dt), npts[pid, dt]))
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = []
    for pid in order:
        pd_ = days[days.p_id == pid].sort_values("date")
        flags = list(pd_.loc[pd_.label == 1, "date"]) or [pd_.date.iloc[-1]]
        normal = pd_.loc[pd_.label_pm2 == 0, "date"]
        win = lambda de: normal[(normal >= de - pd.Timedelta(days=7)) & (normal < de)]
        de = next((f for f in flags if len(win(f))), flags[0])
        nm = list(win(de))
        pooled = None
        if nm:
            pts = np.vstack([tda.cloud(x[row[pid, dt]], None, 1, p["dim"]) for dt in nm])
            h0, h1 = (np.asarray(h).reshape(-1, 2) * (2 if method == "rips" else 1) for h in tda.diagrams(pts, method))
            fin0 = h0[np.isfinite(h0[:, 1]) & (h0[:, 1] > h0[:, 0])]
            pooled = _enc(fin0[:, 1], h1[h1[:, 1] > h1[:, 0]], len(h0), len(pts)) if len(h0) else None
        k = len(meta)
        (out_dir / f"{k}.json").write_text(json.dumps(
            {"exac": day(pid, de), "normal": [day(pid, dt) for dt in nm], "pooled": pooled,
             "offsets": [int((dt - de).days) for dt in nm]}, separators=(",", ":")))
        meta.append({"group": pid[0], "n_ex": int(ne.get(pid, 0)), "n_norm": len(nm),
                     "flag": (flags.index(de) + 1) if ne.get(pid, 0) else 0})
    return meta


def _paired(d, days, npts, n0=40, n1=24):
    """Median over exacerbators of each one's mean-per-day diagram (and, `*n`, per point: each bar weighted 1 / points in its day) (loops as birth x lifetime), normal vs exacerbation, within each exacerbator, then averaged over
    them, so every patient counts once and a patient never compares against someone else."""
    one = d[d.h == 1]
    hi0 = float(d.loc[d.h == 0, "death"].max())       # full range: nothing cut, nothing piled into the last bin
    hb, hl = float(one.birth.max()), float((one.death - one.birth).max())   # loops: birth x lifetime
    e0, eb, el = np.linspace(0, hi0, n0 + 1), np.linspace(0, hb, n1 + 1), np.linspace(0, hl, n1 + 1)
    clip = lambda v, hi: np.minimum(v, hi * (1 - 1e-12))  # only so the maximum itself lands in the last bin
    acc, accn, n_days = {0: [], 1: []}, {0: [], 1: []}, [0, 0]
    for pid, dd in days.groupby("p_id"):
        if set(dd.label) != {0, 1}:
            continue
        g = d[d.p_id == pid]
        for lab in (0, 1):
            gg, nd = g[g.label == lab], int((dd.label == lab).sum())
            a, b = gg[gg.h == 0], gg[gg.h == 1]
            wa, wb = 1 / npts.loc[list(zip(a.p_id, a.date))].to_numpy(), 1 / npts.loc[list(zip(b.p_id, b.date))].to_numpy()
            acc[lab].append((np.histogram(a.death, e0)[0] / nd,
                             np.histogram2d(clip(b.birth, hb), clip(b.death - b.birth, hl), [eb, el])[0] / nd))
            accn[lab].append((np.histogram(a.death, e0, weights=wa)[0] / nd,
                              np.histogram2d(clip(b.birth, hb), clip(b.death - b.birth, hl), [eb, el], weights=wb)[0] / nd))
            n_days[lab] += nd
    m = lambda A, lab, k: np.round(np.median([x[k] for x in A[lab]], axis=0), 6).tolist()   # median over patients
    return {"n_pat": len(acc[1]), "n_days": n_days, "hi0": hi0, "hb": hb, "hl": hl,
            "h0": [m(acc, 0, 0), m(acc, 1, 0)], "h1": [m(acc, 0, 1), m(acc, 1, 1)],
            "h0n": [m(accn, 0, 0), m(accn, 1, 0)], "h1n": [m(accn, 0, 1), m(accn, 1, 1)]}


def summary(method="alpha"):
    """Per-patient JSON at <data>/reports/tda/diag/<method>/<setting>__<signal>/<k>.json and the
    averaged maps in diagrams.json[method]. Rips stays in edge length (= 2 x ball radius)."""
    from wearable.steps.join import _pm2
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"], dtype={"p_id": str}, usecols=["p_id", "date", "label", "episode"])
    pm2 = _pm2(lab)[["p_id", "date", "label", "label_pm2"]]
    res = {}
    for name in SETTINGS:
        for sig in ("hrv", "hr"):
            f = OUT / method / f"{name}__{sig}.csv.gz"
            if not f.exists():
                continue
            d = pd.read_csv(f, parse_dates=["date"], dtype={"p_id": str})
            npts = d[d.h == 0].groupby(["p_id", "date"]).size()     # clusters incl. the one that never dies = points
            d = d[np.isfinite(d.death) & (d.death > d.birth) & d.label.notna()]
            days = d[["p_id", "date"]].drop_duplicates().merge(pm2, on=["p_id", "date"], how="left")
            p = {**tda.DEFAULTS, **SETTINGS[name]}
            meta = _patients(d, days, npts, _allpts(sig, p), p, sig, REPORTS_DIR / "tda" / "diag" / method / f"{name}__{sig}", method)
            # averaged maps: exacerbation = within +-2 days of a flag (label_pm2), normal = every other day
            dw = d.drop(columns="label").merge(pm2[["p_id", "date", "label_pm2"]].rename(columns={"label_pm2": "label"}), on=["p_id", "date"])
            res[f"{name}|{sig}"] = {"pats": meta, **_paired(dw, days.drop(columns="label").rename(columns={"label_pm2": "label"}), npts)}
            r = res[f"{name}|{sig}"]
            print(f"{method} {name}|{sig}: {len(r['pats'])} patients ({sum(p['n_ex'] > 0 for p in r['pats'])} exacerbators), {r['n_pat']} with both kinds of day, days {r['n_days']}")
    f = REPORTS_DIR / "tda" / "diagrams.json"
    allm = json.loads(f.read_text()) if f.exists() else {}
    allm = allm if set(allm) <= {"alpha", "rips"} else {}   # an older file was alpha-only and flat
    allm[method] = res
    f.write_text(json.dumps(allm, separators=(",", ":")))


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


def _full(x):
    """One day, every embedded point, the encoder's 4-hour minimum -> (points, Betti counts at betti.RADII, H0 then H1)."""
    from wearable.encoders import betti
    pts = tda.cloud(x, None, tda.min_points(tda.DEFAULTS, len(x)), tda.DEFAULTS["dim"])
    if pts is None:
        return None
    return len(pts), np.concatenate([betti.betti(h) for h in tda.diagrams(pts)])


def perpoint(sig="hr", win=2, far=14):
    """Betti numbers per point (the supervisor, 18 Dec): each day's Betti curve divided by the
    number of points in that day's delay embedding (1-min heart rate, 3-D). Built here on EVERY
    embedded point (as the encoder now is too), so "points in the embedding" and "points the
    diagram was built on" are the same number. Every labelled patient; the comparisons use exacerbators. Day classes: x = flagged day
    +-`win`; m = midpoint +-`win` between two episodes at least `far` days apart; f = at least
    `far` days from any flagged day. -> tda/perpoint.json (no ids or dates: day numbers from each
    patient's first labelled day)."""
    from wearable.encoders import betti
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"], dtype={"p_id": str}, usecols=["p_id", "date", "label", "episode"])
    ex = set(lab.loc[lab.label == 1, "p_id"])
    idx, series = encode._windows(sig, 1, 1440, stat=tda.DEFAULTS["slot_stat"])
    keep = idx.p_id.isin(set(lab.p_id)).to_numpy()
    idx, series = idx[keep].reset_index(drop=True), series[keep]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(_full, series, chunksize=16))
    ok = [i for i, r in enumerate(res) if r is not None]
    v = idx.iloc[ok].assign(n=[res[i][0] for i in ok]).reset_index(drop=True)
    V = np.stack([res[i][1] for i in ok])           # raw Betti counts; the page and the means divide by n
    cols = [f"b{k}" for k in range(2 * len(betti.RADII))]
    v = v.join(pd.DataFrame(V, columns=cols))
    pats, gaps = [], []
    for pid, L in lab.groupby("p_id"):
        L = L.sort_values("date"); t0 = L.date.min()
        flag = L.loc[L.label == 1, "date"]
        dist = L.date.apply(lambda x: (flag - x).abs().min().days) if len(flag) else pd.Series(10**6, index=L.index)
        cls = pd.Series("o", index=L.index); cls[dist >= far] = "f"
        ep = list(L[L.episode.notna()].groupby("episode").date.agg(["min", "max"]).sort_values("min").itertuples(index=False))
        for (_, a), (b, _) in zip(ep[:-1], ep[1:]):
            g = (b - a).days; gaps.append(g)
            if g >= far:
                mid = a + pd.Timedelta(days=g // 2)
                cls[(L.date - mid).abs() <= pd.Timedelta(days=win)] = "m"
        cls[dist <= win] = "x"
        L = L.assign(c=cls).merge(v[["p_id", "date", "n", *cols]], on=["p_id", "date"])
        if L.empty:
            continue
        B = L[cols].to_numpy().astype(int).tolist()
        days = [[int((dt - t0).days), c, int(n), int(y), *b] for dt, c, n, y, b in zip(L.date, L.c, L.n, L.label, B)]
        pats.append({"group": pid[0], "episodes": len(ep), "ex": pid in ex, "days": days})
    pats.sort(key=lambda p: (-p["episodes"], -sum(r[3] for r in p["days"])))
    O = 4                                           # first Betti value in a day row
    def mean_by(ps, c):                             # median within patient, then over patients
        return np.median([np.median([np.array(r[O:O + 2 * len(betti.RADII)]) / (r[O] + 1) for r in p["days"] if r[1] == c], 0) for p in ps], 0)
    has = lambda p, cs: all(any(r[1] == c for r in p["days"]) for c in cs)
    pair = {}
    for c in "xmf":
        ps = [p for p in pats if p["ex"] and has(p, {c, "x", "f"})]
        pair[c] = {"n_pat": len(ps), "curve": np.round(mean_by(ps, c), 4).tolist() if ps else None,
                   "points": round(float(np.mean([np.mean([r[2] for r in p["days"] if r[1] == c]) for p in ps])), 1) if ps else None}
    tri = [p for p in pats if has(p, "xmf")]
    out = {"setting": "1-min · 3-D · all embedded points", "signal": sig, "win": win, "far": far, "o": O,
           "radii": [round(r, 3) for r in betti.RADII], "gaps": gaps, "n_pat": sum(p["ex"] for p in pats), "n_all": len(pats),
           "multi": sum(p["episodes"] > 1 for p in pats), "pair": pair, "patients": pats,
           "trio": {c: np.round(mean_by(tri, c), 4).tolist() for c in "xmf"} if tri else None, "n_trio": len(tri),
           "n_short": len(res) - len(ok), "points_median": int(v.n.median()), "count": {c: sum(r[1] == c for p in pats for r in p["days"]) for c in "xmfo"}}
    (REPORTS_DIR / "tda" / "perpoint.json").write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(f"perpoint: {len(pats)} patients ({out['n_pat']} exacerbators), {len(ok):,} days with a shape ({out['n_short']} under 4 hours), "
          f"points per day median {int(v.n.median())}, days {out['count']}, pair {[(k, x['n_pat'], x['points']) for k, x in pair.items()]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["summary"]:
        for m in sys.argv[2:] or ["alpha", "rips"]:
            summary(m)
    elif sys.argv[1:] == ["inputs"]:
        inputs()
    elif sys.argv[1:] == ["perpoint"]:
        perpoint()
    else:
        a = sys.argv[1:]
        method = a.pop(0) if a and a[0] in ("alpha", "rips") else "alpha"
        for s in a or SETTINGS:
            run(s, method)
