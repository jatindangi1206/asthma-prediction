"""Two settings of the TDA encoder, measured on the data instead of chosen (the user, 21 Dec 2026).

    WEARABLE_DATA=data/aiims taskset -c 2-39 .venv/bin/python scripts/tda_settings_study.py points
    WEARABLE_DATA=data/aiims .venv/bin/python scripts/tda_settings_study.py radii     # after tda_diagrams.py alpha

points  How few points can a day have and still show its own shape?
        Reference days = each setting's best-worn days (the top 10 % by points) among days with NO
        stuck hour: no run of identical consecutive readings lasting >= 60 min (the raw export
        repeats one value for hours on 13 % of HR days; those would pose as best-worn). From each, a
        STRETCH of n consecutive points (random start, 3 starts) stands in for a day worn only
        that long. Its Betti curve per point (H0 and H1, / distinct points: the supervisor's
        normalisation) is compared with the whole day's: area between the two curves. The yardstick
        is how far apart two whole days of the SAME patient are (same measure, reference days only).
        ratio(n) = median stretch-vs-own-day distance / median day-vs-day distance.
        ratio < 1: n points already tell the day apart better than days differ from one another.
        Also: the share of all days and of exacerbation days that have >= n points.
radii   Where do the bars live, and how many radii keep a Betti curve's shape?
        Births/deaths of every bar (alpha files, all days): quantiles per setting x signal.
        Then, on 300 days per setting, the exact Betti curve vs the curve read off K radii (log or
        linear spacing, from the smallest to the largest finite value) -> relative area error.
Writes <data>/reports/tda/settings_study.json. No ids or dates. Alpha complex, no thinning,
median slots: the encoder's settings as of 21 Dec 2026.
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from wearable.config import LABELS_CSV, PROFILE_BINS, REPORTS_DIR
from wearable.encoders import tda
from wearable.steps import encode

OUT = REPORTS_DIR / "tda" / "settings_study.json"
SET = {"tda": {}, **{f"tda-{k}": v for k, v in tda.SETTINGS.items() if "complex" not in v}}
NGRID = {10: [8, 12, 16, 20, 24, 32, 40, 48, 64, 80], 1: [12, 24, 48, 96, 144, 240, 360, 480, 720, 960]}
RNG = np.random.default_rng(0)


def _series(name, sig):
    p = {**tda.DEFAULTS, **SET[name]}
    slot = (p["slot_min"] or {}).get(sig) or 10
    idx, x = encode._windows(sig, 1, 1440 // slot, stat=p["slot_stat"])
    pts = [tda.cloud(r, None, 1, p["dim"]) for r in x]
    return idx, pts, slot, np.array([_longest_run(r) for r in x]) * slot


def _longest_run(r):
    """Longest run of identical consecutive filled slots."""
    best = cur = 0
    for a, b in zip(r[:-1], r[1:]):
        cur = cur + 1 if (a == b and np.isfinite(a)) else 0
        best = max(best, cur)
    return best + 1


def _curve(pts, grid):
    """Betti curve per distinct point, H0 and H1, on `grid` (alpha complex)."""
    h0, h1 = tda.diagrams(pts)
    n = len(h0)                                   # distinct points (alpha merges repeats)
    if n == 0:                                    # all points identical or coplanar-degenerate: no complex
        return np.full((2, len(grid)), np.nan)
    c = lambda d: ((d[:, :1].T <= grid[:, None]) & (grid[:, None] < d[:, 1:].T)).sum(1) if len(d) else np.zeros(len(grid))
    return np.stack([c(np.asarray(h0)), c(np.asarray(h1))]) / n


def _one(a):
    pts, ns, grid, seed = a
    rng = np.random.default_rng(seed)
    full = _curve(pts, grid)
    dr = grid[1] - grid[0]
    out = []
    for n in ns:
        if n >= len(pts):
            out.append([np.nan, np.nan]); continue
        d = [np.abs(_curve(pts[s:s + n], grid) - full).sum(1) * dr for s in rng.integers(0, len(pts) - n + 1, 3)]
        out.append(np.nanmedian(d, axis=0).tolist())
    return full, out


def points():
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"], dtype={"p_id": str}, usecols=["p_id", "date", "label", "sample"])
    res = {}
    for name in SET:
        for sig in ("hrv", "hr"):
            if sig == "hrv" and "1m" in name:
                continue                          # HRV stays 10-min: same clouds as the 10-min setting
            idx, pts, slot, run = _series(name, sig)
            npts = np.array([0 if q is None else len(q) for q in pts])
            df = idx.assign(n=npts).merge(lab, on=["p_id", "date"], how="inner")
            df = df[df["sample"] == 1]
            ok = (npts > 0) & (run < 60)
            ref = np.where(ok & (npts >= np.quantile(npts[ok], .9)))[0]
            ref = RNG.choice(ref, min(300, len(ref)), replace=False)
            top = max(float(np.max([pd_.max() for pd_ in [np.ptp(pts[i], 0) for i in ref]])), 1.0)
            grid = np.linspace(0, top, 4001)      # fine, linear: an integral, not the encoder's grid
            ns = [n for n in NGRID[slot] if n < np.quantile(npts[ref], .5)]
            with ProcessPoolExecutor() as ex:
                got = list(ex.map(_one, [(pts[i], ns, grid, int(i)) for i in ref], chunksize=4))
            stretch = np.array([g[1] for g in got])                       # day x n x (H0, H1)
            curves = {i: g[0] for i, g in zip(ref, got)}
            pid = idx.p_id.to_numpy()
            between = []
            for p_ in np.unique(pid[ref]):
                mine = [i for i in ref if pid[i] == p_]
                between += [np.abs(curves[a] - curves[b]).sum(1) * (grid[1] - grid[0]) for k, a in enumerate(mine) for b in mine[k + 1:]]
            between = np.nanmedian(between, axis=0) if between else np.array([np.nan, np.nan])
            med = np.nanmedian(stretch, axis=0)
            key = f"{name}|{sig}"
            res[key] = {"slot_min": slot, "dim": {**tda.DEFAULTS, **SET[name]}["dim"], "n": ns, "n_ref_days": int(len(ref)),
                        "ref_min_points": int(npts[ref].min()), "stuck_days": round(float((run[npts > 0] >= 60).mean()), 3), "between_day": between.round(5).tolist(),
                        "stretch": med.round(5).tolist(), "ratio": (med / between).round(3).tolist(),
                        "share_days": [round(float((df.n >= n).mean()), 3) for n in ns],
                        "share_exac": [round(float((df[df.label == 1].n >= n).mean()), 3) for n in ns],
                        "share_days_24": round(float((df.n >= 24).mean()), 3), "share_exac_24": round(float((df[df.label == 1].n >= 24).mean()), 3)}
            r = res[key]
            print(f"\n{key}  ({slot}-min slots, {r['n_ref_days']} reference days with >= {r['ref_min_points']} points; {r['stuck_days']:.1%} of days with a shape have a stuck hour)")
            print("  n points  | minutes covered | ratio H0  ratio H1 | days with >= n  exac days with >= n")
            for j, n in enumerate(ns):
                print(f"  {n:8d}  | {n * slot:7d} min     | {r['ratio'][j][0]:7.2f}  {r['ratio'][j][1]:7.2f}  | {r['share_days'][j]:6.1%}          {r['share_exac'][j]:6.1%}")
    return res


def radii():
    res = {}
    q = [0, .001, .01, .1, .5, .9, .99, .999, 1]
    for f in sorted((REPORTS_DIR / "tda" / "diagrams" / "alpha").glob("*.csv.gz")):
        d = pd.read_csv(f, usecols=["p_id", "date", "h", "birth", "death"], dtype={"p_id": str})
        d = d[np.isfinite(d.death)]
        key = f.name.replace(".csv.gz", "").replace("__", "|")
        h0, h1 = d[d.h == 0], d[d.h == 1]
        r = {"quantiles": q, "h0_death": h0.death.quantile(q).round(3).tolist(),
             "h1_birth": h1.birth.quantile(q).round(3).tolist(), "h1_death": h1.death.quantile(q).round(3).tolist()}
        lo, hi = float(min(h0.death[h0.death > 0].min(), h1.birth[h1.birth > 0].min())), float(max(h0.death.max(), h1.death.max()))
        days = list(d.groupby(["p_id", "date"]))
        pick = RNG.choice(len(days), min(300, len(days)), replace=False)
        fine = np.geomspace(lo, hi, 4000)
        err = {}
        for sp in ("log", "linear"):
            for K in (8, 16, 32, 64, 128, 256):
                g = np.geomspace(lo, hi, K) if sp == "log" else np.linspace(lo, hi, K)
                e = []
                for i in pick:
                    dd = days[i][1]
                    for h in (0, 1):
                        b = dd[dd.h == h][["birth", "death"]].to_numpy()
                        if not len(b):
                            continue
                        exact = ((b[:, :1].T <= fine[:, None]) & (fine[:, None] < b[:, 1:].T)).sum(1)
                        at = ((b[:, :1].T <= g[:, None]) & (g[:, None] < b[:, 1:].T)).sum(1)
                        step = at[np.clip(np.searchsorted(g, fine, side="right") - 1, 0, K - 1)]   # read off the grid
                        w = np.diff(fine, append=fine[-1])
                        if (exact * w).sum() > 0:
                            e.append((h, float((np.abs(exact - step) * w).sum() / (exact * w).sum())))
                err[f"{sp}{K}"] = [round(float(np.median([v for h, v in e if h == k])), 3) for k in (0, 1)]
        r |= {"lo": round(lo, 4), "hi": round(hi, 3), "error": err, "n_days": int(len(pick))}
        res[key] = r
        print(f"\n{key}: smallest finite value {lo:.3g}, largest {hi:.3g}")
        print("  quantiles      " + "  ".join(f"{x:>7}" for x in q))
        for k in ("h0_death", "h1_birth", "h1_death"):
            print(f"  {k:13s}  " + "  ".join(f"{x:7.3g}" for x in r[k]))
        print("  median area error, H0/H1:", {k: v for k, v in err.items()})
    return res


if __name__ == "__main__":
    for what in sys.argv[1:] or ["points", "radii"]:
        got = {"points": points, "radii": radii}[what]()
        out = json.loads(OUT.read_text()) if OUT.exists() else {}      # re-read: another run may have written
        out[what] = got
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, separators=(",", ":")))
