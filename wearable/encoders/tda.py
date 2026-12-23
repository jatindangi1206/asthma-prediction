"""Topological summary of one day — persistent homology of its point cloud.

    python -m wearable encode tda --signal hr

No network and nothing learned: the shape of the classified day, as numbers. All of the
topology is GUDHI's (gudhi.inria.fr); this file only picks the day and the settings.
  1. The classified day (the window's last `profile` slots, 10 min each by default) in its
     ORIGINAL units — no standardising. A slot's readings become their median (`slot_stat`). Every `dim` consecutive slots that all hold a
     reading make one point: (x_t, x_t+1, x_t+2) at dim 3, (x_t, x_t+1) at dim 2. No point
     ever spans a gap, and the day's end is not joined to its start. (TimeDelayEmbedding,
     delay 1.) `slot_min` sets the slot size per channel, e.g. {"hr": 1} reads heart rate
     at its native minute (1,440 slots, up to 1,438 points); HRV
     arrives every 10 min, so it stays at the step's 10-min default.
  2. Persistent homology on all of them: AlphaComplex, or Vietoris-Rips with `complex="rips"`. `points` set to an int
     would thin to that many by farthest-point sampling (choose_n_farthest_points); off by default.
     A ball grows around every point; H0 = clusters, H1 = loops. Radii in the signal's
     own units (ms for HRV, bpm for HR).
  3. Each diagram -> 5 statistics of its lifetimes (count, sum, max, mean, SD), its
     persistent entropy (representations.Entropy) and its Betti curve at 16 radii
     (representations.BettiCurve): 22 numbers. H0 and H1: 44 numbers per day.
A day with fewer than `min_minutes` of points (4 h: 24 points at 10 min, 240 at 1 min) stays blank.

Why consecutive readings: they are correlated, so the cloud is not a random scatter; its
shape is what happened that day. The hypothesis is that an exacerbation day's shape
differs from the days before it. `ONE_DAY` makes `join` treat the 44 numbers as day
features: `--baseline N` adds each one against the patient's own previous N days
(`<col>_rel`, the "change"), and `--days 7` lags them, one token per day for `transformer`.
They reach the model as they are — `model` compresses only an unlagged block wider than 64.

The radii grid is per channel (RANGE). Before 22 Dec it was one log-spaced 0.25-45 grid for both: on real worn days
(14 Dec 2026, 10-min slots) H1 deaths reach 44 ms (99th pct) on HRV and 21 bpm on HR.
A worn day gives a median of 17 points on HRV and 39 on HR; 45 % / 60 % reach 24.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

LABEL = "Persistent homology of one day's consecutive readings, GUDHI (44 numbers)"
# points=None: every embedded point, no thinning; slot_stat: a slot's readings -> their median
# (both the user's, 21 Dec 2026). An int `points` thins by farthest-point sampling.
# complex: "alpha" (AlphaComplex) or "rips" (Vietoris-Rips) — the user asked for both, 21 Dec 2026.
# min_minutes: a day needs this many minutes of points (the user, 22 Dec 2026: 4 h for every signal,
# = 24 points at 10-min slots, 240 at 1-min) — scripts/tda_settings_study.py points.
DEFAULTS = {"points": None, "min_minutes": 240, "dim": 3, "slot_min": {}, "slot_stat": "median", "complex": "alpha"}
# Named settings: `experiment` makes one input variant per entry, `embed@tda-<name>`.
SETTINGS = {"2d": {"dim": 2}, "1m": {"slot_min": {"hr": 1}},
            "2d-1m": {"dim": 2, "slot_min": {"hr": 1}}}
SETTINGS |= {"rips": {"complex": "rips"}, **{f"{k}-rips": {**v, "complex": "rips"} for k, v in SETTINGS.items()}}
ONE_DAY = True                            # the classified day only: encode runs with days=1
# Ball radii per channel, log-spaced from the smallest finite bar to the 99.9th percentile of deaths
# over that channel's settings (scripts/tda_settings_study.py radii, 21 Dec 2026; the user, 22 Dec):
# HRV 0.25-53 ms, HR 0.04-35 bpm. Any other channel keeps the old shared 0.25-45.
RANGE = {"hrv": (0.25, 53.0), "hr": (0.04, 35.0)}
grid = lambda signal, k: np.geomspace(*RANGE.get(signal, (0.25, 45.0)), k)
RADII = grid("hr", 16)                    # the default channel's; encode() picks the signal's own


def min_points(p: dict, slots_per_day: int) -> int:
    """`min_minutes` as a number of points at this slot size."""
    return int(np.ceil(p["min_minutes"] * slots_per_day / 1440))


def _summary(d: np.ndarray, radii=RADII) -> list[float]:
    from gudhi.representations import BettiCurve, Entropy
    d = d[np.isfinite(d[:, 1]) & (d[:, 1] > d[:, 0])] if len(d) else np.zeros((0, 2))
    if not len(d):
        return [0.0] * (6 + len(radii))
    life = d[:, 1] - d[:, 0]
    entropy = Entropy(mode="scalar", normalized=False).fit_transform([d])[0, 0]
    betti = BettiCurve(predefined_grid=radii).fit_transform([d])[0]
    return [len(life), life.sum(), life.max(), life.mean(), life.std(), float(entropy), *map(float, betti)]


def cloud(x: np.ndarray, points: int, min_points: int, dim: int = 3):
    """-> the subsampled `dim`-D points of consecutive slots, or None if too few."""
    from gudhi.point_cloud.timedelay import TimeDelayEmbedding
    from gudhi.subsampling import choose_n_farthest_points
    pts = TimeDelayEmbedding(dim=int(dim), delay=1)(np.asarray(x, float))
    pts = pts[np.isfinite(pts).all(axis=1)]          # a slot without a reading breaks the run
    if len(pts) < min_points:
        return None
    if points is None or len(pts) <= int(points):
        return pts
    return np.asarray(choose_n_farthest_points(points=pts, nb_points=int(points), starting_point=0))


def diagrams(pts: np.ndarray, complex: str = "alpha"):
    """-> (H0, H1) persistence intervals in BALL RADII. alpha: AlphaComplex (repeated points merged).
    rips: Vietoris-Rips; GUDHI gives edge lengths (= 2 x ball radius), halved here so one radius
    grid reads both. The raw Rips files (scripts/tda_diagrams.py rips) keep edge lengths."""
    import gudhi
    if complex == "rips":
        from gudhi.sklearn.rips_persistence import RipsPersistence
        h0, h1 = RipsPersistence(homology_dimensions=[0, 1], n_jobs=1).fit_transform([pts])[0]
        return np.asarray(h0).reshape(-1, 2) / 2, np.asarray(h1).reshape(-1, 2) / 2
    st = gudhi.AlphaComplex(points=pts).create_simplex_tree(output_squared_values=False)
    st.compute_persistence()
    return st.persistence_intervals_in_dimension(0), st.persistence_intervals_in_dimension(1)


def _one(args) -> np.ndarray:
    x, points, need, dim, cx, radii = (*args, "alpha", RADII)[:6]
    pts = cloud(x, points, need, dim)
    if pts is None:
        return np.full(2 * (6 + len(radii)), np.nan, dtype=np.float32)
    h0, h1 = diagrams(pts, cx)
    return np.asarray(_summary(h0, radii) + _summary(h1, radii), dtype=np.float32)


def encode(series, **params):
    """(n, days*profile) windows, oldest slot first, NaN where unobserved -> (n, 44).
    Only the last `profile` slots — the classified day — are used."""
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    series = np.asarray(series, dtype=float)
    day = int(params.get("profile") or series.shape[1])
    radii = grid(params.get("signal", "hr"), len(RADII))
    jobs = [(row[-day:], p["points"], min_points(p, day), p["dim"], p["complex"], radii) for row in series]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(_one, jobs, chunksize=64))
    return np.stack(out) if out else np.zeros((0, 44), dtype=np.float32)


if __name__ == "__main__":
    t = np.arange(144)
    rng = np.random.default_rng(0)
    ring = 70 + 15 * np.sin(t / 3.0)                       # a clean rhythm, HR-like units
    noise = 70 + rng.normal(scale=3.0, size=144)
    f = encode(np.stack([ring, noise]), profile=144)
    assert f.shape == (2, 44) and f[0, 22 + 2] > 3 * f[1, 22 + 2], f[:, 24]   # longest loop
    # original units: the same rhythm twice as large has loops about twice as long
    big = encode((70 + 30 * np.sin(t / 3.0))[None], profile=144)
    assert 1.6 < big[0, 24] / f[0, 24] < 2.4, (big[0, 24], f[0, 24])
    # no point spans a gap: a hole in the rhythm leaves the remaining points on the ring
    holed = ring.copy(); holed[60:70] = np.nan
    h = _one((holed, 256, 24, 3))
    assert np.isfinite(h).all() and abs(h[24] - f[0, 24]) < 0.25 * f[0, 24], (h[24], f[0, 24])
    # only the last day of the window is read
    two = encode(np.concatenate([noise, ring])[None], profile=144)
    assert np.allclose(two[0], f[0]), "read more than the classified day"
    assert np.isnan(_one((np.full(144, np.nan), 256, 24, 3))).all()
    # 2-D: a point needs 2 readings in a row, so a day of isolated pairs has points in 2-D only
    pairs = np.full(144, np.nan); pairs[::3] = 70 + rng.normal(size=48); pairs[1::3] = 71 + rng.normal(size=48)
    assert np.isnan(_one((pairs, 256, 24, 3))).all() and np.isfinite(_one((pairs, 256, 24, 2))).all()
    # 2-D and 3-D see the same rhythm as a loop
    assert encode(ring[None], profile=144, dim=2)[0, 24] > 3 * encode(noise[None], profile=144, dim=2)[0, 24]
    # 1-min slots: all 1,438 points, no thinning, still 44 numbers
    fine = 70 + 15 * np.sin(np.arange(1440) / 30.0) + rng.normal(scale=.5, size=1440)
    assert np.isfinite(encode(fine[None], profile=1440)).all()
    # Vietoris-Rips sees the same loop, in the same ball-radius units
    rr = encode(ring[None], profile=144, complex="rips")[0, 24]
    assert rr > 3 * encode(noise[None], profile=144, complex="rips")[0, 24] and 0.5 < rr / f[0, 24] < 2, (rr, f[0, 24])
    print("ok: a rhythm's loop outlives noise's", f[:, 24].round(2), "; scale kept (x2 ->",
          round(float(big[0, 24] / f[0, 24]), 2), "); no point across a gap; last day only;",
          "2-D keeps days 3-D drops; 1-min day encodes")
