from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

LABEL = "Persistent homology of one day's consecutive readings, GUDHI (44 numbers)"
DEFAULTS = {"points": None, "min_minutes": 240, "dim": 3, "slot_min": {}, "slot_stat": "median", "complex": "alpha"}
SETTINGS = {"2d": {"dim": 2}, "1m": {"slot_min": {"hr": 1}},
            "2d-1m": {"dim": 2, "slot_min": {"hr": 1}}}
SETTINGS |= {"rips": {"complex": "rips"}, **{f"{k}-rips": {**v, "complex": "rips"} for k, v in SETTINGS.items()}}
ONE_DAY = True
RANGE = {"hrv": (0.25, 53.0), "hr": (0.04, 35.0)}
grid = lambda signal, k: np.geomspace(*RANGE.get(signal, (0.25, 45.0)), k)
RADII = grid("hr", 16)


def min_points(p: dict, slots_per_day: int) -> int:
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
    from gudhi.point_cloud.timedelay import TimeDelayEmbedding
    from gudhi.subsampling import choose_n_farthest_points
    pts = TimeDelayEmbedding(dim=int(dim), delay=1)(np.asarray(x, float))
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < min_points:
        return None
    if points is None or len(pts) <= int(points):
        return pts
    return np.asarray(choose_n_farthest_points(points=pts, nb_points=int(points), starting_point=0))


def diagrams(pts: np.ndarray, complex: str = "alpha"):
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
    ring = 70 + 15 * np.sin(t / 3.0)
    noise = 70 + rng.normal(scale=3.0, size=144)
    f = encode(np.stack([ring, noise]), profile=144)
    assert f.shape == (2, 44) and f[0, 22 + 2] > 3 * f[1, 22 + 2], f[:, 24]
    big = encode((70 + 30 * np.sin(t / 3.0))[None], profile=144)
    assert 1.6 < big[0, 24] / f[0, 24] < 2.4, (big[0, 24], f[0, 24])
    holed = ring.copy(); holed[60:70] = np.nan
    h = _one((holed, 256, 24, 3))
    assert np.isfinite(h).all() and abs(h[24] - f[0, 24]) < 0.25 * f[0, 24], (h[24], f[0, 24])
    two = encode(np.concatenate([noise, ring])[None], profile=144)
    assert np.allclose(two[0], f[0]), "read more than the classified day"
    assert np.isnan(_one((np.full(144, np.nan), 256, 24, 3))).all()
    pairs = np.full(144, np.nan); pairs[::3] = 70 + rng.normal(size=48); pairs[1::3] = 71 + rng.normal(size=48)
    assert np.isnan(_one((pairs, 256, 24, 3))).all() and np.isfinite(_one((pairs, 256, 24, 2))).all()
    assert encode(ring[None], profile=144, dim=2)[0, 24] > 3 * encode(noise[None], profile=144, dim=2)[0, 24]
    fine = 70 + 15 * np.sin(np.arange(1440) / 30.0) + rng.normal(scale=.5, size=1440)
    assert np.isfinite(encode(fine[None], profile=1440)).all()
    rr = encode(ring[None], profile=144, complex="rips")[0, 24]
    assert rr > 3 * encode(noise[None], profile=144, complex="rips")[0, 24] and 0.5 < rr / f[0, 24] < 2, (rr, f[0, 24])
    print("ok: a rhythm's loop outlives noise's", f[:, 24].round(2), "; scale kept (x2 ->",
          round(float(big[0, 24] / f[0, 24]), 2), "); no point across a gap; last day only;",
          "2-D keeps days 3-D drops; 1-min day encodes")
