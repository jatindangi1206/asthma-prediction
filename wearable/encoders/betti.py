"""Betti vector of one day: how many clusters (H0) and loops (H1) are alive at each ball radius.

    python -m wearable encode betti --signal hr

The same day, point cloud and persistence diagram as `tda` (imported, not re-implemented:
`tda.cloud`, `tda.diagrams`), reduced to the Betti curves alone on a finer grid: 128 radii,
log-spaced per channel (tda.RANGE: HRV 0.25-53 ms, HR 0.04-35 bpm). H0 at 128 radii, then
H1 at 128 radii = 256 numbers per day, one token per day. Betti_k(r) = the number of bars of
dimension k with birth <= r < death (GUDHI's BettiCurve); the cluster that never dies is left
out, so H0 is one less than the number of connected pieces. A day under `min_points` points
stays blank, as in `tda`.

Same settings and variants as `tda` (`embed@betti`, `-2d`, `-1m`, `-2d-1m`). Its cache key
hashes this file only: editing `tda.cloud`/`tda.diagrams` needs `--force` here.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wearable.encoders import tda

LABEL = "Betti numbers of one day's persistence diagram at 128 radii, H0 + H1 (256 numbers)"
DEFAULTS = dict(tda.DEFAULTS)
SETTINGS = tda.SETTINGS
ONE_DAY = True
RADII = tda.grid("hr", 128)            # 128 per channel since 22 Dec (the user): ~3 % H0 error, see tda.RANGE


def betti(d: np.ndarray, radii=RADII) -> np.ndarray:
    """One diagram -> its Betti number at each radius in `radii`."""
    from gudhi.representations import BettiCurve
    d = d[np.isfinite(d[:, 1]) & (d[:, 1] > d[:, 0])] if len(d) else np.zeros((0, 2))
    return BettiCurve(predefined_grid=radii).fit_transform([d])[0] if len(d) else np.zeros(len(radii))


def _one(args) -> np.ndarray:
    x, points, need, dim, cx, radii = (*args, "alpha", RADII)[:6]
    pts = tda.cloud(x, points, need, dim)
    if pts is None:
        return np.full(2 * len(radii), np.nan, dtype=np.float32)
    return np.concatenate([betti(h, radii) for h in tda.diagrams(pts, cx)]).astype(np.float32)


def encode(series, **params):
    """(n, days*profile) windows, NaN where unobserved -> (n, 256). Only the last `profile`
    slots, the classified day, are read."""
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    series = np.asarray(series, dtype=float)
    day = int(params.get("profile") or series.shape[1])
    radii = tda.grid(params.get("signal", "hr"), len(RADII))
    jobs = [(row[-day:], p["points"], tda.min_points(p, day), p["dim"], p["complex"], radii) for row in series]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(_one, jobs, chunksize=64))
    return np.stack(out) if out else np.zeros((0, 2 * len(RADII)), dtype=np.float32)


if __name__ == "__main__":
    t = np.arange(144)
    ring = 70 + 15 * np.sin(t / 3.0)
    f = encode(np.stack([ring, np.full(144, np.nan)]), profile=144)
    assert f.shape == (2, 2 * len(RADII)) and np.isnan(f[1]).all()
    # the vector is exactly "bars alive at r", counted straight from the diagrams
    h0, h1 = tda.diagrams(tda.cloud(ring, 256, 24))
    alive = lambda d, r: int(((d[:, 0] <= r) & (r < d[:, 1]) & np.isfinite(d[:, 1])).sum())
    K = len(RADII)
    assert [alive(h0, r) for r in RADII] == list(f[0, :K]) and [alive(h1, r) for r in RADII] == list(f[0, K:])
    assert f[0, K:].max() >= 1, "a clean rhythm should show a loop at some radius"
    print("betti ok")
