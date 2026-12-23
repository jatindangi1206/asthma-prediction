"""Betti numbers per point (the supervisor, 18 Dec): the `betti` vector of one day divided by
the number of distinct points in that day's cloud.

    python -m wearable encode betti_norm --signal hr --slot_min "{'hr': 1}"

GUDHI's alpha complex merges repeated points (whole-bpm heart rate repeats many), so every day's
H0 starts at (n - 1) / n and a 100-point day compares with a 700-point one. Same cloud, diagram,
radii per channel and complex as `betti` (imported). Variant `embed@betti_norm-1m`: HR at its
native minute, HRV at 10 min.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from wearable.encoders import betti, tda

LABEL = "Betti numbers per point: H0 + H1 at 128 radii on every embedded point, / points in the cloud"
DEFAULTS = betti.DEFAULTS
SETTINGS = {"1m": {"slot_min": {"hr": 1}}}
ONE_DAY = True


def _one(args) -> np.ndarray:
    pts = tda.cloud(*args[:4])
    return betti._one(args) / (len(np.unique(pts, axis=0)) if pts is not None else 1)


def encode(series, **params):
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    series = np.asarray(series, dtype=float)
    day = int(params.get("profile") or series.shape[1])
    radii = tda.grid(params.get("signal", "hr"), len(betti.RADII))
    jobs = [(row[-day:], p["points"], tda.min_points(p, day), p["dim"], p["complex"], radii) for row in series]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(_one, jobs, chunksize=64))
    return np.stack(out) if out else np.zeros((0, 2 * len(betti.RADII)), dtype=np.float32)


if __name__ == "__main__":
    x = np.r_[np.full(30, 70.0), 70 + np.round(10 * np.sin(np.arange(200) / 4))]   # repeats + a rhythm
    f = encode(np.stack([x, np.full(230, np.nan)]), profile=230)
    assert f.shape == (2, 2 * len(betti.RADII)) and np.isnan(f[1]).all()
    pts = tda.cloud(x, None, 24)
    n = len(np.unique(pts, axis=0))
    assert np.isclose(f[0, 0], (n - 1) / n), "H0 at the smallest radius = (distinct points - 1) / distinct points"
    assert np.allclose(f[0], np.concatenate([betti.betti(h) for h in tda.diagrams(pts)]) / n)
    hrv = encode(x[None], profile=230, signal="hrv")[0]
    assert not np.allclose(hrv, f[0]), "HRV reads its own radius grid"
    print("betti_norm ok")
