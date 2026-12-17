"""Topological change detection on the original values: two days, two shapes.

At the first arrival after each `stride_min`, take the PAST window (the 24 h before the
present one) and the PRESENT window (the last 24 h). Each becomes a persistence diagram,
all of it done by GUDHI (gudhi.inria.fr):

  1. consecutive readings, (x_i, x_i+1, x_i+2) gudhi.point_cloud.timedelay.TimeDelayEmbedding
  2. the same number of points on both sides gudhi.subsampling.choose_n_farthest_points
  3. a ball grows around every point; the    gudhi.AlphaComplex (radii, not squared)
     union's shape is tracked as it grows
  4. how far apart the two diagrams are      gudhi.wasserstein.wasserstein_distance (order 2, H0)
                                             gudhi.bottleneck_distance (H1)

    H0  clusters. Each point starts alone; a cluster dies when its ball touches another.
    H1  loops. A loop is born when the balls close a ring, and dies when it fills in.

The score of each stream is a distance between the past and present diagrams in that
dimension: how far the bars must move to turn one day's shape into the next day's. These
are the standard distances between diagrams, and they are stable: a small change in the
readings moves them only a little.
  clusters  Wasserstein-2: every bar counts, the large ones most.
  loops     bottleneck (the largest single move): noise makes hundreds of tiny loops,
            and a sum over them buries the one that matters. On synthetic days a new
            cycle scored 7.5x no-change by bottleneck, 2.3x by W2 and 1.1x by W1;
            louder noise and spikes scored 2.8x and 2.7x by W2 on clusters. Its threshold is calibrated on no-change
noise from the patient's own data, like every other detector.

Adapted from a sliding-window TDA notebook (Perea & Harer 2015; Seversky et al. 2016):
  * it reads the column it is run on in its ORIGINAL units (`priors["r"]`: raw HRV/HR
    with `--on raw`, binned like every detector), not the whitened z: the shape of the
    day itself. z still decides when the detector is armed; the threshold comes from the
    no-change twin, which carries the same original values;
  * a window is 24 h of clock time, a whole day-night cycle. It may contain watch-off
    gaps (two unbroken days almost never happen), but a delay vector is formed only from
    consecutive readings at most `pair_max_min` apart, so no point joins readings across
    a gap. A window needs `min_points` such vectors;
  * both windows are compared at the same number of points, because H0 distances shrink
    as a cloud gets denser;
  * subsampling is greedy farthest-point from the first point (deterministic), not random;
  * the threshold is calibrated on the no-change twin, not set from the whole record's
    mean and SD (that one looked at the future).

It stays silent for the first `wait_min` (7 days). Before then its threshold comes from a
twin of one worn day, and a change in shape between two windows is a statistic whose
spread one day cannot show: on real heart rate it fired 5.1 times per worn day in week
one, against 0.5 afterwards. Measured on two training patients, 12 Dec 2026.

The score is set at each evaluation and held until the next one. Causal: an evaluation at
time T uses readings up to T.
"""

import numpy as np
from wearable.cpd._contracts import series, positive, hit, excess

DEFAULTS = {
    "half_min": 1440.0,        # each window's length (24 h)
    "stride_min": 60.0,        # evaluate every hour (a 24-h window moves 4 % per hour)
    "pair_max_min": 30.0,      # longest step allowed inside one delay vector
    "max_points": 96,          # subsample (greedy farthest point)
    "min_points": 24,          # fewer delay vectors in a window: no score
    "wait_min": 10080.0,       # silent for the patient's first 7 days (see below)
}
THRESHOLDS = {"clusters": np.inf, "loops": np.inf}   # original units: no fallback, calibrate
PHENO_CLUSTERS = "TDA_Cluster_Shift"
PHENO_LOOPS = "TDA_Loop_Shift"


def embed(t, z, pair_max):
    """(z_i, z_i+1, z_i+2) for every run of three readings with no step over `pair_max`."""
    from gudhi.point_cloud.timedelay import TimeDelayEmbedding
    if len(z) < 3:
        return np.zeros((0, 3))
    x = np.asarray(z, float)
    cut = np.flatnonzero(np.diff(t) > pair_max) + 1        # a gap: a NaN between the runs
    x = np.insert(x, cut, np.nan)
    pts = TimeDelayEmbedding(dim=3, delay=1)(x)
    return pts[np.isfinite(pts).all(axis=1)]


def diagrams(cloud, n_points):
    """-> (H0, H1) finite persistence diagrams of `n_points` of the cloud, in ball radii."""
    import gudhi
    from gudhi.subsampling import choose_n_farthest_points
    pts = np.asarray(choose_n_farthest_points(points=cloud, nb_points=int(n_points), starting_point=0))
    st = gudhi.AlphaComplex(points=pts).create_simplex_tree(output_squared_values=False)
    st.compute_persistence()
    out = []
    for k in (0, 1):
        d = st.persistence_intervals_in_dimension(k)
        out.append(d[np.isfinite(d[:, 1]) & (d[:, 1] > d[:, 0])] if len(d) else np.zeros((0, 2)))
    return out


def distance(a, b, k):
    """H0: Wasserstein-2. H1: bottleneck (see the docstring for why they differ).
    Exact optimal transport (POT), not gudhi.hera: hera's auction never returns on two
    diagrams equal to rounding error, and the twin repeats whole days, so it hung there."""
    import gudhi
    from gudhi.wasserstein import wasserstein_distance
    return float(wasserstein_distance(a, b, order=2) if k == 0 else gudhi.bottleneck_distance(a, b))


def score(time, values, priors=None, **params):
    p = {**DEFAULTS, **params}
    t, z, _ = series(time, values, priors)
    x = np.asarray((priors or {}).get("r", z), float)     # original values; z only as fallback
    positive(half_min=p["half_min"], stride_min=p["stride_min"],
             pair_max_min=p["pair_max_min"], max_points=p["max_points"])
    n = len(z)
    out = {"clusters": np.full(n, np.nan), "loops": np.full(n, np.nan)}
    w = p["half_min"]
    ok = np.flatnonzero(np.isfinite(z) & np.isfinite(x))
    bt, bz = t[ok], x[ok]
    if bt.size < 6:
        return out
    grid, due = [], bt[0] + 2 * w
    for arrival in bt:                       # first arrival after each due time
        if arrival >= due:
            grid.append(arrival)
            due = arrival + p["stride_min"]
    last_i, last_val = None, (np.nan, np.nan)
    for T in grid:
        j = np.searchsorted(bt, T, side="right") - 1
        past, pres = (bt > T - 2 * w) & (bt <= T - w), (bt > T - w) & (bt <= T)
        a = embed(bt[past], bz[past], p["pair_max_min"])
        b = embed(bt[pres], bz[pres], p["pair_max_min"])
        val = (np.nan, np.nan)
        if len(a) >= p["min_points"] and len(b) >= p["min_points"]:
            m = min(len(a), len(b), int(p["max_points"]))
            da, db = diagrams(a, m), diagrams(b, m)
            val = (distance(da[0], db[0], 0), distance(da[1], db[1], 1))
        i = int(ok[j])
        if last_i is not None and i > last_i:
            out["clusters"][last_i:i], out["loops"][last_i:i] = last_val
        last_i, last_val = i, val
    if last_i is not None:
        out["clusters"][last_i:], out["loops"][last_i:] = last_val
    for s in out.values():
        s[~np.isfinite(z) | (t - t[0] < max(p["wait_min"], 2 * w))] = np.nan
    return out


def detect(time, values, priors=None, **params):
    n = len(values)
    out = {"anomaly": np.zeros(n, int),
           "phenotype": np.full(n, "normal", dtype=object),
           "magnitude": np.zeros(n), "severity": np.zeros(n)}
    if n < 2:
        return out
    s = score(time, values, priors, **params)
    out["scores"] = s
    th = {**THRESHOLDS, **(priors or {}).get("thresholds", {})}
    out["available"] = np.any(np.stack([np.isfinite(v) & np.isfinite(th[k])
                                        for k, v in s.items()]), axis=0)
    for name, pheno in (("loops", PHENO_LOOPS), ("clusters", PHENO_CLUSTERS)):
        x = s[name]
        fired = hit(x, th[name])
        out["anomaly"][fired] = 1
        out["phenotype"][fired] = pheno
        out["magnitude"][fired] = x[fired]
        out["severity"][fired] = excess(x, th[name])[fired]
    return out


# --- registry metadata (auto-discovered; see wearable/registry.py) ---
LABEL = "Distance between two days' persistence diagrams (GUDHI)"
PHENOTYPES = (PHENO_CLUSTERS, PHENO_LOOPS)


if __name__ == "__main__":
    r = np.random.default_rng(0)
    t = np.arange(0, 6 * 1440, 10.0)
    z = r.normal(size=t.size)
    z[t > 4 * 1440] = np.sin(np.arange((t > 4 * 1440).sum()) * 0.6) * 2.5   # noise -> a cycle
    s = score(t, z, {"step_min": 10.0}, wait_min=0)
    before, after = np.nanmax(s["loops"][t < 3.9 * 1440]), np.nanmax(s["loops"][t > 4.5 * 1440])
    assert after > 2 * before, (before, after)
    gap = t.copy(); gap[300:] += 600                                       # a 10-h hole
    zg = z.copy(); zg[300] = 50.0                                          # one wild reading after it
    assert len(embed(gap[295:305], zg[295:305], 30.0)) == 6, "a delay vector crossed the gap"
    pre = score(t[:500], z[:500], {"step_min": 10.0}, wait_min=0)["loops"]
    assert np.array_equal(np.nan_to_num(pre, nan=-1), np.nan_to_num(s["loops"][:500], nan=-1)), "not causal"
    assert not np.isfinite(score(t, z, {"step_min": 10.0})["loops"]).any(), "spoke inside its 7-day wait"
    big = score(t, z, {"step_min": 10.0, "r": 70 + 10 * z}, wait_min=0)["loops"]       # original units
    assert np.allclose(big, 10 * s["loops"], equal_nan=True), "did not read the original values"
    print(f"ok: a switch from noise to a cycle moves the loop score {before:.2f} -> {after:.2f}; "
          "reads original values; no delay vector across a gap; prefix run identical (causal); silent in the first 7 days")
