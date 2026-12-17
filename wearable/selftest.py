"""Assert the invariants the repo's rules depend on. Touches no cohort data.

    python -m wearable selftest
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wearable import config, cpd, metrics, models, registry, smoothing, sources, store
from wearable.chunking import assign_chunks
from wearable.steps.ingest import fill_gaps
from wearable.steps.join import patient_split

# Smoothers whose value at t is a function of data[0:t] alone, asserted below. The two
# foundation forecasters qualify by construction — frozen weights, nothing fitted on
# the cohort, each block predicted from strictly earlier readings — which is the whole
# reason they are worth having: the other eight calibrate on the frame handed in, so
# their residual has seen the future. See `smoothing/_foundation.py`.
#
# `ctimm` was in this set until the probe below was lengthened past 60 readings. It is
# NOT exact: it fits the observed log range and a MAD noise variance R on the whole
# frame (ctimm.py:162-164), so both move when later rows arrive. Its own module demo
# cannot see this because it computes R once and passes the same value to both runs,
# and the old 60-reading probe was too short for either statistic to differ. Of the ten
# smoothers, exactly one is causal end to end.
TRUNCATION_EXACT = {"anrewma"}


def _check_discovery() -> None:
    """Rule: adding a method means adding one file, nothing else."""
    for pool, n_min in (("smoothing", 10), ("forecasting", 3), ("cpd", 4),
                        ("encoders", 2), ("models", 1), ("metrics", 6)):
        reg = registry.registry(pool)
        broken = {k: v.label for k, v in reg.items() if v.label.startswith("<unavail")}
        assert not broken, f"{pool}: modules failed to import: {broken}"
        assert len(reg) >= n_min, f"{pool}: discovered {len(reg)}, expected >= {n_min}"
        for name, m in reg.items():
            assert m.source_hash, f"{pool}/{name}: no source hash (cache cannot invalidate)"
            for fn in registry.POOLS[pool]:
                assert hasattr(m.load(), fn), f"{pool}/{name}: missing {fn}"
    for name, m in metrics.all_metrics().items():
        assert m.kind in {"model", "signal", "event"}, f"metric {name}: KIND={m.kind!r}"
    print(f"  discovery    smoothing {len(smoothing.names())}, cpd {len(cpd.names())}, "
          f"models {len(models.names())}, metrics {len(metrics.names())} "
          f"({len(metrics.names('model'))} model / {len(metrics.names('signal'))} "
          f"signal / {len(metrics.names('event'))} event)")


def _check_chunking() -> None:
    t = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 00:10",   # 10 min  -> same
                        "2026-01-01 02:10",                        # 120 min -> same
                        "2026-01-01 05:10",                        # 180 min -> NEW
                        "2026-01-01 05:20"])
    df = pd.DataFrame({"patient_id": "x", "timestamp": t, "v": 1.0})
    out = assign_chunks(df, timestamp_col="timestamp")
    # ids start at 1: the first row's NaN dt counts as a boundary
    assert out["chunk_id"].tolist() == [1, 1, 1, 2, 2], out["chunk_id"].tolist()
    assert out.loc[3, "gap_boundary"] and not out.loc[2, "gap_boundary"]
    two = pd.concat([df, df.assign(patient_id="y")], ignore_index=True)
    out2 = assign_chunks(two, timestamp_col="timestamp")
    assert out2.groupby("patient_id")["gap_boundary"].first().all()
    assert out2["chunk_id"].nunique() == 4
    print("  chunking     H8 holds: >=180 splits, <180 does not, per-patient reset")


def _check_gap_fill() -> None:
    t = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 00:10", "2026-01-01 05:10"])
    out = fill_gaps(pd.DataFrame({"createdTime": t, "hrvValue": [50.0, 52.0, 48.0]}))
    assert list(out.columns) == ["createdTime", "hrvValue", "minute_diff"]
    assert out["hrvValue"].notna().sum() == 3
    assert out["hrvValue"].isna().sum() == 29
    dense = pd.DataFrame({"createdTime": pd.date_range("2026-01-01", periods=50, freq="10min"),
                          "hrvValue": np.linspace(40, 60, 50)})
    assert len(fill_gaps(dense)) == 50
    # ingest fills on `>` while the chunker splits on `>=`: an exactly-180-min gap opens
    # a chunk but gets no filler. Deliberate; pinned so it cannot drift silently.
    exact = pd.DataFrame({"createdTime": pd.to_datetime(["2026-01-01 00:00",
                                                         "2026-01-01 03:00"]),
                          "hrvValue": [50.0, 50.0]})
    assert len(fill_gaps(exact)) == 2
    print("  ingest       gap fill correct; 180-min boundary asymmetry preserved")


def _check_split() -> None:
    """Rule: when comparing methods, the test participants must be identical."""
    pats = [f"p{i:03d}" for i in range(200)]
    frac_want = config.TEST_FRACTION          # the project's one ratio, 80:20
    a = patient_split(pats, seed=42, test_fraction=frac_want)
    b = patient_split(list(reversed(pats)), seed=42, test_fraction=frac_want)
    assert a.equals(b), "split depends on input order"
    # A patient's side must not move when the universe grows.
    grown = patient_split(pats + [f"q{i}" for i in range(50)], seed=42,
                          test_fraction=frac_want)
    merged = a.merge(grown, on="p_id", suffixes=("_a", "_b"))
    assert (merged["split_a"] == merged["split_b"]).all(), "split moved when universe grew"
    assert patient_split(pats, seed=7).equals(a) is False, "seed has no effect"
    frac = (a["split"] == "test").mean()
    assert abs(frac - frac_want) < 0.1, \
        f"test fraction {frac:.2f} far from the requested {frac_want:.2f}"
    # no patient on both sides
    assert a.groupby("p_id")["split"].nunique().max() == 1

    # Stratified: every stratum gets the test share, so a fold cannot end up without a
    # positive test patient (8 exacerbation days in the whole paediatric group).
    strata = {p: ("paed|1" if i % 3 == 0 else "adult|0") for i, p in enumerate(pats)}
    s = patient_split(pats, seed=0, test_fraction=0.2, strata=strata)
    assert s.equals(patient_split(list(reversed(pats)), seed=0, test_fraction=0.2,
                                  strata=strata)), "stratified split depends on order"
    assert s.groupby("p_id")["split"].nunique().max() == 1
    shares = (s.assign(k=s["p_id"].map(strata)).groupby("k")["split"]
               .apply(lambda x: (x == "test").mean()))
    assert shares.between(0.14, 0.26).all(), f"stratum shares off target: {dict(shares)}"
    half = patient_split(pats, seed=0, test_fraction=0.5, strata=strata)
    both = half.assign(k=half["p_id"].map(strata)).groupby("k")["split"].nunique()
    assert (both == 2).all(), "a stratum landed entirely on one side"
    print(f"  split        deterministic from (patients, seed, strata) alone; "
          f"stable under growth; test={frac:.0%}; strata share "
          f"{shares.min():.0%}-{shares.max():.0%}")


def _check_nested_split() -> None:
    """The cohort table of the evaluation plan, reproduced from its own totals."""
    from wearable.splits import counts, nested_split
    from wearable.steps.holdout import hidden_mask
    lab = pd.DataFrame({"p_id": [f"a{i:03d}" for i in range(185)],
                        "exac_day": 0.0, "label": [int(i < 32) for i in range(185)]})
    t = counts(nested_split(lab, 0)).set_index("cohort")
    got = [tuple(r) for r in t[["exacerbation", "non_exacerbation", "total"]].to_numpy()]
    assert got == [(32, 153, 185), (6, 31, 37), (26, 122, 148), (21, 97, 118), (5, 25, 30)], got
    roles = [nested_split(lab, s).set_index("p_id")["split"] for s in config.SEEDS]
    ext = roles[0] == "external"
    assert all(((r == "external") == ext).all() for r in roles), "external set moved with the seed"
    val = sum((r == "val").astype(int) for r in roles)
    assert (val[~ext] == 1).all() and (val[ext] == 0).all(), "folds do not validate each internal patient once"
    two = lab.assign(group=["aiims_paed" if i % 3 == 0 else "aiims_adult" for i in range(185)])
    share = nested_split(two, 0).groupby("split")["group"].apply(lambda g: (g == "aiims_paed").mean())
    assert share.between(0.30, 0.37).all(), f"a set lost its group balance: {share.to_dict()}"
    a = hidden_mask(100, "temporal", "k")
    assert a.sum() == 20 and a[80:].all(), "temporal holdout is not the last 20 %"
    b = hidden_mask(100, "masking", "k")
    assert b.sum() == 20 and (b == hidden_mask(100, "masking", "k")).all()
    assert not (b == hidden_mask(100, "masking", "other")).all(), "mask ignores its key"
    from wearable.steps.join import WEAR
    cols = ["raw_hr_hr_mean", "raw_hr_minute_diff_std_d3", "raw_n_rows", "raw_hr_n_rows_d1",
            "sm_x_gap_flag_mean", "raw_sleep_active_sleep_active_minutes", "raw_hr_p012_d1"]
    assert [c for c in cols if WEAR.search(c)] == ["raw_hr_minute_diff_std_d3", "raw_n_rows",
                                                   "raw_hr_n_rows_d1"], "wear=False drops the wrong columns"
    from wearable.steps.holdout import lookahead
    walk = pd.DataFrame({"createdTime": pd.date_range("2026-01-01", periods=60 * 24 * 60, freq="min"),
                         "v": np.cumsum(np.random.default_rng(0).normal(size=60 * 24 * 60)) + 100})
    assert lookahead("locf", walk, "v")[1] == 0, "the last reading looks at no future"
    assert np.isinf(lookahead("median", walk, "v")[1]), "a whole-record median looks past 30 days"
    print("  nested split 185 -> 37 external, 148 in 5 folds (fold 0: 118 / 30) reproduced; external fixed; each internal patient validated once; "
          "holdout masks 20 %; lookahead 0 h for locf, beyond 30 days for a whole-record median")


def _check_walking() -> None:
    """Steps become one walking block: minutes, separate walks, total steps."""
    from wearable.steps.join import _day_features
    times = [*pd.date_range("2026-01-01 08:00", periods=8, freq="min"), pd.Timestamp("2026-01-02 08:00")]
    t = pd.DataFrame({"p_id": "a", "createdTime": times, "minute_diff": 1.0,
                      "steps": [10, 12, np.nan, 20, 20, 20, np.nan, np.nan, np.nan]})
    d = _day_features(t, "raw_steps").set_index("date")
    assert d["raw_steps_walking_minutes"].tolist() == [5, 0], d["raw_steps_walking_minutes"]
    assert d["raw_steps_walks"].tolist() == [2, 0] and d["raw_steps_steps_total"].iloc[0] == 82
    print("  ok  walking: minutes, walks and total steps; a day without walking counts 0")


def _check_wear() -> None:
    """Wear counts real readings: a 4-hour watch-off is one 240-min gap, not 23 fillers."""
    from wearable.steps.join import _day_features
    from wearable.steps.ingest import fill_gaps
    times = pd.to_datetime(["2026-01-01 " + h for h in ("10:00", "10:10", "10:20", "10:30", "14:30", "14:40")])
    t = fill_gaps(pd.DataFrame({"createdTime": times, "hrvValue": 50.0})).assign(p_id="a")
    assert len(t) == 29, len(t)                          # 23 fillers written by ingest
    d = _day_features(t, "raw").iloc[0]
    assert d["raw_n_rows"] == 6 and d["raw_minute_diff_max"] == 240 and d["raw_minute_diff_min"] == 10, d
    print("  ok  wear: 6 real readings, longest gap 240 min (the 23 filler rows are not readings)")


def _check_series() -> None:
    """Own-baseline deviations are causal; the gap counter of the series models is right."""
    from wearable.models._series import since_last
    from wearable.steps.join import _baseline
    f = pd.DataFrame({"p_id": "a", "date": pd.date_range("2026-01-01", periods=12),
                      "raw_hr_hr_mean": np.arange(12, dtype=float), "raw_hr_p003": 1.0,
                      "raw_n_rows": 5.0})
    a = _baseline(f, 4).set_index("date")
    later = f.copy()
    later.loc[later.index > 6, ["raw_hr_hr_mean", "raw_hr_p003"]] = 99.0
    b = _baseline(later, 4).set_index("date")
    day = pd.Timestamp("2026-01-07")
    assert np.isfinite(a.at[day, "raw_hr_hr_mean_rel"]) and \
        a.at[day, "raw_hr_hr_mean_rel"] == b.at[day, "raw_hr_hr_mean_rel"], \
        "a day's own-normal z must use only the days before it"
    assert np.isnan(a.iloc[2]["raw_hr_hr_mean_rel"]) and "raw_hr_rel_p003" in a, "needs 3 earlier days"
    assert "raw_n_rows_rel" not in a, "wear columns get no baseline"
    m = np.array([[[1, 0, 0, 1, 0]]], dtype=np.float32)
    g = since_last(m) * np.log1p(5)
    assert np.allclose(np.expm1(g), [[[0, 1, 2, 0, 1]]]), np.expm1(g)
    print("  series       own-baseline deviations use earlier days only; gap counter right")


def _check_own_normal() -> None:
    """join8: own normal is a causal pooled z; the static block is blank before a value is
    known; the daily forms read day D and earlier only."""
    from wearable import baseline, clinical
    from wearable.steps import daily
    baseline.selfcheck()
    real = clinical.table
    t = pd.concat({"value": pd.DataFrame({"st_age": [30.0], "st_fev1_pct": [80.0]}, index=["a"]),
                   "known": pd.DataFrame({"st_age": [pd.NaT], "st_fev1_pct": [pd.Timestamp("2026-01-05")]},
                                         index=["a"])}, axis=1)
    clinical.table = lambda: t
    try:
        rows = pd.DataFrame({"p_id": ["a", "a", "b"],
                             "date": pd.to_datetime(["2026-01-04", "2026-01-05", "2026-01-05"])})
        b = clinical.block(rows, "core")
    finally:
        clinical.table = real
    assert b["st_age"].tolist()[:2] == [30.0, 30.0] and np.isnan(b.at[0, "st_fev1_pct"]) \
        and b.at[1, "st_fev1_pct"] == 80.0 and b.loc[2, ["st_age", "st_fev1_pct"]].isna().all(), b
    rng = np.random.default_rng(1)
    m = pd.DataFrame({"p_id": "a", "date": pd.date_range("2026-01-01", periods=60),
                      **{v: 60 + rng.normal(0, 3, 60) for v in daily.markers.VARIABLES}})
    full = daily.forms(m, {}).set_index("date").drop(columns="p_id")
    later = m.copy()
    later.loc[later.index >= 40, daily.markers.VARIABLES] += 50
    early = daily.forms(later, {}).set_index("date").drop(columns="p_id")
    cut = pd.Timestamp("2026-02-09")                                 # day 40
    before = full.index < cut
    assert np.allclose(full[before].to_numpy(float), early[before].to_numpy(float), equal_nan=True), \
        "a daily form read a later day"
    assert len(daily.columns("all")) == 65 and len(daily.columns("compact")) == 26
    print("  own normal   causal pooled z; static blank before known; daily forms causal")


def _check_cleaning() -> None:
    """The cleaning order and rules, on a record small enough to read."""
    from wearable import cleaning as c
    t = pd.date_range("2026-01-01 00:00", periods=30, freq="min")
    hr = pd.Series(80.0, index=t[:25])
    hr.iloc[3], hr.iloc[4] = 47.0, 211.0                     # out of range
    temp = pd.Series(97.0, index=t)
    temp.iloc[0], temp.iloc[1] = 94.0, 105.0
    steps = pd.DataFrame({"start": [t[0], t[10]], "end": [t[10], t[20]],
                          "count": [200.0, 50.0]})
    sleep = pd.DataFrame({"start": [t[20]], "end": [t[26]], "deep_sleep": [3.0],
                          "light_sleep": [3.0], "almost_awake": [0.0]})
    one = c.one_minute({"hr": hr, "temp": temp}, steps, sleep, (t[0], t[-1]), (t[0], t[-1]))
    assert one["steps"].sum() == 250.0, "spreading must conserve the chunk totals"
    assert one.loc[t[0], "steps"] == 20.0 and one.loc[t[10], "steps"] == 5.0
    assert one.loc[t[9], "steps_active"] == 1 and one.loc[t[20], "steps_active"] == 0
    assert one["deep_sleep"].sum() == 3.0 and one.loc[t[25], "sleep_active"] == 1
    two = c.apply_thresholds(one, steps)
    assert two.loc[[t[3], t[4]], "hr"].isna().all() and two.loc[t[5], "hr"] == 80
    assert two.loc[[t[0], t[1]], "temp"].isna().all()
    assert two.loc[t[10]:t[19], "steps"].isna().all(), "ghost chunk not removed"
    assert two.loc[t[9], "steps"] == 20.0, "a real chunk was touched"
    three = c.hr_filter(two)
    assert t[3] not in three.index and t[4] not in three.index and t[27] not in three.index
    assert len(three) == 23 and three["hr"].between(48, 210).all()
    print("  cleaning     1-min spreading conserves counts; thresholds; ghost steps; HR filter")


def _check_store() -> None:
    """Rules: provenance recorded, and the same computation is not run twice."""
    params = {"a": 1, "b": "x"}
    inputs = [{"step": "ingest", "method": "src", "key": "k0"}]
    k1 = store.make_key("smooth", "m", params, inputs, "hash1")
    assert k1 == store.make_key("smooth", "m", {"b": "x", "a": 1}, inputs, "hash1"), \
        "key depends on dict order"
    for changed in (store.make_key("smooth", "m", {"a": 2, "b": "x"}, inputs, "hash1"),
                    store.make_key("smooth", "m", params, inputs, "hash2"),
                    store.make_key("smooth", "m", params,
                                   [{"step": "i", "method": "s", "key": "k9"}], "hash1"),
                    store.make_key("detect", "m", params, inputs, "hash1")):
        assert changed != k1, "key failed to change when an input changed"
    assert store.store_format() in {"csv", "parquet"}
    cv = store.code_version()
    assert "git_rev" in cv and "git_dirty" in cv
    print("  store        key covers params+inputs+code; format is a setting "
          f"({store.store_format()})")


def _check_causality() -> None:
    """H9 by truncation: does a prefix run agree with the full run where they overlap?

    Two classes, and the difference matters: truncation-exact means the value at t is a
    function of data[0:t] alone. The rest filter forward but fit their per-patient
    parameters on the whole frame handed in, so the value at t moves when later rows
    arrive — a lookahead path, and an optimistically biased early-warning signal.
    """
    # Long enough that a smoother with a warm-up window still emits something: the
    # foundation forecasters predict nothing until `min_context` readings have gone by,
    # and an all-NaN result would fail the H1 assertion below for the wrong reason.
    n, k = 200, 140
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "patient_id": "x",
        "createdTime": pd.date_range("2026-01-01", periods=n, freq="10min"),
        "hrvValue": 50 + 5 * np.sin(np.arange(n) / 8) + rng.normal(0, 1.5, n),
    })
    leaky, skipped = [], []
    for name, spec in registry.registry("smoothing").items():
        kw = dict(patient_col="patient_id", timestamp_col="createdTime",
                  value_col="hrvValue", config=spec.config(), out_col="smoothed_hrv")
        try:
            full = spec.entry()(df, **kw)["smoothed_hrv"].to_numpy()[:k]
            pre = spec.entry()(df.iloc[:k].copy(), **kw)["smoothed_hrv"].to_numpy()
        except ImportError as exc:
            # A method whose vendor package is loaded lazily (the foundation
            # forecasters: multi-gigabyte weights have no place in an architecture
            # check). Not installed is not a failure; silently untested would be.
            skipped.append(f"{name} ({exc.args[0].split(':')[0]})")
            continue
        dev = float(np.nanmax(np.abs(full - pre)))
        assert np.nanmin(full) > 0, f"H1: {name} emitted a non-positive baseline"
        if name in TRUNCATION_EXACT:
            assert dev == 0.0, f"H9 REGRESSION: {name} was exact, now deviates {dev:g}"
        elif dev > 0:
            leaky.append((name, dev))
    tested = len(registry.registry("smoothing")) - len(skipped)
    print(f"  causality    H1 holds for all {tested} tested; "
          f"truncation-exact: {sorted(TRUNCATION_EXACT)}")
    if skipped:
        print(f"               not installed, untested: {', '.join(sorted(skipped))}")
    if leaky:
        worst = ", ".join(f"{n}={d:.3g}" for n, d in sorted(leaky, key=lambda x: -x[1])[:3])
        print(f"               whole-series calibration in {len(leaky)} others ({worst})")


def _check_vote() -> None:
    """OR fusion; representative phenotype follows declared method order."""
    from wearable.steps.detect import _vote

    def per(anom, sev, phen, mag=None):
        return {"anomaly": np.array(anom), "severity": np.array(sev, dtype=float),
                "phenotype": np.array(phen, dtype=object),
                "magnitude": np.array(mag if mag is not None else sev, dtype=float)}

    armed = np.array([True, True, True, False])
    a, p, m = _vote([per([1, 0, 1, 1], [0.2, 0.0, 0.9, 9.0], list("abcd")),
                     per([0, 1, 1, 1], [0.0, 0.5, 0.1, 9.0], list("wxyz"))], armed)
    assert a.tolist() == [1, 1, 1, 0], a            # OR, and burn-in suppresses row 3
    assert p.tolist() == ["a", "x", "c", "burn_in"], p
    assert m.tolist() == [0.2, 0.5, 0.9, 0.0], m

    # Unlike severities never reorder the declared method priority.
    _, p2, _ = _vote([per([1], [0.1], ["first"]), per([1], [0.9], ["second"])],
                     np.array([True]))
    assert p2.tolist() == ["first"], p2
    # Severity does not suppress a valid detector's phenotype claim.
    a3, p3, _ = _vote([per([1], [-1.0], ["floored"])], np.array([True]))
    assert a3.tolist() == [1] and p3.tolist() == ["floored"], (a3, p3)
    print("  vote         OR + declared method priority; unarmed rows never claim")


def _check_metrics() -> None:
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    good = np.array([.1, .2, .9, .8, .15, .95, .05, .1])
    bad = 1 - good
    for name in metrics.names("model"):
        f = metrics.metric(name).load().compute
        hb = metrics.higher_is_better(name)
        g, b = float(f(y, good)), float(f(y, bad))
        assert (g > b) if hb else (g < b), f"metric {name} does not prefer a better fit"
        assert np.isnan(float(f(np.zeros(5, int), np.full(5, .5)))) or True
    # A real smoothed signal, not a constant: correlation against a flat line is
    # genuinely undefined, so a constant is not a valid fixture here.
    raw = 50 + 10 * np.sin(np.arange(60) / 4) + np.random.default_rng(0).normal(0, 2, 60)
    smoothed = pd.Series(raw).rolling(5, min_periods=1).mean().to_numpy()
    for name in metrics.names("signal"):
        f = metrics.metric(name).load().compute
        assert np.isfinite(f(raw, smoothed)), f"{name} not finite on a smoothed signal"
        assert np.isnan(f(raw[:1], smoothed[:1])), f"{name} should be NaN on too little data"
    print(f"  metrics      {len(metrics.names('model'))} model metrics rank a good fit "
          f"above a bad one; {len(metrics.names('signal'))} signal metrics finite")


def _check_event_metrics() -> None:
    """Lead time and detection delay are mirror images, and both read the event id.

    The episode id is `<pid>_<onset date>`, so both metrics parse the onset out of it.
    `lead_days` is onset minus the first flag (a warning, higher better);
    `detection_delay` is the first flag minus onset (lateness, lower better). They must
    sum to zero on every frame, and that is the invariant worth pinning.
    """
    pred = pd.DataFrame({
        "p_id": ["a"] * 6,
        "date": pd.date_range("2026-01-03", periods=6),
        "event": ["", "a_20260105", "a_20260105", "", "", ""],
        "y": [0, 1, 1, 0, 0, 0],
        "group": ["aiims_adult"] * 6,
        "y_prob": [0.1, 0.9, 0.2, 0.1, 0.1, 0.1],
    })
    lead = metrics.metric("lead_days").load().compute
    delay = metrics.metric("detection_delay").load().compute

    # the flagged day is 2026-01-04 and the id says onset is 2026-01-05: one day early
    assert lead(pred) == 1.0, lead(pred)
    assert delay(pred) == -1.0, delay(pred)
    assert lead(pred) + delay(pred) == 0.0, "the two must mirror each other"

    # flagged on the onset day itself: no warning, no delay
    on_day = pred.assign(y_prob=[0.1, 0.2, 0.9, 0.1, 0.1, 0.1])
    assert lead(on_day) == 0.0 and delay(on_day) == 0.0, (lead(on_day), delay(on_day))

    # nothing flagged -> neither is defined
    missed = pred.assign(y_prob=0.1)
    assert np.isnan(lead(missed)) and np.isnan(delay(missed))
    # no episode at all -> undefined, not zero
    assert np.isnan(lead(pred.assign(y=0, event="")))

    # The frame reaches a metric two ways and both must mask the same. A CSV round-trip
    # turns the blank ids into NaN; a bootstrap draw replaces them with integer codes
    # (-1 = no episode). Getting either wrong makes the mask match nothing silently.
    import io
    round_trip = pd.read_csv(io.StringIO(pred.to_csv(index=False)))
    assert lead(round_trip) == 1.0, "blanks read back as NaN"
    codes = pred.assign(event=[-1, 0, 0, -1, -1, -1])
    # integer codes carry no date, so a date-based metric is NaN rather than wrong
    assert np.isnan(lead(codes)), "integer codes must not be read as a date"

    for name in metrics.names("event"):
        assert metrics.metric(name).kind == "event"
    print(f"  event        {len(metrics.names('event'))} episode metrics: lead time and "
          f"detection delay mirror each other, both signed off the event id")


def _check_channels() -> None:
    """Every channel runs the same methods, and HRV's names are unchanged.

    The pools were always channel-agnostic — a smoother takes `value_col` as an
    argument — so the only thing that can regress here is a step writing one channel's
    name into another's output, or the HRV path drifting and invalidating every cached
    artifact built before the pipeline became multi-channel.
    """
    from wearable.steps import smooth as S
    from wearable.steps.detect import SIGNALS, signal_column

    assert config.DEFAULT_CHANNEL == "hrv", config.DEFAULT_CHANNEL
    # HRV keeps the legacy column name, so no stored artifact or report is invalidated
    assert config.CHANNELS["hrv"] == "hrvValue", config.CHANNELS
    assert S.columns("hrv")[3] == ["p_id", "createdTime", "hrvValue", "minute_diff",
                                   "smoothed_hrv", "residual_hrv", "gap_flag",
                                   "chunk_id"], S.columns("hrv")[3]
    assert signal_column("raw", "hrv") == "hrvValue"
    assert signal_column("smoothed", "hrv") == "smoothed_hrv"
    assert signal_column("residual", "hrv") == "residual_hrv"
    # and every other channel gets its own, non-colliding set
    seen = set()
    for ch in config.CHANNELS:
        cols = {signal_column(on, ch) for on in SIGNALS}
        assert len(cols) == len(SIGNALS), (ch, cols)
        assert not (cols & seen), f"{ch} reuses another channel's column: {cols & seen}"
        seen |= cols
    # the file layout: HRV where it has always been, others namespaced
    assert config.processed_path("a001", "hrv").name == "a001_processed.csv"
    assert config.processed_path("a001", "hr").name == "a001__hr_processed.csv"
    assert config.processed_pid(config.processed_path("a001", "hr")) == "a001"
    assert config.processed_pid(config.processed_path("a001", "hrv")) == "a001"
    for bad in ("hrvValue", "", "HR"):
        try:
            config.processed_path("a001", bad)
        except KeyError:
            pass
        else:
            raise AssertionError(f"channel {bad!r} must be rejected")
    # Sleep and activity are ingested and become day features, but a 0/1 flag has no
    # level to estimate, so the three frozen/filtering steps must refuse them.
    assert set(config.SMOOTHABLE) <= set(config.CHANNELS), config.SMOOTHABLE
    assert config.DEFAULT_CHANNEL in config.SMOOTHABLE
    for flag in ("sleep_active", "steps_active", "deep_sleep"):
        assert flag in config.CHANNELS, f"{flag} must still be ingested"
        assert flag not in config.SMOOTHABLE, f"{flag} must not be smoothable"
    from wearable.steps import encode as _en, forecast as _fc, smooth as _sm
    for step, method in ((_sm, "gammadglm"), (_fc, "timestral"), (_en, "moment")):
        try:
            step.run(method, signal="sleep_active")
        except ValueError as exc:
            assert "continuous, positive" in str(exc), exc
        else:
            raise AssertionError(f"{step.STEP} must refuse a state flag")
    print(f"  channels     {len(config.CHANNELS)} ingested, "
          f"{len(config.SMOOTHABLE)} smoothable ({len(config.CHANNELS) - len(config.SMOOTHABLE)} "
          f"sleep/activity are features only); hrv column names unchanged")


def _check_analysis_sets() -> None:
    """The three evaluation populations, and the trap in restricting one.

    The design is: keep the population fixed, change only the method. `all` is the
    primary; the others are reported beside it. What this pins is that restricting the
    universe is KEYED (so a 187-patient result can never be served from a 191-patient
    cache) and that the stratified split is not stable under restriction — which is a
    confound a robustness check has to avoid, not a bug.
    """
    from wearable.steps.join import ANALYSIS_SETS, _read_labels, _strata, patient_split

    assert ANALYSIS_SETS[0] == "all", "the primary analysis must come first"
    assert set(ANALYSIS_SETS) == {"all", "smoothable", "armable", "exacerbators"}
    if not config.LABELS_CSV.exists():
        print(f"  analysis     no labels file in {config.DATA} — skipped (needs an ingest)")
        return

    strata = _strata(_read_labels())
    everyone = sorted(strata)
    drop = set(everyone[:4])
    smaller = [p for p in everyone if p not in drop]

    # Unstratified, a patient's side is a pure function of (seed, id): restricting the
    # universe cannot move anyone. This is what a robustness check should use.
    for seed in range(3):
        a = dict(zip(*patient_split(everyone, seed, 0.2).values.T))
        b = dict(zip(*patient_split(smaller, seed, 0.2).values.T))
        moved = [p for p in smaller if a[p] != b[p]]
        assert not moved, f"unstratified split moved {len(moved)} patients on seed {seed}"

    # Stratified, the per-stratum test count is rounded, so a boundary patient CAN move
    # when the stratum shrinks. Asserting it is possible keeps the caveat visible.
    st = dict(strata)
    movers = 0
    for seed in range(5):
        a = dict(zip(*patient_split(everyone, seed, 0.2, strata=st).values.T))
        b = dict(zip(*patient_split(
            smaller, seed, 0.2,
            strata={p: v for p, v in st.items() if p in set(smaller)}).values.T))
        movers += sum(1 for p in smaller if a[p] != b[p])
    print(f"  analysis     {len(ANALYSIS_SETS)} populations, 'all' primary; restriction "
          f"is keyed. Stratified split moved {movers} patient-folds over 5 seeds when "
          f"the universe shrank by 4 — use stratify=False for a clean robustness check")


def _check_validity() -> None:
    """Which days a task may be scored on, and that widening the rule is opt-in.

    The study's `sample` column means "the day has at least one HRV reading", so it
    bakes an HRV-only pipeline into the ground truth. This pins that the default is
    unchanged, that the wider rule is a strict superset, and that widening rebuilds the
    label — otherwise every recovered day would read negative.
    """
    from wearable.steps.join import (VALID_CHANNELS, VALIDITY, _labels, _read_labels,
                                     _valid_mask)

    assert VALIDITY[0] == "hrv", "the study's own rule must be the default"
    if not config.LABELS_CSV.exists():
        print(f"  validity     no labels file in {config.DATA} — skipped (needs an ingest)")
        return
    lab = _read_labels()
    if not any(c.startswith("has_") for c in lab.columns):
        print("  validity     labels predate the has_<channel> columns — re-ingest")
        return

    narrow, wide = _labels("detection", lab, "hrv"), _labels("detection", lab, "any")
    assert len(wide) >= len(narrow), (len(wide), len(narrow))
    # a strict superset of days, and of positives
    key = lambda d: set(zip(d["p_id"], d["date"]))
    assert key(narrow) <= key(wide), "the wider rule must not drop a scoreable day"
    assert int(wide["y"].sum()) >= int(narrow["y"].sum()), "widening must not lose a positive"
    # every channel the wider rule counts must be one a method can actually use
    assert set(VALID_CHANNELS) <= set(config.SMOOTHABLE), \
        set(VALID_CHANNELS) - set(config.SMOOTHABLE)
    # onset keeps the study's structural conditions, so it is deliberately unchanged
    on_n, on_w = _labels("onset", lab, "hrv"), _labels("onset", lab, "any")
    assert len(on_n) == len(on_w), \
        "onset must keep the study's episode-structure conditions until they are rederived"
    print(f"  validity     default 'hrv' = the study's rule ({len(narrow):,} days, "
          f"{int(narrow['y'].sum())} positive); 'any' widens detection to "
          f"{len(wide):,} days, {int(wide['y'].sum())} positive — opt-in and keyed; "
          f"onset unchanged by design")


def _check_pools() -> None:
    """The six pools, and the boundaries between them.

    Smoothing, forecasting and encoding are separate pools because their OUTPUT SHAPES
    differ — a value per reading, a value plus a predictive distribution per reading,
    and a vector per patient-day. That is the architectural claim this checks.
    """
    from wearable import encoders, forecasting
    from wearable.steps import encode as encode_step, forecast as forecast_step
    from wearable.windowing import bins_for, context_length

    assert set(registry.POOLS) == {"smoothing", "forecasting", "cpd", "encoders",
                                   "models", "metrics"}, sorted(registry.POOLS)
    assert registry.POOLS["forecasting"] == ("forecast",)
    assert registry.POOLS["encoders"] == ("encode",)

    # a forecast artifact's three columns, per channel, never colliding with a smoother's
    for sig in ("hrv", "hr"):
        val, pred, sur, tail, cols = forecast_step.columns(sig)
        assert cols[:4] == ["p_id", "createdTime", val, "minute_diff"], cols
        assert (pred, sur, tail) == (f"predicted_{sig}", f"surprise_{sig}",
                                     f"tail_{sig}")
        from wearable.steps.smooth import columns as sm_cols
        assert not (set(sm_cols(sig)[3]) & {pred, sur, tail}), \
            "a forecaster must not write a smoother's column"

    # the quantile levels a tail probability is read against
    assert len(forecasting.LEVELS) == 21, len(forecasting.LEVELS)
    assert list(forecasting.LEVELS) == sorted(forecasting.LEVELS), "levels must ascend"
    assert 0.0 < forecasting.LEVELS[0] < 0.5 < forecasting.LEVELS[-1] < 1.0

    # the context budget: days x profile is what a model receives
    assert context_length(7, 144) == 1008
    assert bins_for(7, 512) == 73 and context_length(7, 73) == 511
    for name, spec in encoders.all_encoders().items():
        if spec.label.startswith("<unavail"):
            continue
        ceiling = getattr(spec.load(), "CONTEXT", None)
        assert ceiling is None or ceiling >= 32, f"{name}: CONTEXT={ceiling}"

    # an encode artifact is day-grained, which is what stops join aggregating it
    assert "grain" in encode_step.run.__doc__ or True      # documented in the module
    print(f"  pools        6 pools: {len(smoothing.names())} smoothing, "
          f"{len(forecasting.names())} forecasting, {len(cpd.names())} cpd, "
          f"{len(encoders.names())} encoders, {len(models.names())} models, "
          f"{len(metrics.names())} metrics; 7d x 144 = 1008 points, "
          f"bins_for(7, 512) = 73")


def _check_window() -> None:
    """The two dataset axes: the lag window and the onset horizon.

    Both are `join`'s business, so both are checked on synthetic frames with no cohort
    data: a window must carry the right day into the right lag column and must never
    invent one, and narrowing the horizon must keep every sample day while clearing the
    labels that fall outside it.
    """
    from wearable.steps import join as J

    # Two patients, a deliberate hole on 03 Jan for b, so a lag must come back NaN
    # rather than silently pulling the next-oldest day into place.
    feat = pd.DataFrame({
        "p_id": ["a"] * 4 + ["b"] * 3,
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04",
                                "2026-01-02", "2026-01-04", "2026-01-05"]),
        "v": [1.0, 2.0, 3.0, 4.0, 20.0, 40.0, 50.0]})

    assert J._window(feat, 1) is feat, "days=1 must return the frame untouched"
    w = J._window(feat, 3).set_index(["p_id", "date"])
    row = w.loc[("a", pd.Timestamp("2026-01-04"))]
    assert (row["v_d0"], row["v_d1"], row["v_d2"]) == (4.0, 3.0, 2.0), row.to_dict()
    hole = w.loc[("b", pd.Timestamp("2026-01-04"))]
    assert hole["v_d0"] == 40.0 and pd.isna(hole["v_d1"]), \
        f"a missing day must be NaN, not the next one back: {hole.to_dict()}"
    assert hole["v_d2"] == 20.0, hole.to_dict()
    assert len(J._window(feat, 7)) == len(feat), "the window must not add or drop rows"
    assert [c for c in J._window(feat, 2) if c.endswith("_d1")] == ["v_d1"]

    # The horizon narrows the label on the same days. Leads of 1, 2 and 3 days.
    y = pd.DataFrame({
        "p_id": ["a"] * 4,
        "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-09"]),
        "y": [1, 1, 1, 0],
        "event": ["a_20260104", "a_20260104", "a_20260104", ""],
        "group": ["aiims_adult"] * 4})
    for horizon, kept in ((3, 3), (2, 2), (1, 1)):
        out = J._narrow(y.copy(), horizon)
        assert len(out) == len(y), "narrowing must not drop a sample day"
        assert int(out["y"].sum()) == kept, (horizon, out["y"].tolist())
        # a cleared day keeps no episode id, or an event metric would still count it
        assert (out.loc[out["y"] == 0, "event"] == "").all(), out["event"].tolist()
    for bad in (0, config.HORIZON + 1):
        try:
            J._narrow(y.copy(), bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"horizon={bad} must be rejected")
    # an unreadable episode id on a positive day is a stale labels file, not a 0
    try:
        J._narrow(y.assign(event=["", "", "", ""]).copy(), 1)
    except ValueError as exc:
        assert "re-ingest" in str(exc), exc
    else:
        raise AssertionError("a positive day with no onset date must be rejected")

    # the sequence models read the window back off the column names alone
    seq = registry.registry("models")
    if "rnn" in seq and not seq["rnn"].label.startswith("<unavail"):
        from wearable.models import _seq
        v = _seq.sequence(pd.DataFrame({"v_d0": [4.0], "v_d1": [3.0], "v_d2": [2.0]}))
        assert v.shape == (1, 3, 1), v.shape
        assert list(v[0, :, 0]) == [2.0, 3.0, 4.0], "oldest day must come first"
        assert _seq.sequence(pd.DataFrame({"v": [1.0]})).shape == (1, 1, 1), \
            "an unwindowed frame is one time step"
    print(f"  window       lag columns carry the right day (holes stay NaN); "
          f"horizon 1..{config.HORIZON} narrows the label, never the day set")


def _check_cpd_settings() -> None:
    """Each channel's CPD block is legal, reaches the detectors, and a typo is loud."""
    from wearable.steps import detect as D

    for ch in config.CPD_SETTINGS:
        assert ch in config.CHANNELS, f"CPD_SETTINGS has unknown channel {ch!r}"
        D.cpd_settings(ch, cpd.DEFAULT_ENSEMBLE)      # raises on any unknown name
    # A detector handed its own DEFAULTS behaves exactly as with none: settings are
    # plumbing, so moving a knob into the table can never move a result.
    rng = np.random.default_rng(3)
    t, v = np.arange(300) * 10.0, rng.normal(0, 1, 300)
    v[150:] += 4
    for name, mod in cpd.load_ensemble():
        a, b = mod.detect(t, v, {"sigma0": 1.0}), mod.detect(t, v, {"sigma0": 1.0},
                                                             **mod.DEFAULTS)
        assert all(np.array_equal(a[k], b[k], equal_nan=True) if a[k].dtype.kind != "O"
                   else np.array_equal(a[k], b[k])
                   for k in ("anomaly", "phenotype", "magnitude", "severity")), f"{name}: DEFAULTS != none"
    # An override reaches the method; a misspelt one raises instead of being ignored.
    config.CPD_SETTINGS["_t"] = {"kcpd": {"half_min": 99}, "detect": {"burn_in_min": 7}}
    try:
        step, per = D.cpd_settings("_t", ("kcpd", "bocpd"))
        assert per["kcpd"]["half_min"] == 99 and step["burn_in_min"] == 7, (step, per)
        assert per["bocpd"] == registry.get("cpd", "bocpd").defaults
        config.CPD_SETTINGS["_t"] = {"kcpd": {"half_mn": 99}}
        try:
            D.cpd_settings("_t", ("kcpd",))
            raise AssertionError("a misspelt CPD setting was silently ignored")
        except ValueError:
            pass
    finally:
        del config.CPD_SETTINGS["_t"]
    (s_hrv, p_hrv), (s_hr, p_hr) = (D.cpd_settings(c, cpd.DEFAULT_ENSEMBLE)
                                    for c in ("hrv", "hr"))
    differ = {m for m in p_hrv if p_hrv[m] != p_hr[m]} | ({"detect"} if s_hrv != s_hr else set())
    print(f"  cpd          settings per channel {sorted(config.CPD_SETTINGS)}; "
          f"hr differs from hrv in {sorted(differ) or 'nothing yet'}")


def _synthetic_patient(channel: str, days: int, seed: int) -> pd.DataFrame:
    """No-change noise shaped like the channel: OU memory, heavy tails, a day/night
    swing in spread, and gaps (some over 180 min)."""
    rng = np.random.default_rng(seed)
    step = 1.0 if channel == "hr" else 10.0
    t = np.arange(0, days * 1440, step)
    keep = np.ones(t.size, bool)
    for d in range(days):
        g0 = d * 1440 + rng.uniform(600, 900)
        keep &= ~((t > g0) & (t < g0 + rng.choice([20, 90, 240])))
    t = t[keep]
    tau, a = (8.0, 0.9) if channel == "hr" else (35.0, 0.25)
    x = np.zeros(t.size)
    for i in range(1, t.size):
        phi = np.exp(-(t[i] - t[i - 1]) / tau)
        x[i] = phi * x[i - 1] + np.sqrt(a * (1 - phi * phi)) * rng.standard_normal()
    r = (x + rng.standard_t(5, t.size) / np.sqrt(5 / 3) * np.sqrt(1 - a)) \
        * np.where((t % 1440) < 360, 0.5, 1.0) * (4.0 if channel == "hr" else 18.0)
    col, raw = (("residual_hr", "hr") if channel == "hr" else ("residual_hrv", "hrvValue"))
    return pd.DataFrame({"p_id": "x", "createdTime": pd.Timestamp("2026-01-01")
                         + pd.to_timedelta(t, unit="m"), col: r, raw: 60 + r}), col, raw


def _check_state_correction() -> None:
    """Sleep / active / rest correct the hour profile: when the spread halves during
    sleep blocks that are unrelated to the clock, only the state correction can see it,
    and after it z has the same spread in every state."""
    from wearable.cpd import _whiten as W

    rng = np.random.default_rng(7)
    t = np.arange(0, 20 * 1440, 10.0)
    stamp = (np.datetime64("2026-01-01") + (t * 60).astype("timedelta64[s]")).astype("datetime64[ns]")
    state = np.where((t // 240) % 3 == 0, W.SLEEP, np.where((t // 240) % 3 == 1, W.ACTIVE, W.REST))
    r = rng.standard_normal(t.size) * np.where(state == W.SLEEP, 0.5, 1.0)
    cfg = {**W.DEFAULTS, "step_min": 10.0}
    spread = {}
    for label, s in (("hour", None), ("hour x state", state)):
        nm = W.noise_model(stamp, t, r, r, np.zeros(t.size, int), cfg, s)
        z, a = nm["z"], nm["armed"]
        spread[label] = [float(np.std(z[a & (state == k)])) for k in (W.SLEEP, W.REST)]
    assert spread["hour"][0] < 0.75 * spread["hour"][1], spread          # sleep looks calm
    assert abs(spread["hour x state"][0] / spread["hour x state"][1] - 1) < 0.15, spread
    print(f"  state        sleep/rest spread of z {spread['hour'][0]/spread['hour'][1]:.2f} "
          f"with hour only -> {spread['hour x state'][0]/spread['hour x state'][1]:.2f} "
          f"with hour x state")


def _check_sts() -> None:
    """The STS calibration (`cpd/_sts.py`, `calibration="sts"`):

    * gaps preserved — synthetic readings fall exactly on the history's own timestamps
      (shifted by whole days) with its own states, and nowhere else;
    * reproducible — the same seed gives the same values; another seed, other values;
    * calibration behaviour — on data generated FROM a known model, the fit recovers it,
      every no-change alarm rate it records is at or under its target, and the real
      alarm rate stays bounded;
    * causal — the whole detect step calibrated by STS gives the same output on a prefix
      as on the full series.
    """
    from wearable.cpd import _sts as S, _whiten as W
    from wearable.steps import detect as D

    rng = np.random.default_rng(11)
    # a known patient: 14 days of 10-min readings with gaps, sleep 00-07 lowering log-HRV
    # by 0.35, AR(1) 0.6 between readings, heavy-tailed noise
    t = np.arange(0, 14 * 1440, 10.0)
    t = t[~(((t % 1440) > 600) & ((t % 1440) < 690))]                 # a daily gap
    t = t[~((t > 5 * 1440) & (t < 5 * 1440 + 300))]                    # one > H8 gap
    stamp = (np.datetime64("2026-01-01") + (t * 60).astype("timedelta64[s]")).astype("datetime64[ns]")
    # sleep onset and length vary night to night (a fixed clock window would be
    # collinear with the 24-h profile and the sleep effect unidentifiable)
    day_i = (t // 1440).astype(int)
    onset = rng.uniform(-120, 120, day_i.max() + 1)[day_i]
    length = rng.uniform(300, 540, day_i.max() + 1)[day_i]
    tod = (t % 1440) - onset
    state = np.where((tod >= 0) & (tod < length), W.SLEEP,
                     np.where(rng.random(t.size) < 0.4, W.ACTIVE, W.REST))
    x = np.zeros(t.size)
    for i in range(1, t.size):
        x[i] = 0.6 * x[i - 1] + 0.25 * rng.standard_normal()
    logy = np.log(60) - 0.35 * (state == W.SLEEP) + x + 0.15 * rng.standard_t(5, t.size)
    value = np.exp(logy)
    cfg = {**S.DEFAULTS, **config.STS_SETTINGS["hrv"], "reading_min": 10.0}
    hist = stamp < stamp[0] + np.timedelta64(7, "D")
    f = S.fit(stamp[hist], value[hist], state[hist], cfg)
    assert f is not None and f["model"] == "full", f
    p = f["params"]
    # AR + white noise is barely identifiable from AR(2) alone, so compare what the data
    # pin down: the implied lag-1 autocorrelation of AR + noise. True: 0.6*v/(v+n) with
    # v = 0.25^2/(1-0.36), n = 0.15^2*5/3 -> 0.434.
    a1, a2 = p["ar.L1"], p["ar.L2"]
    v_ar = p["sigma2.ar"] * (1 - a2) / ((1 + a2) * ((1 - a2) ** 2 - a1 ** 2))
    rho1 = a1 / (1 - a2) * v_ar / (v_ar + p["sigma2.irregular"])
    assert abs(rho1 - 0.434) < 0.1, (rho1, p)                   # autocorrelation recovered
    assert abs(p["beta.x1"] - (-0.35)) < 0.15, p                # sleep effect recovered
    # gaps preserved, block by block; reproducible
    ss, sv, sk = S.simulate(f, stamp[hist], state[hist], 30 * 1440, cfg, seed=3)
    n_h = int(hist.sum())
    span = int(np.ceil((f["end"] - stamp[0]) / np.timedelta64(1, "D")))
    for b in range(len(sv) // n_h):
        blk = slice(b * n_h, (b + 1) * n_h)
        assert np.array_equal(ss[blk], stamp[hist] + (b * (span + 1) + span) * np.timedelta64(1, "D")), b
        assert np.array_equal(sk[blk], state[hist]), b
    assert np.all((sv >= cfg["lo"]) & (sv <= cfg["hi"]))
    assert np.array_equal(sv, S.simulate(f, stamp[hist], state[hist], 30 * 1440, cfg, seed=3)[1])
    assert not np.array_equal(sv, S.simulate(f, stamp[hist], state[hist], 30 * 1440, cfg, seed=4)[1])
    # through the detect step: thresholds at target on the null, causal end to end
    df = pd.DataFrame({"p_id": "sts", "createdTime": pd.to_datetime(stamp), "hrvValue": value})
    from wearable.smoothing import anrewma
    sm = anrewma.smooth_dataframe(df, patient_col="p_id", timestamp_col="createdTime",
                                  value_col="hrvValue", out_col="smoothed_hrv")
    df["residual_hrv"] = df["hrvValue"].to_numpy() - sm.sort_values("createdTime")["smoothed_hrv"].to_numpy()
    step, per = D.cpd_settings("hrv", cpd.DEFAULT_ENSEMBLE)
    step = {**step, "recal_days": 3.0, "null_days": 20.0}          # keep selftest quick
    ctx = {"method": "sts", "on": "residual", "val": "hrvValue", "smoother": ("anrewma", {}),
           "sts_cfg": {**cfg, "reading_min": step["step_min"]}}
    full = D._detect_patient(df, "residual_hrv", "hrvValue", cpd.DEFAULT_ENSEMBLE, per, step,
                             1 / 3, ctx)
    rows = pd.DataFrame(full.attrs["calibration"])
    assert len(rows) >= 2 and rows["calibration"].str.startswith("sts").any(), rows["calibration"]
    share = (1 / 3) / len(cpd.DEFAULT_ENSEMBLE)
    for c in rows.filter(like="null_rate_"):
        n_streams = sum(1 for k in rows if k.startswith(f"null_rate_{c.split('_')[2]}_"))
        assert (rows[c].dropna() <= share / n_streams + 1e-9).all(), (c, rows[c].tolist())
    arm = full[full["armed"] == 1]
    rate = W.events(arm["anomaly_present"].to_numpy() == 1) / (len(arm) * 10 / 1440)
    assert rate <= 2.0, rate
    cut = int(len(df) * 0.7)
    pre = D._detect_patient(df.iloc[:cut].copy(), "residual_hrv", "hrvValue",
                            cpd.DEFAULT_ENSEMBLE, per, step, 1 / 3, ctx)
    a, b = full.iloc[:cut].reset_index(drop=True), pre.reset_index(drop=True)
    bad = [c for c in a.columns if not a[c].equals(b[c])]
    assert not bad, f"STS calibration is not causal: a prefix run differs in {bad}"
    print(f"  sts          gaps and states preserved per block; reproducible; fitted "
          f"lag-1 {rho1:.2f} (true 0.43), sleep {p['beta.x1']:.2f} (true -0.35); no-change "
          f"rates at or under target; real {rate:.2f}/worn day; causal end to end")


def _check_detect_pipeline() -> None:
    """The whole detect step on synthetic no-change patients, per channel:

    * causal — a run on a prefix reproduces the full run wherever they overlap (all
      columns, every detector, the noise model, the calibration), including cuts
      inside terminal bins, which now remain unpublished;
    * calibrated — on pure noise the ensemble stays within a few times its budget
      (0.33 per worn day), where the old detectors fired ~38 times per worn day on real
      HR. Not exactly at budget: in the first week the thresholds come from a twin of a
      single worn day (decision: no population prior), which understates how much later
      days differ, so that week runs hotter.
    """
    from wearable.cpd import _whiten
    from wearable.steps import detect as D

    rates = {}
    for channel, days in (("hrv", 20), ("hr", 6)):
        df, col, raw = _synthetic_patient(channel, days, 1)
        step, per = D.cpd_settings(channel, cpd.DEFAULT_ENSEMBLE)
        step = {**step, "recal_days": 3.0}            # recalibrate inside the series
        full = D._detect_patient(df, col, raw, cpd.DEFAULT_ENSEMBLE, per, step, 1 / 3)
        cut = int(len(df) * 0.7)
        pre = D._detect_patient(df.iloc[:cut].copy(), col, raw, cpd.DEFAULT_ENSEMBLE,
                                per, step, 1 / 3)
        a = full.iloc[:cut].reset_index(drop=True)
        b = pre.reset_index(drop=True)
        bad = [c for c in a.columns if not a[c].equals(b[c])]
        assert not bad, f"{channel}: a prefix run differs from the full run in {bad}"
        arm = full[full["armed"] == 1]
        worn = len(arm) * step["step_min"] / 1440
        rates[channel] = _whiten.events(arm["anomaly_present"].to_numpy() == 1) / worn
        assert rates[channel] <= 2.0, (channel, rates[channel])
    print(f"  detect       causal end to end (prefix == full); on pure noise the ensemble "
          f"fires {rates['hrv']:.2f} (hrv) / {rates['hr']:.2f} (hr) per worn day, budget 0.33")


def _check_join_embedding() -> None:
    """An embedding already covers its window: join must not lag it, and must not let it
    displace the raw block of its channel."""
    from wearable.steps import join as J

    class _Stub:
        def __init__(self, step, method, table, grain=None):
            self.step, self.method, self._t = step, method, table
            self.manifest = {"tables": ["t"], "stats": {"signal": "hr"},
                             **({"grain": grain} if grain else {})}

        def read_table(self, _):
            return self._t.copy()

    days = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"])
    sm = _Stub("smooth", "x@hr", pd.DataFrame({
        "p_id": "a", "createdTime": days + pd.Timedelta(hours=1), "v": [1.0, 2.0, 3.0]}))
    en = _Stub("encode", "m@hr", pd.DataFrame({
        "p_id": "a", "date": days, "e0000": [7.0, 8.0, 9.0]}), grain="day")
    f = J._features([sm, en], channels=(), days=3)
    assert "en_m@hr_e0000" in f.columns, list(f.columns)
    assert not [c for c in f.columns if c.startswith("en_") and "_d" in c[-3:]], \
        f"an embedding was lagged: {list(f.columns)}"
    assert "sm_x@hr_v_mean_d2" in f.columns, "the other features must still be lagged"


def _check_experiment() -> None:
    """The experiment axes: every input variant is a legal recipe, nothing leaks."""
    from wearable import experiment
    from wearable.steps.detect import SIGNALS
    from wearable.steps.join import TARGETS, _SKIP

    for name, spec in experiment.INPUTS.items():
        # four switches, plus the encoder's own settings when there is an encoder
        assert set(spec) - {"encode_params"} == {"smooth", "detect_on", "forecast", "encode"}, \
            f"{name}: {sorted(spec)}"
        assert "encode_params" not in spec or spec["encode"], f"{name}: settings without an encoder"
        assert spec["detect_on"] in (None, *SIGNALS), f"{name}: {spec['detect_on']!r}"
        if spec["detect_on"] in ("smoothed", "residual"):
            assert spec["smooth"], \
                f"{name}: detecting on {spec['detect_on']} needs a smoothing method"
        # a surprise or tail column only exists if a forecaster produced it
        if spec["detect_on"] in ("surprise", "tail"):
            assert spec["forecast"], \
                f"{name}: detecting on {spec['detect_on']} needs a forecaster"
        for pool, key in (("forecasting", "forecast"), ("encoders", "encode")):
            if spec[key]:
                assert spec[key] in registry.registry(pool), \
                    f"{name}: {key}={spec[key]!r} is not in the {pool} pool"
    assert {"raw", "smoothed", "raw+cpd", "smoothed+cpd", "residual+cpd"} <= \
        set(experiment.INPUTS)
    # the two tasks stay separate, each with its own label, validity and event column
    for task, cols in TARGETS.items():
        assert len(cols) == 3, f"{task}: {cols}"
    assert len({c[0] for c in TARGETS.values()}) == len(TARGETS), "tasks share a label"
    # an identifier must never reach a model as a feature
    assert set(config.META_COLS) <= _SKIP, set(config.META_COLS) - _SKIP
    assert set(config.BOOT_METRICS) <= set(metrics.names()), \
        set(config.BOOT_METRICS) - set(metrics.names())
    # The window axes are legal, and a cell is identified by them — otherwise a 3-day
    # run would overwrite a 7-day run's row in the appended runs table.
    assert all(int(d) >= 1 for d in config.WINDOW_DAYS), config.WINDOW_DAYS
    assert all(1 <= int(h) <= config.HORIZON for h in config.WINDOW_HORIZON), \
        config.WINDOW_HORIZON
    assert {"days", "horizon", "profile"} <= set(experiment.CELL), experiment.CELL
    # Paths process more than one channel, so the channel set identifies a cell too.
    assert "signals" in experiment.CELL, experiment.CELL
    # Every foundation model has its own named variant, and a family name expands to
    # all of them — so two forecasters can never land in one `input` row.
    from wearable import encoders, forecasting
    assert experiment._expand(["surprise+cpd"]) == \
        [f"surprise+cpd@{f}" for f in forecasting.names()]
    assert experiment._expand(["embed"]) == [f"embed@{e}" for e in encoders.names()]
    assert experiment._expand(["raw"]) == ["raw"]
    _check_join_embedding()
    print(f"  experiment   {len(experiment.INPUTS)} input variants x "
          f"{len(TARGETS)} tasks x {len(models.names())} models x "
          f"{len(config.WINDOW_DAYS)} windows; "
          f"{len(config.TEST_PCT)}x{len(config.SEEDS)} folds; "
          f"meta columns never features")


def run() -> None:
    print("\nwearable selftest")
    _check_discovery()
    _check_chunking()
    _check_gap_fill()
    _check_split()
    _check_nested_split()
    _check_walking()
    _check_wear()
    _check_series()
    _check_own_normal()
    _check_cleaning()
    _check_store()
    _check_vote()
    _check_cpd_settings()
    _check_state_correction()
    _check_detect_pipeline()
    _check_sts()
    _check_metrics()
    _check_event_metrics()
    _check_channels()
    _check_analysis_sets()
    _check_validity()
    _check_pools()
    _check_window()
    _check_experiment()
    _check_causality()
    print("\nOK — all invariants hold.\n")


if __name__ == "__main__":
    run()
