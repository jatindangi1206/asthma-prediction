"""Who is in which patient set. Not a step: `join`, the reports and the selftest read it.

The nested design, patients never crossing a boundary:

    full cohort
      external    20 %   drawn once, with `config.SEED`, the same for every run. Only a
                         final, already-chosen model is ever scored on it.
      internal    80 %   5-fold cross-validation: seed s (0-4) validates fold s and
                         trains on the other four, so the five seeds validate every
                         internal patient exactly once. What methods are compared on.

Both the external draw and the folds are stratified by group (adult / paediatric) x "has an exacerbation day the
models can score", rounded half up inside each stratum, so one combined model is chosen
and tested on both groups in proportion.
"""
from __future__ import annotations

import hashlib

import pandas as pd

from wearable.config import (EXTERNAL_FRACTION, LABELS_CSV, REPORTS_DIR, SEED, SEEDS,
                             TEST_FRACTION)

SETS = ("external", "train", "val")


def _uniform(seed: int, pid: str) -> float:
    """Stable uniform in [0,1) from (seed, pid) — the one source of split randomness."""
    return int(hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest()[:16], 16) / 16 ** 16


def patient_split(patients, seed: int = SEED, test_fraction: float = TEST_FRACTION,
                  strata=None):
    """Deterministic patient-level split from the id list, the seed and the strata only.

    Hashing each id with the seed (rather than shuffling) means a patient's side is
    stable even if the universe changes — adding a cohort cannot move existing
    patients between train and test.

    `strata` (a dict or Series pid -> stratum) draws the test share *within* each
    stratum, ranking its members by the same hash: with ~1% positive days and only 8
    exacerbation days among the children, an unstratified draw can leave a fold with no
    positive test patient at all and no computable AUROC. Stratifying costs a little of
    the growth stability above — a patient at a stratum's rounding boundary can move
    when that stratum gains members — but the split is still a pure function of
    (universe, seed, fraction, strata), which is what a fair comparison needs.
    """
    ids = sorted(set(map(str, patients)))
    u = {p: _uniform(seed, p) for p in ids}
    if strata is None:
        side = {p: "test" if u[p] < test_fraction else "train" for p in ids}
    else:
        strata = dict(strata)
        buckets: dict[str, list[str]] = {}
        for p in ids:
            buckets.setdefault(str(strata.get(p, "")), []).append(p)
        side = {}
        for key in sorted(buckets):
            members = sorted(buckets[key], key=lambda p: (u[p], p))
            n_test = int(len(members) * test_fraction + 0.5)      # rounded half up
            side.update({p: ("test" if i < n_test else "train")
                         for i, p in enumerate(members)})
    return pd.DataFrame({"p_id": ids, "split": [side[p] for p in ids]})


def exacerbators(lab: pd.DataFrame) -> pd.Series:
    """pid -> 1 if the patient has a scoreable exacerbation day, for every patient with
    at least one day the exacerbation sheet covers. Days past it (NaN) say nothing."""
    known = lab[lab["exac_day"].notna()]
    return known.groupby("p_id")["label"].max().astype(int)


def nested_split(lab: pd.DataFrame, seed: int = SEEDS[0]) -> pd.DataFrame:
    """-> p_id, group, exacerbator, split (external | train | val)."""
    pos = {str(p): int(v) for p, v in exacerbators(lab).items()}
    group = lab.groupby("p_id")["group"].first().astype(str).to_dict() \
        if "group" in lab else {}
    strata = {p: f"{group.get(p, '')}|{v}" for p, v in pos.items()}
    outer = patient_split(strata, SEED, EXTERNAL_FRACTION, strata=strata)
    external = set(outer.loc[outer["split"] == "test", "p_id"])
    internal = {p: v for p, v in strata.items() if p not in external}
    # dealt round-robin stratum after stratum, in a fixed hashed order and carrying on
    # where the last stratum stopped: folds of equal size (±1) and mix, the same every seed
    fold, i = {}, 0
    for key in sorted(set(internal.values())):
        for p in sorted((p for p, v in internal.items() if v == key), key=lambda p: (_uniform(SEED, p), p)):
            fold[p], i = i % len(SEEDS), i + 1
    val = {p for p, f in fold.items() if f == SEEDS.index(seed)}
    return pd.DataFrame({"p_id": sorted(pos)}).assign(
        group=lambda d: d["p_id"].map(group),
        exacerbator=lambda d: d["p_id"].map(pos),
        split=lambda d: ["external" if p in external else "val" if p in val else "train"
                         for p in d["p_id"]])


def counts(roles: pd.DataFrame) -> pd.DataFrame:
    """The cohort table: exacerbation / non-exacerbation / total per set."""
    sets = {"Full cohort": roles,
            "External validation (20%)": roles[roles["split"] == "external"],
            "Internal cohort (80%)": roles[roles["split"] != "external"],
            "Training (80% of internal)": roles[roles["split"] == "train"],
            "Internal validation (20% of internal)": roles[roles["split"] == "val"]}
    return pd.DataFrame([{"cohort": k, "exacerbation": int(d["exacerbator"].sum()),
                          "non_exacerbation": int((d["exacerbator"] == 0).sum()),
                          "total": len(d)} for k, d in sets.items()])


def write_cohort() -> pd.DataFrame:
    """Record each seed's membership (patient ids, so it stays under data/)."""
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"], dtype={"p_id": str})
    first = nested_split(lab, SEEDS[0])
    table = first[["p_id", "group", "exacerbator"]].copy()
    for s in SEEDS:
        table[f"seed_{s}"] = nested_split(lab, s)["split"].to_numpy()
    out = REPORTS_DIR / "cohort"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "membership.csv", index=False)
    summary = counts(first)
    summary.to_csv(out / "split_counts.csv", index=False)
    return summary
