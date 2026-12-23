"""The static block: who the patient is, from the patient sheet and the baseline clinical sheets.

    everyone   st_age, st_sex                         (AIIMS_patients.xlsx)
    lungs      st_fev1_pct (pre-reliever FEV1 % predicted), st_fev1fvc (pre-reliever
               FEV1/FVC %), st_fev1_rev (% change after the reliever)
               children: AIIMS_baseline_clinical.xlsx · adults: AIIMS_adult_lft.xlsx
    children   st_prior_episodes (past 12 months, capped at 3), st_prior_hosp (capped
               at 2), st_control (0 controlled, 1 partly, 2 uncontrolled)
    full only  st_log_feno, st_ics_ug_day, st_bmi, st_upper_airway (children)

Chosen from the literature review (past attacks and control first, then FEV1/FVC, which
in children carries more than FEV1). Left out on purpose: the treatment plan (a decision
taken at the visit, which changes the outcome), post-reliever values beyond the % change,
oscillometry, PEF, FEF25-75, symptom lists, triggers, vitals and the examination.

TIMING: every value comes with the date it became known (the visit, or the spirometry
date). `join` uses it only on days on or after that date and leaves earlier days blank.
Nothing here reads the study's labels. Adults have no history columns: they stay blank,
never filled from children.
"""
from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from wearable.config import AIIMS_CLINICAL_ADULT, AIIMS_CLINICAL_CHILD

AGESEX = ["st_age", "st_sex"]
CORE = AGESEX + ["st_fev1_pct", "st_fev1fvc", "st_fev1_rev",
                 "st_prior_episodes", "st_prior_hosp", "st_control"]
FULL = CORE + ["st_log_feno", "st_ics_ug_day", "st_bmi", "st_upper_airway"]
LFT = AGESEX + ["st_fev1_pct", "st_fev1fvc", "st_fev1_rev"]   # age, sex and the lung-function test
STATIC = {"none": [], "agesex": AGESEX, "lft": LFT, "core": CORE, "full": FULL}


def _pid(s: pd.Series) -> pd.Series:
    m = s.astype(str).str.strip().str.lower().str.extract(r"^([ap])\s*-?\s*0*(\d+)$")
    return pd.Series([f"{a}{int(float(b)):03d}" if isinstance(a, str) else None
                      for a, b in zip(m[0], m[1])], index=s.index)


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _tab(path, sheet: str, expect: dict) -> pd.DataFrame:
    """A child-sheet tab: 3 header rows, the id in column 0. `expect` = {position: header
    prefix}, asserted so a re-ordered sheet fails loudly instead of reading the wrong column."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    for j, head in expect.items():
        got = str(raw.iat[2, j]).strip()
        if not got.lower().startswith(head.lower()):
            raise ValueError(f"{path}:{sheet} column {j} is {got!r}, expected {head!r}")
    d = raw.iloc[3:].copy()
    d["p_id"] = _pid(d[0])
    return d[d["p_id"].notna()].drop_duplicates("p_id").set_index("p_id")


def _children() -> pd.DataFrame:
    if not AIIMS_CLINICAL_CHILD.exists():
        return pd.DataFrame()
    b = _tab(AIIMS_CLINICAL_CHILD, "Baseline Info",
             {1: "Date", 32: "Current state of symptom control", 34: "No. of breakthrough",
              36: "No. of exacerbations requiring", 37: "Respiratory co-morbid"})
    p = _tab(AIIMS_CLINICAL_CHILD, "Physical Info", {1: "Date", 2: "Weight", 3: "Height"})
    t = _tab(AIIMS_CLINICAL_CHILD, "Treatment History and PFT",
             {22: "Inhaled ster", 24: "iInhaled steroids dose", 25: "Inhaled steroids frequency",
              32: "Nasal topical steroids", 49: "FeNO", 52: "Spirometry date",
              58: "Pre BD", 59: "Predicted", 62: "% change", 63: "Pre BD"})
    visit = pd.to_datetime(b[1], errors="coerce")
    spiro = pd.to_datetime(t[52], errors="coerce").reindex(b.index).fillna(visit)
    ics_per_day = t[25].astype(str).str.upper().str.startswith("BD").map({True: 2, False: 1})
    out = pd.DataFrame({
        "st_fev1_pct": _num(t[59]), "st_fev1fvc": _num(t[63]), "st_fev1_rev": _num(t[62]),
        "st_prior_episodes": _num(b[34]).clip(upper=3), "st_prior_hosp": _num(b[36]).clip(upper=2),
        "st_control": _num(b[32]).map({1: 0, 2: 1, 3: 2}),
        "st_log_feno": np.log(_num(t[49]).where(_num(t[49]) > 0)),
        "st_ics_ug_day": np.where(_num(t[22]) == 1, _num(t[24]) * ics_per_day, 0.0),
        "st_bmi": _num(p[2]) / (_num(p[3]) / 100) ** 2,
        "st_upper_airway": ((_num(b[37]) == 1) | (_num(t[32]) == 1)).astype(float),
    }).reindex(b.index)
    known = pd.DataFrame({c: visit for c in out.columns})
    for c in ("st_fev1_pct", "st_fev1fvc", "st_fev1_rev"):
        known[c] = spiro
    return pd.concat({"value": out, "known": known}, axis=1)


def _adults() -> pd.DataFrame:
    if not AIIMS_CLINICAL_ADULT.exists():
        return pd.DataFrame()
    d = pd.read_excel(AIIMS_CLINICAL_ADULT)
    need = ["Parti_Id", "Pul_spiro_dt", "fev1 pred", "fev1/fvc (Pre)", "fev1 change"]
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise ValueError(f"{AIIMS_CLINICAL_ADULT} lacks {missing}")
    d["p_id"] = _pid(d["Parti_Id"])
    d = d[d["p_id"].notna()].drop_duplicates("p_id").set_index("p_id")
    out = pd.DataFrame({"st_fev1_pct": _num(d["fev1 pred"]), "st_fev1fvc": _num(d["fev1/fvc (Pre)"]),
                        "st_fev1_rev": _num(d["fev1 change"])})
    when = pd.to_datetime(d["Pul_spiro_dt"], errors="coerce").fillna(
        pd.to_datetime(d.get("Date of Onboarding"), errors="coerce"))
    known = pd.DataFrame({c: when for c in out.columns})
    return pd.concat({"value": out, "known": known}, axis=1)


@lru_cache(maxsize=1)
def table() -> pd.DataFrame:
    """p_id -> ('value', col) and ('known', col): every static column and the date it is
    known from (NaT = always, for age and sex)."""
    from wearable.sources import aiims_sheet
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        people, _ = aiims_sheet()
        parts = [p for p in (_children(), _adults()) if len(p)]
    people = people.drop_duplicates("p_id").set_index("p_id")
    base = pd.concat({"value": pd.DataFrame({"st_age": people["age"],
                                             "st_sex": people["sex"].map({"Male": 1.0, "Female": 0.0})}),
                      "known": pd.DataFrame({"st_age": pd.NaT, "st_sex": pd.NaT}, index=people.index)},
                     axis=1)
    clin = pd.concat(parts) if parts else pd.DataFrame()
    clin = clin[~clin.index.duplicated()]
    return base.join(clin, how="outer")


def block(rows: pd.DataFrame, mode: str) -> pd.DataFrame:
    """The static columns of `mode` for the (p_id, date) rows: a value only on days on or
    after the date it became known; NaN before, and NaN for a patient without it."""
    cols = STATIC[mode]
    out = rows[["p_id", "date"]].copy()
    if not cols:
        return out
    t = table()
    for c in cols:
        if ("value", c) not in t.columns:
            out[c] = np.nan
            continue
        v = out["p_id"].map(t[("value", c)])
        k = pd.to_datetime(out["p_id"].map(t[("known", c)]))
        out[c] = v.where(k.isna() | (pd.to_datetime(out["date"]) >= k)).astype(float)
    return out
