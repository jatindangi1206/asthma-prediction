"""AUROC inside each patient, averaged: are a patient's exacerbation days ranked above
that same patient's normal days?

The pooled AUROC mixes this with ranking patients against each other, and a model that
only learns WHO exacerbates (long wear, long follow-up) scores well there. This one cannot
be won that way: every comparison is between two days of one person. Only patients with
both kinds of day count, so it reads NaN when there are none.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

KIND = "event"
LABEL = "Within-patient AUROC (mean over patients)"
HIGHER_IS_BETTER = True


def compute(predictions):
    if "p_id" not in predictions.columns:
        return float("nan")
    a = [roc_auc_score(g["y"], g["y_prob"]) for _, g in predictions.groupby("p_id")
         if g["y"].nunique() == 2]
    return float(np.mean(a)) if a else float("nan")
