"""MiniRocket on the recorded series (Dempster et al., KDD 2021) — path 10.

The day-summary paths hand a model four numbers per channel per day. This reads the
series itself: every profile slot of every channel over the window (7 days x 288 five-minute
slots = 2,016 points per channel), plus each channel's mask, so an empty slot is never
mistaken for a reading. MiniRocket turns them into ~10,000 features from fixed random
convolutions; a class-balanced logistic regression on those gives the probability. The
transform learns nothing, which is why it suits a few hundred positive days.

`mask_only=True` keeps the masks alone (`minirocket_mask`): if that scores as well, the
model reads when the watch was worn, not the physiology (decision 8).
"""
from __future__ import annotations

import warnings

import numpy as np

from wearable.models import _series

LABEL = "MiniRocket on the recorded series"
DEFAULTS = {"C": 0.1, "mask_only": False}


def _input(X, fitted):
    z, mask = _series.values_and_mask(_series.series(X), fitted["mu"], fitted["sd"])
    return mask if fitted["mask_only"] else np.concatenate([z, mask], axis=1)


def fit(X, y, seed: int = 42, **params):
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    warnings.filterwarnings("ignore", module="sktime")
    mu, sd = _series.scale(_series.series(X))
    fitted = {"mu": mu, "sd": sd, "mask_only": bool(p["mask_only"]), "cols": list(X.columns)}
    x = _input(X, fitted)
    fitted["rocket"] = MiniRocketMultivariate(random_state=seed, n_jobs=8).fit(x)
    f = fitted["rocket"].transform(x).to_numpy(np.float32)
    fitted["head"] = make_pipeline(StandardScaler(), LogisticRegression(
        C=p["C"], class_weight="balanced", max_iter=2000, random_state=seed))
    fitted["head"].fit(f, np.asarray(y).astype(int))
    fitted["static"] = _series.static_prior(X, y, seed)
    return fitted


def predict_proba(fitted, X):
    x = _input(X.reindex(columns=fitted["cols"]), fitted)
    return _series.with_static(fitted.get("static"), X, fitted["head"].predict_proba(
        fitted["rocket"].transform(x).to_numpy(np.float32))[:, 1])
