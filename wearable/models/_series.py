"""Shared input for the models that read the recorded SERIES (path 10).

Not a method — the leading underscore keeps it out of the registry. `join --profile N`
writes one column per time-of-day slot (`<prefix>_p<slot>_d<k>`); `windowing.channel_series`
turns them back into (samples, channels, slots), oldest slot first. Here each channel is
scaled by its training mean and SD, an empty slot is set to 0 (the training mean) and
never to an invented reading, and the mask says which slots held one.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from wearable.windowing import channel_series


def series(X) -> np.ndarray:
    """A modelling table -> (n, channels, slots), NaN where a slot held no reading."""
    return channel_series(pd.DataFrame(X))[1]


def scale(v: np.ndarray):
    """Each channel's mean and SD over the readings the training samples hold."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu, sd = np.nanmean(v, axis=(0, 2)), np.nanstd(v, axis=(0, 2))
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return mu.astype(np.float32), sd.astype(np.float32)


def values_and_mask(v: np.ndarray, mu, sd):
    """-> scaled values with 0 in empty slots, and the 0/1 mask, both (n, channels, slots)."""
    mask = np.isfinite(v)
    z = np.where(mask, (v - mu[None, :, None]) / sd[None, :, None], 0.0).astype(np.float32)
    return z, mask.astype(np.float32)


def since_last(mask: np.ndarray) -> np.ndarray:
    """Slots since each channel's last reading, log-scaled to 0..1 (1 = none yet)."""
    t = np.arange(mask.shape[-1])
    last = np.maximum.accumulate(np.where(mask > 0, t, -1), axis=-1)
    gap = np.where(last >= 0, t - last, mask.shape[-1])
    return (np.log1p(gap) / np.log1p(mask.shape[-1])).astype(np.float32)


# THE STATIC BLOCK (`st_*`: age, sex, lung function, the children's history) as a PRIOR.
# A series model reads only profile columns, and Mantis standardises each sample's channels,
# so a constant "static channel" would be erased. Instead a small logistic model on the
# static columns, fitted on the training patients, gives each patient a baseline risk, and
# the series model's output is shifted by it on the logit scale:
#     logit p = logit p_series + logit p_static - logit(base rate)
# Nothing is fitted on the series model's own (overfit) training predictions, and with no
# static columns the output is unchanged.
def static_prior(X, y, seed: int = 42):
    cols = [c for c in pd.DataFrame(X).columns if str(c).startswith("st_")]
    y = np.asarray(y).astype(int)
    if not cols or y.sum() == 0:
        return None
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x = pd.DataFrame(X)[cols].to_numpy(float)
    keep = [j for j in range(x.shape[1]) if np.isfinite(x[:, j]).any()]
    if not keep:
        return None
    head = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000, random_state=seed))
    head.fit(x[:, keep], y)
    return {"cols": [cols[j] for j in keep], "head": head, "base": float(y.mean())}


def with_static(prior, X, p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    if prior is None:
        return p
    ps = np.clip(prior["head"].predict_proba(pd.DataFrame(X).reindex(columns=prior["cols"])
                                             .to_numpy(float))[:, 1], 1e-6, 1 - 1e-6)
    lg = lambda q: np.log(q / (1 - q))
    return 1 / (1 + np.exp(-(lg(p) + lg(ps) - lg(np.clip(prior["base"], 1e-6, 1 - 1e-6)))))
