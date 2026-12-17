"""A GRU over the recorded series — path 10. GRU-Simple of Che et al. (2018).

One time step per profile slot (5 minutes at `--profile 288`, so 2,016 steps for 7 days),
oldest first. Each step gets, for every channel: the value scaled by its training mean and
SD (0 where the slot is empty), a "present" flag, and the time since that channel's last
reading. The state at the last slot of day D gives the probability. GRU-D learns a decay
on the last two instead of reading them; upgrade to it if this row is competitive.

Runs on the GPU when there is one. `mask_only=True` (`gru_series_mask`) drops the values:
the decision 8 check.
"""
from __future__ import annotations

import numpy as np
import torch

from wearable.models import _seq, _series

LABEL = "GRU over the recorded series (values, masks, gaps)"
DEFAULTS = {**_seq.DEFAULTS, "mask_only": False}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _tensor(X, fitted) -> np.ndarray:
    z, mask = _series.values_and_mask(_series.series(X), fitted["mu"], fitted["sd"])
    parts = [mask, _series.since_last(mask)] if fitted["mask_only"] else \
        [z, mask, _series.since_last(mask)]
    return np.ascontiguousarray(np.concatenate(parts, axis=1).transpose(0, 2, 1))


def fit(X, y, seed: int = 42, **params):
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    mu, sd = _series.scale(_series.series(X))
    fitted = {"mu": mu, "sd": sd, "mask_only": bool(p["mask_only"]), "cols": list(X.columns)}
    fitted["net"] = _seq.train(_tensor(X, fitted), y, "GRU", seed, p, DEVICE)
    fitted["static"] = _series.static_prior(X, y, seed)
    return fitted


def predict_proba(fitted, X):
    return _series.with_static(fitted.get("static"), X, _seq.run(
        fitted["net"], _tensor(X.reindex(columns=fitted["cols"]), fitted), device=DEVICE))
