"""`gru_series` handed the masks and gaps alone — the decision 8 check for path 10."""
from __future__ import annotations

from wearable.models import gru_series

LABEL = "GRU over the masks only (wear check)"
DEFAULTS = {**gru_series.DEFAULTS, "mask_only": True}


def fit(X, y, seed: int = 42, **params):
    return gru_series.fit(X, y, seed=seed, **{**params, "mask_only": True})


predict_proba = gru_series.predict_proba
