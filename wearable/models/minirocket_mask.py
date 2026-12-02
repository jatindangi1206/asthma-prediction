"""`minirocket` handed the masks alone — the decision 8 check for path 10. If this row
scores close to `minirocket`, the series model is reading wear, not physiology."""
from __future__ import annotations

from wearable.models import minirocket

LABEL = "MiniRocket on the masks only (wear check)"
DEFAULTS = {**minirocket.DEFAULTS, "mask_only": True}


def fit(X, y, seed: int = 42, **params):
    return minirocket.fit(X, y, seed=seed, **{**params, "mask_only": True})


predict_proba = minirocket.predict_proba
