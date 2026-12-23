"""C1: the day's median HR, and that minus the median of the patient's earlier days in the window -- a control arm for `jepa_day` (same window, same own-normal days, same head).
Its cache key hashes THIS file only: after editing jepa_day.py, run with --force."""
# 19 Dec: medians throughout and a 14-day own normal (council design) -- this line also renews the cache key.
from wearable.models import jepa_day as _j

LABEL = "C1: day median HR vs own normal (median of earlier days)"
DEFAULTS = _j.DEFAULTS


def fit(X, y, seed: int = 42, **params):
    return _j.fit(X, y, seed, mode="level", **params)


predict_proba = _j.predict_proba
