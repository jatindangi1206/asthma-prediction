"""C3: the day's 48 half-hour medians in place of the learned summary -- a control arm for `jepa_day` (same window, same own-normal days, same head).
Its cache key hashes THIS file only: after editing jepa_day.py, run with --force."""
# 19 Dec: medians throughout and a 14-day own normal (council design) -- this line also renews the cache key.
from wearable.models import jepa_day as _j

LABEL = "C3: raw 48 half-hour medians, distance to own normal (median)"
DEFAULTS = _j.DEFAULTS


def fit(X, y, seed: int = 42, **params):
    return _j.fit(X, y, seed, mode="raw48", **params)


predict_proba = _j.predict_proba
