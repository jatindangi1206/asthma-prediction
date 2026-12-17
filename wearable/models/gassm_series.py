"""A gap-aware state space model over the recorded series — path 10.

Reads what `gru_series` reads: every 5-minute slot of the window, oldest first, with each
channel's scaled value, a present flag and the time since its last reading. A linear
projection, zeroed in slots where no channel recorded anything, feeds `layers` residual
blocks of the gap-aware state space layer (`_ssm.py`): memory fades by the real minutes
that passed, from one slot to three days, so a watch-off gap is time, not a skipped row.
The probability reads the state at the end of day D beside its mean over the window.

Close to S4D/S5 with a fixed physical step; the selective step of Mamba is left out
because it stops Δ meaning elapsed time (TIDES, NeurIPS 2026).
"""
from __future__ import annotations

import torch
from torch import nn

from wearable.models import _seq, _series, _ssm, gru_series

LABEL = "Gap-aware state space model over the recorded series"
DEFAULTS = {**_seq.DEFAULTS, "slot_min": 5.0}
DEVICE = gru_series.DEVICE


class Net(nn.Module):
    def __init__(self, n_in: int, p: dict):
        super().__init__()
        h, self.c = int(p["hidden"]), n_in // 3
        self.inp = nn.Linear(n_in, h)
        self.blocks = nn.Sequential(*[_ssm.Block(h, p["dropout"], p["slot_min"]) for _ in range(int(p["layers"]))])
        self.head = nn.Linear(2 * h, 1)

    def forward(self, x):                                   # (b, T, 3c)
        z = self.blocks(self.inp(x) * _ssm.present(x, self.c))
        return self.head(torch.cat([z[:, -1], z.mean(1)], 1)).squeeze(-1)


def fit(X, y, seed: int = 42, **params):
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    mu, sd = _series.scale(_series.series(X))
    fitted = {"mu": mu, "sd": sd, "mask_only": False, "cols": list(X.columns)}
    fitted["net"] = _seq.train(gru_series._tensor(X, fitted), y, "", seed, p, DEVICE,
                               build=lambda n: Net(n, p))
    fitted["static"] = _series.static_prior(X, y, seed)
    return fitted


predict_proba = gru_series.predict_proba
