"""A temporal convolutional network (TCN) over the recorded series — path 10.

Reads what `gru_series` reads (value, present flag, time since last reading, per channel
per 5-minute slot). The TCN of Bai, Kolter & Koltun (2018): residual blocks of two causal
convolutions (padded on the left only, so a slot never sees a later one), with dilation
doubling 1, 2, 4 … 256. With kernel 3 that is a receptive field of 2,045 slots, the
whole 7-day window (2,016). The probability reads the last slot, the end of
day D, which by then has seen every earlier slot.
"""
from __future__ import annotations

from torch import nn

from wearable.models import _seq, _series, gru_series

LABEL = "Temporal convolutional network (TCN) over the recorded series"
DEFAULTS = {**_seq.DEFAULTS, "kernel": 3, "levels": 9}
DEVICE = gru_series.DEVICE


class Block(nn.Module):
    def __init__(self, c_in: int, h: int, k: int, d: int, dropout: float):
        super().__init__()
        pad = nn.ConstantPad1d(((k - 1) * d, 0), 0.0)          # causal: the past only
        # ponytail: no weight norm (Bai et al. use it) — its parametrization cannot be pickled
        # into model.joblib; add it back with a state_dict save if training is unstable
        self.f = nn.Sequential(pad, nn.Conv1d(c_in, h, k, dilation=d), nn.ReLU(), nn.Dropout(dropout),
                               pad, nn.Conv1d(h, h, k, dilation=d), nn.ReLU(), nn.Dropout(dropout))
        self.skip = nn.Conv1d(c_in, h, 1) if c_in != h else nn.Identity()

    def forward(self, x):
        return nn.functional.relu(self.f(x) + self.skip(x))


class Net(nn.Module):
    def __init__(self, n_in: int, p: dict):
        super().__init__()
        h, k = int(p["hidden"]), int(p["kernel"])
        self.body = nn.Sequential(*[Block(n_in if i == 0 else h, h, k, 2 ** i, p["dropout"])
                                    for i in range(int(p["levels"]))])
        self.head = nn.Linear(h, 1)

    def forward(self, x):                                   # (b, T, F)
        return self.head(self.body(x.transpose(1, 2))[..., -1]).squeeze(-1)


def fit(X, y, seed: int = 42, **params):
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    mu, sd = _series.scale(_series.series(X))
    fitted = {"mu": mu, "sd": sd, "mask_only": False, "cols": list(X.columns)}
    fitted["net"] = _seq.train(gru_series._tensor(X, fitted), y, "", seed, p, DEVICE,
                               build=lambda n: Net(n, p))
    fitted["static"] = _series.static_prior(X, y, seed)
    return fitted


predict_proba = gru_series.predict_proba


if __name__ == "__main__":
    # causal: changing the last slot never moves an earlier output
    import torch
    net = Net(6, {**DEFAULTS, "hidden": 8}).eval()
    x = torch.randn(1, 6, 100)
    a = net.body(x)
    x[..., -1] += 5
    assert torch.allclose(a[..., :-1], net.body(x)[..., :-1]), "a later slot leaked into an earlier one"
    print("ok: causal")
