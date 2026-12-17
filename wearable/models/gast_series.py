"""A gap-aware state-space transformer over the recorded series — path 10.

Reads what `gru_series` reads. The 5-minute slots are cut into hour patches (12 slots):
one token per hour, 168 for 7 days, from a learned linear patch embedding. Then `layers`
pairs of
  1. the gap-aware state space block (`_ssm.py`, one-hour step), input zeroed for hours
     with no reading: long memory that fades by elapsed time, and
  2. self-attention with a bias that falls with the hours between two tokens (ALiBi), and
     empty hours masked out as keys: any hour can look at any other, nearer ones more.
The probability reads the mean over day D's tokens beside the mean over the window.

The hybrid follows the observation that SSMs carry long memory cheaply while attention
picks out a few distant moments (STraTS and mTAN for irregular clinical series use
attention alone; this keeps the time-aware part in the SSM instead of an embedding).
"""
from __future__ import annotations

import torch
from torch import nn

from wearable.models import _seq, _series, _ssm, gru_series

LABEL = "Gap-aware state-space transformer over the recorded series"
DEFAULTS = {**_seq.DEFAULTS, "slot_min": 5.0, "patch": 12, "heads": 4}
DEVICE = gru_series.DEVICE


class Attn(nn.Module):
    def __init__(self, h: int, heads: int, dropout: float):
        super().__init__()
        self.norm, self.heads = nn.LayerNorm(h), heads
        self.att = nn.MultiheadAttention(h, heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 2 * h), nn.GELU(), nn.Linear(2 * h, h))
        self.register_buffer("slopes", 2.0 ** -torch.arange(1, heads + 1, dtype=torch.float32))

    def forward(self, x, empty):                            # (b, L, h), (b, L) bool
        b, L, _ = x.shape
        i = torch.arange(L, device=x.device)
        bias = -self.slopes[:, None, None] * (i[None, :] - i[:, None]).abs()          # hours apart
        bias = bias[None].expand(b, -1, -1, -1).masked_fill(empty[:, None, None, :], float("-inf"))
        q = self.norm(x)
        x = x + self.att(q, q, q, attn_mask=bias.reshape(b * self.heads, L, L), need_weights=False)[0]
        return x + self.mlp(x)


class Net(nn.Module):
    def __init__(self, n_in: int, p: dict):
        super().__init__()
        h, self.c, self.P = int(p["hidden"]), n_in // 3, int(p["patch"])
        self.embed = nn.Conv1d(n_in, h, self.P, stride=self.P)
        self.ssm = nn.ModuleList([_ssm.Block(h, p["dropout"], p["slot_min"] * self.P) for _ in range(int(p["layers"]))])
        self.att = nn.ModuleList([Attn(h, int(p["heads"]), p["dropout"]) for _ in range(int(p["layers"]))])
        self.head = nn.Linear(2 * h, 1)

    def forward(self, x):                                   # (b, T, 3c)
        L = x.shape[1] // self.P
        x = x[:, -L * self.P:]                              # whole hours, the newest kept
        seen = _ssm.present(x, self.c).reshape(len(x), L, self.P).amax(-1)       # (b, L)
        z = self.embed(x.transpose(1, 2)).transpose(1, 2) * seen[..., None]
        empty = seen == 0
        empty[:, -1] = False                                # never a row with no key
        for s, a in zip(self.ssm, self.att):
            z = a(s(z), empty)
        day = z[:, -max(1, L // 7):].mean(1)
        return self.head(torch.cat([day, z.mean(1)], 1)).squeeze(-1)


def fit(X, y, seed: int = 42, **params):
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    mu, sd = _series.scale(_series.series(X))
    fitted = {"mu": mu, "sd": sd, "mask_only": False, "cols": list(X.columns)}
    fitted["net"] = _seq.train(gru_series._tensor(X, fitted), y, "", seed, p, DEVICE,
                               build=lambda n: Net(n, p))
    fitted["static"] = _series.static_prior(X, y, seed)
    return fitted


predict_proba = gru_series.predict_proba
