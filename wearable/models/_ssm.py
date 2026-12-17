"""A gap-aware diagonal state space layer, shared by `gassm_series` and `gast_series`.

Not a method — the leading underscore keeps it out of the registry.

Each of `h` channels keeps `n` states, each forgetting at its own rate: across Δt minutes
a state is multiplied by e^(−Δt/τ), with the τ learned and spread at start from one slot
to three days. On the fixed slot grid that factor is the same every slot, so the layer
is one long convolution with kernel K[k] = Σ C·B·e^(−k·Δt/τ) (the S4D trick), done by
FFT. The caller zeroes the input where the watch recorded nothing, so a gap adds
nothing and only lets memory fade by the real time that passed.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class SSM(nn.Module):
    def __init__(self, h: int, n: int = 16, dt: float = 5.0, tau_max: float = 3 * 1440):
        super().__init__()
        tau = torch.logspace(math.log10(dt), math.log10(tau_max), n)
        self.log_tau = nn.Parameter(tau.log().repeat(h, 1))           # (h, n), minutes
        self.B = nn.Parameter(torch.randn(h, n) / math.sqrt(n))
        self.C = nn.Parameter(torch.randn(h, n) / math.sqrt(n))
        self.D = nn.Parameter(torch.ones(h))
        self.dt = dt

    def forward(self, u):                                               # (b, T, h)
        T = u.shape[1]
        k = torch.arange(T, device=u.device, dtype=u.dtype)
        K = ((self.C * self.B)[..., None]
             * torch.exp(-k * self.dt / self.log_tau.exp()[..., None])).sum(1)   # (h, T)
        y = torch.fft.irfft(torch.fft.rfft(u.transpose(1, 2), n=2 * T)
                            * torch.fft.rfft(K, n=2 * T), n=2 * T)[..., :T]
        return y.transpose(1, 2) + u * self.D


class Block(nn.Module):
    """Pre-norm residual: x + W·GELU(SSM(norm x))."""

    def __init__(self, h: int, dropout: float, dt: float):
        super().__init__()
        self.norm, self.ssm = nn.LayerNorm(h), SSM(h, dt=dt)
        self.out, self.drop = nn.Linear(h, h), nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.out(nn.functional.gelu(self.ssm(self.norm(x)))))


def present(x, c: int):
    """(b, T, 3c) series tensor [values, masks, gaps] -> (b, T, 1): did any channel read?"""
    return (x[..., c:2 * c].sum(-1, keepdim=True) > 0).to(x.dtype)


if __name__ == "__main__":
    # a gap only decays: zero input after a pulse leaves a monotone fading response
    s = SSM(1, n=4, dt=5.0)
    with torch.no_grad():
        s.B.fill_(1.0), s.C.fill_(1.0), s.D.zero_()
        u = torch.zeros(1, 50, 1)
        u[0, 0, 0] = 1.0
        y = s(u)[0, :, 0]
    assert torch.all(y[1:] <= y[:-1] + 1e-5) and y[-1] > 0, y
    print("ok: memory fades through a gap")
