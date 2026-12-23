"""JEPA over the day window, LeWorldModel-style: learn without labels to predict tomorrow's
embedding from earlier days, then answer the task's question with a linear probe.

Reads what `rnn`/`lstm` read: the `_d<k>` lag columns `join --days N` writes, recovered by
`_seq.sequence`, scaled, with a "present" flag per feature. One token per day.

  1  encoder     each day on its own: MLP -> `dim`-wide embedding (BatchNorm at the end, as
                 LeWM's projector). A day never sees another day here.
  2  predictor   causal transformer over the day embeddings (a day attends to itself and
                 earlier days), learned day positions, then a linear layer: at every day k it
                 outputs a guess of day k+1's embedding. All days in parallel, teacher-forced.
  3  loss        MSE(guess_k, embedding_k+1) over consecutive pairs whose next day was worn
                 + `lam` x SIGReg(embeddings of worn days). Nothing else: no EMA teacher, no
                 stop-gradient, no reconstruction. SIGReg keeps the embeddings spread out as an
                 isotropic Gaussian, which is what stops the trivial "everything is the same
                 point" answer (LeJEPA, Balestriero & LeCun 2025; LeWM, Maes et al. 2026).
  4  probe       encoder and predictor frozen. Each row -> [today's embedding, the guess of
                 today made from the earlier days, surprise = squared miss between the two]
                 -> logistic regression (class-weighted). Only this step sees the labels.

Steps 1-3 use every training row, exacerbation or not; only `fit`'s rows are used, so test
patients never train it. Each task (`detection`, `onset`) fits its own probe on the same
recipe. A 1-day window has no earlier day: the guess and the surprise are 0 and flagged.

Settings follow LeWM where they carry over: MSE, lambda 0.09, 1,024 random projections and
17 knots in SIGReg, AdamW (weight decay 1e-3), gradient clip 1.0. Sizes are ours: 7 tokens and
about 12,600 training windows, so a 64-wide, 2-layer predictor. Runs on the GPU when visible.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from wearable.models import _seq

LABEL = "JEPA over day tokens (LeWM-style: next-day embedding + SIGReg, linear probe)"
DEFAULTS = {"dim": 64, "hidden": 128, "layers": 2, "heads": 4, "dropout": 0.1,
            "steps": 2000, "batch": 256, "lr": 1e-3, "weight_decay": 1e-3, "clip": 1.0,
            "lam": 0.09, "num_proj": 1024}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_DAYS = 64


class SIGReg(nn.Module):
    """Epps-Pulley test of random 1-D projections against N(0, 1), as in LeWM's module.py."""

    def __init__(self, knots: int = 17, num_proj: int = 1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots)
        w = torch.full((knots,), 2 * 3 / (knots - 1)); w[[0, -1]] = 3 / (knots - 1)
        self.register_buffer("t", t)
        self.register_buffer("phi", torch.exp(-t.square() / 2))
        self.register_buffer("weights", w * torch.exp(-t.square() / 2))

    def forward(self, z):                                    # (N, D)
        A = torch.randn(z.size(-1), self.num_proj, device=z.device)
        A = A / A.norm(dim=0)
        x = (z @ A).unsqueeze(-1) * self.t                   # (N, P, knots)
        err = (x.cos().mean(0) - self.phi).square() + x.sin().mean(0).square()
        return ((err @ self.weights) * z.size(0)).mean()


class Net(nn.Module):
    def __init__(self, n_in, dim, hidden, layers, heads, dropout):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, dim), nn.BatchNorm1d(dim))
        self.pos = nn.Parameter(torch.zeros(MAX_DAYS, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.pred = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(dim, dim)

    def embed(self, x):                                      # (n, T, 2F) -> (n, T, D)
        n, T, f = x.shape
        return self.enc(x.reshape(n * T, f)).reshape(n, T, -1)

    def guess(self, e):                                      # (n, T, D) -> guess of day k+1 at k
        T = e.shape[1]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=e.device), 1)
        return self.out(self.pred(e + self.pos[-T:], mask=causal))


def _worn(x):                                                # (n, T) a day with any reading
    return x[..., x.shape[-1] // 2:].sum(-1) > 0


def _features(net, x, batch: int = 2048):
    """-> (n, 2D+2): today's embedding, the guess of today, surprise, has-earlier-day flag."""
    out = []
    net.eval()
    with torch.no_grad():
        for k in range(0, len(x), batch):
            xb = torch.as_tensor(x[k:k + batch]).to(DEVICE)
            e = net.embed(xb)
            today = e[:, -1]
            if xb.shape[1] > 1:
                g = net.guess(e[:, :-1])[:, -1]              # made from the days before today
                ok = _worn(xb[:, :-1]).any(1, keepdim=True).float()
            else:
                g, ok = torch.zeros_like(today), today.new_zeros(len(today), 1)
            g = g * ok
            s = ((g - today) ** 2).mean(1, keepdim=True) * ok
            out.append(torch.cat([today, g, s, ok], 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def fit(X, y, seed: int = 42, **params):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        raise ValueError("no exacerbation day among the training days")
    v = _seq.sequence(X)
    scale = _seq.scales(v)
    x = _seq.tensor(v, scale)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    net = Net(x.shape[-1], p["dim"], p["hidden"], p["layers"], p["heads"], p["dropout"]).to(DEVICE)
    sig = SIGReg(num_proj=int(p["num_proj"])).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    xt, rng = torch.as_tensor(x), np.random.default_rng(seed)
    net.train()
    for _ in range(int(p["steps"])):                         # labels are not used here
        xb = xt[rng.choice(len(xt), min(int(p["batch"]), len(xt)), replace=False)].to(DEVICE)
        worn = _worn(xb)
        e = net.embed(xb)
        loss = p["lam"] * sig(e[worn])
        if xb.shape[1] > 1:
            pair = worn[:, 1:] & worn[:, :-1]
            if pair.any():
                loss = loss + F.mse_loss(net.guess(e[:, :-1])[pair], e[:, 1:][pair])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), p["clip"])
        opt.step()
    probe = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    probe.fit(_features(net, x), y)
    return {"net": net, "probe": probe, "scale": scale, "cols": list(X.columns)}


def predict_proba(fitted, X):
    import pandas as pd
    x = _seq.tensor(_seq.sequence(pd.DataFrame(X).reindex(columns=fitted["cols"])), fitted["scale"])
    return fitted["probe"].predict_proba(_features(fitted["net"], x))[:, 1]


if __name__ == "__main__":
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    n, T = 3000, 7
    level = rng.normal(0, 3, size=(n, 1))                      # each "patient" its own normal
    a = level + np.cumsum(rng.normal(0, 0.2, size=(n, T)), 1)  # a slowly drifting normal
    y = (rng.random(n) < 0.15).astype(int)
    a[:, -1] += 2.0 * y                                        # positive = today left the drift
    a[rng.random((n, T)) < 0.15] = np.nan                      # days with the watch off
    a[:, -1] = np.where(np.isnan(a[:, -1]), level[:, 0] + 2.0 * y, a[:, -1])
    X = pd.DataFrame({f"f_d{k}": a[:, T - 1 - k] for k in range(T)} |
                     {f"g_d{k}": -a[:, T - 1 - k] + rng.normal(0, .1, n) for k in range(T)})
    tr, te = slice(0, 2200), slice(2200, None)
    m = fit(X.iloc[tr], y[tr], seed=0, steps=800)
    p = predict_proba(m, X.iloc[te])
    auc, auc_today = roc_auc_score(y[te], p), roc_auc_score(y[te], X["f_d0"].iloc[te])
    assert np.isfinite(p).all() and auc > 0.85 and auc > auc_today + 0.15, (auc, auc_today)
    net = m["net"]
    xt = torch.as_tensor(_seq.tensor(_seq.sequence(X.iloc[:64]), m["scale"])).to(DEVICE)
    x2 = xt.clone(); x2[:, -1, :2] += 5.0
    with torch.no_grad():
        e1, e2 = net.embed(xt), net.embed(x2)
        assert torch.allclose(e1[:, :-1], e2[:, :-1]) and torch.allclose(net.guess(e1)[:, :-1], net.guess(e2)[:, :-1], atol=1e-5), \
            "an earlier day saw today"
        spread = net.embed(torch.as_tensor(_seq.tensor(_seq.sequence(X.iloc[tr]), m["scale"])).to(DEVICE)).std(0).mean().item()
    assert spread > 0.3, f"embeddings collapsed (std {spread:.3f})"
    one = predict_proba(m, X[["f_d0", "g_d0"]].iloc[:5])        # a 1-day window: no earlier day
    assert np.isfinite(one).all()
    print(f"ok on {DEVICE}: drift-relative change found (AUROC {auc:.2f}, today alone {auc_today:.2f}); "
          f"causal; no collapse (embedding SD {spread:.2f}); 1-day window runs")
