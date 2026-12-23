"""Time-JEPA over ONE day of heart rate (the council of 19 Dec 2026, design O4), scored
against the patient's own earlier days in the window.

Reads the profile columns `join --channels hr --blocks grid --profile 288 --days N` writes:
heart rate in 5-minute slots, `raw_hr_p<slot>_d<k>`, recovered from the names alone.

  1  tokens      a day = 48 half-hour tokens; each token = its 6 five-minute values
                 (scaled), 6 "worn" bits, and its time of day. Unworn slots are 0 + bit 0.
  2  masking     4 target blocks, each 15-20 % of the day (7-10 tokens, about 3.5-5 h).
                 The context encoder never sees a target position (attention-masked).
  3  target      a slow (EMA) copy of the context encoder reads the whole day; the target
                 of a token is the layer-normed mean of its last 2 layers (point2vec).
  4  predictor   reads the context and, at each target position, a mask token plus the
                 TIME OF DAY only -- never the token's mean, which holds 73 % of the answer.
  5  loss        Smooth-L1 between the prediction and the target, on worn target tokens.
                 No labels. Trained inside `fit`, on the training patients' days only.
  6  scores      per day: surprise (median miss over the hidden tokens, median over 8 fixed
                 maskings) and a day summary (target-encoder tokens, median per dimension).
                 Against the earlier days of the SAME row -- the same patient's preceding
                 days, up to 14 at the council's --days 15 -- so every score is relative:
                 surprise - own median surprise, and the median |summary - own median|.
                 Medians throughout (scaling too: median and MAD); only the loss is a mean.
  7  head        class-weighted logistic regression on those few scores. Only it sees y.

`MODE` picks the arm, everything else identical (same window, same own-normal days, head):
  jepa       the model above (J)
  untrained  the same network, never trained (C2: does training matter?)
  raw48      the 48 half-hour medians instead of the learned summary (C3)
  level      the day's median heart rate, today and minus own normal (C1)
A 1-day window has no earlier day: the relative scores are 0 and flagged.
"""
from __future__ import annotations

import copy
import re
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

LABEL = "Time-JEPA over a day of HR (48 half-hour tokens, EMA target), vs own earlier days"
DEFAULTS = {"dim": 96, "layers": 4, "pred_layers": 2, "heads": 4, "steps": 3000,
            "batch": 256, "lr": 1e-3, "weight_decay": 0.05, "ema": 0.996, "blocks": 4,
            "block_lo": 0.15, "block_hi": 0.20, "min_tokens": 8, "score_masks": 8}
MODE = "jepa"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SLOT, TOK = 288, 48                                         # 5-min slots, half-hour tokens
PER = SLOT // TOK


def days_of(X: pd.DataFrame) -> np.ndarray:
    """HR profile columns -> (n, days, 288), oldest day first, NaN where unworn."""
    cols = {}
    for c in X.columns:
        m = re.fullmatch(r"raw_hr_p(\d+)(?:_d(\d+))?", str(c))
        if m:
            cols[(int(m.group(2) or 0), int(m.group(1)))] = c
    if not cols:
        raise ValueError("jepa_day reads HR 5-min slots: join --channels hr --blocks grid --profile 288")
    T, bins = max(k for k, _ in cols) + 1, max(s for _, s in cols) + 1
    if bins != SLOT:
        raise ValueError(f"jepa_day needs --profile {SLOT} (5-minute slots), got {bins}")
    v = np.full((len(X), T, SLOT), np.nan, dtype=np.float32)
    for (k, s), c in cols.items():
        v[:, T - 1 - k, s] = pd.to_numeric(X[c], errors="coerce").to_numpy(np.float32)
    return v


def tokens(v: np.ndarray, mu: float, sd: float):
    """(..., 288) -> tokens (..., 48, 12) and worn (..., 48)."""
    x = v.reshape(*v.shape[:-1], TOK, PER)
    ok = ~np.isnan(x)
    return (np.concatenate([np.nan_to_num((x - mu) / sd), ok.astype(np.float32)], -1).astype(np.float32),
            ok.any(-1))


class Encoder(nn.Module):
    def __init__(self, dim, layers, heads):
        super().__init__()
        self.inp = nn.Linear(2 * PER, dim)
        self.pos = nn.Parameter(torch.randn(TOK, dim) * 0.02)          # time of day
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(dim, heads, 2 * dim, 0.0, batch_first=True,
                                                               norm_first=True) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, hide):                         # hide: (n, 48) True = not visible
        h, outs = self.inp(x) + self.pos, []
        for b in self.blocks:
            h = b(h, src_key_padding_mask=hide)
            outs.append(h)
        return self.norm(h), outs


class Predictor(nn.Module):
    def __init__(self, dim, layers, heads):
        super().__init__()
        self.mask = nn.Parameter(torch.zeros(dim))
        self.pos = nn.Parameter(torch.randn(TOK, dim) * 0.02)
        self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, 2 * dim, 0.0, batch_first=True,
                                                                    norm_first=True), layers,
                                         enable_nested_tensor=False)
        self.out = nn.Linear(dim, dim)

    def forward(self, ctx, target, hide):
        # a target position carries ONLY the mask token + its time of day
        h = torch.where(target[..., None], self.mask + self.pos, ctx + self.pos)
        return self.out(self.net(h, src_key_padding_mask=hide))


def _open(hide):
    """A row with nothing visible would attend to nothing (NaN): let it see all; it is never scored."""
    return hide & ~hide.all(1, keepdim=True)


def _target(teacher, x, worn):
    _, outs = teacher(x, _open(~worn))
    return F.layer_norm(torch.stack(outs[-2:]).mean(0), outs[-1].shape[-1:])


def masks(n, worn, p, rng):
    """4 contiguous blocks of 15-20 % of the day, as Point-JEPA's target blocks."""
    t = np.zeros((n, TOK), bool)
    for _ in range(int(p["blocks"])):
        L = rng.integers(round(p["block_lo"] * TOK), round(p["block_hi"] * TOK) + 1, n)
        s = rng.integers(0, TOK - L + 1)
        idx = np.arange(TOK)
        t |= (idx >= s[:, None]) & (idx < (s + L)[:, None])
    t = torch.as_tensor(t, device=worn.device) & worn
    return t


def _step(enc, teacher, pred, x, worn, tgt):
    hide = ~worn | tgt                                   # context: worn and not a target
    ctx, _ = enc(x, _open(hide))
    with torch.no_grad():
        y = _target(teacher, x, worn)
    loss = F.smooth_l1_loss(pred(ctx, tgt, _open(~worn)), y, reduction="none").mean(-1)
    keep = tgt & ~hide.all(1, keepdim=True)              # scored: a target with some context
    loss = torch.where(keep, loss, torch.zeros_like(loss))
    return loss.sum() / keep.sum().clamp(min=1), loss, keep


def pretrain(x, worn, p, seed):
    torch.manual_seed(seed)
    enc = Encoder(p["dim"], p["layers"], p["heads"]).to(DEVICE)
    pred = Predictor(p["dim"], p["pred_layers"], p["heads"]).to(DEVICE)
    teacher = copy.deepcopy(enc).requires_grad_(False)
    opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters()], lr=p["lr"], weight_decay=p["weight_decay"])
    steps, rng = int(p["steps"]), np.random.default_rng(seed)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, p["lr"], total_steps=max(steps, 1), pct_start=0.1)
    xt, wt = torch.as_tensor(x), torch.as_tensor(worn)
    for i in range(steps):
        b = rng.choice(len(xt), min(int(p["batch"]), len(xt)), replace=False)
        xb, wb = xt[b].to(DEVICE), wt[b].to(DEVICE)
        loss, _, _ = _step(enc, teacher, pred, xb, wb, masks(len(b), wb, p, rng))
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_([*enc.parameters(), *pred.parameters()], 1.0)
        opt.step(); sched.step()
        m = 1 - (1 - p["ema"]) * (np.cos(np.pi * i / steps) + 1) / 2      # 0.996 -> 1
        with torch.no_grad():
            for a, b_ in zip(teacher.parameters(), enc.parameters()):
                a.mul_(m).add_(b_.detach(), alpha=1 - m)
    return enc.eval(), teacher.eval(), pred.eval()


def day_scores(net, x, worn, p, batch=2048):
    """(N, 48, 12) days -> surprise (N,) and summary (N, dim), both medians. Fixed maskings."""
    enc, teacher, pred = net
    S, E = [], []
    nan = torch.tensor(float("nan"), device=DEVICE)
    with torch.no_grad():
        for k in range(0, len(x), batch):
            xb, wb = torch.as_tensor(x[k:k + batch]).to(DEVICE), torch.as_tensor(worn[k:k + batch]).to(DEVICE)
            rng, miss = np.random.default_rng(0), []
            for _ in range(int(p["score_masks"])):              # median miss over hidden tokens, per masking
                _, loss, keep = _step(enc, teacher, pred, xb, wb, masks(len(xb), wb, p, rng))
                miss.append(torch.where(keep, loss, nan).nanmedian(1).values)
            S.append(torch.stack(miss, 1).nanmedian(1).values.cpu().numpy())   # then median over maskings
            y = torch.where(wb[..., None], _target(teacher, xb, wb), nan)
            E.append(y.nanmedian(1).values.cpu().numpy())        # per dimension, median over worn tokens
    return np.concatenate(S), np.concatenate(E)


def features(fitted, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # an unworn day/token: NaN median, handled
        return _features(fitted, X)


def _features(fitted, X):
    """Per row: [today valid, has an earlier day, today's score(s), today minus own normal]."""
    p, mode = fitted["p"], fitted["mode"]
    v = days_of(pd.DataFrame(X))
    n, T, _ = v.shape
    x, worn = tokens(v, fitted["mu"], fitted["sd"])
    valid = worn.sum(-1) >= p["min_tokens"]                                       # (n, T)
    if mode in ("jepa", "untrained"):
        s, e = day_scores(fitted["net"], x.reshape(n * T, TOK, -1), worn.reshape(n * T, TOK), p)
        s, e = s.reshape(n, T), e.reshape(n, T, -1)
    elif mode == "raw48":
        e = np.nanmedian(v.reshape(n, T, TOK, PER), -1)                                # half-hour medians
        s = np.zeros((n, T))
    else:                                                                            # level
        s = np.nanmedian(v, -1)                                                      # the day's median HR
        e = None
    ok = valid[:, :-1]                                                               # earlier valid days
    has = ok.any(1) & valid[:, -1]

    def own(a):                                     # own normal: median over the earlier valid days
        return np.nanmedian(np.where(ok if a.ndim == 2 else ok[..., None], a[:, :-1], np.nan), 1)

    out = [valid[:, -1], has]
    if mode != "raw48":
        st = np.where(valid[:, -1], np.nan_to_num(s[:, -1]), 0)
        out += [st, np.where(has, np.nan_to_num(s[:, -1] - own(s)), 0)]
    if e is not None:                               # distance: median |today - own normal| over tokens / dims
        out.append(np.where(has, np.nan_to_num(np.nanmedian(np.abs(e[:, -1] - own(e)), 1)), 0))
    return np.column_stack(out).astype(float)


def fit(X, y, seed: int = 42, mode: str | None = None, **params):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = {**DEFAULTS, **{k: v for k, v in params.items() if k in DEFAULTS}}
    mode = mode or MODE
    y = np.asarray(y).astype(int)
    if y.sum() == 0:
        raise ValueError("no exacerbation day among the training days")
    v = days_of(X)
    today = v[:, -1]
    mu = float(np.nanmedian(today))
    sd = 1.4826 * float(np.nanmedian(np.abs(today - mu))) or 1.0           # robust: median and MAD
    fitted = {"p": p, "mode": mode, "mu": mu, "sd": sd, "cols": list(X.columns)}
    if mode in ("jepa", "untrained"):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        x, worn = tokens(today, mu, sd)
        keep = worn.sum(-1) >= p["min_tokens"]                      # training days, no labels
        fitted["net"] = pretrain(x[keep], worn[keep], {**p, "steps": 0 if mode == "untrained" else p["steps"]}, seed)
    head = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    fitted["head"] = head.fit(features(fitted, X), y)
    return fitted


def predict_proba(fitted, X):
    X = pd.DataFrame(X).reindex(columns=fitted["cols"])
    return fitted["head"].predict_proba(features(fitted, X))[:, 1]


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    n, T = 2000, 4
    tod = np.sin(np.arange(SLOT) / SLOT * 2 * np.pi)
    level = rng.normal(75, 8, (n, 1, 1))                                 # each row its own normal
    shape_ = rng.normal(8, 2, (n, 1, 1)) * tod
    v = level + shape_ + rng.normal(0, 2, (n, T, SLOT))
    y = (rng.random(n) < 0.2).astype(int)
    v[:, -1] += y[:, None] * 6 * np.cos(np.arange(SLOT) / SLOT * 6 * np.pi)   # positive = today's SHAPE changes
    v[rng.random((n, T, SLOT)) < 0.3] = np.nan
    X = pd.DataFrame({f"raw_hr_p{s:03d}_d{k}": v[:, T - 1 - k, s] for k in range(T) for s in range(SLOT)})
    tr, te = slice(0, 1500), slice(1500, None)
    m = fit(X.iloc[tr], y[tr], seed=0, steps=600)
    auc = roc_auc_score(y[te], predict_proba(m, X.iloc[te]))
    lv = roc_auc_score(y[te], predict_proba(fit(X.iloc[tr], y[tr], mode="level"), X.iloc[te]))
    assert auc > 0.75 and auc > lv + 0.1, (auc, lv)                   # finds a shape change the level misses
    x, worn = tokens(v[:8, -1], m["mu"], m["sd"])
    xt, wt = torch.as_tensor(x).to(DEVICE), torch.as_tensor(worn).to(DEVICE)
    tgt = masks(8, wt, m["p"], np.random.default_rng(1))
    x2 = xt.clone(); x2[tgt] += 50.0                                     # change only the hidden tokens
    with torch.no_grad():
        a, _ = m["net"][0](xt, _open(~wt | tgt)); b, _ = m["net"][0](x2, _open(~wt | tgt))
    assert torch.allclose(a[~tgt & wt], b[~tgt & wt], atol=1e-4), "the context encoder saw a target"
    e = day_scores(m["net"], *tokens(v[:500, -1], m["mu"], m["sd"]), m["p"])[1]
    assert e.std(0).mean() > 0.05, "summaries collapsed"
    one = X[[c for c in X.columns if c.endswith("_d0")]].iloc[:5]
    assert np.isfinite(predict_proba(m, one)).all()                       # 1-day window runs
    print(f"jepa_day ok on {DEVICE}: shape change found (AUROC {auc:.2f} vs level {lv:.2f}); "
          f"targets hidden from context; no collapse; 1-day window runs")
