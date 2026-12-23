"""STraTS, Raindrop, GRU-D and Neural CDE on the native inputs (`wearable/native.py`).

Not in the `models/` pool: those take a day-feature table; these read the raw-sequence store.
The training loop is the existing sequence models' (`models/_seq.py`): batches half
exacerbation days, Adam 1e-3, BCE on the logit, gradients clipped at 1, a fixed 600 steps,
hidden size 64. No early stopping: there is no validation set in the 80:20 design.

What each network is, and where it departs from its paper (decisions of 22 Dec):
  strats     STraTS (Tipirneni & Reddy 2022): triplet embedding = CVE(time) + CVE(value) +
             variable embedding, Transformer, fusion attention. Applied to each DAY (time = time
             of day), then a 1-layer Transformer over the 7 day vectors. No reading is dropped.
  raindrop   Raindrop-style (Zhang et al. 2022), re-implemented (the official code needs a fixed
             max_len of 60-600 and torch_geometric): per-sensor observation embeddings, messages
             from observed to all sensors over a learned sensor graph at each timestamp, a
             Transformer over time, per day, then over the 7 days. The mask comes from M.
  grud       GRU-D (Che et al. 2018), as in the paper: input decay towards the training mean
             (0 after z-scoring), hidden-state decay from Delta, the mask fed to the gates; over
             all 10,080 minutes of the window.
  ncde       Neural CDE (Kidger et al. 2020, torchcde 0.2.5): time + values + cumulative counts,
             Hermite cubic with backward differences, Euler, one step per observation row.
  ssm        Gap-aware state space model: S5 (Smith, Warrington & Linderman 2023; s5-pytorch 0.2.1
             for its HiPPO init and parallel scan). One step per minute with any reading (the 8
             values + 8 masks), discretised (ZOH) with the real minutes since the previous step,
             so the state decays across a gap by exactly the time that passed (the paper's own
             irregular-sampling use). A last step carries the state to the window's end; that
             state is the window summary.
Every network ends: [window summary, static block] -> MLP -> one logit.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from wearable import native

DAY, DAYS, V = native.DAY, 7, native.V
DEFAULTS = {"hidden": 64, "steps": 600, "batch": 32, "lr": 1e-3, "clip": 1.0, "dropout": 0.1}


# ---------------------------------------------------------------- data ----------------
def static_matrix(win, cols, stats):
    """Static block: z-scored with the training patients' mean/sd; blank -> 0 + a missing flag."""
    x = win[cols].to_numpy(float)
    mu = np.array([stats[c]["mean"] or 0.0 for c in cols])
    sd = np.array([stats[c]["std"] or 1.0 for c in cols])
    miss = np.isnan(x)
    z = np.where(miss, 0.0, (x - mu) / np.where(sd > 0, sd, 1.0))
    return np.hstack([z, miss]).astype(np.float32)


class Windows(torch.utils.data.Dataset):
    """One item = one window, in the format the network reads (numpy; padded in `collate`)."""

    def __init__(self, kind, store, pids, anchors, y, static, stats, days=DAYS):
        self.kind, self.store, self.pids, self.anchors = kind, store, list(pids), list(anchors)
        self.y, self.static, self.stats, self.days = np.asarray(y, np.float32), static, stats, days
        self.empty = {"t": np.array([], np.int64), "var": np.array([], np.int8), "value": np.array([], np.float32)}

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, i):
        p = self.store.get(self.pids[i], self.empty)
        f = {"strats": native.strats, "raindrop": native.raindrop, "grud": native.grud, "ncde": native.ncde,
             "ssm": native.grud}[self.kind]
        return f(p, self.anchors[i], self.days, self.stats), self.static[i], self.y[i]


def _by_day(items, days):
    """Split each window's rows by day -> list (B*days) of row-index arrays."""
    out = []
    for it in items:
        d = it["day"]
        for k in range(days):
            out.append(np.flatnonzero(d == k))
    return out


def collate(kind, days=DAYS):
    def f(batch):
        items, st, y = zip(*batch)
        st, y = torch.as_tensor(np.stack(st)), torch.as_tensor(np.array(y))
        if kind == "strats":
            groups = _by_day(items, days)
            n = max(1, max(len(g) for g in groups))
            B = len(items) * days
            tod, var, val = torch.zeros(B, n), torch.zeros(B, n, dtype=torch.long), torch.zeros(B, n)
            pad = torch.ones(B, n, dtype=torch.bool)
            for b, g in enumerate(groups):
                it = items[b // days]
                k = len(g)
                tod[b, :k] = torch.as_tensor((it["minute"][g] % DAY) / DAY)
                var[b, :k] = torch.as_tensor(it["varis"][g])
                val[b, :k] = torch.as_tensor(it["values"][g])
                pad[b, :k] = False
            return {"tod": tod, "var": var, "val": val, "pad": pad}, st, y
        if kind == "raindrop":
            groups = _by_day(items, days)
            n = max(1, max(len(g) for g in groups))
            B = len(items) * days
            X, M, tod = torch.zeros(B, n, V), torch.zeros(B, n, V), torch.zeros(B, n)
            pad = torch.ones(B, n, dtype=torch.bool)
            for b, g in enumerate(groups):
                it = items[b // days]
                k = len(g)
                X[b, :k] = torch.as_tensor(np.nan_to_num(it["X"][g], nan=0.0))
                M[b, :k] = torch.as_tensor(it["M"][g].astype(np.float32))
                tod[b, :k] = torch.as_tensor(((it["time_h"][g] * 60) % DAY) / DAY)
                pad[b, :k] = False
            return {"X": X, "M": M, "tod": tod, "pad": pad}, st, y
        if kind == "grud":
            X = torch.as_tensor(np.stack([np.nan_to_num(it["X"], nan=0.0) for it in items]))
            M = torch.as_tensor(np.stack([it["M"] for it in items]).astype(np.float32))
            Dl = torch.as_tensor(np.stack([it["Delta"] for it in items]) / 60.0)        # hours
            return {"X": X, "M": M, "D": Dl.float()}, st, y
        if kind == "ncde":
            L = days * DAY
            xs = []
            for it in items:
                x = it["x"].copy()
                x[:, 1 + V:] /= L                       # counts -> share of the window's minutes
                # torchcde's own NaN fill: straight lines between readings, flat at the ends,
                # by row index. Done here, vectorised: inside torchcde it took ~220 s a batch.
                # Same coefficients to 2e-6 (checked). A variable with no reading in the
                # window -> 0, its training mean after z-scoring.
                i = np.arange(len(x))
                for c in range(1, 1 + V):
                    ok = ~np.isnan(x[:, c])
                    x[:, c] = np.interp(i, i[ok], x[ok, c]) if ok.any() else 0.0
                xs.append(x if len(x) else np.zeros((1, 1 + 2 * V), np.float32))
            n = max(len(x) for x in xs)
            out = np.stack([np.vstack([x, np.repeat(x[-1:], n - len(x), 0)]) for x in xs])  # fill forward
            return {"x": torch.as_tensor(out)}, st, y
        if kind == "ssm":
            L = days * DAY
            seqs = []
            for it in items:
                M = it["M"].astype(bool)
                obs = np.flatnonzero(M.any(1))                  # minutes with any reading
                u = np.hstack([np.nan_to_num(it["X"][obs], nan=0.0), M[obs]]).astype(np.float32)
                end = np.r_[obs + 1, L]                         # a minute ends at t+1; last step = window end
                seqs.append((np.vstack([u, np.zeros((1, 2 * V), np.float32)]), np.diff(np.r_[0, end])))
            n = max(len(d) for _, d in seqs)
            U, DT = torch.zeros(len(seqs), n, 2 * V), torch.zeros(len(seqs), n)   # padding: step 0 = identity
            for b, (u, d) in enumerate(seqs):
                U[b, :len(d)], DT[b, :len(d)] = torch.as_tensor(u), torch.as_tensor(d, dtype=torch.float32)
            last = torch.as_tensor([len(d) - 1 for _, d in seqs])
            return {"u": U, "dt": DT, "last": last}, st, y
        raise KeyError(kind)
    return f


# ---------------------------------------------------------------- shared parts ---------
class Head(nn.Module):
    def __init__(self, d, n_static, dropout):
        super().__init__()
        self.static = nn.Sequential(nn.Linear(n_static, d), nn.GELU())
        self.out = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, h, st):
        return self.out(torch.cat([h, self.static(st)], -1)).squeeze(-1)


def encoder(d, layers, dropout, heads=4):
    layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


def masked_pool(h, pad, score):
    """Attention pooling over unpadded positions (STraTS's fusion attention)."""
    a = score(h).squeeze(-1).masked_fill(pad, -1e9)
    return (torch.softmax(a, -1).unsqueeze(-1) * h).sum(1)


class OverDays(nn.Module):
    """7 day vectors (an empty day gets a learned vector) -> 1-layer Transformer -> pooled."""

    def __init__(self, d, dropout, days=DAYS):
        super().__init__()
        self.days, self.pos, self.empty = days, nn.Parameter(torch.zeros(days, d)), nn.Parameter(torch.zeros(d))
        self.enc, self.score = encoder(d, 1, dropout), nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(self, dayvec, empty):
        h = torch.where(empty.unsqueeze(-1), self.empty.expand_as(dayvec), dayvec)
        h = h.view(-1, self.days, h.shape[-1]) + self.pos
        e = empty.view(-1, self.days)
        h = self.enc(h)
        return masked_pool(h, e & ~e.all(1, keepdim=True), self.score)


def _safe_pad(pad):
    """A day with no reading: unmask one position so attention is defined; the day vector is
    replaced by OverDays' learned empty vector afterwards."""
    empty = pad.all(1)
    pad = pad.clone()
    pad[empty, 0] = False
    return pad, empty


# ---------------------------------------------------------------- the four networks ----
class CVE(nn.Module):
    def __init__(self, d):
        super().__init__()
        k = int(math.sqrt(d))
        self.net = nn.Sequential(nn.Linear(1, k), nn.Tanh(), nn.Linear(k, d, bias=False))

    def forward(self, x):
        return self.net(x.unsqueeze(-1))


class STraTS(nn.Module):
    def __init__(self, n_static, d=64, dropout=0.1, days=DAYS):
        super().__init__()
        self.t, self.v, self.var = CVE(d), CVE(d), nn.Embedding(V, d)
        self.enc, self.score = encoder(d, 2, dropout), nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.days, self.head = OverDays(d, dropout, days), Head(d, n_static, dropout)

    def forward(self, b, st):
        pad, empty = _safe_pad(b["pad"])
        h = self.enc(self.t(b["tod"]) + self.v(b["val"]) + self.var(b["var"]), src_key_padding_mask=pad)
        return self.head(self.days(masked_pool(h, pad, self.score), empty), st)


class Raindrop(nn.Module):
    def __init__(self, n_static, d=64, dropout=0.1, days=DAYS, d_ob=8, n_pe=16):
        super().__init__()
        self.w, self.b = nn.Parameter(torch.randn(V, d_ob) * .1), nn.Parameter(torch.zeros(V, d_ob))
        self.obs = nn.Parameter(torch.zeros(V, d_ob))
        self.q, self.k, self.val = nn.Linear(d_ob, d_ob), nn.Linear(d_ob, d_ob), nn.Linear(d_ob, d_ob)
        self.graph = nn.Parameter(torch.zeros(V, V))        # learned sensor graph, starts fully connected
        self.freq = nn.Parameter(2 * math.pi * torch.arange(1, n_pe // 2 + 1).float(), requires_grad=False)
        self.inp = nn.Linear(V * d_ob + n_pe, d)
        self.enc, self.score = encoder(d, 2, dropout), nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1))
        self.days, self.head = OverDays(d, dropout, days), Head(d, n_static, dropout)

    def forward(self, b, st):
        X, M = b["X"], b["M"]
        e = M.unsqueeze(-1) * (X.unsqueeze(-1) * self.w + self.b + self.obs)        # [N,R,V,d_ob]
        s = torch.einsum("nrid,nrjd->nrij", self.q(e), self.k(e)) / math.sqrt(e.shape[-1]) + self.graph
        s = s.masked_fill(M.unsqueeze(-2) == 0, -1e9)                                # only observed send
        a = torch.softmax(s, -1) * (M.sum(-1, keepdim=True).unsqueeze(-1) > 0)
        e = e + torch.einsum("nrij,nrjd->nrid", a, self.val(e))                     # observed -> every sensor
        ph = b["tod"].unsqueeze(-1) * self.freq
        h = self.inp(torch.cat([e.flatten(-2), torch.sin(ph), torch.cos(ph)], -1))
        pad, empty = _safe_pad(b["pad"])
        h = self.enc(h, src_key_padding_mask=pad)
        return self.head(self.days(masked_pool(h, pad, self.score), empty), st)


def _grud_loop(pre: torch.Tensor, gh: torch.Tensor, Uzr: torch.Tensor, Uh: torch.Tensor) -> torch.Tensor:
    """pre [T,B,3H] = input + mask projections; gh [T,B,H] hidden decay. Returns the last h.
    unbind, not pre[t]: indexing inside the loop makes every backward step write a full-size
    gradient (77 s per batch at T = 10,080 instead of 3 s)."""
    H = Uh.shape[0]
    h = torch.zeros(pre.shape[1], H, device=pre.device, dtype=pre.dtype)
    for p, g in zip(pre.unbind(0), gh.unbind(0)):
        h = g * h
        zr = torch.sigmoid(p[:, :2 * H] + h @ Uzr)
        z, r = zr[:, :H], zr[:, H:]
        c = torch.tanh(p[:, 2 * H:] + (r * h) @ Uh)
        h = (1 - z) * h + z * c
    return h


class GRUD(nn.Module):
    def __init__(self, n_static, d=64, dropout=0.1):
        super().__init__()
        self.wx, self.bx = nn.Parameter(torch.zeros(V)), nn.Parameter(torch.zeros(V))      # diagonal input decay
        self.dh = nn.Linear(V, d)                                                            # hidden decay
        self.W = nn.Linear(2 * V, 3 * d)                                                     # [x_hat, m] -> z, r, c
        self.Uzr, self.Uh = nn.Parameter(torch.randn(d, 2 * d) / math.sqrt(d)), nn.Parameter(torch.randn(d, d) / math.sqrt(d))
        self.head = Head(d, n_static, dropout)

    def forward(self, b, st):
        X, M, Dl = b["X"], b["M"], b["D"]                                                    # [B,T,V]
        T = X.shape[1]
        idx = torch.where(M > 0, torch.arange(T, device=X.device).view(1, T, 1).expand_as(M), torch.zeros_like(M, dtype=torch.long) - 1)
        last = torch.cummax(idx, 1).values                                                   # last observed index (<= t)
        x_last = torch.where(last >= 0, X.gather(1, last.clamp(min=0)), torch.zeros_like(X))
        gx = torch.exp(-F.relu(Dl * self.wx + self.bx))
        x_hat = M * X + (1 - M) * gx * x_last                    # decays toward the training mean, 0 after z-scoring
        pre = self.W(torch.cat([x_hat, M], -1)).transpose(0, 1).contiguous()
        gh = torch.exp(-F.relu(self.dh(Dl))).transpose(0, 1).contiguous()
        return self.head(_grud_loop(pre, gh, self.Uzr, self.Uh), st)


class NCDE(nn.Module):
    def __init__(self, n_static, d=64, dropout=0.1, width=128):
        super().__init__()
        import torchcde
        self.cde, self.c = torchcde, 1 + 2 * V
        self.z0 = nn.Linear(self.c, d)
        self.f = nn.Sequential(nn.Linear(d, width), nn.ReLU(), nn.Linear(width, d * self.c), nn.Tanh())
        self.d, self.head = d, Head(d, n_static, dropout)

    def forward(self, b, st):
        """The Hermite path with backward differences (torchcde's), gaps filled in `collate`; the
        solve is Euler with one step per row. That reads the path's derivative only at each row,
        so the steps are unrolled here with unbind: identical to torchcde.cdeint(method="euler",
        step_size=1) to 1.5e-5 (checked), without its per-step indexing, whose backward is
        quadratic in length."""
        x = b["x"]
        # The Hermite path's derivative at each row (torchcde's `b` coefficient block) is, for unit
        # row spacing, the backward difference; the first interval uses x1 - x0. Written out here
        # because torchcde's own call validates t with a Python loop that synchronises the GPU at
        # every row (~5 ms each when the GPU is shared). Equal to torchcde's block exactly (checked).
        d = x[:, 1:] - x[:, :-1]
        slope = torch.cat([d[:, :1], d[:, :-1]], 1)                                # [B, L-1, C]
        z = self.z0(x[:, 0])                                                       # the path at t = 0
        for dX in slope.unsqueeze(-1).unbind(1):                                   # [B, C, 1] each
            z = z + torch.bmm(self.f(z).view(z.shape[0], self.d, self.c), dX).squeeze(-1)
        return self.head(z, st)


class _S5Layer(nn.Module):
    """LayerNorm -> S5 with a per-step dt -> GELU + residual (s5-pytorch's S5Block without its
    feed-forward). s5-pytorch's own per-step path builds a P x H input matrix for every step
    (~10 GB a batch here); (exp(L dt) - 1) / L * (B u) is the same ZOH product, elementwise."""

    def __init__(self, d, blocks=4):
        super().__init__()
        from s5 import S5
        self.ssm, self.norm = S5(d, d, block_count=blocks).seq, nn.LayerNorm(d)

    def forward(self, x, dt):
        return x + F.gelu(s5_scan(self.ssm, self.norm(x), dt))


def s5_scan(s, u, dt):
    """u [B, L, H], dt [B, L] -> y [B, L, H] for an s5-pytorch S5SSM, one ZOH step of dt per row."""
    from s5.jax_compat import associative_scan
    from s5.s5_model import binary_operator
    B, C = s.get_BC_tilde()
    lam = torch.complex(s.Lambda.real.clamp(max=-1e-4), s.Lambda.imag)       # stable (the S5 repo's clip_eigs)
    lam_bar = torch.exp(lam * (dt.unsqueeze(-1) * torch.exp(s.log_step)))  # [B, L, P]; dt = 0 -> 1
    Bu = (lam_bar - 1) / lam * (u.to(B.dtype) @ B.T)                         # dt = 0 -> 0
    _, h = associative_scan(binary_operator, (lam_bar, Bu), axis=1)
    return (h @ C.T).real + s.D * u


class SSM(nn.Module):
    def __init__(self, n_static, d=64, dropout=0.1, layers=2):
        super().__init__()
        self.inp = nn.Linear(2 * V, d)
        self.layers, self.norm = nn.ModuleList(_S5Layer(d) for _ in range(layers)), nn.LayerNorm(d)
        self.head = Head(d, n_static, dropout)

    def forward(self, b, st):
        x = self.inp(b["u"])
        for layer in self.layers:
            x = layer(x, b["dt"])
        h = self.norm(x)[torch.arange(x.shape[0], device=x.device), b["last"]]   # state at the window end
        return self.head(h, st)


NETS = {"strats": STraTS, "raindrop": Raindrop, "grud": GRUD, "ncde": NCDE, "ssm": SSM}


# ---------------------------------------------------------------- train / predict ------
def fit(kind, train_ds, n_static, seed=0, device="cuda", workers=4, log=print, **kw):
    p = {**DEFAULTS, **kw}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = NETS[kind](n_static, p["hidden"], p["dropout"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=p["lr"])
    y = train_ds.y
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos = p["batch"] // 2
    batches = [np.concatenate([rng.choice(pos, n_pos, replace=len(pos) < n_pos),
                               rng.choice(neg, p["batch"] - n_pos, replace=False)]) for _ in range(p["steps"])]
    dl = torch.utils.data.DataLoader(train_ds, batch_sampler=batches, num_workers=workers,
                                     collate_fn=collate(kind, train_ds.days), persistent_workers=False)
    amp = kind in ("strats", "raindrop")
    net.train()
    for step, (b, st, yy) in enumerate(dl):
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logit = net(b, st.to(device))
        loss = F.binary_cross_entropy_with_logits(logit.float(), yy.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), p["clip"])
        opt.step()
        if step % 50 == 0 or step == p["steps"] - 1:
            log(f"  step {step:4d}  loss {loss.item():.4f}")
    return net


@torch.no_grad()
def predict(kind, net, ds, device="cuda", workers=4, batch=32):
    net.eval()
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                                     collate_fn=collate(kind, ds.days))
    out = []
    amp = kind in ("strats", "raindrop")
    for b, st, _ in dl:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out.append(torch.sigmoid(net(b, st.to(device)).float()).cpu().numpy())
    return np.concatenate(out)
