"""Gap filling, round 2: every method starts from the reference and learns how far to move.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/gapfill.py classic|nn|tsfm|summary

Chunks as in round 1 (`Gap Filling Plan.html`, template scripts/gap_plan_page.html): walked on
waits over 20 min (HRV) / 2 min (heart rate); a chunk of 24+ readings is usable. One separate
run per gap size k = 1…12: in every usable chunk, 20 % of its readings are hidden as runs of
exactly k, at random places (seeded by patient, signal and k), never touching the chunk's ends
or each other. At most 40 usable chunks per patient, picked at random once (the same for
every k and every method), so the time-series foundation models fit on a CPU. A chunk too short to hold one run of k at 20 % is not scored at that k. The
method gets the patient's whole trajectory without them. Error per chunk, then per patient,
then over patients, with a patient bootstrap. Three ways, each the same at every level:
mean (mean miss per chunk → mean over chunks → mean over patients), median (median at each
level) and RMSE (√ mean squared miss per chunk → √ mean of chunk RMSE² → √ mean of patient RMSE²). cnn, vae and gast are trained afresh for each k,
on runs of exactly k at the same 20 %. Round 1 (evenly spaced, one model for all k) stays in
summary_v1.csv.

Every method runs in two modes:
  both — may read both sides of the gap; its reference is the straight line between them.
  past — may read only readings before the gap; its reference is the last reading (locf).
What changed from round 1, for every method:
  * a reference to improve on: fill = ref + w·(method − ref). w comes from a grid
    0, 0.1 … 1.2 and is chosen on the other 4 folds' patients (cross-fitted), so it is
    0 when the method only hurts. w = 1 with the default variant is the method on its own
    ("plain" in the summary).
  * a time-of-day baseline: the patient's usual hour-of-day level (log scale, ±2 h smoothed,
    from their own kept readings). Variant "day" fills the signal with it divided out and
    multiplies it back; the variant is chosen on the other folds too.
  * smoothers keep their memory across the whole trajectory: the 180-min restart is switched
    off for this test (each smoother's own gap_threshold_min setting), so a watch-off no longer
    wipes the level. Eight of the ten let their uncertainty grow with the real minutes elapsed,
    so after a long gap the next readings take over; with the "day" variant the remembered level
    is relative to the patient's usual level for that hour, so it comes back at that hour's level.
    krlst and ossa have no elapsed-time dynamics: they carry the old level as it was.
  * smoothers, both sides: run forward and on the time-mirrored series, and draw the line
    between their two levels at the gap's edges (each an average of many readings instead
    of one noisy one). Past only: the forward level at the last reading, as round 1.
  * local: a fit through the m readings each side (both: a line; past: their mean), m in
    1, 2, 3, 5 chosen on the other folds. m = 1 is exactly the straight line / locf.
  * cnn, vae, gast: predict the correction to the reference, with the reference, the
    time-of-day baseline and the clock hour as inputs. Past versions see nothing after the
    gap (causal convolutions, attention only backwards, no "minutes to next reading").
    Early stopping on 1 in 7 training patients held out.
  * round 3, from a literature review (stages gbm · pypots · tsfmcov · tabpfn · gp): gbm, a
    gradient-boosted correction to the reference; saits and brits (PyPOTS) trained on our own
    hidden runs; chronos_cov and timesfm_cov, the frozen forecasters given covariates; tabpfn, value
    regressed on time per chunk (TabPFN V2, local, both sides only); gp, a per-patient Gaussian
    process (celerite2: slow OU + Matérn-3/2 + daily rhythm + noise). "_cov" rows also read a second
    signal at the hidden times: heart rate inside the hidden HRV reading's 10 minutes, or walking and
    asleep in a hidden heart-rate minute. A missing covariate stays missing.
  * time-series foundation models from the pipeline, frozen (nothing fitted): chronos
    (Chronos-2), timesfm (TimesFM 2.5), timestral (Timestral-209M) forecast the gap from the
    512 grid slots before it (past); both sides adds a forecast from the 512 slots after it,
    run backwards in time, and blends the two across the gap. moment (MOMENT-1-base)
    reconstructs masked slots of a 512-slot window: both sides, windows centred on the
    hidden runs; past, a window ending at the run. Mantis has no reconstruction head.
The time-of-day baseline and the smoothers' own per-patient settings come from the patient's
whole kept record in both modes; "past" means the fill reads only earlier readings.
Patients: the 159 internal ones; the 39 external patients are never read.
"""
from __future__ import annotations

import dataclasses
import math
import os
import zlib
from functools import lru_cache
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable import registry  # noqa: E402
from wearable.config import PROCESSED_DIR, REPORTS_DIR, SEEDS  # noqa: E402
from wearable.splits import nested_split  # noqa: E402

SIG = {"hrv": ("{}_processed.csv", "hrvValue", 10, 20),      # file, column, clock (min), cut (min)
       "hr": ("{}__hr_processed.csv", "hr", 1, 2)}
KS, MIN_LEN, SHARE, MAX_CHUNKS = range(1, 13), 24, 0.2, 40
SMOOTHERS = ["anrewma", "ctimm", "gammadglm", "gpssm", "hrkf", "kim", "krlst", "logmhw", "ossa", "rspf"]
MODES = ("both", "past")
W_GRID = np.round(np.arange(0, 1.21, .1), 2)
LOCAL_M = (1, 2, 3, 5)
OUT = REPORTS_DIR / "gapfill"
PARTS = OUT / "parts_v3"                               # v3: whole-trajectory smoothers, mean · median · RMSE


def dev() -> str:
    """The GPU when torch can reach it (nvidia-smi may still fail on a driver/library mismatch)."""
    import torch
    return "cuda" if torch.cuda.is_available() and os.environ.get("GAPFILL_DEVICE", "cuda") != "cpu" else "cpu"


def roles():
    lab = pd.read_csv(PROCESSED_DIR / "labels_pass1.csv")
    return lab, nested_split(lab, SEEDS[0]).query("split != 'external'")


def load(pid: str, sig: str):
    """-> clock times, minutes since the first reading, values; None without a file."""
    pat, col, _, _ = SIG[sig]
    f = PROCESSED_DIR / pat.format(pid)
    if not f.exists():
        return None
    d = pd.read_csv(f, usecols=["createdTime", col]).dropna()
    d = d[d[col] > 0].assign(createdTime=lambda x: pd.to_datetime(x.createdTime))
    d = d.sort_values("createdTime").drop_duplicates("createdTime", keep="last")
    ct = d["createdTime"].to_numpy()
    return ct, (ct - ct[0]).astype("timedelta64[s]").astype(float) / 60, d[col].to_numpy(float)


def place(n: int, K: int, rng) -> np.ndarray:
    """Starts of runs of K among n readings: SHARE of them hidden, at random places, at least one
    real reading before, after and between runs. Empty when not even one run fits the share."""
    J = int(round(SHARE * n / K))
    while J and J * (K + 1) + 1 > n:
        J -= 1
    if not J:
        return np.array([], int)
    extra = n - J * K - (J + 1)                          # readings left after the runs and one-reading gaps
    b = np.sort(rng.choice(extra + J, J, replace=False))
    return 1 + b + np.arange(J) * K


def plan(t: np.ndarray, cut: float, K: int, seed: str):
    """Start of every hidden run and its chunk number, for one patient, signal and k."""
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    edges = np.r_[0, np.flatnonzero(np.diff(t) > cut) + 1, len(t)]
    use = [c for c, (a, b) in enumerate(zip(edges[:-1], edges[1:])) if b - a >= MIN_LEN]
    if len(use) > MAX_CHUNKS:                            # the same chunks for every k: seeded without k
        use = set(np.random.default_rng(zlib.crc32(seed.rsplit("|", 1)[0].encode())).choice(use, MAX_CHUNKS, replace=False))
    S, C = [], []
    for c, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if c in use:
            st = a + place(b - a, K, rng)
            S += list(st)
            C += [c] * len(st)
    return np.array(S, int), np.array(C, int)


def hours(ct) -> np.ndarray:
    return (ct - ct.astype("datetime64[D]")).astype("timedelta64[s]").astype(float) / 3600


def prof_table(h, ly) -> np.ndarray:
    """24 hourly log offsets from the patient's own readings: shrunk where an hour is thin, ±2 h smoothed."""
    b = h.astype(int) % 24
    n = np.bincount(b, minlength=24)
    m = np.bincount(b, ly - np.median(ly), 24) / np.maximum(n, 1) * n / (n + 20)
    return sum(np.roll(m, s) for s in (-2, -1, 0, 1, 2)) / 5


def prof_at(m, h) -> np.ndarray:
    x = h - .5
    i = np.floor(x).astype(int) % 24
    fr = x - np.floor(x)
    return m[i] * (1 - fr) + m[(i + 1) % 24] * fr


STATS = ("E", "Emed", "Ermse")                           # mean · median · RMSE, each the same at every level


def errs(f, ref, y, chi):
    """Patient error at every blend weight, three ways, misses |ref + w(f − ref) − y|:
    E     mean per chunk, then mean over chunks
    Emed  median per chunk, then median over chunks
    Ermse √(mean squared) per chunk, then √(mean of chunk RMSE²) over chunks
    -> a list of (E, Emed, Ermse), one per w, the fallback count and the chunk count."""
    bad = ~np.isfinite(f)
    f = np.where(bad, ref, f)
    _, inv = np.unique(chi, return_inverse=True)
    cnt = np.bincount(inv)
    order = np.argsort(inv, kind="stable")
    cuts = np.cumsum(cnt)[:-1]
    out = []
    for w in W_GRID:
        e = np.abs(ref + w * (f - ref) - y)
        med = [np.median(c) for c in np.split(e[order], cuts)]
        out.append(((np.bincount(inv, e, len(cnt)) / cnt).mean(), float(np.median(med)),
                    float(np.sqrt((np.bincount(inv, e * e, len(cnt)) / cnt).mean()))))
    return out, int(bad.sum()), len(cnt)


def local(t, y, keep, S, K, m, mode):
    """Fit through m kept readings each side: a line (both) or the mean of the m before (past)."""
    kt, ky = t[keep], y[keep]
    pl = (np.cumsum(keep) - 1)[S - 1]
    L = np.clip(pl[:, None] - np.arange(m)[None], 0, len(kt) - 1)
    if mode == "past":
        return np.repeat(ky[L].mean(1), K)
    R = np.clip(pl[:, None] + 1 + np.arange(m)[None], 0, len(kt) - 1)
    X, Y = np.c_[kt[L], kt[R]], np.c_[ky[L], ky[R]]
    xm, ym = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    b = ((X - xm) * (Y - ym)).sum(1, keepdims=True) / np.maximum(((X - xm) ** 2).sum(1, keepdims=True), 1e-9)
    return (ym + b * (t[S[:, None] + np.arange(K)] - xm)).ravel()


# ---- gap-aware state space model: OU level on log values, Kalman forward, RTS back ----
from numba import njit  # noqa: E402


@njit(cache=False)
def _kf(x, dt, obs, mu, tau, s2, r):
    n = len(x)
    m, P, mp, Pp, a = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.zeros(n)
    mm, PP, ll = mu, s2, 0.0
    for i in range(n):
        if i > 0:
            ai = math.exp(-dt[i] / tau)
            mm, PP, a[i] = mu + ai * (mm - mu), ai * ai * PP + s2 * (1 - ai * ai), ai
        mp[i], Pp[i] = mm, PP
        if obs[i]:
            S = PP + r
            v = x[i] - mm
            ll -= 0.5 * (math.log(2 * math.pi * S) + v * v / S)
            mm, PP = mm + PP / S * v, PP * r / S
        m[i], P[i] = mm, PP
    return ll, m, P, mp, Pp, a


@njit(cache=False)
def _rts(m, P, mp, Pp, a):
    ms = m.copy()
    for i in range(len(m) - 2, -1, -1):
        ms[i] = m[i] + P[i] * a[i + 1] / Pp[i + 1] * (ms[i + 1] - mp[i + 1])
    return ms


def gassm(t, x, keep, idx, clock):
    """x: log values. 4 numbers (mu, tau, sigma, noise) by maximum likelihood on the kept
    readings. -> log level at the hidden readings: both sides (smoother), past only (prediction)."""
    from scipy.optimize import minimize
    dt = np.r_[0.0, np.diff(t)]
    v = x[keep]
    var = max(float(np.var(v)), 1e-6)

    def unpack(th):
        return th[0], math.exp(min(max(th[1], math.log(clock)), math.log(1e5))), math.exp(th[2]), math.exp(th[3])

    th = minimize(lambda th: -_kf(x, dt, keep, *unpack(th))[0],
                  [float(np.median(v)), math.log(30 * clock), math.log(.7 * var), math.log(.3 * var)],
                  method="Nelder-Mead", options={"maxiter": 600, "xatol": 1e-4, "fatol": 1e-3}).x
    _, m, P, mp, Pp, a = _kf(x, dt, keep, *unpack(th))
    return _rts(m, P, mp, Pp, a)[idx], mp[idx]


def smooth(method, ct, y) -> np.ndarray:
    spec = registry.get("smoothing", method)
    cfg = dataclasses.replace(spec.config(), gap_threshold_min=math.inf)   # memory across the whole trajectory
    wt = warp(ct)
    d = pd.DataFrame({"patient_id": "p", "createdTime": wt, "v": y})
    o = spec.entry()(d, patient_col="patient_id", timestamp_col="createdTime",
                     value_col="v", config=cfg, out_col="s")
    return o.set_index("createdTime")["s"].reindex(wt).to_numpy(float)


def warp(ct, cap_days: int = 7):
    """Clock times with every gap over `cap_days` shortened by whole days (time of day kept). A
    smoother's memory has faded long before a week, so this changes nothing it would remember,
    and it keeps the arithmetic finite (hrkf inflates its uncertainty per 10 minutes elapsed:
    over a 30-day watch-off that overflows)."""
    ct = np.asarray(ct, "datetime64[ns]")
    day = np.timedelta64(1, "D")
    gap = np.diff(ct)
    cut = np.maximum((gap - cap_days * day) // day, 0) * day          # whole days to drop from each gap
    return ct - np.r_[np.timedelta64(0, "ns"), np.cumsum(cut)]


def classic(job) -> str:
    pid, sig = job
    f = PARTS / f"classic_{sig}_{pid}.parquet"
    if f.exists() or (L := load(pid, sig)) is None:
        return f"{sig} {pid}: skip"
    ct, t, y = L
    _, _, clock, cut = SIG[sig]
    hr = hours(ct)
    rows = []
    for K in KS:
        S, C = plan(t, cut, K, f"{pid}|{sig}|{K}")
        if not len(S):
            continue
        idx = (S[:, None] + np.arange(K)).ravel()
        chi, prev, nxt = np.repeat(C, K), np.repeat(S - 1, K), np.repeat(S + K, K)
        keep = np.ones(len(t), bool)
        keep[idx] = False
        pos = np.cumsum(keep) - 1
        a = (t[idx] - t[prev]) / (t[nxt] - t[prev])
        line = y[prev] + a * (y[nxt] - y[prev])

        def add(method, mode, variant, fv):
            E, bad, nc = errs(fv, line if mode == "both" else y[prev], y[idx], chi)
            rows.extend((method, mode, variant, K, w, *e, nc, len(idx), bad) for w, e in zip(W_GRID, E))

        add("line", "both", "raw", line)
        add("locf", "past", "raw", y[prev])
        q = np.exp(prof_at(prof_table(hr[keep], np.log(y[keep])), hr))
        for v, qq in (("raw", np.ones(len(t))), ("day", q)):
            yd = y / qq
            for m in LOCAL_M:
                for mode in MODES:
                    add("local", mode, f"m{m}_{v}", local(t, yd, keep, S, K, m, mode) * qq[idx])
            lb, lp = gassm(t, np.log(yd), keep, idx, clock)
            add("ga_ssm", "both", v, np.exp(lb) * qq[idx])
            add("ga_ssm", "past", v, np.exp(lp) * qq[idx])
            mirror = ct[keep][0] + (ct[keep][-1] - ct[keep][::-1])
            for sm in SMOOTHERS:
                try:
                    fwd = smooth(sm, ct[keep], yd[keep])
                    bwd = smooth(sm, mirror, yd[keep][::-1])[::-1]
                except Exception as e:                   # noqa: BLE001 — recorded, filled by the reference
                    print(f"{sig} {pid} {sm} {v} k={K}: {type(e).__name__}: {e}", flush=True)
                    fwd = bwd = np.full(keep.sum(), np.nan)
                l0, l1 = fwd[pos[prev]], bwd[pos[nxt]]
                add(sm, "past", v, l0 * qq[idx])
                add(sm, "both", v, (l0 + a * (l1 - l0)) * qq[idx])
    pd.DataFrame(rows, columns=["method", "mode", "variant", "k", "w", *STATS, "chunks", "hidden", "fallback"]) \
        .assign(p_id=pid, signal=sig).to_parquet(f, index=False)
    return f"{sig} {pid}: {len(rows)} rows"


# ---- learned fillers: cnn, vae, gast (torch, CPU), one per signal × mode × fold ----
def ref_of(t, z, obs, mode):
    """The reference at every position: own value where observed; elsewhere the straight line
    between the observed neighbours (both) or the last observed value (past)."""
    n = len(obs)
    i = np.arange(n)
    p = np.maximum.accumulate(np.where(obs, i, -1))
    q = np.minimum.accumulate(np.where(obs, i, n)[::-1])[::-1]
    hp, hq = p >= 0, q < n
    pc, qc = np.clip(p, 0, None), np.clip(q, None, n - 1)
    if mode == "past":
        return np.where(hp, z[pc], 0).astype(np.float32)
    zp = np.where(hp, z[pc], np.where(hq, z[qc], 0))
    zq = np.where(hq, z[qc], zp)
    span = t[qc] - t[pc]
    w = np.where(hp & hq & (span > 0), (t - t[pc]) / np.where(span > 0, span, 1), 0)
    return (zp + w * (zq - zp)).astype(np.float32)


def feats(val, pres, hrs, hl, clock, mode):
    """(8, G): value, present, minutes since the last / to the next reading (0 in past mode),
    the reference, the time-of-day baseline, the clock hour as sin and cos."""
    G = len(pres)
    i = np.arange(G)
    last = np.maximum.accumulate(np.where(pres, i, -10 ** 9))
    nxt = np.minimum.accumulate(np.where(pres, i, 10 ** 9)[::-1])[::-1]
    prev, after = np.r_[-10 ** 9, last[:-1]], np.r_[nxt[1:], 10 ** 9]
    f = lambda d: np.log1p(np.minimum(d * clock, 1440)) / np.log1p(1440)  # noqa: E731
    ang = 2 * np.pi * hrs / 24
    return np.stack([val * pres, pres, f(i - prev), f(after - i) * (mode == "both"),
                     ref_of(i * float(clock), val, pres, mode), hl, np.sin(ang), np.cos(ang)]).astype(np.float32)


def nets():
    import torch
    from torch import nn
    F = nn.functional

    class CNN(nn.Module):                                # 6 dilated layers; causal in past mode
        def __init__(s, past, h=48):
            super().__init__()
            s.past, s.i, s.o = past, nn.Conv1d(8, h, 1), nn.Conv1d(h, 1, 1)
            s.L = nn.ModuleList(nn.Conv1d(h, h, 3, dilation=d) for d in (1, 2, 4, 8, 16, 32))

        def forward(s, x):                               # (b, 8, T) -> (b, T): reference + correction
            h = s.i(x)
            for c in s.L:
                d = c.dilation[0]
                h = h + F.gelu(c(F.pad(h, (2 * d, 0) if s.past else (d, d))))
            return x[:, 4] + s.o(h)[:, 0]

    class VAE(nn.Module):                                # 64-slot window -> 16 numbers -> correction
        def __init__(s, past):
            super().__init__()
            s.enc = nn.Sequential(nn.Conv1d(8, 32, 5, 2, 2), nn.GELU(), nn.Conv1d(32, 64, 5, 2, 2), nn.GELU(),
                                  nn.Flatten(), nn.Linear(64 * 16, 32))
            s.dec = nn.Sequential(nn.Linear(16, 64 * 16), nn.GELU(), nn.Unflatten(1, (64, 16)),
                                  nn.ConvTranspose1d(64, 32, 4, 2, 1), nn.GELU(), nn.ConvTranspose1d(32, 1, 4, 2, 1))

        def forward(s, x, n=1):
            mu, lv = s.enc(x).chunk(2, 1)
            z = mu[None] + torch.randn(n, *mu.shape, device=mu.device) * (0.5 * lv).exp()[None]
            return x[:, 4] + s.dec(z.flatten(0, 1))[:, 0].view(n, len(x), -1).mean(0), mu, lv

    class GAST(nn.Module):                               # tokens: real readings + valueless hidden times
        def __init__(s, past, d=64, n=16, heads=4, blocks=2):
            super().__init__()
            s.past, s.emb, s.head, s.H = past, nn.Linear(6, d), nn.Linear(d, 1), heads
            s.tau = nn.Parameter(torch.linspace(math.log(2), math.log(2880), n))
            s.B = nn.ModuleList(nn.ModuleDict({
                "n1": nn.LayerNorm(d), "wp": nn.Linear(n * d, d), "n2": nn.LayerNorm(d),
                "qkv": nn.Linear(d, 3 * d), "o": nn.Linear(d, d), "n3": nn.LayerNorm(d),
                "ff": nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))}) for _ in range(blocks))
            s.lam = nn.Parameter(torch.zeros(blocks, heads))
            s.mix = nn.Parameter(torch.randn(blocks, 2, n) * .1)

        def forward(s, x, t):                            # x (b, L, 6) = z, obs, ref, day, sin, cos
            b, L, _ = x.shape
            obs, ref = x[..., 1], x[..., 2]
            h = s.emb(x)
            dt = t[:, :, None] - t[:, None, :]           # query minus key, minutes
            E = torch.exp(-dt.abs()[:, None] / s.tau.exp()[None, :, None, None])
            past, fut = (dt >= 0).float()[:, None], (dt < 0).float()[:, None] * (not s.past)
            kmask = torch.where(obs[:, None, None, :] > 0, 0.0, -1e9)
            if s.past:                                   # nothing after the query
                kmask = kmask + torch.where(dt[:, None] < 0, -1e9, 0.0)
            for j, B in enumerate(s.B):
                u = B["n1"](h) * obs[..., None]
                K = E * (s.mix[j, 0][None, :, None, None] * past + s.mix[j, 1][None, :, None, None] * fut)
                h = h + B["wp"](torch.einsum("bnqk,bkd->bqnd", K / L, u).reshape(b, L, -1))
                q, k, v = B["qkv"](B["n2"](h)).view(b, L, 3, s.H, -1).unbind(2)
                a = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(q.shape[-1])
                a = a - F.softplus(s.lam[j])[None, :, None, None] * dt.abs()[:, None] / 60 + kmask
                h = h + B["o"](torch.einsum("bhqk,bkhd->bqhd", a.softmax(-1), v).reshape(b, L, -1))
                h = h + B["ff"](B["n3"](h))
            return ref + s.head(h)[..., 0]

    return {"cnn": CNN, "vae": VAE, "gast": GAST}


W = {"cnn": 256, "vae": 64, "gast": 128}


@lru_cache(maxsize=None)
def cached(pid, sig):
    """Training patients, read once per worker process."""
    return patient(pid, sig)


def patient(pid, sig, med_from=None):
    """Arrays a learned filler reads. z = log value − log median; the day baseline from `med_from` readings."""
    L = load(pid, sig)
    if L is None:
        return None
    ct, t, y = L
    clock = SIG[sig][2]
    keep = np.ones(len(t), bool) if med_from is None else med_from
    ly, hr = np.log(y), hours(ct)
    lm, tab = np.median(ly[keep]), prof_table(hr[keep], ly[keep])
    s = np.rint(t / clock).astype(int)
    G = max(s[-1] + 1, 256)
    hs = (hr[0] + np.arange(G) * clock / 60) % 24
    return {"t": t, "y": y, "z": (ly - lm).astype(np.float32), "lm": lm, "s": s, "G": G,
            "hs": hs, "hls": prof_at(tab, hs).astype(np.float32),
            "ht": hr, "hlt": prof_at(tab, hr).astype(np.float32)}


def tokens(P, keep, mode, sl=slice(None)):
    """(L, 6) token features and times for readings `sl`, hidden where ~keep."""
    t, z, k = P["t"][sl], P["z"][sl], keep[sl]
    ang = 2 * np.pi * P["ht"][sl] / 24
    x = np.stack([z * k, k, ref_of(t, z, k, mode), P["hlt"][sl], np.sin(ang), np.cos(ang)], -1)
    return x.astype(np.float32), (t - t[0]).astype(np.float32)


def grid(P, keep):
    val, pres = np.zeros(P["G"], np.float32), np.zeros(P["G"], bool)
    val[P["s"][keep]], pres[P["s"][keep]] = P["z"][keep], True
    return val, pres


def batch(model, mode, Ps, rng, clock, n, K):
    """n training windows, SHARE of their readings hidden as runs of exactly K (the scoring rule).
    vae: the window is then placed on one of those runs, centred (both) or ending on it (past)."""
    X, T, Y, H = [], [], [], []
    w = W[model]
    for _ in range(n):
        P = Ps[rng.integers(len(Ps))]
        N = len(P["t"])
        c = int(rng.integers(N))
        if model == "gast":
            a = int(np.clip(c - w // 2, 0, max(N - w, 0)))
            r = np.arange(a, min(a + w, N))
        else:
            r = np.flatnonzero(np.abs(P["s"] - P["s"][c]) < w)     # readings near c, on the grid
        hid = np.zeros(N, bool)
        st = r[0] + place(len(r), K, rng)
        for j in st:
            hid[j:j + K] = True
        keep = ~hid
        if model == "gast":
            sl = slice(r[0], r[-1] + 1)
            x, tt = tokens(P, keep, mode, sl)
            pad = w - len(tt)
            X.append(np.pad(x, ((0, pad), (0, 0)))), T.append(np.pad(tt, (0, pad), constant_values=tt[-1] + 1e5))
            Y.append(np.pad(P["z"][sl], (0, pad))), H.append(np.pad(hid[sl], (0, pad)))
            continue
        val, pres = grid(P, keep)
        hs = np.zeros(P["G"], bool)
        hs[P["s"][hid]] = True
        full = np.zeros(P["G"], np.float32)
        full[P["s"]] = P["z"]
        if model == "vae" and len(st):
            j = st[np.argmin(np.abs(st - c))]
            a0, a1 = P["s"][j], P["s"][j + K - 1]
            a = (a0 + a1) // 2 - w // 2 if mode == "both" else a1 - w + 1
        else:
            a1, a = None, P["s"][c] - w // 2
        a = int(np.clip(a, 0, P["G"] - w))
        sl = slice(a, a + w)
        x, hw = feats(val[sl], pres[sl], P["hs"][sl], P["hls"][sl], clock, mode), hs[sl].copy()
        if model == "vae" and mode == "past" and a1 is not None:
            x[:6, a1 - a + 1:] = 0                      # nothing after the run
            hw[a1 - a + 1:] = False
        X.append(x), Y.append(full[sl]), H.append(hw)
    out = [np.stack(X), np.stack(Y), np.stack(H)]
    return out + [np.stack(T)] if model == "gast" else out


def predict(net, model, mode, P, keep, idx, S, K, clock):
    """Normalised predictions at the hidden readings `idx` of one patient."""
    import torch
    w = W[model]
    dv = next(net.parameters()).device
    T_ = lambda a: torch.from_numpy(a).to(dv)  # noqa: E731
    with torch.no_grad():
        if model == "cnn":
            val, pres = grid(P, keep)
            x = feats(val, pres, P["hs"], P["hls"], clock, mode)
            return net(T_(x)[None])[0].cpu().numpy()[P["s"][idx]]
        if model == "vae":
            val, pres = grid(P, keep)
            Fx = feats(val, pres, P["hs"], P["hls"], clock, mode)
            a0, a1 = P["s"][S], P["s"][S + K - 1]
            st = np.clip((a0 + a1) // 2 - w // 2 if mode == "both" else a1 - w + 1, 0, P["G"] - w)
            out = np.empty((len(S), w), np.float32)
            for b in range(0, len(S), 1024):
                xb = np.stack([Fx[:, a:a + w] for a in st[b:b + 1024]])
                if mode == "past":
                    for i, (a, e) in enumerate(zip(st[b:b + 1024], a1[b:b + 1024])):
                        xb[i, :6, e - a + 1:] = 0
                out[b:b + 1024] = net(T_(xb), n=8)[0].cpu().numpy()
            return out[np.repeat(np.arange(len(S)), K), P["s"][idx] - np.repeat(st, K)]
        n, h = len(P["t"]), w // 2                       # gast: tiles of w tokens, stride w/2
        st = (np.rint((idx - h) / h) if mode == "both" else np.floor((idx - h) / h)).astype(int) * h
        st = np.clip(st, 0, max(n - w, 0))
        us, inv = np.unique(st, return_inverse=True)
        out = np.empty((len(us), min(w, n)), np.float32)
        for b in range(0, len(us), 256):
            xs = [tokens(P, keep, mode, slice(a, a + w)) for a in us[b:b + 256]]
            out[b:b + 256] = net(*(T_(np.stack(v)) for v in zip(*xs))).cpu().numpy()
        return out[inv, idx - st]


def nn_job(job) -> str:
    sig, model, mode, fold, K, steps = job
    f = PARTS / f"nn_{sig}_{model}_{mode}_k{K:02d}_{fold}.parquet"
    if f.exists():
        return f"{f.name}: skip"
    import copy

    import torch
    torch.set_num_threads(2)
    torch.manual_seed(fold)
    lab, _ = roles()
    r = nested_split(lab, fold)
    _, _, clock, cut = SIG[sig]
    train = sorted(r.query("split == 'train'").p_id)
    hold = set(train[::7])                               # early stopping on patients the model never trains on
    Ps = [P for p in train if p not in hold and (P := cached(p, sig)) is not None and len(P["t"]) > 60]
    Pv = [P for p in sorted(hold) if (P := cached(p, sig)) is not None and len(P["t"]) > 60]
    D = dev()
    net = nets()[model](mode == "past").to(D)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    bs = 32 if model == "gast" else 64
    rng, vr = np.random.default_rng(100 * fold + K), np.random.default_rng(1000 + 100 * fold + K)
    val_b = [batch(model, mode, Pv, vr, clock, bs, K) for _ in range(6)]

    def loss_of(b, n=1):
        if model == "gast":
            X, Y, H, T = (torch.from_numpy(a).to(D) for a in b)
            pred = net(X, T)
        else:
            X, Y, H = (torch.from_numpy(a).to(D) for a in b)
            out = net(X, n) if model == "vae" else net(X)
            pred = out[0] if model == "vae" else out
        H = H.float()
        L1 = ((pred - Y).abs() * H).sum() / H.sum().clamp(min=1)
        if model == "vae":
            L1 = L1 - 1e-3 * (1 + out[2] - out[1] ** 2 - out[2].exp()).sum(1).mean()
        return L1

    best, best_state = float("inf"), None
    for step in range(steps):
        net.train()
        loss = loss_of(batch(model, mode, Ps, rng, clock, bs, K))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(), sch.step()
        if step % 250 == 249 or step == steps - 1:
            net.eval()
            with torch.no_grad():
                v = float(np.mean([loss_of(b).item() for b in val_b]))
            if v < best:
                best, best_state, best_step = v, copy.deepcopy(net.state_dict()), step + 1
            if step == steps - 1:
                print(f"{sig} {model} {mode} k={K} fold {fold}: train {loss.item():.4f} held-out {v:.4f}", flush=True)
    net.load_state_dict(best_state)
    net.eval()
    rows = []
    for pid in r.query("split == 'val'").p_id:
        if (L := load(pid, sig)) is None:
            continue
        t, y = L[1], L[2]
        for K in (K,):
            S, C = plan(t, cut, K, f"{pid}|{sig}|{K}")
            if not len(S):
                continue
            idx = (S[:, None] + np.arange(K)).ravel()
            chi, prev, nxt = np.repeat(C, K), np.repeat(S - 1, K), np.repeat(S + K, K)
            keep = np.ones(len(t), bool)
            keep[idx] = False
            P = patient(pid, sig, keep)
            fv = np.exp(predict(net, model, mode, P, keep, idx, S, K, clock) + P["lm"])
            a = (t[idx] - t[prev]) / (t[nxt] - t[prev])
            ref = y[prev] + a * (y[nxt] - y[prev]) if mode == "both" else y[prev]
            E, bad, nc = errs(fv, ref, y[idx], chi)
            rows.extend((pid, model, mode, "raw", K, w, *e, nc, len(idx), bad) for w, e in zip(W_GRID, E))
    pd.DataFrame(rows, columns=["p_id", "method", "mode", "variant", "k", "w", *STATS, "chunks", "hidden", "fallback"]) \
        .assign(signal=sig, best_step=best_step).to_parquet(f, index=False)
    return f"{f.name}: {len(rows)} rows, best step {best_step}, held-out {best:.4f}"


TSFM = ("chronos", "timestral", "timesfm", "moment")
CTX = 512


def _moment():
    from momentfm import MOMENTPipeline
    m = MOMENTPipeline.from_pretrained("AutonLab/MOMENT-1-base", model_kwargs={"task_name": "reconstruction"})
    m.init()
    return m.to(dev()).eval()


def _interp(x):
    """Unobserved slots of a window filled by a straight line between observed ones (MOMENT takes no NaN)."""
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.where(ok, x, np.nanmean(x) if ok.any() else 0.0)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])


def moment_fill(net, gv, windows, hidden_mask_of):
    """Reconstruct 512-slot windows starting at `windows`; hidden_mask_of(a) -> slots to mask in it."""
    import torch
    out = np.empty((len(windows), CTX), np.float32)
    for b in range(0, len(windows), 128):
        X, Mk, Im = [], [], []
        for a in windows[b:b + 128]:
            x = np.full(CTX, np.nan)
            seg = gv[max(a, 0):a + CTX]
            x[max(a, 0) - a:max(a, 0) - a + len(seg)] = seg
            im = np.zeros(CTX)
            im[max(a, 0) - a:max(a, 0) - a + len(seg)] = 1     # outside the record: not input
            mk = np.ones(CTX)
            mk[hidden_mask_of(a)] = 0
            X.append(_interp(x)), Mk.append(mk), Im.append(im)
        dv = next(net.parameters()).device
        with torch.no_grad():
            o = net(x_enc=torch.tensor(np.array(X), dtype=torch.float32, device=dv)[:, None],
                    input_mask=torch.tensor(np.array(Im), dtype=torch.float32, device=dv),
                    mask=torch.tensor(np.array(Mk), dtype=torch.float32, device=dv))
        out[b:b + 128] = o.reconstruction[:, 0].cpu().numpy()
    return out


def HB(h) -> int:
    """One horizon per 64 steps: an adapter that compiles per horizon (timesfm) keeps 1 copy, not 24."""
    return -(-int(h) // 64) * 64


def tsfm_job(job) -> str:
    pid, sig, model = job
    f = PARTS / f"tsfm_{sig}_{model}_{pid}.parquet"
    if f.exists() or (L := load(pid, sig)) is None:
        return f"{f.name}: skip"
    import torch
    torch.set_num_threads(int(os.environ.get("TSFM_THREADS", 4)))
    _, t, y = L
    _, _, clock, cut = SIG[sig]
    s = np.rint(t / clock).astype(int)
    if model == "moment":
        global _NET
        if "_NET" not in globals():
            _NET = _moment()
    else:
        spec = registry.get("forecasting", model)
        fc, cfg = spec.entry(), spec.config()
    rows = []
    for K in KS:
        S, C = plan(t, cut, K, f"{pid}|{sig}|{K}")
        if not len(S):
            continue
        idx = (S[:, None] + np.arange(K)).ravel()
        chi, prev, nxt = np.repeat(C, K), np.repeat(S - 1, K), np.repeat(S + K, K)
        keep = np.ones(len(t), bool)
        keep[idx] = False
        gv = np.full(s[-1] + 1, np.nan)
        gv[s[keep]] = y[keep]
        run = np.repeat(np.arange(len(S)), K)
        a0, a1, sj = s[S], s[S + K - 1], s[idx]
        u = (t[idx] - t[prev]) / (t[nxt] - t[prev])
        if model == "moment":
            hid = np.zeros(len(gv) + 2 * CTX, bool)
            hid[sj] = True
            st = np.unique(np.clip(np.rint((sj - CTX // 2) / (CTX // 2)).astype(int) * (CTX // 2), 0, max(len(gv) - CTX, 0)))
            rec = moment_fill(_NET, gv, st, lambda a: np.flatnonzero(hid[max(a, 0):a + CTX]) + max(a, 0) - a)
            ti = np.searchsorted(st, np.clip(np.rint((sj - CTX // 2) / (CTX // 2)).astype(int) * (CTX // 2), 0, max(len(gv) - CTX, 0)))
            both = rec[ti, sj - st[ti]]
            pst = a1 - CTX + 1                           # past: one window ending on each run
            out = np.empty((len(S), CTX), np.float32)
            for b in range(0, len(S), 512):
                sub = pst[b:b + 512]
                runs = {int(a): np.arange(a0[b + i], a1[b + i] + 1) - int(a) for i, a in enumerate(sub)}
                out[b:b + 512] = moment_fill(_NET, gv, sub, lambda a: runs[int(a)])
            past = out[run, sj - pst[run]]
        else:
            h = a1 - a0 + 1
            fw, bw = np.empty(len(idx)), np.empty(len(idx))
            for hh in np.unique(h):
                r = np.flatnonzero(h == hh)
                F = np.full((len(r), CTX), np.nan)
                B = np.full((len(r), CTX), np.nan)
                for i, j in enumerate(r):
                    seg = gv[max(a0[j] - CTX, 0):a0[j]]
                    F[i, CTX - len(seg):] = seg
                    seg = gv[a1[j] + 1:a1[j] + 1 + CTX][::-1]
                    B[i, CTX - len(seg):] = seg
                mf = np.vstack([fc(F[b:b + 256], HB(hh), config=cfg)[0] for b in range(0, len(r), 256)])
                mb = np.vstack([fc(B[b:b + 256], HB(hh), config=cfg)[0] for b in range(0, len(r), 256)])
                pos = {j: i for i, j in enumerate(r)}
                for q in np.flatnonzero(np.isin(run, r)):
                    i = pos[run[q]]
                    fw[q], bw[q] = mf[i, sj[q] - a0[run[q]]], mb[i, a1[run[q]] - sj[q]]
            past, both = fw, (1 - u) * fw + u * bw
        line = y[prev] + u * (y[nxt] - y[prev])
        for mode, fv, ref in (("both", both, line), ("past", past, y[prev])):
            E, bad, nc = errs(np.asarray(fv, float), ref, y[idx], chi)
            rows.extend((model, mode, "raw", K, w, *e, nc, len(idx), bad) for w, e in zip(W_GRID, E))
    pd.DataFrame(rows, columns=["method", "mode", "variant", "k", "w", *STATS, "chunks", "hidden", "fallback"]) \
        .assign(p_id=pid, signal=sig).to_parquet(f, index=False)
    return f"{f.name}: {len(rows)} rows"


# ---- round 3: five candidates from the literature review (12 Dec 2026), built, not yet run ----
# Every one that can read a second signal comes twice: alone, and "_cov" with the other signal
# at the hidden times (HRV gap: the heart rate inside the hidden reading's 10 minutes; heart-rate
# gap: walking and asleep in that minute). A missing covariate stays missing (NaN), never invented;
# in a real watch-off it would be missing too, so a _cov row says what a second signal adds where
# it exists, and is reported beside, never instead of, the plain row.
COV_N = 2


@lru_cache(maxsize=16)
def _minutes(pid: str, ch: str):
    f = PROCESSED_DIR / f"{pid}__{ch}_processed.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, usecols=["createdTime", ch]).dropna()
    d["createdTime"] = pd.to_datetime(d.createdTime)
    return d.drop_duplicates("createdTime", keep="last").set_index("createdTime")[ch].sort_index()


def cov_at(pid: str, sig: str, ct) -> np.ndarray:
    """(n, 2) the other signals at each reading's time, NaN where none was recorded.
    HRV reading: heart-rate mean and SD over the 10 minutes it summarises (≥ 3 minutes of HR).
    Heart-rate reading: walking (steps_active) and asleep (sleep_active) in that minute."""
    t = pd.DatetimeIndex(np.asarray(ct, "datetime64[ns]")).floor("min")
    out = np.full((len(t), COV_N), np.nan)
    if sig == "hrv":
        hr = _minutes(pid, "hr")
        if hr is not None:
            r = hr.rolling("10min")
            m = r.mean().where(r.count() >= 3)
            s = r.std().where(r.count() >= 3)
            out[:, 0] = m.reindex(t, method="ffill", tolerance=pd.Timedelta("2min")).to_numpy()
            out[:, 1] = s.reindex(t, method="ffill", tolerance=pd.Timedelta("2min")).to_numpy()
    else:
        for j, ch in enumerate(("steps_active", "sleep_active")):
            s = _minutes(pid, ch)
            if s is not None:
                out[:, j] = s.reindex(t).to_numpy()
    return out


def _runs(t, cut, K, pid, sig):
    S, C = plan(t, cut, K, f"{pid}|{sig}|{K}")
    idx = (S[:, None] + np.arange(K)).ravel()
    keep = np.ones(len(t), bool)
    keep[idx] = False
    return S, C, idx, np.repeat(C, K), np.repeat(S - 1, K), np.repeat(S + K, K), keep


def _ref(t, y, idx, prev, nxt, mode):
    a = (t[idx] - t[prev]) / (t[nxt] - t[prev])
    return (y[prev] + a * (y[nxt] - y[prev])) if mode == "both" else y[prev], a


# 1 · gbm: a learned correction to the reference, gradient-boosted trees (sklearn) --------------
def gbm_X(pid, sig, ct, t, y, keep, S, K, mode, cov):
    """Features of every hidden reading and the target log(real) − log(reference). Only kept
    readings are read; past mode reads nothing after the gap."""
    idx, prev, nxt = (S[:, None] + np.arange(K)).ravel(), np.repeat(S - 1, K), np.repeat(S + K, K)
    ref, a = _ref(t, y, idx, prev, nxt, mode)
    ly, lr = np.log(y), np.log(ref)
    kp, pos = np.flatnonzero(keep), np.cumsum(keep) - 1
    nb = lambda j: ly[kp[np.clip(j, 0, len(kp) - 1)]]              # noqa: E731 — the j-th kept reading
    h = hours(ct)
    lq = prof_at(prof_table(h[keep], ly[keep]), h)                  # usual level for the hour (log offset)
    pp, pn = pos[prev], pos[nxt]
    X = [np.full(len(idx), K), t[idx] - t[prev], lr - np.median(ly[keep]), lq[idx] - lq[prev],
         np.sin(2 * np.pi * h[idx] / 24), np.cos(2 * np.pi * h[idx] / 24),
         nb(pp - 1) - ly[prev], nb(pp - 2) - ly[prev], nb(pp - 5) - ly[prev]]
    if mode == "both":
        X += [a, t[nxt] - t[idx], ly[nxt] - ly[prev], nb(pn + 1) - ly[nxt], nb(pn + 2) - ly[nxt], lq[idx] - lq[nxt]]
    if cov is not None:
        X += [cov[idx, 0], cov[idx, 1], cov[idx, 0] - cov[prev, 0], cov[idx, 1] - cov[prev, 1]]
        if mode == "both":
            X += [cov[idx, 0] - cov[nxt, 0], cov[idx, 1] - cov[nxt, 1]]
    return np.column_stack(X), ly[idx] - lr, ref


def gbm_job(job) -> str:
    sig, mode, fold, use_cov = job
    name = "gbm_cov" if use_cov else "gbm"
    f = PARTS / f"gbm_{sig}_{name}_{mode}_{fold}.parquet"
    if f.exists():
        return f"{f.name}: skip"
    from sklearn.ensemble import HistGradientBoostingRegressor
    lab, _ = roles()
    r = nested_split(lab, fold)
    cut = SIG[sig][3]
    rng, Xs, Ys = np.random.default_rng(fold), [], []
    for pid in sorted(r.query("split == 'train'").p_id):
        if (L := load(pid, sig)) is None:
            continue
        ct, t, y = L
        cov = cov_at(pid, sig, ct) if use_cov else None
        for K in KS:
            S, C, idx, *_ , keep = _runs(t, cut, K, pid, sig)
            if not len(S):
                continue
            X, Y, _ = gbm_X(pid, sig, ct, t, y, keep, S, K, mode, cov)
            take = rng.choice(len(Y), min(len(Y), 300), replace=False)   # every patient and k weigh alike
            Xs.append(X[take]), Ys.append(Y[take])
    m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.05,
                                      max_leaf_nodes=31, l2_regularization=1.0, random_state=fold)
    m.fit(np.vstack(Xs), np.concatenate(Ys))
    rows = []
    for pid in r.query("split == 'val'").p_id:
        if (L := load(pid, sig)) is None:
            continue
        ct, t, y = L
        cov = cov_at(pid, sig, ct) if use_cov else None
        for K in KS:
            S, C, idx, chi, prev, nxt, keep = _runs(t, cut, K, pid, sig)
            if not len(S):
                continue
            X, _, ref = gbm_X(pid, sig, ct, t, y, keep, S, K, mode, cov)
            E, bad, nc = errs(ref * np.exp(m.predict(X)), ref, y[idx], chi)
            rows.extend((pid, name, mode, "raw", K, w, *e, nc, len(idx), bad) for w, e in zip(W_GRID, E))
    pd.DataFrame(rows, columns=["p_id", "method", "mode", "variant", "k", "w", *STATS, "chunks", "hidden", "fallback"]) \
        .assign(signal=sig).to_parquet(f, index=False)
    return f"{f.name}: {len(rows)} rows"


# shared by the grid models (pypots, tsfm with covariates): one patient on its clock grid ---------
def on_grid(pid, sig, use_cov):
    """Slots of `clock` minutes: log value − the patient's median (NaN without a reading), the
    hour as sin/cos, and the covariates scaled (heart rate: (x − median) / 10, SD / 5; flags 0/1)."""
    ct, t, y = load(pid, sig)
    clock = SIG[sig][2]
    s = np.rint(t / clock).astype(int)
    n = s[-1] + 1
    t0 = np.asarray(ct, "datetime64[ns]")[0]
    grid_t = t0 + (np.arange(n) * clock * 60).astype("timedelta64[s]")
    h = hours(grid_t)
    G = [np.full(n, np.nan), np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)]
    if use_cov:
        c = cov_at(pid, sig, grid_t)
        if sig == "hrv":
            c = np.column_stack([(c[:, 0] - np.nanmedian(c[:, 0])) / 10, c[:, 1] / 5])
        G += [c[:, 0], c[:, 1]]
    return ct, t, y, s, np.column_stack(G).astype(np.float32), float(np.median(np.log(y)))


# 2 · saits / brits: deep imputers (PyPOTS), trained on our own hidden runs -------------------------
LW = {"hrv": 48, "hr": 120}                                  # window: 8 h of HRV slots, 2 h of heart-rate minutes


def _windows(G, s, idx, S, K, keep, y, lm, mode, Lw, truth: bool):
    """One window per hidden run: centred on it (both) or ending at its last slot (past, so
    nothing after the gap is read). -> X (value NaN at every hidden slot), X_ori, starts."""
    g = G.copy()
    g[s[keep], 0] = np.log(y[keep]) - lm
    a0, a1 = s[S], s[S + K - 1]
    st = (a0 - (Lw - (a1 - a0 + 1)) // 2) if mode == "both" else (a1 - Lw + 1)
    pad = np.full((Lw, G.shape[1]), np.nan, np.float32)
    gp = np.vstack([pad, g, pad])
    X = np.stack([gp[a + Lw:a + 2 * Lw] for a in st])
    Xo = None
    if truth:
        go = gp.copy()
        go[s[idx] + Lw, 0] = np.log(y[idx]) - lm
        Xo = np.stack([go[a + Lw:a + 2 * Lw] for a in st])
    return X, Xo, st


def pypots_job(job) -> str:
    sig, model, mode, fold, use_cov = job
    name = model + ("_cov" if use_cov else "")
    f = PARTS / f"pypots_{sig}_{name}_{mode}_{fold}.parquet"
    if f.exists():
        return f"{f.name}: skip"
    from pypots.imputation import BRITS, SAITS
    lab, _ = roles()
    r = nested_split(lab, fold)
    cut, Lw = SIG[sig][3], LW[sig]
    train = sorted(r.query("split == 'train'").p_id)
    hold = set(train[::7])                                   # early stopping on patients never trained on
    rng, sets = np.random.default_rng(fold), {True: ([], []), False: ([], [])}
    for pid in train:
        if load(pid, sig) is None:
            continue
        ct, t, y, s, G, lm = on_grid(pid, sig, use_cov)
        for K in KS:
            S, C, idx, chi, prev, nxt, keep = _runs(t, cut, K, pid, sig)
            if not len(S):
                continue
            pick = rng.choice(len(S), min(len(S), 40), replace=False)
            sel = np.isin(np.repeat(np.arange(len(S)), K), pick)
            X, Xo, _ = _windows(G, s, idx[sel], S[pick], K, keep, y, lm, mode, Lw, True)
            sets[pid in hold][0].append(X), sets[pid in hold][1].append(Xo)
    tr = {"X": np.concatenate(sets[False][0]), "X_ori": np.concatenate(sets[False][1])}
    va = {"X": np.concatenate(sets[True][0]), "X_ori": np.concatenate(sets[True][1])}
    F = tr["X"].shape[2]
    kw = dict(n_steps=Lw, n_features=F, batch_size=128, epochs=30, patience=4, device=dev(), verbose=False)
    net = SAITS(n_layers=2, d_model=64, n_heads=4, d_k=16, d_v=16, d_ffn=128, dropout=.1, **kw) if model == "saits" \
        else BRITS(rnn_hidden_size=64, **kw)
    net.fit(tr, va)
    rows = []
    for pid in r.query("split == 'val'").p_id:
        if load(pid, sig) is None:
            continue
        ct, t, y, s, G, lm = on_grid(pid, sig, use_cov)
        for K in KS:
            S, C, idx, chi, prev, nxt, keep = _runs(t, cut, K, pid, sig)
            if not len(S):
                continue
            X, _, st = _windows(G, s, idx, S, K, keep, y, lm, mode, Lw, False)
            imp = net.predict({"X": X})["imputation"]
            run = np.repeat(np.arange(len(S)), K)
            fv = np.exp(imp[run, s[idx] - st[run], 0] + lm)
            ref, _ = _ref(t, y, idx, prev, nxt, mode)
            E, bad, nc = errs(fv, ref, y[idx], chi)
            rows.extend((pid, name, mode, "raw", K, w, *e, nc, len(idx), bad) for w, e in zip(W_GRID, E))
    pd.DataFrame(rows, columns=["p_id", "method", "mode", "variant", "k", "w", *STATS, "chunks", "hidden", "fallback"]) \
        .assign(signal=sig).to_parquet(f, index=False)
    return f"{f.name}: {len(rows)} rows"


# 3 · chronos_cov / timesfm_cov: the frozen forecasters, given the other signal ----------------------
def tsfmcov_job(job) -> str:
    """As tsfm_job (512 slots before the gap; both sides also 512 after, run backwards, blended),
    plus the covariates over context and gap as known inputs. Chronos-2 reads blanks natively;
    TimesFM's covariate path needs a full context, so its blanks get the straight line (as MOMENT)."""
    pid, sig, model = job
    name = model + "_cov"
    f = PARTS / f"tsfmcov_{sig}_{name}_{pid}.parquet"
    if f.exists() or load(pid, sig) is None:
        return f"{f.name}: skip"
    import torch
    torch.set_num_threads(int(os.environ.get("TSFM_THREADS", 4)))
    ct, t, y, s, G, lm = on_grid(pid, sig, True)
    cut = SIG[sig][3]
    if model == "chronos":
        from wearable.forecasting import chronos as M
        pipe = M._model(M.ChronosConfig())
    else:
        from wearable.forecasting import timesfm as M
    rows = []
    for K in KS:
        S, C, idx, chi, prev, nxt, keep = _runs(t, cut, K, pid, sig)
        if not len(S):
            continue
        gv = np.full(len(G), np.nan)
        gv[s[keep]] = y[keep]
        cv = np.nan_to_num(G[:, 3:5]) ; pres = np.isfinite(G[:, 3]).astype(float)
        cov = np.column_stack([cv, pres])
        a0, a1, sj, run = s[S], s[S + K - 1], s[idx], np.repeat(np.arange(len(S)), K)
        hh = a1 - a0 + 1
        fw, bw = np.empty(len(idx)), np.empty(len(idx))

        def one(ctx_v, ctx_c, fut_c, h):
            if model == "chronos":
                inp = [{"target": v, "past_covariates": {f"c{j}": c[:, j] for j in range(3)},
                        "future_covariates": {f"c{j}": u[:, j] for j in range(3)}} for v, c, u in zip(ctx_v, ctx_c, fut_c)]
                q, _ = pipe.predict_quantiles(inp, prediction_length=h, quantile_levels=[.5])
                return np.stack([np.asarray(x, float).reshape(-1)[:h] for x in q])
            net = _timesfm_xreg(HB(h))
            out, _ = net.forecast_with_covariates(
                inputs=[_interp(v) for v in ctx_v],
                dynamic_numerical_covariates={f"c{j}": [np.r_[c[:, j], u[:, j]] for c, u in zip(ctx_c, fut_c)] for j in range(3)})
            return np.stack([np.asarray(x, float)[:h] for x in out])

        for H in np.unique(hh):
            rr = np.flatnonzero(hh == H)
            parts = {}
            for side in ("f", "b"):
                V, Cc, U = [], [], []
                for j in rr:
                    if side == "f":
                        lo = max(a0[j] - CTX, 0)
                        V.append(gv[lo:a0[j]]), Cc.append(cov[lo:a0[j]]), U.append(cov[a0[j]:a1[j] + 1])
                    else:
                        hi = min(a1[j] + 1 + CTX, len(gv))
                        V.append(gv[a1[j] + 1:hi][::-1]), Cc.append(cov[a1[j] + 1:hi][::-1]), U.append(cov[a0[j]:a1[j] + 1][::-1])
                parts[side] = np.vstack([one(V[b:b + 256], Cc[b:b + 256], U[b:b + 256], int(H)) for b in range(0, len(rr), 256)])
            at = {j: i for i, j in enumerate(rr)}
            for q in np.flatnonzero(np.isin(run, rr)):
                i = at[run[q]]
                fw[q], bw[q] = parts["f"][i, sj[q] - a0[run[q]]], parts["b"][i, a1[run[q]] - sj[q]]
        line, u = _ref(t, y, idx, prev, nxt, "both")
        for mode, fv, ref in (("both", (1 - u) * fw + u * bw, line), ("past", fw, y[prev])):
            E, bad, nc = errs(np.asarray(fv, float), ref, y[idx], chi)
            rows.extend((name, mode, "raw", K, w, *e, nc, len(idx), bad) for w, e in zip(W_GRID, E))
    pd.DataFrame(rows, columns=["method", "mode", "variant", "k", "w", *STATS, "chunks", "hidden", "fallback"]) \
        .assign(p_id=pid, signal=sig).to_parquet(f, index=False)
    return f"{f.name}: {len(rows)} rows"


_TFM = {}


def _timesfm_xreg(h: int):
    """TimesFM 2.5 compiled for covariates: its XReg path needs return_backcast, which the
    pipeline's adapter (wearable/forecasting/timesfm.py) does not set."""
    if h not in _TFM:
        import timesfm
        from wearable.forecasting.timesfm import TimesFMConfig
        m = timesfm.TimesFM_2p5_200M_torch.from_pretrained(TimesFMConfig().repo)
        m.compile(timesfm.ForecastConfig(max_context=CTX, max_horizon=h, normalize_inputs=True,
                                         use_continuous_quantile_head=True, return_backcast=True))
        _TFM[h] = m
    return _TFM[h]


# 4 · tabpfn: value regressed on time (TabPFN-TS style), one fit per chunk; both sides only ----------
_TABPFN = None


def tabpfn_job(job) -> str:
    """Per chunk and k: fit TabPFN (V2 weights, Apache-2.0, run locally, never the cloud client) on
    the chunk's kept readings, features minutes · hour sin/cos (+ covariates), target log value;
    predict the hidden ones. At most 2,000 kept readings, the ones nearest the hidden runs. Past
    only would need one fit per run, too slow here: not run."""
    pid, sig, use_cov = job
    name = "tabpfn" + ("_cov" if use_cov else "")
    f = PARTS / f"tabpfn_{sig}_{name}_{pid}.parquet"
    if f.exists() or (L := load(pid, sig)) is None:
        return f"{f.name}: skip"
    global _TABPFN
    if _TABPFN is None:
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        _TABPFN = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device=dev(), n_estimators=4)
    ct, t, y = L
    h = hours(ct)
    Z = np.column_stack([t, np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)] +
                        ([cov_at(pid, sig, ct)] if use_cov else []))
    cut, rows = SIG[sig][3], []
    for K in KS:
        S, C, idx, chi, prev, nxt, keep = _runs(t, cut, K, pid, sig)
        if not len(S):
            continue
        fv = np.full(len(idx), np.nan)
        edges = np.r_[0, np.flatnonzero(np.diff(t) > cut) + 1, len(t)]
        for c in np.unique(C):
            lo, hi = edges[c], edges[c + 1]
            tr = np.arange(lo, hi)[keep[lo:hi]]
            mine = chi == c
            if len(tr) > 2000:
                d = np.abs(t[tr][:, None] - t[idx[mine]][None, :]).min(1)
                tr = tr[np.argsort(d)[:2000]]
            _TABPFN.fit(Z[tr], np.log(y[tr]))
            fv[mine] = np.exp(_TABPFN.predict(Z[idx[mine]]))
        line, _ = _ref(t, y, idx, prev, nxt, "both")
        E, bad, nc = errs(fv, line, y[idx], chi)
        rows.extend((name, "both", "raw", K, w, *e, nc, len(idx), bad) for w, e in zip(W_GRID, E))
    pd.DataFrame(rows, columns=["method", "mode", "variant", "k", "w", *STATS, "chunks", "hidden", "fallback"]) \
        .assign(p_id=pid, signal=sig).to_parquet(f, index=False)
    return f"{f.name}: {len(rows)} rows"


# 5 · gp: a per-patient Gaussian process (celerite2), slow OU + Matérn-3/2 + daily rhythm + noise -----
def gp_fit(t, z):
    """Hyperparameters by marginal likelihood on the log values (≤ 30,000 readings in a row)."""
    import celerite2
    from celerite2 import terms
    from scipy.optimize import minimize
    if len(t) > 30000:
        o = len(t) // 2 - 15000
        t, z = t[o:o + 30000], z[o:o + 30000]
    v = np.var(z)

    def build(p):
        s1, l1, s2, l2, s3, q3, sn = np.exp(p)
        k = terms.RealTerm(a=s1 ** 2, c=1 / l1) + terms.Matern32Term(sigma=s2, rho=l2) + \
            terms.SHOTerm(sigma=s3, rho=1440.0, Q=.5 + q3)
        return celerite2.GaussianProcess(k, mean=0.0), sn ** 2

    def nll(p):
        gp, n2 = build(p)
        try:
            gp.compute(t, diag=np.full(len(t), n2), quiet=True)
            return -gp.log_likelihood(z)
        except Exception:                                        # noqa: BLE001 — a bad corner of the search
            return 1e25
    p0 = np.log([np.sqrt(v / 3), 600, np.sqrt(v / 3), 30, np.sqrt(v / 6), 1, np.sqrt(v / 3)])
    return build(minimize(nll, p0, method="L-BFGS-B").x)


def gp_job(job) -> str:
    pid, sig = job
    f = PARTS / f"gp_{sig}_{pid}.parquet"
    if f.exists() or (L := load(pid, sig)) is None:
        return f"{f.name}: skip"
    ct, t, y = L
    lz = np.log(y)
    cut, rows = SIG[sig][3], []
    for K in KS:
        S, C, idx, chi, prev, nxt, keep = _runs(t, cut, K, pid, sig)
        if not len(S):
            continue
        m = np.median(lz[keep])
        (gp, n2) = gp_fit(t[keep], lz[keep] - m)
        kt, kz = t[keep], lz[keep] - m
        gp.compute(kt, diag=np.full(len(kt), n2), quiet=True)
        both = np.exp(gp.predict(kz, t=t[idx]) + m)              # both sides: the whole kept record
        pos, past = np.cumsum(keep) - 1, np.empty(len(idx))
        for i, s0 in enumerate(S):                               # past only: the 400 kept readings before the run
            e = pos[s0 - 1] + 1
            b = max(e - 400, 0)
            gp.compute(kt[b:e], diag=np.full(e - b, n2), quiet=True)
            past[i * K:(i + 1) * K] = np.exp(gp.predict(kz[b:e], t=t[s0:s0 + K]) + m)
        line, _ = _ref(t, y, idx, prev, nxt, "both")
        for mode, fv, ref in (("both", both, line), ("past", past, y[prev])):
            E, bad, nc = errs(fv, ref, y[idx], chi)
            rows.extend(("gp", mode, "raw", K, w, *e, nc, len(idx), bad) for w, e in zip(W_GRID, E))
    pd.DataFrame(rows, columns=["method", "mode", "variant", "k", "w", *STATS, "chunks", "hidden", "fallback"]) \
        .assign(p_id=pid, signal=sig).to_parquet(f, index=False)
    return f"{f.name}: {len(rows)} rows"


DEFAULT = {"local": "m1_raw"}                            # what "plain" is: the method alone, w = 1


AGG = {"E": ("mean", np.mean), "Emed": ("median", np.median), "Ermse": ("rmse", lambda x, axis=None: np.sqrt(np.mean(np.square(x), axis=axis)))}


def summary() -> None:
    """summary.csv: one row per signal, k, method, mode and statistic (mean · median · RMSE), the
    cohort value of each patient error the same way. per_patient.parquet: every patient's error,
    for the distribution charts."""
    lab, R = roles()
    fold = {p: s for s in SEEDS for p in nested_split(lab, s).query("split == 'val'").p_id}
    d = pd.concat(map(pd.read_parquet, PARTS.glob("*.parquet")), ignore_index=True)
    rng, out, per = np.random.default_rng(0), [], []
    for (sig, k), g in d.groupby(["signal", "k"]):
        pts = sorted(g.query("method == 'line'").p_id.unique())
        boot = rng.integers(0, len(pts), (1000, len(pts)))
        fo = np.array([fold[p] for p in pts])
        lines = g.query("method == 'line' and mode == 'both' and w == 1.0").groupby("p_id")[list(STATS)].first().loc[pts]
        for (m, mode), h in g.groupby(["method", "mode"]):
            hh = h[h.w == 1.0].drop_duplicates(["p_id", "variant"])
            for st, (name, agg) in AGG.items():
                T = h.pivot_table(index="p_id", columns=["variant", "w"], values=st)
                if set(T.index) < set(pts):              # still running: report it once every patient is in
                    print(f"{sig} k={k} {m} {mode}: {len(T)}/{len(pts)} patients, left out"); break
                assert sorted(T.index) == pts, f"{sig} k={k} {m} {mode}: scored on other patients"
                T = T.loc[pts]
                E, ch = np.empty(len(pts)), []
                for f in SEEDS:                          # cross-fit: choose on the other folds, apply to this one
                    te = fo == f
                    c = pd.Series(agg(T[~te].to_numpy(), axis=0), T.columns).idxmin()
                    E[te] = T.loc[te, c].to_numpy()
                    ch += [c] * int(te.sum())
                plain = T[(DEFAULT.get(m, "raw"), 1.0)].to_numpy()
                ln = lines[st].to_numpy()
                r = plain / ln                           # per patient: the method alone against the line
                b = agg(E[boot], axis=1)
                out.append({"signal": sig, "method": m, "mode": mode, "k": int(k), "stat": name, "mae": agg(E),
                            "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5), "plain": agg(plain),
                            "beat": np.mean(r < 1), "q1": np.nanpercentile(r, 25), "q3": np.nanpercentile(r, 75),
                            "w": float(np.mean([c[1] for c in ch])),
                            "variant": pd.Series([c[0] for c in ch]).mode()[0],
                            "patients": len(pts), "hidden": int(hh.groupby("p_id").hidden.first().sum()),
                            "fallback": int(hh.query(f"variant == '{DEFAULT.get(m, 'raw')}'").fallback.sum())})
                per.append(pd.DataFrame({"signal": sig, "k": int(k), "method": m, "mode": mode, "stat": name,
                                         "p_id": pts, "tuned": E, "plain": plain, "line": ln}))
    s = pd.DataFrame(out).round(4)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.concat(per, ignore_index=True).to_parquet(OUT / "per_patient.parquet", index=False)   # patient ids: stays local
    lin = s.query("method == 'line'").set_index(["signal", "k", "stat"]).mae
    s["R"] = s.mae / s.set_index(["signal", "k", "stat"]).index.map(lin)
    print(s.pivot_table(index=["mode", "method"], columns=["stat", "signal"], values="R").round(3).to_string())


if __name__ == "__main__":
    PARTS.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    workers = int(os.environ.get("WORKERS", os.cpu_count() - 3))
    if what == "classic":
        _, R = roles()
        jobs = [(p, s) for s in ("hr", "hrv") for p in R.p_id]           # heart rate first: the long ones
        if os.environ.get("REVERSE"):                    # a second pool from the other end
            jobs = jobs[::-1]
        with ProcessPoolExecutor(workers) as ex:
            for m in ex.map(classic, jobs):
                print(m, flush=True)
    elif what == "nn":
        steps = {"gast": int(os.environ.get("STEPS_GAST", 1000)), "cnn": int(os.environ.get("STEPS", 1500)),
                 "vae": int(os.environ.get("STEPS", 1500))}
        jobs = [(s, m, mo, f, K, steps[m]) for m in ("gast", "cnn", "vae") for s in ("hr", "hrv")
                for mo in MODES for K in KS for f in SEEDS]
        if os.environ.get("REVERSE"):                    # a second pool from the other end: parts already written are skipped
            jobs = jobs[::-1]
        with ProcessPoolExecutor(workers) as ex:
            for m in ex.map(nn_job, jobs):
                print(m, flush=True)
    elif what == "tsfm":
        _, R = roles()
        models = os.environ.get("TSFM_MODELS", ",".join(TSFM)).split(",")
        jobs = [(p, s, m) for m in models for s in ("hrv", "hr") for p in R.p_id]
        if os.environ.get("REVERSE"):                    # a second pool from the other end
            jobs = jobs[::-1]
        with ProcessPoolExecutor(workers) as ex:
            for m in ex.map(tsfm_job, jobs):
                print(m, flush=True)
    elif what in ("gbm", "pypots", "tsfmcov", "tabpfn", "gp"):      # round 3 (literature review)
        _, R = roles()
        pts = list(R.p_id)
        jobs = {"gbm": [(s, mo, f, c) for s in ("hr", "hrv") for mo in MODES for f in SEEDS for c in (False, True)],
                "pypots": [(s, m, mo, f, c) for m in ("saits", "brits") for s in ("hr", "hrv") for mo in MODES
                           for f in SEEDS for c in (False, True)],
                "tsfmcov": [(p, s, m) for m in ("chronos", "timesfm") for s in ("hrv", "hr") for p in pts],
                "tabpfn": [(p, s, c) for c in (False, True) for s in ("hrv", "hr") for p in pts],
                "gp": [(p, s) for s in ("hrv", "hr") for p in pts]}[what]
        fn = {"gbm": gbm_job, "pypots": pypots_job, "tsfmcov": tsfmcov_job, "tabpfn": tabpfn_job, "gp": gp_job}[what]
        if os.environ.get("REVERSE"):
            jobs = jobs[::-1]
        if os.environ.get("LIMIT"):                      # a quick trial: the first n jobs
            jobs = jobs[:int(os.environ["LIMIT"])]
        with ProcessPoolExecutor(workers) as ex:
            for m in ex.map(fn, jobs):
                print(m, flush=True)
    elif what == "summary":
        summary()

    # self-checks: 20 % hidden as runs of k, never at the ends or touching; local m=1 is the line /
    # locf; the reference is the line between neighbours, or the last value
    rng = np.random.default_rng(0)
    for n, K in ((24, 1), (36, 3), (60, 12), (24, 12), (500, 7)):
        st = place(n, K, rng)
        h = np.zeros(n, int)
        for j in st:
            h[j:j + K] += 1
        assert h.max() <= 1 and h[0] == 0 and h[-1] == 0, (n, K)               # touching runs would fail "exactly K" below
        runs = np.diff(np.r_[0, h, 0])
        assert (np.flatnonzero(runs == -1) - np.flatnonzero(runs == 1) == K).all(), (n, K)   # runs of exactly K
        assert abs(h.sum() / n - SHARE) <= K / n / 2 + 1e-9 or not len(st), (n, K, h.sum())
    t = np.arange(24.0) * 10
    S = np.array([6])
    keep = np.ones(24, bool)
    keep[6:18] = False
    y = 50 + t + (t % 20)
    line = y[5] + (t[6:18] - t[5]) / (t[18] - t[5]) * (y[18] - y[5])
    assert np.allclose(local(t, y, keep, S, 12, 1, "both"), line)
    assert np.allclose(local(t, y, keep, S, 12, 1, "past"), y[5])
    assert np.allclose(ref_of(t, y, keep, "both")[6:18], line) and np.allclose(ref_of(t, y, keep, "past")[6:18], y[5])
    # warp: a 30-day gap becomes 7 days + the same time of day; short gaps untouched
    w = warp(np.array(["2026-01-01T08:00", "2026-01-01T08:10", "2026-01-31T09:10", "2026-01-31T09:20"], "datetime64[ns]"))
    assert (np.diff(w) == np.array([10, 7 * 1440 + 60, 10], "timedelta64[m]")).all()
    # the three statistics on the plan's worked example: misses 2, 2, 3 and 1, 4, 1 in two chunks
    yy, miss = np.full(6, 80.0), np.array([2, 2, 3, 1, 4, 1.0])
    (e, emed, ermse), _, _ = errs(yy + miss, yy, yy, np.array([0, 0, 0, 1, 1, 1]))[0][list(W_GRID).index(1.0)], 0, 0
    assert np.isclose(e, (7 / 3 + 2) / 2) and np.isclose(emed, 1.5) and np.isclose(ermse, np.sqrt((17 / 3 + 6) / 2))
