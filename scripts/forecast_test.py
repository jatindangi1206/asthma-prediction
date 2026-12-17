"""Forecast test: from a start point, predict the next 12 readings from earlier data only.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/forecast_test.py classic|nn|tsfm|summary

The companion of scripts/gapfill.py (which it imports, unchanged): gap filling asks how well
a method fills a hole it can see around; this asks how well it predicts what comes next.

Start points ("origins"): in each patient's usable chunks (the same 40 per patient as the gap
test), at least 12 readings into the chunk and 12 before its end; 30 per patient, picked at
random once (seeded). At each origin the method reads only earlier data and predicts the
next H = 12 readings. Error per step ahead h = 1…12: mean over the patient's origins, then
over patients, with a patient bootstrap.

Nothing may see the future. Every setting comes from the 7 days before the origin: the
patient's level and time-of-day pattern, the smoothers' per-patient settings, ga_ssm's 4
numbers. The networks are trained on other folds' patients; the foundation models are frozen.

Reference: persistence (the last reading). Also shown: daymean, the patient's usual level
for that hour, from the 7 days before. As in the gap test, fill = persistence + w·(method −
persistence), with w and the variant chosen on the other 4 folds' patients; "plain" is w = 1.
"""
from __future__ import annotations

import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gapfill as G  # noqa: E402
from wearable.config import REPORTS_DIR, SEEDS  # noqa: E402
from wearable.splits import nested_split  # noqa: E402

H, MAX_ORIGINS, MIN_BEFORE, HIST_DAYS = 12, 30, 12, 7
OUT = REPORTS_DIR / "forecast"
PARTS = OUT / "parts"
COLS = ["p_id", "signal", "method", "variant", "h", "w", "E", "origins", "fallback"]


def origins(t, cut, seed: str) -> np.ndarray:
    """Start points: the gap test's chunks (same cap, same seed), MIN_BEFORE in, H before the end."""
    edges = np.r_[0, np.flatnonzero(np.diff(t) > cut) + 1, len(t)]
    use = [c for c, (a, b) in enumerate(zip(edges[:-1], edges[1:])) if b - a >= G.MIN_LEN]
    if len(use) > G.MAX_CHUNKS:
        use = set(np.random.default_rng(zlib.crc32(seed.encode())).choice(use, G.MAX_CHUNKS, replace=False))
    cand = [o for c in use for o in range(edges[c] + MIN_BEFORE, edges[c + 1] - H + 1)]
    if not cand:
        return np.array([], int)
    rng = np.random.default_rng(zlib.crc32((seed + "|forecast").encode()))
    return np.sort(rng.choice(cand, min(MAX_ORIGINS, len(cand)), replace=False))


def rows_of(pid, sig, O, y, fills: dict) -> list:
    """fills[(method, variant)] = (origins, H) predictions -> error rows per step and weight."""
    Y = y[O[:, None] + np.arange(H)]
    ref = np.repeat(y[O - 1][:, None], H, 1)
    out = []
    for (m, v), Fv in fills.items():
        Fv = np.asarray(Fv, float)
        bad = ~np.isfinite(Fv)
        Fv = np.where(bad, ref, Fv)
        for w in G.W_GRID:
            E = np.abs(ref + w * (Fv - ref) - Y).mean(0)
            out += [(pid, sig, m, v, h + 1, w, E[h], len(O), int(bad[:, h].sum())) for h in range(H)]
    return out


def save(f, rows):
    pd.DataFrame(rows, columns=COLS).to_parquet(f, index=False)


def classic(job) -> str:
    pid, sig = job
    f = PARTS / f"classic_{sig}_{pid}.parquet"
    if f.exists() or (L := G.load(pid, sig)) is None:
        return f"{f.name}: skip"
    ct, t, y = L
    _, _, clock, cut = G.SIG[sig]
    O = origins(t, cut, f"{pid}|{sig}")
    hr = G.hours(ct)
    fills: dict = {}

    def put(m, v, i, val):
        fills.setdefault((m, v), np.full((len(O), H), np.nan))[i] = val

    for i, o in enumerate(O):
        lo = np.searchsorted(t, t[o] - HIST_DAYS * 1440)
        hs, tg = slice(lo, o), np.arange(o, o + H)
        tab = G.prof_table(hr[hs], np.log(y[hs]))
        put("persistence", "raw", i, y[o - 1])
        put("daymean", "raw", i, np.exp(np.median(np.log(y[hs])) + G.prof_at(tab, hr[tg])))
        for v in ("raw", "day"):
            qh = np.exp(G.prof_at(tab, hr[hs])) if v == "day" else np.ones(o - lo)
            qt = np.exp(G.prof_at(tab, hr[tg])) if v == "day" else np.ones(H)
            yh = y[hs] / qh
            for m in G.LOCAL_M:
                put("local", f"m{m}_{v}", i, yh[-m:].mean() * qt)
            n = o - lo                                   # ga_ssm: targets appended as unobserved points
            try:
                fc = G.gassm(np.r_[t[hs], t[tg]], np.r_[np.log(yh), np.zeros(H)],
                             np.r_[np.ones(n, bool), np.zeros(H, bool)], np.arange(n, n + H), clock)[1]
            except Exception as e:                       # noqa: BLE001 — recorded, filled by persistence
                print(f"{sig} {pid} ga_ssm {v} origin {i}: {type(e).__name__}: {e}", flush=True)
                fc = np.full(H, np.nan)
            put("ga_ssm", v, i, np.exp(fc) * qt)
            if v == "day" and sig == "hr":
                continue
            for sm in G.SMOOTHERS:
                try:
                    lvl = G.smooth(sm, ct[hs], yh)[-1]
                except Exception as e:                   # noqa: BLE001 — recorded, filled by persistence
                    print(f"{sig} {pid} {sm} {v} origin {i}: {type(e).__name__}: {e}", flush=True)
                    lvl = np.nan
                put(sm, v, i, lvl * qt)
    save(f, rows_of(pid, sig, O, y, fills) if len(O) else [])
    return f"{f.name}: {len(O)} origins"


# ---- learned forecasters: the gap test's past-only cnn, vae, gast, trained to predict the next H ----
def fbatch(model, Ps, rng, clock, n):
    """n windows: a random origin, the next H readings hidden, nothing after them in reach."""
    X, T, Y, Hm = [], [], [], []
    w = G.W[model]
    for _ in range(n):
        P = Ps[rng.integers(len(Ps))]
        N = len(P["t"])
        o = int(rng.integers(MIN_BEFORE + 1, N - H + 1))
        tg = np.arange(o, o + H)
        keep = np.arange(N) < o
        if model == "gast":
            a = max(o + H - w, 0)
            sl = slice(a, o + H)
            x, tt = G.tokens(P, keep, "past", sl)
            pad = w - len(tt)
            X.append(np.pad(x, ((0, pad), (0, 0)))), T.append(np.pad(tt, (0, pad), constant_values=tt[-1] + 1e5))
            hid = np.zeros(N, bool)
            hid[tg] = True
            Y.append(np.pad(P["z"][sl], (0, pad))), Hm.append(np.pad(hid[sl], (0, pad)))
            continue
        val, pres = G.grid(P, keep)
        full = np.zeros(P["G"], np.float32)
        full[P["s"]] = P["z"]
        hs = np.zeros(P["G"], bool)
        hs[P["s"][tg]] = True
        a = int(np.clip(P["s"][tg[-1]] - w + 1, 0, P["G"] - w))
        sl = slice(a, a + w)
        X.append(G.feats(val[sl], pres[sl], P["hs"][sl], P["hls"][sl], clock, "past")), Y.append(full[sl]), Hm.append(hs[sl])
    out = [np.stack(X), np.stack(Y), np.stack(Hm)]
    return out + [np.stack(T)] if model == "gast" else out


def nn_job(job) -> str:
    sig, model, fold, steps = job
    f = PARTS / f"nn_{sig}_{model}_{fold}.parquet"
    if f.exists():
        return f"{f.name}: skip"
    import copy

    import torch
    torch.set_num_threads(2)
    torch.manual_seed(fold)
    lab, _ = G.roles()
    r = nested_split(lab, fold)
    _, _, clock, cut = G.SIG[sig]
    train = sorted(r.query("split == 'train'").p_id)
    hold = set(train[::7])
    Ps = [P for p in train if p not in hold and (P := G.cached(p, sig)) is not None and len(P["t"]) > 60]
    Pv = [P for p in sorted(hold) if (P := G.cached(p, sig)) is not None and len(P["t"]) > 60]
    D = G.dev()
    net = G.nets()[model](True).to(D)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    bs = 32 if model == "gast" else 64
    rng, vr = np.random.default_rng(fold), np.random.default_rng(1000 + fold)
    val_b = [fbatch(model, Pv, vr, clock, bs) for _ in range(6)]

    def loss_of(b):
        if model == "gast":
            X, Y, Hm, T = (torch.from_numpy(a).to(D) for a in b)
            pred = net(X, T)
        else:
            X, Y, Hm = (torch.from_numpy(a).to(D) for a in b)
            out = net(X)
            pred = out[0] if model == "vae" else out
        Hm = Hm.float()
        L1 = ((pred - Y).abs() * Hm).sum() / Hm.sum().clamp(min=1)
        if model == "vae":
            L1 = L1 - 1e-3 * (1 + out[2] - out[1] ** 2 - out[2].exp()).sum(1).mean()
        return L1

    best, best_state, best_step = float("inf"), None, 0
    for step in range(steps):
        net.train()
        loss = loss_of(fbatch(model, Ps, rng, clock, bs))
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
    net.load_state_dict(best_state)
    net.eval()
    rows = []
    for pid in r.query("split == 'val'").p_id:
        if (L := G.load(pid, sig)) is None:
            continue
        t, y = L[1], L[2]
        O = origins(t, cut, f"{pid}|{sig}")
        if not len(O):
            continue
        Fv = np.full((len(O), H), np.nan)
        for i, o in enumerate(O):
            lo = np.searchsorted(t, t[o] - HIST_DAYS * 1440)
            keep = np.arange(len(t)) < o
            hist = keep & (np.arange(len(t)) >= lo)      # level and day pattern from the 7 days before
            P = G.patient(pid, sig, hist)
            Fv[i] = np.exp(G.predict(net, model, "past", P, keep, np.arange(o, o + H), np.array([o]), H, clock) + P["lm"])
        rows += rows_of(pid, sig, O, y, {(model, "raw"): Fv})
    save(f, rows)
    return f"{f.name}: {len(rows)} rows, best step {best_step}, held-out {best:.4f}"


def tsfm_job(job) -> str:
    pid, sig, model = job
    f = PARTS / f"tsfm_{sig}_{model}_{pid}.parquet"
    if f.exists() or (L := G.load(pid, sig)) is None:
        return f"{f.name}: skip"
    import torch
    torch.set_num_threads(int(os.environ.get("TSFM_THREADS", 4)))
    _, t, y = L
    _, _, clock, cut = G.SIG[sig]
    O = origins(t, cut, f"{pid}|{sig}")
    if not len(O):
        save(f, [])
        return f"{f.name}: no origins"
    s = np.rint(t / clock).astype(int)
    Fv = np.full((len(O), H), np.nan)
    if model == "moment":
        if "_NET" not in globals():
            globals()["_NET"] = G._moment()
        for i, o in enumerate(O):
            gv = np.full(s[-1] + 1, np.nan)
            gv[s[:o]] = y[:o]                            # only the past is in the record
            tg = s[o:o + H]
            a = tg[-1] - G.CTX + 1
            rec = G.moment_fill(globals()["_NET"], gv, np.array([a]), lambda a_: tg - a_)[0]
            Fv[i] = rec[tg - a]
    else:
        from wearable import registry
        spec = registry.get("forecasting", model)
        fc, cfg = spec.entry(), spec.config()
        last = s[O - 1]
        hz = s[O + H - 1] - last
        for hh in np.unique(hz):
            r = np.flatnonzero(hz == hh)
            C = np.full((len(r), G.CTX), np.nan)
            for j, i in enumerate(r):
                gv = np.full(last[i] + 1, np.nan)
                gv[s[:O[i]]] = y[:O[i]]
                seg = gv[max(last[i] + 1 - G.CTX, 0):]
                C[j, G.CTX - len(seg):] = seg
            med = fc(C, G.HB(hh), config=cfg)[0]
            for j, i in enumerate(r):
                Fv[i] = med[j, s[O[i]:O[i] + H] - last[i] - 1]
    save(f, rows_of(pid, sig, O, y, {(model, "raw"): Fv}))
    return f"{f.name}: {len(O)} origins"


DEFAULT = {"local": "m1_raw"}


def summary() -> None:
    lab, _ = G.roles()
    fold = {p: s for s in SEEDS for p in nested_split(lab, s).query("split == 'val'").p_id}
    d = pd.concat([x for f in PARTS.glob("*.parquet") if len(x := pd.read_parquet(f))], ignore_index=True)
    rng, out = np.random.default_rng(0), []
    for (sig, h), g in d.groupby(["signal", "h"]):
        pts = sorted(g.query("method == 'persistence'").p_id.unique())
        boot = rng.integers(0, len(pts), (1000, len(pts)))
        fo = np.array([fold[p] for p in pts])
        for m, gm in g.groupby("method"):
            T = gm.pivot_table(index="p_id", columns=["variant", "w"], values="E")
            assert sorted(T.index) == pts, f"{sig} h={h} {m}: scored on other patients"
            T = T.loc[pts]
            E, ch = np.empty(len(pts)), []
            for f in SEEDS:                              # cross-fit: choose on the other folds
                te = fo == f
                c = T[~te].mean().idxmin()
                E[te] = T.loc[te, c].to_numpy()
                ch += [c] * int(te.sum())
            b = E[boot].mean(1)
            out.append({"signal": sig, "method": m, "h": int(h), "mae": E.mean(),
                        "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5),
                        "plain": T[(DEFAULT.get(m, "raw"), 1.0)].mean(),
                        "w": float(np.mean([c[1] for c in ch])), "variant": pd.Series([c[0] for c in ch]).mode()[0],
                        "patients": len(pts), "origins": int(gm.query("w == 1.0").drop_duplicates("p_id").origins.sum())})
    s = pd.DataFrame(out).round(4)
    s.to_csv(OUT / "summary.csv", index=False)
    ref = s.query("method == 'persistence'").set_index(["signal", "h"]).mae
    s["R"] = s.mae / s.set_index(["signal", "h"]).index.map(ref)
    print(s.pivot_table(index="method", columns=["signal", "h"], values="R").round(3).iloc[:, [0, 2, 5, 11, 12, 14, 17, 23]].to_string())


if __name__ == "__main__":
    PARTS.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    workers = int(os.environ.get("WORKERS", os.cpu_count() - 3))
    _, R = G.roles()
    if what == "classic":
        jobs = [(p, s) for s in ("hr", "hrv") for p in R.p_id]
        fn = classic
    elif what == "nn":
        steps = {"gast": int(os.environ.get("STEPS_GAST", 2000)), "cnn": 3000, "vae": 3000}
        jobs, fn = [(s, m, f, steps[m]) for m in ("gast", "cnn", "vae") for s in ("hr", "hrv") for f in SEEDS], nn_job
    elif what == "tsfm":
        models = os.environ.get("TSFM_MODELS", ",".join(G.TSFM)).split(",")
        jobs, fn = [(p, s, m) for m in models for s in ("hrv", "hr") for p in R.p_id], tsfm_job
    elif what == "summary":
        summary()
        jobs = []
    else:
        jobs = []
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            for m in ex.map(fn, jobs):
                print(m, flush=True)

    # self-check: origins sit inside the gap test's chunks, with room before and after
    t = np.r_[np.arange(30.0), 500 + np.arange(40.0)] * 10
    O = origins(t, 20, "x|hrv")
    edges = [(0, 30), (30, 70)]
    assert len(O) and all(any(a + MIN_BEFORE <= o <= b - H for a, b in edges) for o in O), O
