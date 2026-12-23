"""10 random chunks per signal: the straight line against each smoother, chunk by chunk.

Same hidden readings and the same smoother fills as scripts/gapfill.py (the smoother runs on
the patient's whole record with the hidden readings removed). Writes a page with patient ids,
so it stays under data/:  data/aiims/reports/gapfill/chunk_check.html
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import gapfill as G  # noqa: E402

N, KS = 10, (1, 3, 6, 12)
OUT = G.OUT / "chunk_check.html"


def pick(sig):
    """N random (patient, chunk) among the chunks the gap test scores."""
    _, R = G.roles()
    cut = G.SIG[sig][3]
    cand = []
    for pid in R.p_id:
        if (L := G.load(pid, sig)) is not None:
            S, C = G.plan(L[1], cut, 1, f"{pid}|{sig}|1")
            cand += [(pid, int(c)) for c in np.unique(C)]
    rng = np.random.default_rng(7)
    return [cand[i] for i in rng.choice(len(cand), N, replace=False)]


def job(a):
    pid, sig, c = a
    ct, t, y = G.load(pid, sig)
    cut = G.SIG[sig][3]
    edges = np.r_[0, np.flatnonzero(np.diff(t) > cut) + 1, len(t)]
    lo, hi = int(edges[c]), int(edges[c + 1])
    out = {"pid": pid, "sig": sig, "chunk": c + 1, "of": len(edges) - 1, "start": str(ct[lo])[:16].replace("T", " "),
           "n": hi - lo, "t": np.round(t[lo:hi] - t[lo], 2).tolist(), "y": np.round(y[lo:hi], 1).tolist(), "k": {}}
    for K in KS:
        S, C = G.plan(t, cut, K, f"{pid}|{sig}|{K}")
        idx = (S[:, None] + np.arange(K)).ravel()
        keep = np.ones(len(t), bool)
        keep[idx] = False
        pos = np.cumsum(keep) - 1
        mine = np.repeat(C, K) == c                      # hidden readings in this chunk
        idx, prev, nxt = idx[mine], np.repeat(S - 1, K)[mine], np.repeat(S + K, K)[mine]
        a = (t[idx] - t[prev]) / (t[nxt] - t[prev])
        fills = {"line": y[prev] + a * (y[nxt] - y[prev]), "locf": y[prev]}
        mirror = ct[keep][0] + (ct[keep][-1] - ct[keep][::-1])
        for sm in G.SMOOTHERS:
            try:
                fwd = G.smooth(sm, ct[keep], y[keep])
                bwd = G.smooth(sm, mirror, y[keep][::-1])[::-1]
            except Exception:                            # noqa: BLE001 — shown as missing
                fwd = bwd = np.full(keep.sum(), np.nan)
            l0, l1 = fwd[pos[prev]], bwd[pos[nxt]]
            fills[sm + "|both"], fills[sm + "|past"] = l0 + a * (l1 - l0), l0
            fills[sm + "|level"] = np.r_[fwd[pos[lo]:pos[hi - 1] + 1]]       # its curve on the kept readings
        out["k"][K] = {"hid": (idx - lo).tolist(),
                       "fill": {m: np.round(v, 2).tolist() for m, v in fills.items()},
                       "err": {m: float(np.nanmean(np.abs(v - y[idx]))) for m, v in fills.items() if not m.endswith("|level")},
                       "keep": (np.flatnonzero(keep[lo:hi])).tolist()}
    return out


if __name__ == "__main__":
    jobs = [(p, s, c) for s in ("hrv", "hr") for p, c in pick(s)]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 10))) as ex:
        res = list(ex.map(job, jobs))
    page = Path(__file__).with_name("chunk_check_page.html").read_text(encoding="utf-8")
    OUT.write_text(page.replace("/*__DATA__*/null", json.dumps({"chunks": res, "smoothers": G.SMOOTHERS})), encoding="utf-8")
    print(OUT)
