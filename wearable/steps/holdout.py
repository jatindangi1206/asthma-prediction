"""Step: holdout. How well does a method recover readings it was never shown?

    input   the ingested series of the TRAINING patients, one channel
    output  table `scores`: p_id, n_hidden, n_scored, mae, rmse, bias

Three strategies, each run separately on each channel:

    temporal   the last 20 % of a patient's readings are hidden (past -> future)
    masking    a random 20 % of them are hidden (observed -> masked)
    lookahead  how far into the future the method looks: its estimate at a cut, run on the
               data up to the cut plus 0 h ... 30 days more, against the full run's.
               `lookahead_h` is the extra time after which the estimate stops moving
               (0 = causal, inf = beyond 30 days); `mae` is the move with no later data.

The method sees only the other 80 %. A hidden reading is then scored against the method's
latest estimate at or before its time, so no method is credited with a value it could
only have known afterwards. `locf` (the last shown reading) and `median` (the patient's
median of shown readings) are the references a method has to beat.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import multiprocessing
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

from wearable import registry, store
from wearable.config import (CHANNELS, HOLDOUT_FRACTION,
                             LOOKAHEAD_CUTS, LOOKAHEAD_HOURS, LOOKAHEAD_TOL,
                             MIN_SEGMENT_ROWS, PROCESSED_DIR, SMOOTHABLE, processed_path)

warnings.filterwarnings("ignore")

STEP = "holdout"
BASELINES = ("locf", "median")
_VERSION = "holdout1"
MASKED = ("temporal", "masking")


def hidden_mask(n: int, strategy: str, key: str,
                fraction: float = HOLDOUT_FRACTION) -> np.ndarray:
    """Which of `n` time-ordered readings are hidden; a pure function of its arguments."""
    if strategy not in MASKED:
        raise ValueError(f"strategy must be one of {MASKED}, got {strategy!r}")
    k = int(n * fraction + 0.5)
    mask = np.zeros(n, dtype=bool)
    if strategy == "temporal":
        mask[n - k:] = True
    else:
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
        mask[rng.choice(n, k, replace=False)] = True
    return mask


def _latest(times: np.ndarray, values: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The last value at or before each time in `at`, NaN before the first."""
    i = np.searchsorted(times, at, side="right") - 1
    return np.where(i >= 0, values[np.clip(i, 0, None)], np.nan)


def _estimate(method: str, shown: pd.DataFrame, val: str, at: np.ndarray) -> np.ndarray:
    if method == "median":
        return np.full(len(at), shown[val].median())
    if method == "locf":
        return _latest(shown["createdTime"].to_numpy(), shown[val].to_numpy(float), at)
    spec = registry.get("smoothing", method)
    out = spec.entry()(shown.assign(patient_id=shown["p_id"]), patient_col="patient_id",
                       timestamp_col="createdTime", value_col=val, config=spec.config(),
                       out_col="estimate")
    out = out[["createdTime", "estimate"]].dropna().sort_values("createdTime")
    return _latest(out["createdTime"].to_numpy(), out["estimate"].to_numpy(float), at)


def lookahead(method: str, df: pd.DataFrame, val: str) -> tuple[dict, float]:
    """-> (mean |estimate - full-run estimate| at the cuts, per extra hour; the horizon)."""
    t = df["createdTime"]
    cuts = [t.iloc[int(q * (len(df) - 1))] for q in LOOKAHEAD_CUTS]
    full = _estimate(method, df, val, np.array(cuts, dtype="datetime64[ns]"))
    dev = {}
    for h in LOOKAHEAD_HOURS:
        est = [_estimate(method, df[t <= c + pd.Timedelta(hours=h)].reset_index(drop=True), val,
                         np.array([c], dtype="datetime64[ns]"))[0] for c in cuts]
        moved = np.abs(np.asarray(est, dtype=float) - full)
        dev[h] = float(np.nanmean(moved)) if np.isfinite(moved).any() else np.nan
    tol = LOOKAHEAD_TOL * float(df[val].std())
    settled = [h for h in LOOKAHEAD_HOURS
               if all(dev[k] <= tol for k in LOOKAHEAD_HOURS if k >= h)]
    return dev, float(min(settled)) if settled else float("inf")


def _one(args):
    pid, method, signal, strategy, seed, fraction = args
    val = CHANNELS[signal]
    row = {"p_id": pid, "n_hidden": 0, "n_scored": 0, "mae": np.nan, "rmse": np.nan,
           "bias": np.nan, "error": ""}
    path = processed_path(pid, signal)
    if not path.exists():
        row["error"] = "no readings"
        return row
    df = pd.read_csv(path, usecols=["createdTime", val])
    df = df[df[val].notna()].assign(p_id=pid)
    df["createdTime"] = pd.to_datetime(df["createdTime"])
    df = df.sort_values("createdTime").reset_index(drop=True)
    if len(df) < 2 * MIN_SEGMENT_ROWS:
        row["error"] = "too few readings"
        return row
    if strategy == "lookahead":
        try:
            dev, horizon = lookahead(method, df, val)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            return row
        row.update(n_hidden=len(LOOKAHEAD_CUTS), n_scored=int(np.isfinite(dev[0])) * len(LOOKAHEAD_CUTS),
                   mae=dev[0], lookahead_h=horizon, **{f"dev_{h}h": v for h, v in dev.items()})
        return row
    hide = hidden_mask(len(df), strategy, f"{seed}:{pid}:{signal}", fraction)
    target = df.loc[hide]
    row["n_hidden"] = len(target)
    try:
        est = _estimate(method, df.loc[~hide].reset_index(drop=True), val,
                        target["createdTime"].to_numpy())
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    err = est - target[val].to_numpy(float)
    err = err[np.isfinite(err)]
    if len(err):
        row.update(n_scored=len(err), mae=float(np.abs(err).mean()),
                   rmse=float(np.sqrt((err ** 2).mean())), bias=float(err.mean()))
    return row


def run(method: str, signal: str, strategy: str, patients, seed: int = 0,
        fraction: float = HOLDOUT_FRACTION, force: bool = False,
        workers: int | None = None):
    if signal not in SMOOTHABLE:
        raise ValueError(f"holdout needs a continuous channel, got {signal!r}")
    code = _VERSION if method in BASELINES else \
        f"{_VERSION}:{registry.get('smoothing', method).source_hash}"
    ids = sorted(set(map(str, patients)))
    params = {"signal": signal, "strategy": strategy, "fraction": fraction, "seed": seed,
              "n_patients": len(ids),
              "patients_sha": hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]}
    if strategy == "lookahead":
        params.update(hours=list(LOOKAHEAD_HOURS), cuts=list(LOOKAHEAD_CUTS), tol=LOOKAHEAD_TOL)
    inputs = [{"step": "ingest", "method": "processed_dir", "key": str(PROCESSED_DIR)}]
    name = f"{method}@{signal}@{strategy}"
    if not force:
        hit = store.find(STEP, name, params, inputs, code)
        if hit is not None:
            print(f"[holdout/{name}] reusing {hit.key[:12]}")
            return hit

    art = store.open_artifact(STEP, name, params, inputs, code, label=name)
    workers = workers or max(1, multiprocessing.cpu_count() - 1)
    jobs = [(p, method, signal, strategy, seed, fraction) for p in ids]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(tqdm(pool.map(_one, jobs), total=len(jobs), desc=f"holdout {name}"))
    table = pd.DataFrame(rows)
    art.write_table("scores", table)
    art.complete(method=method, signal=signal, strategy=strategy,
                 n_patients=int((table["n_scored"] > 0).sum()),
                 n_hidden=int(table["n_hidden"].sum()),
                 n_scored=int(table["n_scored"].sum()),
                 mae_median=float(table["mae"].median()),
                 rmse_median=float(table["rmse"].median()),
                 **({"lookahead_h_median": float(table["lookahead_h"].median())}
                    if "lookahead_h" in table else {}))
    return art
