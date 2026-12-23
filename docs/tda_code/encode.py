from __future__ import annotations

import numpy as np
import pandas as pd

from wearable import encoders, registry, store
from wearable.config import (CHANNELS, DAYS, DEFAULT_CHANNEL, PROFILE_BINS,
                             PROCESSED_DIR, SMOOTHABLE, processed_files,
                             processed_pid)
from wearable.windowing import day_profile, lag_window, ordered_series

STEP = "encode"


def _windows(signal: str, days: int, profile: int, input_artifact=None, stat: str = "mean"):
    if input_artifact is None:
        frames = []
        for f in processed_files(signal):
            d = pd.read_csv(f, encoding="utf-8-sig")
            d["p_id"] = processed_pid(f)
            frames.append(d)
        if not frames:
            raise FileNotFoundError(
                f"no {signal} files in {PROCESSED_DIR} — run `ingest` first")
        table = pd.concat(frames, ignore_index=True)
        prefix = f"raw_{signal}"
    else:
        table = input_artifact.read_table(input_artifact.manifest["tables"][0])
        prefix = f"{input_artifact.step[:2]}_{input_artifact.method}".replace("+", "_")

    table["p_id"] = table["p_id"].astype(str)
    table["createdTime"] = pd.to_datetime(table["createdTime"])
    table["date"] = table["createdTime"].dt.normalize()

    prof = day_profile(table, prefix, int(profile), stat=stat)
    if prof is None:
        raise ValueError(f"nothing to profile in the input for signal={signal!r}")
    windowed = lag_window(prof.reset_index(), int(days))
    index = windowed[["p_id", "date"]].reset_index(drop=True)
    return index, ordered_series(windowed)


def run(method: str, signal: str = DEFAULT_CHANNEL, days: int = DAYS,
        profile: int = PROFILE_BINS, input_artifact=None, force: bool = False,
        **overrides):
    if signal not in SMOOTHABLE:
        raise ValueError(
            f"encode needs a continuous, positive channel. {signal!r} is "
            f"{'not a channel at all' if signal not in CHANNELS else 'a state flag or a sparse duration'}; "
            f"choose one of {list(SMOOTHABLE)}. The others are ingested and become "
            f"day features in `join`, but have no level to estimate (H1)")
    spec = registry.get("encoders", method)
    one_day = bool(getattr(spec.load(), "ONE_DAY", False))
    if one_day:
        days = 1
    slot = (spec.params(**overrides).get("slot_min") or {}).get(signal)
    if slot:
        if 1440 % int(slot):
            raise ValueError(f"slot_min {slot} does not divide a day")
        profile = 1440 // int(slot)
    name = method if signal == DEFAULT_CHANNEL else f"{method}@{signal}"
    params = {**spec.params(**overrides), "signal": signal,
              "days": int(days), "profile": int(profile)}
    inputs = ([input_artifact.ref] if input_artifact is not None else
              [{"step": "ingest", "method": f"processed_dir:{signal}",
                "key": str(PROCESSED_DIR)}])

    if not force:
        hit = store.find(STEP, name, params, inputs, spec.source_hash)
        if hit is not None:
            print(f"[encode/{name}] reusing {hit.key[:12]} "
                  f"({hit.manifest['stats'].get('n_rows')} patient-days)")
            return hit

    ctx = int(days) * int(profile)
    ceiling = getattr(spec.load(), "CONTEXT", None)
    print(f"\n[encode/{name}] {spec.label}  signal={signal}")
    print(f"  window  {days} days x {profile} slots = {ctx} points"
          + (f"; model takes {ceiling} (mode={params.get('mode')})" if ceiling else ""))

    index, series = _windows(signal, days, profile, input_artifact,
                             stat=params.get("slot_stat", "mean"))
    print(f"  input   {len(index):,} patient-days, "
          f"{100 * np.isfinite(series).mean():.1f}% of slots observed")

    art = store.open_artifact(STEP, name, params, inputs, spec.source_hash,
                              label=spec.label)
    emb = np.asarray(spec.entry()(series, **spec.params(**overrides), profile=int(profile), signal=signal),
                     dtype=np.float32)
    if emb.ndim != 2 or len(emb) != len(index):
        art.fail(f"encoder returned {emb.shape} for {len(index)} windows")
        raise RuntimeError(f"encode/{name}: expected ({len(index)}, d), got {emb.shape}")

    table = pd.concat(
        [index, pd.DataFrame(emb, columns=[f"e{i:04d}" for i in range(emb.shape[1])])],
        axis=1)
    art.write_table("embedded", table)
    art.manifest["grain"] = "day"
    art.manifest["one_day"] = one_day
    art.complete(grain="day", signal=signal, days=int(days), profile=int(profile),
                 context=ctx, dim=int(emb.shape[1]), n_rows=len(table),
                 n_patients=int(index["p_id"].nunique()),
                 observed_share=float(np.isfinite(series).mean()))
    print(f"  -> {len(table):,} patient-days x {emb.shape[1]} dims "
          f"(key {art.key[:12]})")
    return art
