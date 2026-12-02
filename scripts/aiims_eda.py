"""EDA report and evaluation plan for the AIIMS cohort (adults + children, one combined
model), after cleaning Steps 1-3.

Run through `scripts/run_aiims.sh prepare` (it sets WEARABLE_DATA). Writes aggregate CSVs
and report_numbers.json (every number the protocol page shows) to <data>/reports/eda/,
and two markdown files beside the protocol. The only file holding real patient ids is
wear_time_by_patient.csv, which stays under data/. In the reports a patient is a rank
(W001 = most worn).

The external set is counted but never compared against the outcome: the exacerbation
vs non-exacerbation tables use the internal cohort only.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable import sources, splits  # noqa: E402
from wearable.config import (AIIMS_LABEL_CUTOFF, HOLDOUT_FRACTION, HOLDOUT_SIGNALS,  # noqa: E402
                             HR_VALID, LABELS_CSV, MIN_SEGMENT_ROWS, REPORTS_DIR,
                             SEEDS, STEP_GHOST_BELOW, TEMP_VALID)

OUT = REPORTS_DIR / "eda"
FOLDER = Path("Interactive Asthma Prediction Report")
GROUP = {"a": "Adults", "p": "Children"}
# export file -> its time column, for "records as exported"
EXPORT = {"hr": ("heartrate", "logDateTime"), "hrv": ("hrv", "createdTime"),
          "temp": ("temperature", "createdTime"), "spo2": ("spo2", "createdTime"),
          "steps": ("steps", "logDateTime"), "sleep": ("sleep", "logDateTime"),
          "realtime": ("realtimetemphr", "createdTime")}
# the width of one reading: an HRV value covers 10 minutes, a temperature reading 15
SLOT = {"hrv": 10, "temp": 15}
VARS = {"hr": "HR", "hrv": "HRV", "temp": "Temperature", "steps": "Steps", "sleep": "Sleep"}
BINS = {"hr": ("HR (bpm)", np.arange(45, 215, 10)), "hrv": ("HRV (device units)", np.arange(0, 140, 10)),
        "temp": ("Temperature (°F)", np.arange(95, 104.5, 1)),
        "steps": ("Steps per minute (kept chunks)", np.array([10, 15, 20, 30, 40, 60, 80, 100, 130, 200]))}


def present(d: pd.DataFrame) -> dict:
    return {"hr": d["hr"].notna(), "hrv": d["hrv"].notna(), "temp": d["temp"].notna(), "spo2": d["spo2"].notna(),
            "steps": d["steps"].notna(), "sleep": d["sleep_active"].eq(1)}


def _patient(pid: str) -> dict:
    x = sources.aiims_stages(pid)
    d1, d2, d3 = x["step1"], x["step2"], x["step3"]
    out = {"p_id": pid, "raw": x["raw"], "stages": {}}
    for name, d in (("step1", d1), ("step2", d2), ("step3", d3)):
        out["stages"][name] = {"rows": len(d), **{k: int(v.sum()) for k, v in present(d).items()},
                               "steps_known": int(d["steps_active"].notna().sum()),
                               "sleep_known": int(d["sleep_active"].notna().sum())}
    # the evidence the ghost-step rule needs: do low-count chunks look like real wear?
    st = x["steps"]
    if len(st):
        hr = d1["hr"]
        calm = hr[(d1["steps_active"] != 1) & hr.between(*HR_VALID)]
        out["ghost"] = {}
        for label, part in (("ghost", st[st["count"] < STEP_GHOST_BELOW]),
                            ("kept", st[st["count"] >= STEP_GHOST_BELOW])):
            mins = pd.DatetimeIndex(sources.cleaning.expand(part).index)
            v = hr.reindex(mins)
            out["ghost"][label] = {"chunks": len(part), "steps": float(part["count"].sum()),
                                   "minutes": len(mins), "with_hr": int(v.notna().sum()),
                                   "hr_lift": float(v.mean() - calm.mean())
                                   if v.notna().sum() >= 30 and len(calm) >= 30 else np.nan}
    out["exported"] = _exported(pid)
    # Step 2's removals, split by side, for the limits panel
    hr1, t1 = d1["hr"].dropna(), d1["temp"].dropna()
    out["limits"] = {"hr": len(hr1), "hr_below": int((hr1 < HR_VALID[0]).sum()),
                     "hr_above": int((hr1 > HR_VALID[1]).sum()), "temp": len(t1),
                     "temp_below": int((t1 < TEMP_VALID[0]).sum()),
                     "temp_above": int((t1 > TEMP_VALID[1]).sum())}
    # Step 3 asks for HR in the same minute. How much a +-one-reading window would keep:
    hr_ok = d2["hr"].dropna().index
    for ch, w in SLOT.items():
        t = d2[ch].dropna().index
        near = np.searchsorted(hr_ok.values, (t - pd.Timedelta(minutes=w)).values)
        ok = np.zeros(len(t), bool) if hr_ok.empty else (near < len(hr_ok)) & (
            hr_ok.values[np.minimum(near, len(hr_ok) - 1)] <= (t + pd.Timedelta(minutes=w)).values)
        out.setdefault("window", {})[ch] = {"before": len(t), "same_minute": int(d3[ch].notna().sum()),
                                            "within": int(ok.sum())}
    if d3.empty:
        return out
    # coverage, on the span from the first to the last valid-HR minute (a stray timestamp
    # in another channel, decades away, would otherwise stretch it)
    first, last = d3.index.min(), d3.index.max()
    total = (last - first).total_seconds() / 60 + 1
    worn = len(d3)
    days = pd.date_range(first.normalize(), last.normalize())
    per_day = d3.groupby(d3.index.normalize()).size().reindex(days, fill_value=0)
    asleep, walking = d3["sleep_active"].eq(1), d3["steps"].notna()
    # HRV and temperature are counted in their own slots (10 and 15 min): a slot holding a
    # reading, of all slots in the span (of total) or of the slots with valid HR (of wear)
    out["cover"] = {"total_min": total, "worn_min": worn, "follow_days": len(days),
                    "days_12h": int((per_day >= 720).sum()), "days_none": int((per_day == 0).sum()),
                    **{f"{ch}_slots": d3[ch].dropna().index.floor(f"{w}min").nunique() for ch, w in SLOT.items()},
                    **{f"{ch}_worn_slots": d3.index.floor(f"{w}min").nunique() for ch, w in SLOT.items()},
                    **{f"{ch}_n": int(d3[ch].notna().sum()) for ch in SLOT},
                    "asleep": int(asleep.sum()), "walking": int((walking & ~asleep).sum()),
                    **{f"{ch}_{k}": int((d3[ch].notna() & m).sum())
                       for ch in SLOT for k, m in (("asleep", asleep), ("walking", walking & ~asleep))}}
    out["hist"] = {k: Counter(np.round(d3[k].dropna().to_numpy(), 1).tolist())
                   for k in ("hr", "hrv", "temp", "steps")}
    g = d3.groupby(d3.index.normalize())
    day = pd.DataFrame({"worn_min": g.size(), "hrv_n": g["hrv"].count(), "temp_n": g["temp"].count(),
                        "steps_min": g["steps"].count(), "sleep_min": g["sleep_active"].sum(),
                        "hr": g["hr"].mean(), "hrv": g["hrv"].mean(),
                        "temp": g["temp"].mean(),
                        "steps_day": g["steps"].sum(min_count=1),
                        "steps_known": g["steps_active"].count(),
                        "sleep_h": g["sleep_active"].sum(min_count=1) / 60})
    day.loc[(day["steps_known"] > 0) & day["steps_day"].isna(), "steps_day"] = 0.0
    out["day"] = day.drop(columns="steps_known").rename_axis("date").reset_index()
    span = (d3.index.max().normalize() - d3.index.min().normalize()).days + 1
    out["wear"] = {"worn_hours": len(d3) / 60, "worn_days": len(day), "span_days": span,
                   "hours_per_worn_day": len(d3) / 60 / len(day),
                   "wear_pct_of_span": 100 * len(d3) / (span * 1440),
                   "days_8h_plus": int((day["worn_min"] >= 480).sum())}
    return out


def _exported(pid: str) -> dict:
    """Records per export file, and how often consecutive records sit at each spacing."""
    folder, out = sources._export_folders().get(pid), {}
    for k, (vital, col) in EXPORT.items():
        d = sources._export_table(folder, vital) if folder else None
        if d is None:
            continue
        t = sources._minute(d[col]).dropna().sort_values()
        out[k] = {"n": len(d), "gaps": Counter(t.diff().dt.total_seconds().div(60).round().dropna()
                                               .astype(int).tolist())}
    return out


def table(df: pd.DataFrame) -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if not np.isfinite(v) else f"{v:,.2f}".rstrip("0").rstrip(".")
        return f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
                     + ["| " + " | ".join(cell(v) for v in r) + " |"
                        for r in df.itertuples(index=False)])


def weighted_q(h: Counter, q: float) -> float:
    k = np.array(sorted(h))
    w = np.cumsum([h[x] for x in k])
    return float(k[np.searchsorted(w, q * w[-1])])


def iqr(s) -> str:
    s = pd.Series(s).dropna()
    return "–" if s.empty else f"{s.median():,.1f} ({s.quantile(.25):,.1f}–{s.quantile(.75):,.1f})"


def p_text(p: float) -> str:
    return "–" if not np.isfinite(p) else "<0.001" if p < .001 else f"{p:.3f}"


def pct(a, b) -> float:
    return 100 * a / b if b else float("nan")


def split_table(roles: pd.DataFrame) -> pd.DataFrame:
    t = splits.counts(roles)
    t["ratio"] = 100 * t["exacerbation"] / t["total"]
    return t


def onset_lead(on: pd.DataFrame) -> pd.Series:
    onset = pd.to_datetime(on["onset_id"].str.rsplit("_", n=1).str[-1], format="%Y%m%d",
                           errors="coerce")
    return (onset - on["date"]).dt.days


def day_counts(lab: pd.DataFrame, ids) -> dict:
    """What a model is trained or scored on in a patient set: rows, positives, episodes.
    The same for every path and every window, because `join` keeps every labelled day."""
    d = lab[lab["p_id"].isin(ids)]
    pos, on = d[d["label"] == 1], d[d["onset_valid"] == 1]
    lead = onset_lead(on)
    n = int(d["sample"].sum())
    return {"patients": d["p_id"].nunique(),
            "patients with scoreable days": d.loc[d["sample"] == 1, "p_id"].nunique(),
            "scoreable days (valid HR)": n,
            "exacerbation days": len(pos), "episodes": int(pos["episode"].nunique()),
            "exacerbation patients": int(pos["p_id"].nunique()),
            "exacerbation days %": pct(len(pos), n),
            "onset-eligible days": len(on),
            "onset positives (1-3 days)": int(on["onset_label"].sum()),
            "onset episodes (1-3 days)": int(on.loc[on["onset_label"] == 1, "onset_id"].nunique()),
            "next-day onset positives": int((lead == 1).sum()),
            "next-day onset episodes": int(on.loc[lead == 1, "onset_id"].nunique())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    everyone = sources.aiims_patients()
    with ProcessPoolExecutor(16) as pool:
        rows = list(pool.map(_patient, everyone))
    lab = pd.read_csv(LABELS_CSV, parse_dates=["date"],
                      dtype={"p_id": str, "episode": str, "onset_id": str})
    roles = splits.nested_split(lab, SEEDS[0])
    role = roles.set_index("p_id")["split"]
    known = lab[lab["exac_day"].notna()]
    info, episodes = sources.aiims_sheet()
    info = info.set_index("p_id")
    last_day, cutoff = lab["date"].max(), pd.Timestamp(AIIMS_LABEL_CUTOFF)
    grp = lambda pid: GROUP[pid[0]]

    # ---- records and patients before and after each step ------------------------------
    def flow_of(rs):
        raw = {k: sum(r["raw"][k] for r in rs) for k in ("hr", "hrv", "temp", "steps", "sleep")}
        with_raw = {k: sum(r["raw"][k] > 0 for r in rs) for k in raw}
        flow = [{"stage": "Raw records", "rows": sum(raw.values()),
                 "patients": sum(any(r["raw"][k] for k in raw) for r in rs),
                 **{VARS[k]: raw[k] for k in VARS}}]
        who = [{"stage": "Raw records", "any": flow[0]["patients"], **{VARS[k]: with_raw[k] for k in VARS}}]
        for st, name in names.items():
            s_ = [r["stages"][st] for r in rs]
            flow.append({"stage": name, "rows": sum(x["rows"] for x in s_),
                         "patients": sum(x["rows"] > 0 for x in s_),
                         **{VARS[k]: sum(x[k] for x in s_) for k in VARS}})
            who.append({"stage": name, "any": sum(x["rows"] > 0 for x in s_),
                        **{VARS[k]: sum(x[k] > 0 for x in s_) for k in VARS}})
        return pd.DataFrame(flow), pd.DataFrame(who)
    names = {"step1": "After Step 1 (1-minute rows)", "step2": "After Step 2 (thresholds)",
             "step3": "After Step 3 (HR filter)"}
    flow, who = flow_of(rows)
    by_group = {g: flow_of([r for r in rows if r["p_id"][0] == k]) for k, g in GROUP.items()}
    flow_groups = pd.concat([f.assign(group=g) for g, (f, _) in by_group.items()], ignore_index=True)

    # ---- missing data ------------------------------------------------------------------
    miss = []
    for st, name in names.items():
        s_ = [r["stages"][st] for r in rows]
        n = sum(x["rows"] for x in s_)
        row = {"stage": name, "minute rows": n}
        for k in ("hr", "hrv", "temp"):
            row[f"{VARS[k]} missing %"] = 100 - pct(sum(x[k] for x in s_), n)
        row["Steps status unknown %"] = 100 - pct(sum(x["steps_known"] for x in s_), n)
        row["Sleep status unknown %"] = 100 - pct(sum(x["sleep_known"] for x in s_), n)
        miss.append(row)
    miss = pd.DataFrame(miss)
    s3 = [r["stages"]["step3"] for r in rows]
    n3 = sum(x["rows"] for x in s3)
    final_miss = pd.DataFrame([
        {"variable": VARS[k], "minutes with a value": sum(x[k] for x in s3),
         "value %": pct(sum(x[k] for x in s3), n3), "recorded as none %": 0.0,
         "missing %": 100 - pct(sum(x[k] for x in s3), n3)} for k in ("hr", "hrv", "temp")] + [
        {"variable": lbl, "minutes with a value": sum(x[k] for x in s3),
         "value %": pct(sum(x[k] for x in s3), n3),
         "recorded as none %": pct(sum(x[known_k] - x[k] for x in s3), n3),
         "missing %": 100 - pct(sum(x[known_k] for x in s3), n3)}
        for k, known_k, lbl in (("steps", "steps_known", "Steps (inside a kept chunk)"),
                                ("sleep", "sleep_known", "Sleep (inside a sleep block)"))])

    # ---- distributions -----------------------------------------------------------------
    hist = {k: Counter() for k in ("hr", "hrv", "temp", "steps")}
    for r in rows:
        for k, h in r.get("hist", {}).items():
            hist[k].update(h)
    dist, bars = [], []
    for k, (label, edges) in BINS.items():
        h = hist[k]
        dist.append({"variable": label, "n": sum(h.values()), "min": min(h),
                     **{f"p{q}": weighted_q(h, q / 100) for q in (1, 5, 25, 50, 75, 95, 99)},
                     "max": max(h), "mean": sum(a * b for a, b in h.items()) / sum(h.values())})
        v, w_ = np.array(list(h)), np.array(list(h.values()))
        e = np.r_[edges, max(v.max() + 1, edges[-1] + 1)]
        c = np.histogram(v, bins=e, weights=w_)[0].astype(int)
        for lo, hi, n in zip(e[:-1], e[1:], c):
            bars.append({"variable": label, "bin": f"{lo:g}–{hi:g}", "minutes": int(n),
                         "share %": pct(n, w_.sum())})
    day = pd.concat([r["day"].assign(p_id=r["p_id"]) for r in rows if "day" in r], ignore_index=True)
    daily = pd.DataFrame([
        {"variable": lbl, "patient-days": int(day[c].notna().sum()), "p5": day[c].quantile(.05),
         "p25": day[c].quantile(.25), "median": day[c].median(), "p75": day[c].quantile(.75),
         "p95": day[c].quantile(.95)}
        for c, lbl in (("worn_min", "Worn minutes per day"), ("steps_day", "Steps per day (kept chunks)"),
                       ("sleep_h", "Sleep hours per day (worn minutes)"))])
    dist, bars = pd.DataFrame(dist), pd.DataFrame(bars)

    # ---- wear time per patient ----------------------------------------------------------
    wear = pd.DataFrame([{"p_id": r["p_id"], **r["wear"]} for r in rows if "wear" in r]) \
        .sort_values("worn_hours", ascending=False).reset_index(drop=True)
    wear["cohort"] = wear["p_id"].map(grp)
    wear["group"] = wear["p_id"].map(roles.set_index("p_id")["exacerbator"]) \
        .map({1: "Exacerbation", 0: "Non-exacerbation"}).fillna("Unlabelled")
    wear.to_csv(OUT / "wear_time_by_patient.csv", index=False)
    public = wear.drop(columns="p_id")
    public.insert(0, "patient", [f"W{i + 1:03d}" for i in range(len(public))])
    public = public.rename(columns={"worn_hours": "worn hours", "worn_days": "days worn",
                                    "span_days": "days enrolled", "hours_per_worn_day": "hours per worn day",
                                    "wear_pct_of_span": "wear % of enrolled time",
                                    "days_8h_plus": "days with 8+ h"})
    wsum = pd.DataFrame([{"cohort": g, "measure": a, "median (IQR)": iqr(x[b]), "min": x[b].min(), "max": x[b].max()}
                         for g, x in [("All", wear), *[(g, wear[wear["cohort"] == g]) for g in GROUP.values()]]
                         for a, b in (("Worn hours, total", "worn_hours"), ("Days worn", "worn_days"),
                                      ("Hours per worn day", "hours_per_worn_day"),
                                      ("Wear % of enrolled time", "wear_pct_of_span"),
                                      ("Days with 8+ hours", "days_8h_plus"))])

    # ---- exacerbation vs non-exacerbation, internal cohort only, per group ----------------
    internal = set(role[role != "external"].index)
    anyexac = known.groupby("p_id")["exac_day"].max()
    is_exac = roles.set_index("p_id")["exacerbator"]
    d = day.merge(known[["p_id", "date", "exac_day"]], on=["p_id", "date"])
    per = d.groupby("p_id").agg(hr=("hr", "mean"), hrv=("hrv", "mean"), temp=("temp", "mean"),
                                steps=("steps_day", "mean"), sleep=("sleep_h", "mean"),
                                worn=("worn_min", lambda x: x.mean() / 60), days=("date", "size"))
    per["age"] = info["age"].reindex(per.index)
    comp, within, groups = [], [], {}
    for gk, gname in GROUP.items():
        mine = {p for p in internal if p[0] == gk}
        ge = sorted(p for p in mine if is_exac[p] == 1)
        gn = sorted(p for p in mine if anyexac.get(p, 0) == 0)
        groups[gname] = (ge, gn, len(mine) - len(ge) - len(gn))
        a, b = per.reindex(ge), per.reindex(gn)
        for c, lbl in (("age", "Age, years"), ("days", "Labelled days recorded"), ("worn", "Worn hours per day"),
                       ("hr", "HR, bpm"), ("hrv", "HRV, device units"), ("temp", "Temperature, °F"),
                       ("steps", "Steps per day (kept chunks)"), ("sleep", "Sleep hours per day")):
            x, y = a[c].dropna(), b[c].dropna()
            comp.append({"cohort": gname, "measure": lbl, "exacerbation": iqr(x), "non-exacerbation": iqr(y),
                         "patients with data": f"{len(x)} / {len(y)}",
                         "p": p_text(mannwhitneyu(x, y).pvalue if len(x) > 2 and len(y) > 2 else np.nan)})
        sx = info["sex"].reindex(ge).dropna(), info["sex"].reindex(gn).dropna()
        f = [int((v == "Female").sum()) for v in sx]
        comp.append({"cohort": gname, "measure": "Female, %", "exacerbation": f"{pct(f[0], len(sx[0])):.1f}",
                     "non-exacerbation": f"{pct(f[1], len(sx[1])):.1f}", "patients with data": f"{len(sx[0])} / {len(sx[1])}",
                     "p": p_text(fisher_exact([[f[0], len(sx[0]) - f[0]], [f[1], len(sx[1]) - f[1]]])[1])})
        e = d[d["p_id"].isin(ge)]
        for c, lbl in (("hr", "HR, bpm"), ("hrv", "HRV, device units"), ("temp", "Temperature, °F"),
                       ("steps_day", "Steps per day"), ("sleep_h", "Sleep hours per day"),
                       ("worn_min", "Worn minutes per day")):
            m = e.groupby(["p_id", "exac_day"])[c].mean().unstack()
            if 1.0 not in m or 0.0 not in m:
                continue
            m = m.dropna()
            if len(m) < 3:
                continue
            delta = m[1.0] - m[0.0]
            within.append({"cohort": gname, "measure": lbl, "patients": len(m),
                           "other days, median": m[0.0].median(), "exacerbation days, median": m[1.0].median(),
                           "paired change, median": delta.median(),
                           "p (Wilcoxon)": p_text(wilcoxon(delta).pvalue if (delta != 0).any() else np.nan)})
    comp, within = pd.DataFrame(comp), pd.DataFrame(within)

    # ---- the ghost-step rule, on the evidence --------------------------------------------
    g = {k: {m: sum(r["ghost"][k][m] for r in rows if "ghost" in r) for m in ("chunks", "steps", "minutes", "with_hr")}
         for k in ("ghost", "kept")}
    lift = {k: pd.Series([r["ghost"][k]["hr_lift"] for r in rows if "ghost" in r]).median() for k in g}
    ghost = pd.DataFrame([{"chunks": lbl, "count": g[k]["chunks"],
                           "share of chunks %": pct(g[k]["chunks"], g["ghost"]["chunks"] + g["kept"]["chunks"]),
                           "share of all steps %": pct(g[k]["steps"], g["ghost"]["steps"] + g["kept"]["steps"]),
                           "minutes with HR %": pct(g[k]["with_hr"], g[k]["minutes"]),
                           "HR above non-step minutes, bpm (patient median)": lift[k]}
                          for k, lbl in (("ghost", f"Below {STEP_GHOST_BELOW} (ghost)"),
                                         ("kept", f"{STEP_GHOST_BELOW} or more (kept)"))])

    # ---- split -------------------------------------------------------------------------
    split = split_table(roles)
    full, ext, inn, trn, val = split.itertuples(index=False)
    assert full.exacerbation + full.non_exacerbation == full.total
    assert ext.total + inn.total == full.total and trn.total + val.total == inn.total
    assert ext.exacerbation + inn.exacerbation == full.exacerbation
    assert trn.exacerbation + val.exacerbation == inn.exacerbation
    # four strata (group x exacerbator) each round half up, so a set can sit one patient off
    assert abs(ext.total - full.total * .2) <= 2 and abs(val.total - inn.total * .2) <= 2, "set size"
    for parent, kids in ((full, (ext, inn)), (inn, (trn, val))):
        for row in kids:
            assert abs(row.exacerbation - row.total * parent.exacerbation / parent.total) <= 1.5, row.cohort
    split_groups = []
    for gk, gname in GROUP.items():
        t = split_table(roles[roles["p_id"].str[0] == gk]).assign(group=gname)
        split_groups.append(t)
    split_groups = pd.concat(split_groups, ignore_index=True)
    sets = {"Full cohort": list(roles["p_id"]), "External validation": list(role[role == "external"].index),
            "Internal cohort": list(role[role != "external"].index), "Training": list(role[role == "train"].index),
            "Internal validation": list(role[role == "val"].index)}
    days = pd.DataFrame({k: day_counts(lab, v) for k, v in sets.items()}).T.rename_axis("set").reset_index()
    for c in days.columns[1:]:
        if c != "exacerbation days %":
            days[c] = days[c].astype(int)
    seeds = []
    for sd in SEEDS:
        q = splits.nested_split(lab, sd)
        for nm, lbl in (("train", "Training"), ("val", "Internal validation"), ("external", "External validation")):
            ids = q.loc[q["split"] == nm, "p_id"]
            c = day_counts(lab, ids)
            seeds.append({"seed": sd, "set": lbl, "patients": len(ids),
                          "adults": int((ids.str[0] == "a").sum()), "children": int((ids.str[0] == "p").sum()),
                          "exacerbation patients": int(q.loc[q["split"] == nm, "exacerbator"].sum()), **c})
    seeds = pd.DataFrame(seeds)

    # ---- holdouts within training ---------------------------------------------------------
    train = set(role[role == "train"].index)
    hold = []
    for ch in HOLDOUT_SIGNALS:
        n = [r["stages"]["step3"][ch] for r in rows if r["p_id"] in train and r["stages"]["step3"][ch] > 0]
        ok = [x for x in n if x >= 2 * MIN_SEGMENT_ROWS]
        hide = sum(int(x * HOLDOUT_FRACTION + .5) for x in ok)
        hold.append({"signal": VARS[ch], "training patients with the signal": len(n),
                     "patients usable (≥20 readings)": len(ok), "readings": sum(ok),
                     "training portion (80%)": sum(ok) - hide, "held-out portion (20%)": hide})
    hold = pd.DataFrame(hold)

    # ---- the numbers the protocol page shows ------------------------------------------------
    report = _report_numbers(rows, info, episodes, lab, roles, flow, by_group, ghost, days, last_day)
    (OUT / "report_numbers.json").write_text(json.dumps(report, indent=1, default=float))

    # ---- facts for the text ----------------------------------------------------------------
    no_label = sorted(set(lab["p_id"]) - set(roles["p_id"]))
    no_hr = len(everyone) - lab["p_id"].nunique()
    hr1, hr2 = flow.at[1, "HR"], flow.at[2, "HR"]
    t1, t2 = flow.at[1, "Temperature"], flow.at[2, "Temperature"]
    st1, st2 = flow.at[1, "Steps"], flow.at[2, "Steps"]
    any_exac = int((anyexac == 1).sum())
    pos_days = int(known["label"].sum())
    wnd = {ch: {k: sum(r["window"][ch][k] for r in rows) for k in ("before", "same_minute", "within")} for ch in SLOT}
    months = lab.assign(month=lab["date"].dt.to_period("M").astype(str)).groupby("month").agg(
        patients=("p_id", "nunique"), recorded_days=("date", "size"), labelled_days=("exac_day", "count"),
        scoreable_days=("sample", "sum"), exacerbation_days=("label", "sum")).reset_index()
    for name, t in {"flow_records": flow, "flow_patients": who, "flow_by_group": flow_groups,
                    "missing_by_stage": miss, "missing_final": final_miss,
                    "distributions": dist, "histograms": bars, "daily_distributions": daily, "wear_summary": wsum,
                    "group_comparison": comp, "within_exacerbators": within, "ghost_step_evidence": ghost,
                    "split_counts": split, "split_counts_by_group": split_groups, "split_days": days,
                    "split_seeds": seeds, "holdouts": hold, "monthly": months}.items():
        t.to_csv(OUT / f"{name}.csv", index=False)

    # =========================================================================================
    # EDA report
    # =========================================================================================
    L: list[str] = []
    w = L.append
    w("# AIIMS cohort (adults + children): exploratory data analysis\n")
    w(f"Wearable data through {last_day:%-d %b %Y}; exacerbation labels through {cutoff:%-d %b %Y}. Every number is "
      "computed by `scripts/aiims_eda.py` from the cleaned data. Patients are shown only as ranks, never by id.\n")
    w("## 1. Summary\n")
    w(f"- **Final cohort: {full.total} patients** ({report['split']['adults']} adults, {report['split']['children']} children), "
      f"{full.exacerbation} with a scoreable exacerbation day ({full.ratio:.1f}%) and {full.non_exacerbation} without. "
      "One combined model is trained on both groups.\n"
      f"- **Cleaning kept {flow.at[3, 'rows']:,} of {flow.at[1, 'rows']:,} one-minute rows "
      f"({pct(flow.at[3, 'rows'], flow.at[1, 'rows']):.1f}%).** The rest had no valid heart rate.\n"
      f"- **{int(known['sample'].sum()):,} scoreable days (a day with valid HR), {pos_days} exacerbation days "
      f"({pct(pos_days, int(known['sample'].sum())):.2f}%), {known.loc[known['label'] == 1, 'episode'].nunique()} episodes.**\n"
      f"- **Thresholds:** the HR rule removes {100 - pct(hr2, hr1):.2f}% of HR values and the temperature rule "
      f"{100 - pct(t2, t1):.1f}% of temperature values.\n"
      f"- **Ghost steps (decided 2 Dec 2026: applied).** It removes {ghost.iat[0, 2]:.1f}% of step chunks and "
      f"{ghost.iat[0, 3]:.1f}% of steps, but {ghost.iat[0, 4]:.1f}% of those chunk minutes have a heart rate (section 8).\n"
      "- **Exacerbation patients were followed longer and wore the watch more** in both groups (section 7). A model can "
      "pick this up as a proxy, so it must not be read as a physiological signal.\n")
    w("## 2. Cleaning, in the order applied\n")
    w("| step | rule |\n|---|---|\n"
      "| 1. One timescale | 1-minute rows. HR, HRV, temperature: the reading in that minute. Steps and sleep chunks "
      "(start, end, count) are spread evenly across their minutes |\n"
      f"| 2. Thresholds | HR kept {HR_VALID[0]:g}–{HR_VALID[1]:g}. Temperature kept {TEMP_VALID[0]:g}–{TEMP_VALID[1]:g}. "
      f"A step chunk with fewer than {STEP_GHOST_BELOW} steps is ghost data. HRV and sleep: no filter. Invalid values become missing |\n"
      "| 3. HR filter | A minute is kept only if it has a valid HR. Otherwise HRV, temperature, steps and sleep for that "
      "minute are removed |\n")
    w("## 3. Records and patients before and after each step\n")
    w("Raw rows are the source records (a step or sleep row is one chunk). From Step 1 on, a row is one minute and a "
      "variable's count is the minutes holding a value. Steps count minutes inside a chunk; sleep counts minutes inside a "
      "sleep block. The source is the export alone.\n")
    w(table(flow) + "\n")
    w("### By group\n")
    w(table(flow_groups[["group", *flow.columns]]) + "\n")
    w("### Patients with at least one value\n")
    w(table(who) + "\n")
    w("## 4. Missing-data rate\n")
    w("### Final cleaned data (after Step 3)\n")
    w("For steps and sleep, a minute outside any chunk during a recorded period is *recorded as none*. *Missing* means the "
      "status is unknown.\n")
    w(table(final_miss) + "\n")
    w("### By stage\n")
    w(table(miss) + "\n")
    w("## 5. Distribution of each variable (final cleaned data)\n")
    w(table(dist) + "\n")
    w("### Daily totals\n")
    w(table(daily) + "\n")
    w("### Histograms\n")
    w(table(bars) + "\n")
    w("## 6. Wear time\n")
    w("Wear is a kept minute (valid HR). Enrolled time runs from a patient's first to last kept minute. One row per "
      "patient is in Appendix A.\n")
    w(table(wsum) + "\n")
    w("## 7. Exacerbation vs non-exacerbation\n")
    w(f"**Internal cohort only ({len(internal)} patients)**, so the external set stays unseen, and **per group**, because "
      "adults and children differ in age and habits. Labelled days only. Values are median (IQR) of each patient's mean. "
      "These comparisons are exploratory and not corrected for multiple testing. "
      + " ".join(f"{gname}: {len(v[0])} vs {len(v[1])}" + (f" ({v[2]} with an exacerbation only on unscoreable days left out)"
                                                            if v[2] else "") + "." for gname, v in groups.items()) + "\n")
    w(table(comp) + "\n")
    w("**Read this first.** The two groups differ most in how long they were followed and how much they wore the watch. A "
      "patient followed for longer has more chance of a recorded exacerbation, so this is expected, and differences in sleep "
      "or steps per day may reflect wear rather than disease.\n")
    w("### Within exacerbation patients: exacerbation days vs their other days\n")
    w(table(within) + "\n")
    w("## 8. Data quality problems\n")
    w("### The ghost-step rule, on the evidence\n")
    w(table(ghost) + "\n")
    w(f"Chunks are all 10 minutes long, so {STEP_GHOST_BELOW} steps means 10 steps per minute. If low-count chunks carry a "
      "heart rate about as often as high-count ones and it is raised above non-step minutes, they look like light real "
      "activity rather than ghost data. **The rule is applied, by decision of 2 Dec 2026.**\n")
    w("### All problems found\n")
    w("| problem | what was found | handling |\n|---|---|---|\n"
      "| Export is partial | The earlier files (pass1) hold minutes the export no longer has, for about a third of the earlier patients | Not used: the study uses the export only (decision of 2 Dec 2026) |\n"
      f"| Sheet day count | The sheet's Notes count an episode as End − Start days, so a one-day episode counts 0. {report['episodes']['days_end_minus_start']} by that rule; "
      f"{report['episodes']['days_inclusive']} counting both end days | Both end days are exacerbation days |\n"
      "| Onset after visit | One child episode had its onset 24 days after the visit | Corrected in the sheet to 7 days before the visit (decision of 2 Dec 2026; confirm with the source) |\n"
      f"| HR out of range | {hr1 - hr2:,} minutes ({100 - pct(hr2, hr1):.2f}%) outside {HR_VALID[0]:g}–{HR_VALID[1]:g} | Set missing, minute removed |\n"
      f"| Temperature out of range | {t1 - t2:,} readings ({100 - pct(t2, t1):.1f}%) outside {TEMP_VALID[0]:g}–{TEMP_VALID[1]:g} | Set missing |\n"
      f"| Ghost step chunks | {st1 - st2:,} step minutes ({100 - pct(st2, st1):.1f}%) | Set missing (decided) |\n"
      f"| HRV not in an HR minute | {wnd['hrv']['before'] - wnd['hrv']['same_minute']:,} of {wnd['hrv']['before']:,} HRV readings have no valid HR in the same minute; "
      f"{wnd['hrv']['before'] - wnd['hrv']['within']:,} have none within 10 minutes | Removed: same-minute rule (decided) |\n"
      f"| Temperature not in an HR minute | {wnd['temp']['before'] - wnd['temp']['same_minute']:,} of {wnd['temp']['before']:,} readings; "
      f"{wnd['temp']['before'] - wnd['temp']['within']:,} have none within 15 minutes | Removed: same-minute rule (decided) |\n"
      "| HRV device ceiling | Values pile up at the device cap of 129 | Kept, no filter by rule |\n"
      f"| Patients with no usable HR | {no_hr} | Not in the cohort |\n"
      "| Real-time spot checks | 4 patients have a real-time temperature + HR file (9.6 k readings) | Not used: a different kind of measurement |\n"
      f"| SpO2 too sparse | {report['spo2']['records']:,} records ({report['spo2']['share_of_hr_records']:.2f}% as many as HR), usual gap "
      f"{report['spo2']['usual_min']} min; {report['spo2']['days_share']:.1f}% of scored days have a reading after cleaning | Not given to any model |\n"
      "| Patient id format | The export drops the leading zero from some ids | Restored |\n"
      "| Malformed rows | A few rows with a blank timestamp or value | Dropped |\n")
    w("### Recording over time\n")
    w(table(months) + "\n")
    w("## Appendix A. Wear time per patient\n")
    w("Ranked by total worn hours. W-numbers are not patient ids.\n")
    w(table(public) + "\n")
    (FOLDER / "aiims_eda.md").write_text("\n".join(L))

    # =========================================================================================
    # Evaluation plan
    # =========================================================================================
    P: list[str] = []
    w = P.append
    w("# AIIMS cohort (adults + children): evaluation plan\n")
    w("## 1. Cohort split logic\n")
    w(f"- Full cohort ({full.total} patients): Stratified 80:20 patient-level split. Keep the exacerbation proportions. "
      "Strata are group (adult, child) × exacerbation, so both groups are in every set.\n"
      f"- External validation (20%): {ext.total} patients. Completely held out for final independent evaluation. Same exacerbation ratio as the full cohort.\n"
      f"- Internal cohort (80%): {inn.total} patients. Same exacerbation ratio as the external set. Do a further stratified 80:20 split:\n"
      f"  - Training: {trn.total} patients. Same ratio.\n"
      f"  - Validation: {val.total} patients. Same ratio.\n"
      f"- Within training ({trn.total} patients): Two separate evaluation strategies:\n"
      "  - Temporal holdout: 80% past data, 20% future data.\n"
      "  - Random masking: 80% observed values, 20% randomly masked values.\n"
      "- Apply both strategies separately to HR, HRV and temperature.\n")
    w("## 2. Patient split numbers\n")
    labels = ["Full cohort", "External validation (20%)", "Internal cohort (80%)", "Training (80% of internal)",
              "Internal validation (20% of internal)"]
    show = pd.DataFrame({"Cohort": labels, "Exacerbation": split["exacerbation"],
                         "Non-exacerbation": split["non_exacerbation"], "Total": split["total"],
                         "Exacerbation ratio": [f"{x:.2f}%" for x in split["ratio"]]})
    w(table(show) + "\n")
    dev = (split["ratio"] - full.ratio).iloc[1:]
    w(f"**Real ratios.** Whole patients cannot hit {full.ratio:.2f}% exactly in every set. The largest difference from the "
      f"full cohort is {dev.abs().max():.2f} percentage points ({labels[1 + int(dev.abs().to_numpy().argmax())]}).\n")
    w("Every row adds up (Exacerbation + Non-exacerbation = Total), and each pair of child sets adds up to its parent.\n")
    w("### By group\n")
    w(table(split_groups.assign(ratio=split_groups["ratio"].map(lambda x: f"{x:.2f}%"))
            [["group", "cohort", "exacerbation", "non_exacerbation", "total", "ratio"]]) + "\n")
    w("## 3. Temporal and random masking\n")
    w("| Strategy | Training portion (80%) | Held-out portion (20%) |\n|---|---|---|\n"
      "| Temporal holdout | Past observations | Future observations |\n"
      "| Random masking | Observed values | Randomly masked values |\n")
    w("Applied independently to HR, HRV and temperature.\n")
    w("## Assumptions and rounding choices\n")
    w("### Rounding\n")
    w("1. Patients are rounded to the nearest whole patient, with halves rounded up, separately within each stratum "
      "(adult or child × exacerbation or not). A set's size is the sum of its four strata, so it can sit one patient "
      "off 20% of its parent.\n"
      "2. Within a patient and channel, the held-out count is 20% of that patient's readings, rounded to the nearest whole reading.\n")
    w("### Cohort\n")
    w(f"3. **Population:** AIIMS adults and children together. Of {len(everyone)} patients in the sheet, {no_hr} had no valid "
      f"HR. That leaves N = {full.total}.\n"
      f"4. **Exacerbation patient:** at least one exacerbation day with valid HR (a scoreable day). {report['cohort']['all']['exac_patients']} "
      f"patients have an episode in the sheet; {full.exacerbation} of them have one on a day with valid HR.\n"
      f"5. **Scoreable day:** a day with at least one valid HR minute. Days after {cutoff:%-d %b %Y} would be unlabelled; "
      f"the data end on {last_day:%-d %b %Y}, so there are none.\n"
      "6. **The external set is fixed.** Training and validation are redrawn for each of 5 seeds; their sizes do not change.\n"
      "7. **Stratifying balances patients, not days.** The number of exacerbation days in each set still varies:\n")
    w(table(days[["set", "patients", "scoreable days (valid HR)", "exacerbation days", "episodes",
                  "exacerbation days %", "onset positives (1-3 days)", "next-day onset positives"]]) + "\n")
    w("### Data and cleaning\n")
    w("8. **Source:** the watch export alone (dated 20 Nov 2026). The earlier files are not used.\n"
      "9. **Time:** timestamps are floored to the minute, on the exported clock (+05:30). Several readings in one minute are averaged.\n"
      "10. **Chunks** cover start up to, but not including, end. A chunk's count is divided evenly across its minutes. Re-uploaded "
      "chunks keep the largest count. Overlapping chunks take the larger per-minute value.\n"
      f"11. **Ghost steps (decided):** a chunk under {STEP_GHOST_BELOW} steps has its steps set to missing. HR and other variables "
      "in those minutes are kept. It is applied per chunk, not per day.\n"
      "12. **Sleep stages** are spread as a share of each block's minutes, because the device gives no stage order.\n"
      "13. **SpO2 goes to no model.** It is too sparse to describe a day (section 8 of the EDA has the numbers).\n"
      "14. **Thresholds are inclusive** (48 and 210 for HR; 95 and 104 for temperature). Temperature is taken as °F.\n"
      "15. **Episodes** run from the earlier to the later of their two sheet dates, both days included (adults: start to end; "
      "children: onset to visit).\n"
      "16. **Holdouts** need at least 20 readings of a channel. A hidden reading is scored against the method's latest estimate at or "
      "before its time.\n"
      "17. **Group comparisons** use the internal cohort only, so the external set stays unseen.\n")
    w("Readings available for the two holdout strategies in the training patients (the same counts apply to each strategy):\n")
    w(table(hold) + "\n")
    (FOLDER / "aiims_evaluation_plan.md").write_text("\n".join(P))
    print(f"-> {FOLDER / 'aiims_eda.md'}\n-> {FOLDER / 'aiims_evaluation_plan.md'}\n-> {OUT}")


def _report_numbers(rows, info, episodes, lab, roles, flow, by_group, ghost, days, last_day) -> dict:
    """Every number on the protocol page, by group where the page splits them."""
    R: dict = {"data_through": f"{last_day:%Y-%m-%d}", "labels_through": AIIMS_LABEL_CUTOFF}
    ep = episodes.assign(group=episodes["p_id"].str[0])
    span_days = lambda e: [{(r.p_id, d) for d in pd.date_range(r.start, r.end)} for r in e.itertuples()]
    with_hr = set(lab["p_id"])
    folders = set(sources._export_folders())
    R["cohort"] = {}
    for key, sel in (("all", "ap"), ("adults", "a"), ("children", "p")):
        ids = info[info.index.str[0].isin(list(sel))]
        e = ep[ep["group"].isin(list(sel))]
        exac = set(e["p_id"])
        R["cohort"][key] = {
            "patients": len(ids), "male": int((ids["sex"] == "Male").sum()), "female": int((ids["sex"] == "Female").sum()),
            "sex_missing": int(ids["sex"].isna().sum()), "age_missing": int(ids["age"].isna().sum()),
            "age_min": float(ids["age"].min()), "age_max": float(ids["age"].max()), "age_median": float(ids["age"].median()),
            "exac_patients": len(exac & set(ids.index)), "normal_patients": len(ids) - len(exac & set(ids.index)),
            "episodes": len(e), "episode_days": len(set().union(*span_days(e))) if len(e) else 0,
            "watch_folders": len(folders & set(ids.index)), "valid_hr": len(with_hr & set(ids.index)),
            "exac_patients_valid_hr": len(exac & with_hr & set(ids.index))}
    R["episodes"] = {"days_end_minus_start": int((episodes["end"] - episodes["start"]).dt.days.sum()),
                     "days_inclusive": int((episodes["end"] - episodes["start"]).dt.days.add(1).sum()),
                     "days_unique": R["cohort"]["all"]["episode_days"]}
    # records as exported (the export alone, before anything is merged or cleaned)
    rec = {}
    for k in EXPORT:
        n = {g: sum(r["exported"].get(k, {}).get("n", 0) for r in rows if r["p_id"][0] == g) for g in GROUP}
        pts = {g: sum(k in r["exported"] for r in rows if r["p_id"][0] == g) for g in GROUP}
        gaps = Counter()
        for r in rows:
            gaps.update(r["exported"].get(k, {}).get("gaps", {}))
        gaps.pop(0, None)
        mode = max(gaps, key=gaps.get) if gaps else None
        rec[k] = {"records": sum(n.values()), "adults": pts["a"], "children": pts["p"], "patients": sum(pts.values()),
                  "usual_min": mode, "usual_share": pct(gaps[mode], sum(gaps.values())) if mode else None}
    rec["any"] = {"records": sum(v["records"] for v in rec.values()),
                  "adults": sum(bool(r["exported"]) for r in rows if r["p_id"][0] == "a"),
                  "children": sum(bool(r["exported"]) for r in rows if r["p_id"][0] == "p")}
    R["exported"] = rec
    # SpO2: why it goes to no model
    has = lab.groupby("p_id")["has_spo2"].sum() if "has_spo2" in lab else pd.Series(dtype=float)
    R["spo2"] = {"records": rec["spo2"]["records"], "usual_min": rec["spo2"]["usual_min"],
                 "share_of_hr_records": pct(rec["spo2"]["records"], rec["hr"]["records"]),
                 "days_with": int(lab.get("has_spo2", pd.Series(dtype=float)).sum()),
                 "days_share": pct(int(lab.get("has_spo2", pd.Series(dtype=float)).sum()), len(lab)),
                 "patients_after_cleaning": int((has > 0).sum()),
                 "readings_after_cleaning": int(sum(r["stages"]["step3"]["spo2"] for r in rows))}
    # coverage
    cov = {}
    for key, sel in (("all", "ap"), ("adults", "a"), ("children", "p")):
        rs = [r for r in rows if r["p_id"][0] in sel and "cover" in r]
        c = {k: sum(r["cover"][k] for r in rs) for k in rs[0]["cover"]}
        fol = [r["cover"]["follow_days"] for r in rs]
        cov[key] = {"patients": len(rs), "wear_pct": pct(c["worn_min"], c["total_min"]),
                    "follow_median": float(np.median(fol)), "follow_min": int(min(fol)), "follow_max": int(max(fol)),
                    "days_12h_pct": pct(c["days_12h"], c["follow_days"]), "days_none_pct": pct(c["days_none"], c["follow_days"]),
                    **{f"{ch}_of_total": pct(c[f"{ch}_slots"] * w, c["total_min"]) for ch, w in SLOT.items()},
                    **{f"{ch}_of_wear": pct(c[f"{ch}_slots"], c[f"{ch}_worn_slots"]) for ch in SLOT},
                    **{f"{ch}_patients": sum(r["cover"][f"{ch}_n"] > 0 for r in rs) for ch in SLOT},
                    "asleep_of_wear": pct(c["asleep"], c["worn_min"]), "walking_of_wear": pct(c["walking"], c["worn_min"]),
                    **{f"{ch}_n": c[f"{ch}_n"] for ch in SLOT},
                    **{f"{ch}_{k}_pct": pct(c[f"{ch}_{k}"], c[f"{ch}_n"]) for ch in SLOT for k in ("asleep", "walking")},
                    "worn_minutes": c["worn_min"]}
    R["coverage"] = cov
    # readings in one patient-day, where the channel has any: what a day summary compresses
    day = pd.concat([r["day"] for r in rows if "day" in r], ignore_index=True)
    R["per_day"] = {k: {"median": float(day.loc[day[c] > 0, c].median()), "p90": float(day.loc[day[c] > 0, c].quantile(.9))}
                    for k, c in (("hr", "worn_min"), ("hrv", "hrv_n"), ("temp", "temp_n"),
                                 ("steps", "steps_min"), ("sleep", "sleep_min"))}
    lim = {k: sum(r["limits"][k] for r in rows) for k in rows[0]["limits"]}
    R["limits"] = {"hr_below_pct": pct(lim["hr_below"], lim["hr"]), "hr_above_pct": pct(lim["hr_above"], lim["hr"]),
                   "temp_below_pct": pct(lim["temp_below"], lim["temp"]), "temp_above_pct": pct(lim["temp_above"], lim["temp"]),
                   "ghost_chunks_pct": float(ghost.iat[0, 2]), "ghost_steps_pct": float(ghost.iat[0, 3])}
    R["window"] = {ch: {k: sum(r["window"][ch][k] for r in rows) for k in ("before", "same_minute", "within")} for ch in SLOT}
    R["after"] = {g: {"hr": int(f.at[3, "HR"]), "hrv": int(f.at[3, "HRV"]), "temp": int(f.at[3, "Temperature"]),
                      "rows": int(f.at[3, "rows"]), "patients": int(f.at[3, "patients"])}
                  for g, (f, _) in [("All", (flow, None)), *by_group.items()]}
    full = days.set_index("set").loc["Full cohort"]
    R["tasks"] = {k: int(full[k]) for k in ("scoreable days (valid HR)", "exacerbation days", "episodes",
                                             "exacerbation patients", "onset-eligible days", "onset positives (1-3 days)",
                                             "onset episodes (1-3 days)", "next-day onset positives", "next-day onset episodes")}
    t = splits.counts(roles).set_index("cohort")
    R["split"] = {"table": t.reset_index().to_dict("records"),
                  "adults": int((roles["p_id"].str[0] == "a").sum()), "children": int((roles["p_id"].str[0] == "p").sum())}
    return R


if __name__ == "__main__":
    main()
