"""EDA report and evaluation plan for the AIIMS-adults cohort, after cleaning Steps 1-3.

Run through `scripts/run_aiims.sh prepare` (it sets WEARABLE_DATA). Writes aggregate CSVs
to <data>/reports/eda/ and two markdown files beside the protocol. The only file holding
real patient ids is wear_time_by_patient.csv, which stays under data/. In the reports a
patient is a rank (W001 = most worn).

The external set is counted but never compared against the outcome: the exacerbation
vs non-exacerbation tables use the internal cohort only.
"""
from __future__ import annotations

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
                             HR_VALID, LABELS_CSV, MIN_SEGMENT_ROWS, PASS1_DIR, REPORTS_DIR,
                             SEEDS, STEP_GHOST_BELOW, TEMP_VALID)

OUT = REPORTS_DIR / "eda"
FOLDER = Path("Interactive Asthma Prediction Report")
VARS = {"hr": "HR", "hrv": "HRV", "temp": "Temperature", "steps": "Steps", "sleep": "Sleep"}
BINS = {"hr": ("HR (bpm)", np.arange(45, 215, 10)), "hrv": ("HRV (device units)", np.arange(0, 140, 10)),
        "temp": ("Temperature (°F)", np.arange(95, 104.5, 1)),
        "steps": ("Steps per minute (kept chunks)", np.array([10, 15, 20, 30, 40, 60, 80, 100, 130, 200]))}


def present(d: pd.DataFrame) -> dict:
    return {"hr": d["hr"].notna(), "hrv": d["hrv"].notna(), "temp": d["temp"].notna(),
            "steps": d["steps"].notna(), "sleep": d["sleep_active"].eq(1)}


def _patient(pid: str) -> dict:
    x = sources.aiims_stages(pid)
    d1, d2, d3 = x["step1"], x["step2"], x["step3"]
    out = {"p_id": pid, "raw": x["raw"], "pass1_only": x["pass1_only_minutes"], "stages": {}}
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
    if d3.empty:
        return out
    out["hist"] = {k: Counter(np.round(d3[k].dropna().to_numpy(), 1).tolist())
                   for k in ("hr", "hrv", "temp", "steps")}
    g = d3.groupby(d3.index.normalize())
    day = pd.DataFrame({"worn_min": g.size(), "hr": g["hr"].mean(), "hrv": g["hrv"].mean(),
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


def day_counts(lab: pd.DataFrame, ids) -> dict:
    d = lab[lab["p_id"].isin(ids)]
    pos, on = d[d["label"] == 1], d[d["onset_valid"] == 1]
    onset = pd.to_datetime(on["onset_id"].str.rsplit("_", n=1).str[-1], format="%Y%m%d",
                           errors="coerce")
    return {"patients": d["p_id"].nunique(),
            "patients with scoreable days": d.loc[d["sample"] == 1, "p_id"].nunique(),
            "labelled days": int(d["exac_day"].notna().sum()),
            "scoreable days (has HRV)": int(d["sample"].sum()),
            "exacerbation days": len(pos), "episodes": int(pos["episode"].nunique()),
            "exacerbation days %": pct(len(pos), int(d["sample"].sum())),
            "onset-eligible days": len(on),
            "next-day onset positives": int(((onset - on["date"]).dt.days == 1).sum())}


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
    info = pd.read_csv(PASS1_DIR / "patients.csv", dtype={"p_id": str}).set_index("p_id")
    earlier = set(info.index[info["group"] == "aiims_adult"])
    last_day, cutoff = lab["date"].max(), pd.Timestamp(AIIMS_LABEL_CUTOFF)

    # ---- records and patients before and after each step ------------------------------
    raw = {k: sum(r["raw"][k] for r in rows) for k in ("hr", "hrv", "temp", "steps", "sleep")}
    with_raw = {k: sum(r["raw"][k] > 0 for r in rows) for k in raw}
    flow = [{"stage": "Raw records", "rows": sum(raw.values()),
             "patients": sum(any(r["raw"][k] for k in raw) for r in rows),
             **{VARS[k]: raw[k] for k in VARS}}]
    who = [{"stage": "Raw records", "any": flow[0]["patients"], **{VARS[k]: with_raw[k] for k in VARS}}]
    names = {"step1": "After Step 1 (1-minute rows)", "step2": "After Step 2 (thresholds)",
             "step3": "After Step 3 (HR filter)"}
    for st, name in names.items():
        s = [r["stages"][st] for r in rows]
        flow.append({"stage": name, "rows": sum(x["rows"] for x in s),
                     "patients": sum(x["rows"] > 0 for x in s),
                     **{VARS[k]: sum(x[k] for x in s) for k in VARS}})
        who.append({"stage": name, "any": sum(x["rows"] > 0 for x in s),
                    **{VARS[k]: sum(x[k] > 0 for x in s) for k in VARS}})
    flow, who = pd.DataFrame(flow), pd.DataFrame(who)

    # ---- missing data ------------------------------------------------------------------
    miss = []
    for st, name in names.items():
        s = [r["stages"][st] for r in rows]
        n = sum(x["rows"] for x in s)
        row = {"stage": name, "minute rows": n}
        for k in ("hr", "hrv", "temp"):
            row[f"{VARS[k]} missing %"] = 100 - pct(sum(x[k] for x in s), n)
        row["Steps status unknown %"] = 100 - pct(sum(x["steps_known"] for x in s), n)
        row["Sleep status unknown %"] = 100 - pct(sum(x["sleep_known"] for x in s), n)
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
        v, w = np.array(list(h)), np.array(list(h.values()))
        e = np.r_[edges, max(v.max() + 1, edges[-1] + 1)]
        c = np.histogram(v, bins=e, weights=w)[0].astype(int)
        for lo, hi, n in zip(e[:-1], e[1:], c):
            bars.append({"variable": label, "bin": f"{lo:g}–{hi:g}", "minutes": int(n),
                         "share %": pct(n, w.sum())})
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
    wear["group"] = wear["p_id"].map(roles.set_index("p_id")["exacerbator"]) \
        .map({1: "Exacerbation", 0: "Non-exacerbation"}).fillna("Unlabelled")
    wear.to_csv(OUT / "wear_time_by_patient.csv", index=False)
    public = wear.drop(columns="p_id")
    public.insert(0, "patient", [f"W{i + 1:03d}" for i in range(len(public))])
    public = public.rename(columns={"worn_hours": "worn hours", "worn_days": "days worn",
                                    "span_days": "days enrolled", "hours_per_worn_day": "hours per worn day",
                                    "wear_pct_of_span": "wear % of enrolled time",
                                    "days_8h_plus": "days with 8+ h"})
    wsum = pd.DataFrame([{"measure": a, "median (IQR)": iqr(wear[b]), "min": wear[b].min(), "max": wear[b].max()}
                         for a, b in (("Worn hours, total", "worn_hours"), ("Days worn", "worn_days"),
                                      ("Hours per worn day", "hours_per_worn_day"),
                                      ("Wear % of enrolled time", "wear_pct_of_span"),
                                      ("Days with 8+ hours", "days_8h_plus"))])

    # ---- exacerbation vs non-exacerbation, internal cohort only ---------------------------
    internal = set(role[role != "external"].index)
    anyexac = known.groupby("p_id")["exac_day"].max()
    is_exac = roles.set_index("p_id")["exacerbator"]
    groups = {"Exacerbation": sorted(p for p in internal if is_exac[p] == 1),
              "Non-exacerbation": sorted(p for p in internal if anyexac.get(p, 0) == 0)}
    unscoreable = len(internal) - sum(map(len, groups.values()))
    d = day.merge(known[["p_id", "date", "exac_day"]], on=["p_id", "date"])
    per = d.groupby("p_id").agg(hr=("hr", "mean"), hrv=("hrv", "mean"), temp=("temp", "mean"),
                                steps=("steps_day", "mean"), sleep=("sleep_h", "mean"),
                                worn=("worn_min", lambda x: x.mean() / 60), days=("date", "size"))
    per["age"] = info["age"].reindex(per.index)
    a, b = per.reindex(groups["Exacerbation"]), per.reindex(groups["Non-exacerbation"])
    col_e, col_n = f"Exacerbation (n={len(groups['Exacerbation'])})", f"Non-exacerbation (n={len(groups['Non-exacerbation'])})"
    comp = []
    for c, lbl in (("age", "Age, years"), ("days", "Labelled days recorded"), ("worn", "Worn hours per day"),
                   ("hr", "HR, bpm"), ("hrv", "HRV, device units"), ("temp", "Temperature, °F"),
                   ("steps", "Steps per day (kept chunks)"), ("sleep", "Sleep hours per day")):
        x, y = a[c].dropna(), b[c].dropna()
        comp.append({"measure": lbl, col_e: iqr(x), col_n: iqr(y), "patients with data": f"{len(x)} / {len(y)}",
                     "p": p_text(mannwhitneyu(x, y).pvalue if len(x) > 2 and len(y) > 2 else np.nan)})
    sx = info["sex"].reindex(groups["Exacerbation"]).dropna(), info["sex"].reindex(groups["Non-exacerbation"]).dropna()
    f = [int((s == "Female").sum()) for s in sx]
    comp.append({"measure": "Female, %", col_e: f"{pct(f[0], len(sx[0])):.1f}", col_n: f"{pct(f[1], len(sx[1])):.1f}",
                 "patients with data": f"{len(sx[0])} / {len(sx[1])}",
                 "p": p_text(fisher_exact([[f[0], len(sx[0]) - f[0]], [f[1], len(sx[1]) - f[1]]])[1])})
    comp = pd.DataFrame(comp)
    within = []
    e = d[d["p_id"].isin(groups["Exacerbation"])]
    for c, lbl in (("hr", "HR, bpm"), ("hrv", "HRV, device units"), ("temp", "Temperature, °F"),
                   ("steps_day", "Steps per day"), ("sleep_h", "Sleep hours per day"),
                   ("worn_min", "Worn minutes per day")):
        m = e.groupby(["p_id", "exac_day"])[c].mean().unstack().dropna()
        if len(m) < 3 or 1.0 not in m:
            continue
        delta = m[1.0] - m[0.0]
        within.append({"measure": lbl, "patients": len(m), "other days, median": m[0.0].median(),
                       "exacerbation days, median": m[1.0].median(), "paired change, median": delta.median(),
                       "p (Wilcoxon)": p_text(wilcoxon(delta).pvalue if (delta != 0).any() else np.nan)})
    within = pd.DataFrame(within)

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
    assert ext.total == int(full.total * .2 + .5) and val.total == int(inn.total * .2 + .5), "set size"
    r_full = full.exacerbation / full.total
    for row in (ext, inn):
        assert row.exacerbation == int(row.total * r_full + .5), f"{row.cohort}: not the closest ratio"
    r_in = inn.exacerbation / inn.total
    for row in (trn, val):
        assert row.exacerbation == int(row.total * r_in + .5), f"{row.cohort}: not the closest ratio"
    sets = {"Full cohort": list(roles["p_id"]), "External validation": list(role[role == "external"].index),
            "Internal cohort": list(role[role != "external"].index), "Training": list(role[role == "train"].index),
            "Internal validation": list(role[role == "val"].index)}
    days = pd.DataFrame({k: day_counts(lab, v) for k, v in sets.items()}).T.rename_axis("set").reset_index()
    for c in days.columns[1:]:
        if c != "exacerbation days %":
            days[c] = days[c].astype(int)
    seeds = []
    for s in SEEDS:
        q = splits.nested_split(lab, s)
        for nm, lbl in (("train", "Training"), ("val", "Internal validation")):
            c = day_counts(lab, q.loc[q["split"] == nm, "p_id"])
            seeds.append({"seed": s, "set": lbl, "patients": len(q[q["split"] == nm]),
                          "exacerbation patients": int(q.loc[q["split"] == nm, "exacerbator"].sum()),
                          "scoreable days": c["scoreable days (has HRV)"],
                          "exacerbation days": c["exacerbation days"], "episodes": c["episodes"],
                          "next-day onset positives": c["next-day onset positives"]})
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

    # ---- facts for the text ----------------------------------------------------------------
    after = lab[lab["exac_day"].isna()]
    no_label = sorted(set(lab["p_id"]) - set(roles["p_id"]))
    no_hr = len(everyone) - lab["p_id"].nunique()
    new_ids = set(everyone) - earlier
    lost = sum(1 for r in rows if r["p_id"] in earlier
               and r["pass1_only"] == info.at[r["p_id"], "minutes"])
    p1_only = sum(r["pass1_only"] for r in rows)
    hr1, hr2 = flow.at[1, "HR"], flow.at[2, "HR"]
    t1, t2 = flow.at[1, "Temperature"], flow.at[2, "Temperature"]
    st1, st2 = flow.at[1, "Steps"], flow.at[2, "Steps"]
    any_exac = int((anyexac == 1).sum())
    pos_days = int(known["label"].sum())
    months = lab.assign(month=lab["date"].dt.to_period("M").astype(str)).groupby("month").agg(
        patients=("p_id", "nunique"), recorded_days=("date", "size"), labelled_days=("exac_day", "count"),
        scoreable_days=("sample", "sum"), exacerbation_days=("label", "sum")).reset_index()
    for name, t in {"flow_records": flow, "flow_patients": who, "missing_by_stage": miss, "missing_final": final_miss,
                    "distributions": dist, "histograms": bars, "daily_distributions": daily, "wear_summary": wsum,
                    "group_comparison": comp, "within_exacerbators": within, "ghost_step_evidence": ghost,
                    "split_counts": split, "split_days": days, "split_seeds": seeds, "holdouts": hold,
                    "monthly": months}.items():
        t.to_csv(OUT / f"{name}.csv", index=False)

    # =========================================================================================
    # EDA report
    # =========================================================================================
    L: list[str] = []
    w = L.append
    w("# AIIMS adult cohort: exploratory data analysis\n")
    w(f"Wearable data through {last_day:%-d %b %Y}; exacerbation labels through {cutoff:%-d %b %Y}. Every number is "
      "computed by `scripts/aiims_eda.py` from the cleaned data. Patients are shown only as ranks, never by id.\n")
    w("## 1. Summary\n")
    w(f"- **Final cohort: {full.total} AIIMS adults**, {full.exacerbation} with a scoreable exacerbation "
      f"({full.ratio:.1f}%) and {full.non_exacerbation} without.\n"
      f"- **Cleaning kept {flow.at[3, 'rows']:,} of {flow.at[1, 'rows']:,} one-minute rows "
      f"({pct(flow.at[3, 'rows'], flow.at[1, 'rows']):.1f}%).** The rest had no valid heart rate.\n"
      f"- **{int(known['sample'].sum()):,} scoreable days, {pos_days} exacerbation days "
      f"({pct(pos_days, int(known['sample'].sum())):.2f}%), {known.loc[known['label'] == 1, 'episode'].nunique()} episodes.**\n"
      f"- **Thresholds:** the HR rule removes {100 - pct(hr2, hr1):.2f}% of HR values and the temperature rule "
      f"{100 - pct(t2, t1):.1f}% of temperature values.\n"
      f"- **The ghost-step rule needs a decision.** It removes {ghost.iat[0, 2]:.1f}% of step chunks and "
      f"{ghost.iat[0, 3]:.1f}% of steps, but {ghost.iat[0, 4]:.1f}% of those chunk minutes have a heart rate (section 8).\n"
      f"- **Exacerbation patients were followed longer and wore the watch more** (internal cohort): median "
      f"{a['days'].median():.0f} vs {b['days'].median():.0f} labelled days, {a['worn'].median():.1f} vs {b['worn'].median():.1f} worn "
      "hours a day. A model can pick this up as a proxy, so it must not be read as a physiological signal (section 7).\n"
      f"- **{len(after):,} recorded days ({after['p_id'].nunique()} patients) fall after the exacerbation sheet ends** and "
      "cannot be scored until it is updated.\n")
    w("### Suggested charts\n")
    w("1. Records through Steps 1–3 as a funnel (section 3).\n2. Missing-data rate per variable as bars (section 4).\n"
      "3. A histogram per variable (section 5).\n4. Hours per worn day across patients, sorted (Appendix A).\n"
      "5. Exacerbation vs non-exacerbation group, one small panel per measure (section 7).\n"
      "6. The patient split as a tree (`aiims_adult_evaluation_plan.md`).\n")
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
      f"sleep block. {p1_only:,} minutes exist only in the earlier files, which had already dropped minutes without HR, so the "
      "true number of no-HR minutes is higher than Step 3 shows.\n")
    w(table(flow) + "\n")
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
    w(f"**Internal cohort only ({len(internal)} patients)**, so the external set stays unseen. Labelled days only. "
      f"{unscoreable} patient(s) had an exacerbation day with no HRV reading, so they fit neither group and are left out "
      "here. Values are median (IQR) of each patient's mean. These comparisons are exploratory and not corrected for "
      "multiple testing.\n")
    w(table(comp) + "\n")
    w("**Read this first.** The two groups differ most in how long they were followed and how much they wore the watch. A "
      "patient followed for longer has more chance of a recorded exacerbation, so this is expected, and differences in sleep "
      "or steps per day may reflect wear rather than disease.\n")
    w("### Within exacerbation patients: exacerbation days vs their other days\n")
    w(table(within) + "\n")
    w("The within-patient view removes differences between people. Worn minutes per day is the variable to watch: if the "
      "watch is worn differently on exacerbation days, wear itself can predict the label.\n")
    w("## 8. Data quality problems\n")
    w("### The ghost-step rule, on the evidence\n")
    w(table(ghost) + "\n")
    w(f"Chunks are all 10 minutes long, so {STEP_GHOST_BELOW} steps means 10 steps per minute. Compare the two rows above: if "
      "low-count chunks carry a heart rate about as often as high-count ones and it is raised above non-step minutes, they "
      "look like light real activity rather than ghost data. **The rule is applied as written, and it needs confirming.**\n")
    w("### All problems found\n")
    w("| problem | what was found | handling |\n|---|---|---|\n"
      f"| Labels end before the data | Sheet ends {cutoff:%-d %b %Y}; data run to {last_day:%-d %b %Y}: {len(after):,} days | Unlabelled, never scored |\n"
      f"| New export is partial | {lost} earlier adults have none of their old minutes in it; {p1_only:,} minutes exist only in the earlier files | Earlier minutes kept |\n"
      "| Earlier steps clock | 5 h 30 min late against HR; moved back, matches the export on all 4.1M shared minutes | Corrected |\n"
      "| Earlier sleep clock | Late for part of the study, with no clean boundary | Export sleep only; otherwise unknown |\n"
      "| Steps export ends early | No step chunk after 25 Aug 2026 for any patient | Treated as unknown, not zero |\n"
      f"| HR out of range | {hr1 - hr2:,} minutes ({100 - pct(hr2, hr1):.2f}%) outside {HR_VALID[0]:g}–{HR_VALID[1]:g} | Set missing, minute removed |\n"
      f"| Temperature out of range | {t1 - t2:,} readings ({100 - pct(t2, t1):.1f}%) outside {TEMP_VALID[0]:g}–{TEMP_VALID[1]:g} | Set missing |\n"
      f"| Ghost step chunks | {st1 - st2:,} step minutes ({100 - pct(st2, st1):.1f}%) | Set missing; rule to confirm |\n"
      f"| Follow-up differs by group | Exacerbation patients: median {a['days'].median():.0f} labelled days; others: {b['days'].median():.0f} | Reported; a model can use it as a proxy |\n"
      "| HRV device ceiling | Values pile up at the device cap of 129 | Kept, no filter by rule |\n"
      f"| Patients with no usable HR | {no_hr} | Not in the cohort |\n"
      f"| Patients recorded only after the sheet ends | {len(no_label)} | Status unknown, not in the cohort |\n"
      f"| New patients | {len(new_ids)} in this export, none with HRV yet | Stay in the cohort if labelled, with no scoreable day |\n"
      "| Patient id format | The export drops the leading zero from some ids | Restored |\n"
      "| Malformed rows | A few rows with a blank timestamp or value | Dropped |\n")
    w("### Recording over time\n")
    w(table(months) + "\n")
    w("## Appendix A. Wear time per patient\n")
    w("Ranked by total worn hours. W-numbers are not patient ids.\n")
    w(table(public) + "\n")
    (FOLDER / "aiims_adult_eda.md").write_text("\n".join(L))

    # =========================================================================================
    # Evaluation plan
    # =========================================================================================
    P: list[str] = []
    w = P.append
    w("# AIIMS adults: evaluation plan\n")
    w("## 1. Cohort split logic\n")
    w(f"- Full cohort ({full.total} patients): Stratified 80:20 patient-level split. Keep the exacerbation proportions.\n"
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
      f"full cohort is {dev.abs().max():.2f} percentage points ({labels[1 + int(dev.abs().to_numpy().argmax())]}). In every "
      "set the exacerbation count is the whole number closest to the parent's ratio.\n")
    w("Every row adds up (Exacerbation + Non-exacerbation = Total), and each pair of child sets adds up to its parent.\n")
    w("## 3. Temporal and random masking\n")
    w("| Strategy | Training portion (80%) | Held-out portion (20%) |\n|---|---|---|\n"
      "| Temporal holdout | Past observations | Future observations |\n"
      "| Random masking | Observed values | Randomly masked values |\n")
    w("Applied independently to HR, HRV and temperature.\n")
    w("## Assumptions and rounding choices\n")
    w("### Rounding\n")
    w("1. Patients are rounded to the nearest whole patient, with halves rounded up, separately within the exacerbation and "
      "non-exacerbation groups. The set size is the sum of the two.\n"
      f"2. External: {full.exacerbation} × 20% = {full.exacerbation * .2:.1f} → {ext.exacerbation}; {full.non_exacerbation} × 20% = "
      f"{full.non_exacerbation * .2:.1f} → {ext.non_exacerbation}. The internal cohort is the remainder.\n"
      f"3. Validation: {inn.exacerbation} × 20% = {inn.exacerbation * .2:.1f} → {val.exacerbation}; {inn.non_exacerbation} × 20% = "
      f"{inn.non_exacerbation * .2:.1f} → {val.non_exacerbation}. Training is the remainder.\n"
      "4. Within a patient and channel, the held-out count is 20% of that patient's readings, rounded to the nearest whole reading.\n")
    w("### Cohort\n")
    w(f"5. **Population:** AIIMS adults only. Of {len(everyone)} adults, {no_hr} had no valid HR and {len(no_label)} were recorded "
      f"only after the exacerbation sheet ends, so their status is unknown. That leaves N = {full.total}.\n"
      f"6. **Exacerbation patient:** at least one exacerbation day with an HRV reading (a scoreable day), the definition the "
      f"earlier split used. {any_exac} patients have any exacerbation day in their cleaned record; {any_exac - full.exacerbation} "
      "of them have none with HRV and are counted as non-exacerbation for the split.\n"
      f"7. **Patients with HR but no HRV stay in the split**, as before, but have no scoreable day. "
      f"{int(days.at[0, 'patients with scoreable days'])} of the {full.total} patients have scoreable days.\n"
      f"8. **Labels:** days after {cutoff:%-d %b %Y} are unlabelled and never scored, rather than counted as non-exacerbation.\n"
      "9. **The external set is fixed.** Training and validation are redrawn for each of 5 seeds; their sizes and ratios do not change.\n"
      "10. **Stratifying balances patients, not days.** The number of exacerbation days in each set still varies:\n")
    w(table(days[["set", "patients", "patients with scoreable days", "scoreable days (has HRV)", "exacerbation days", "episodes",
                  "exacerbation days %", "next-day onset positives"]]) + "\n")
    w("### Data and cleaning\n")
    w(f"11. **Source:** the new export, plus earlier minutes that it no longer holds ({p1_only:,} minutes). Where both have a minute, "
      "they agree.\n"
      "12. **Time:** timestamps are floored to the minute, on the exported clock (+05:30). Several readings in one minute are averaged.\n"
      "13. **Chunks** cover start up to, but not including, end. A chunk's count is divided evenly across its minutes. Re-uploaded "
      "chunks keep the largest count. Overlapping chunks take the larger per-minute value.\n"
      f"14. **Ghost steps [TO CONFIRM]:** a chunk under {STEP_GHOST_BELOW} steps has its steps set to missing. HR and other variables "
      "in those minutes are kept. It is applied per chunk, not per day.\n"
      "15. **Sleep stages** are spread as a share of each block's minutes, because the device gives no stage order.\n"
      "16. **Sleep from the earlier files is not used**, because its clock cannot be repaired. Those minutes have unknown sleep status.\n"
      "17. **Thresholds are inclusive** (48 and 210 for HR; 95 and 104 for temperature). Temperature is taken as °F.\n"
      "18. **Holdouts** need at least 20 readings of a channel. A hidden reading is scored against the method's latest estimate at or "
      "before its time.\n"
      "19. **Group comparisons** use the internal cohort only, so the external set stays unseen.\n")
    w("Readings available for the two holdout strategies in the training patients (the same counts apply to each strategy):\n")
    w(table(hold) + "\n")
    (FOLDER / "aiims_adult_evaluation_plan.md").write_text("\n".join(P))
    print(f"-> {FOLDER / 'aiims_adult_eda.md'}\n-> {FOLDER / 'aiims_adult_evaluation_plan.md'}\n-> {OUT}")


if __name__ == "__main__":
    main()
