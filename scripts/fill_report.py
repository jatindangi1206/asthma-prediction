"""Fill the protocol page (`Asthma Prediction Report.html`) with the current numbers.

    WEARABLE_DATA=data/aiims .venv/bin/python scripts/fill_report.py

The page is a Claude Design bundle: its markup and logic sit as one JSON string inside
`<script type="__bundler/template">`. This script edits that string, starting every time
from the untouched original (<data>/reports/report_template.html), so it can be rerun
after every `scripts/run_aiims.sh prepare`. Numbers come from <data>/reports/eda/
(`scripts/aiims_eda.py`); `model_inputs.json` holds the columns each path hands to the
models, counted on real `join` tables. Every edit must hit exactly once, so a changed
template stops the script instead of being half-filled.

An edit made in Claude Design to the published page is lost on the next fill: make it in
the template too.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wearable.config import REPORTS_DIR  # noqa: E402
from wearable.steps.join import WEAR  # noqa: E402

EDA = REPORTS_DIR / "eda"
TEMPLATE = REPORTS_DIR / "report_template.html"
OUT = Path("Asthma Prediction Report.html")

R = json.loads((EDA / "report_numbers.json").read_text())
SEEDS = pd.read_csv(EDA / "split_seeds.csv")
HOLD = pd.read_csv(EDA / "holdouts.csv").set_index("signal")
COLS = json.loads((EDA / "model_inputs.json").read_text())
SUMMARY = REPORTS_DIR / "experiments" / "holdout_summary.csv"

C, A, P = R["cohort"]["all"], R["cohort"]["adults"], R["cohort"]["children"]
V, VA, VP = R["coverage"]["all"], R["coverage"]["adults"], R["coverage"]["children"]
T, L, X, W = R["tasks"], R["limits"], R["exported"], R["window"]
SP = {r["cohort"].split(" (")[0]: r for r in R["split"]["table"]}
full, ext, inn, trn, val = (SP[k] for k in ("Full cohort", "External validation", "Internal cohort",
                                            "Training", "Internal validation"))
s0 = SEEDS[SEEDS["seed"] == SEEDS["seed"].min()].set_index("set")
k = lambda v: f"{v / 1e3:,.0f} k"
M = lambda v: f"{v / 1e6:.2f} M"
f1 = lambda v: f"{v:.1f}"
ratio = lambda r: r["exacerbation"] / r["non_exacerbation"]
no_hr = C["patients"] - C["valid_hr"]
no_folder = C["patients"] - C["watch_folders"]

h = TEMPLATE.read_text(encoding="utf-8")
m = re.search(r'(<script type="__bundler/template">)(.*?)(</script>)', h, re.S)
tpl = json.loads(m.group(2))


def sub(old, new, count=1):
    global tpl
    c = tpl.count(old)
    assert c == count, f"{c} hits (want {count}) for: {old[:90]!r}"
    tpl = tpl.replace(old, new)


def cut(start, end, new):
    """Replace from `start` up to and including `end`."""
    global tpl
    a = tpl.index(start)
    b = tpl.index(end, a) + len(end)
    tpl = tpl[:a] + new + tpl[b:]


# ---------------- no patient identifiers on a page that may be shared ----------------
sub("1 sex, 2 ages not recorded · A118 no data", "1 sex, 2 ages not recorded · 1 with no watch data")
sub(">P012 no data<", ">1 with no watch data<")
sub("<code>a001_20251203</code>", "<code>&lt;patient&gt;_&lt;YYYYMMDD&gt;</code>")

# ---------------- hero ----------------
sub('line-height:1">198</div>', f'line-height:1">{C["valid_hr"]}</div>')
sub('line-height:1">119</div>', f'line-height:1">{C["episodes"]}</div>')
sub('color:#E0715A">570</div>', f'color:#E0715A">{C["episode_days"]}</div>')

# ---------------- objective ----------------
sub("every patient-day with valid HR — 340 exacerbation days, 67 episodes, 48 patients",
    f"every patient-day with valid HR — {T['scoreable days (valid HR)']:,} days, {T['exacerbation days']} of them "
    f"exacerbation days, in {T['episodes']} episodes from {T['exacerbation patients']} patients")
sub("the same days — positive when one of the 67 episodes starts within H days",
    f"{T['onset-eligible days']:,} of the same days (not inside an episode, not a patient’s last 3) — positive when "
    f"an episode starts within H days: {T['next-day onset positives']} days for the next day, "
    f"{T['onset positives (1-3 days)']} within 3")

# ---------------- cohort table ----------------
sub('text-align:right;">570</sc-raw-td>', f'text-align:right;">{C["episode_days"]}</sc-raw-td>')
sub('text-align:right;">231</sc-raw-td>', f'text-align:right;">{A["episode_days"]}</sc-raw-td>')
sub('text-align:right;">339</sc-raw-td>', f'text-align:right;">{P["episode_days"]}</sc-raw-td>')
sub('text-align:right;">207</sc-raw-td><sc-raw-td style="padding:9px 6px;border-bottom:1px solid #DCD6C8;text-align:right;">—</sc-raw-td>',
    f'text-align:right;">{C["watch_folders"]}</sc-raw-td><sc-raw-td style="padding:9px 6px;border-bottom:1px solid #DCD6C8;'
    f'text-align:right;">{C["age_min"]:.0f}–{C["age_max"]:.0f} · median {C["age_median"]:.0f}</sc-raw-td>')
sub('line-height:1">236 d</div>', f'line-height:1">{VA["follow_median"]:g} d</div>')
sub("adults · median follow-up, first to last record (1–407)",
    f"adults · median follow-up, first to last valid-HR minute ({VA['follow_min']}–{VA['follow_max']})")
sub('line-height:1">283.5 d</div>', f'line-height:1">{VP["follow_median"]:g} d</div>')
sub("paediatrics · median follow-up (62–394)", f"paediatrics · median follow-up ({VP['follow_min']}–{VP['follow_max']})")
sub('line-height:1">26 % · 19 %</div>', f'line-height:1">{VA["days_12h_pct"]:.0f} % · {VP["days_12h_pct"]:.0f} %</div>')
sub('line-height:1">41 %</div>', f'line-height:1">{V["days_none_pct"]:.0f} %</div>')
sub("days with no valid HR, both groups", "days with no valid HR, both groups, between first and last valid-HR minute")
sub("records from Oct 2025 to Nov 2026 · episode list ends 24 Nov 2026",
    f"watch data to {pd.Timestamp(R['data_through']):%-d %b %Y} · episode list ends "
    f"{pd.Timestamp(R['labels_through']):%-d %b %Y} · an episode’s days run from its first to its last date, "
    f"both included (the sheet’s End − Start gives {R['episodes']['days_end_minus_start']}, which counts a "
    "one-day episode as 0)")

# ---------------- records table ----------------
for key, old in (("hr", "1 min · 97.3 %"), ("hrv", "10 min · 85.3 %"), ("temp", "15 min · 40.3 %"),
                 ("spo2", "100 min · 34.9 %"), ("steps", "10 min · 30.8 %"), ("sleep", "120 min · 24.9 %")):
    sub(old, f"{X[key]['usual_min']} min · {X[key]['usual_share']:.1f} %")
sub("<span style=\"font-family:'Geist',sans-serif\">Real-time temp + HR</span>",
    "<span style=\"font-family:'Geist',sans-serif\">Real-time temp + HR</span>"
    "<div style=\"font-size:10px;color:#9A978F;margin-top:3px\">spot checks · not used</div>")
sub("<span style=\"font-family:'Geist',sans-serif\">SpO2</span>",
    "<span style=\"font-family:'Geist',sans-serif\">SpO2</span>"
    "<div style=\"font-size:10px;color:#9A978F;margin-top:3px\">too sparse · not used</div>")
sub("share: intervals between records at the usual spacing",
    "share: intervals between records at the usual spacing · the study uses this export only")

# ---------------- coverage panel ----------------
grp = f">{C['valid_hr']}</b> patients · adults {A['valid_hr']} · paed. {P['valid_hr']}"
sub('>198</b> patients · adults 127 · paed. 71<br>with valid HR', grp + "<br>with valid HR")
sub('>198</b> patients · adults 127 · paed. 71</div>', grp + "</div>")
wear = f1(V["wear_pct"])
sub("flex:23.9;", f"flex:{wear};", 2)
sub("flex:76.1;", f"flex:{f1(100 - V['wear_pct'])};", 2)
sub(">23.9 %</b>", f">{wear} %</b>"); sub(">23.9 %</div>", f">{wear} %</div>")
sub(">76.1 %</b>", f">{f1(100 - V['wear_pct'])} %</b>")
sub(">148</b> patients · adults — · paed. —<br>with valid HR · 182 with any HRV record (116 · 66)",
    f">{V['hrv_patients']}</b> patients · adults {VA['hrv_patients']} · paed. {VP['hrv_patients']}<br>with HRV after "
    f"cleaning · {X['hrv']['patients']} with any HRV record ({X['hrv']['adults']} · {X['hrv']['children']})")
sub("flex:13.1;", f"flex:{f1(V['hrv_of_total'])};"); sub(">13.1 %</div>", f">{f1(V['hrv_of_total'])} %</div>")
sub("flex:86.9;", f"flex:{f1(100 - V['hrv_of_total'])};")
sub("flex:48;background:#C8432B;min-width:0", f"flex:{f1(V['hrv_of_wear'])};background:#C8432B;min-width:0")
sub(">48 %</div>", f">{V['hrv_of_wear']:.0f} %</div>")
sub("flex:52;", f"flex:{f1(100 - V['hrv_of_wear'])};"); sub(">no HRV 52 %</div>", f">no HRV {100 - V['hrv_of_wear']:.0f} %</div>")
sub(">201</b> patients · adults 128 · paed. 73<br>with any temperature record",
    f">{V['temp_patients']}</b> patients · adults {VA['temp_patients']} · paed. {VP['temp_patients']}<br>with temperature "
    f"after cleaning · {X['temp']['patients']} with any record ({X['temp']['adults']} · {X['temp']['children']})")
sub("flex:19.4;", f"flex:{f1(V['temp_of_total'])};"); sub(">19.4 %</div>", f">{f1(V['temp_of_total'])} %</div>")
sub("flex:80.6;", f"flex:{f1(100 - V['temp_of_total'])};")
sub("flex:66;", f"flex:{f1(V['temp_of_wear'])};"); sub(">66 %</div>", f">{V['temp_of_wear']:.0f} %</div>")
sub("flex:34;", f"flex:{f1(100 - V['temp_of_wear'])};"); sub(">no temp 34 %</div>", f">no temp {100 - V['temp_of_wear']:.0f} %</div>")
for old, new in ((24.5, V["asleep_of_wear"]), (12.4, V["walking_of_wear"]),
                 (63.1, 100 - V["asleep_of_wear"] - V["walking_of_wear"])):
    sub(f"flex:{old};", f"flex:{f1(new)};"); sub(f">{old} %</b>", f">{f1(new)} %</b>")
sub("507 k valid HRV records", f"{k(V['hrv_n'])} valid HRV records")
for old, new in ((6.7, V["hrv_asleep_pct"]), (15.2, V["hrv_walking_pct"]),
                 (78.1, 100 - V["hrv_asleep_pct"] - V["hrv_walking_pct"])):
    sub(f"flex:{old};", f"flex:{f1(new)};"); sub(f">{old} %</b>", f">{f1(new)} %</b>")
sub("554 k valid temperature readings", f"{k(V['temp_n'])} valid temperature readings")
for old, new in ((28.9, V["temp_asleep_pct"]), (16.4, V["temp_walking_pct"]),
                 (54.7, 100 - V["temp_asleep_pct"] - V["temp_walking_pct"])):
    sub(f"flex:{old};", f"flex:{f1(new)};"); sub(f">{old} %</b>", f">{f1(new)} %</b>")
sub("A reading is valid only near a valid HR minute.",
    "A reading is kept only in a minute that has a valid HR (Step 3, decided 2 Dec 2026). The shaded windows were a "
    f"proposal and are not used: they would keep {k(W['hrv']['within'])} of {k(W['hrv']['before'])} HRV readings instead "
    f"of {k(W['hrv']['same_minute'])}.")
sub("▮ valid HR minute · shaded = window", "▮ valid HR minute (the rule) · shaded = the window not used")

# ---------------- the inputs section: what the code really hands over ----------------
sub("<b style=\"font-weight:500\">All variables go to every model.</b> A path changes only HR and HRV.",
    "<b style=\"font-weight:500\">Every model gets one day table from <code>join</code>.</b> A path changes only "
    "the HR and HRV block. SpO2 goes to no model. Path 8 gets HRV, HR and temperature only; path 10, those and steps and sleep.")
GRID = "display:grid;grid-template-columns:minmax(120px,170px) minmax(200px,1fr) 70px;gap:0 20px"
sub('<div style="display:grid;grid-template-columns:minmax(140px,260px) minmax(200px,1fr);gap:0 20px;font-family:\'Geist Mono\',monospace;font-size:11px;color:#5E626B;text-transform:uppercase;letter-spacing:.08em;padding-bottom:8px;border-bottom:1px solid #15171C"><span>variable</span><span>into model, per day</span></div>',
    f'<div style="font-family:\'Geist Mono\',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#5E626B;margin-bottom:12px">Path 1 · the base day table · read from the code (<code>steps/join.py</code>)</div>'
    f'<div style="{GRID};font-family:\'Geist Mono\',monospace;font-size:11px;color:#5E626B;text-transform:uppercase;letter-spacing:.08em;padding-bottom:8px;border-bottom:1px solid #15171C"><span>channel</span><span>columns per day</span><span style="text-align:right">columns</span></div>')
sub('<div style="display:grid;grid-template-columns:minmax(140px,260px) minmax(200px,1fr);gap:0 20px;align-items:center;padding:12px 0;border-bottom:1px solid #DCD6C8;font-size:13px">\n          <code style="justify-self:start">{{ v.name }}</code>\n          \n          <span style="color:#3A3D44;line-height:1.4">{{ v.gets }}</span>\n        </div>',
    f'<div style="{GRID};align-items:center;padding:12px 0;border-bottom:1px solid #DCD6C8;font-size:13px">\n          <code style="justify-self:start">{{{{ v.name }}}}</code>\n          <span style="color:#3A3D44;line-height:1.4">{{{{ v.gets }}}}</span>\n          <span style="font-family:\'Geist Mono\',monospace;text-align:right">{{{{ v.n }}}}</span>\n        </div>')
PGRID = "display:grid;grid-template-columns:minmax(110px,150px) minmax(220px,1.4fr) minmax(160px,1fr) 90px;gap:0 18px"
NOTE = "font-family:'Geist Mono',monospace;font-size:11px;color:#5E626B;margin-top:10px;line-height:1.6"
paths_block = (
    f'<div style="{NOTE}">minute_diff = minutes since the channel’s previous reading · n_rows = readings that day '
    '(for HR: minutes worn) · × X days: every column repeats for each day of the window (_d0 … _d6) · '
    f'{len(COLS["1 raw|days=1"])} columns at 1 day, {len(COLS["1 raw|days=7"])} at 7</div></div>'
    '<div style="background:#FBFAF6;border:1px solid #DCD6C8;padding:24px 28px;margin-top:20px">'
    '<div style="font-family:\'Geist Mono\',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#5E626B;margin-bottom:12px">What each path hands to the models · counted on real patients</div>'
    f'<div style="{PGRID};font-family:\'Geist Mono\',monospace;font-size:11px;color:#5E626B;text-transform:uppercase;letter-spacing:.08em;padding-bottom:8px;border-bottom:1px solid #15171C"><span>path</span><span>HR &amp; HRV block, per signal, per day</span><span>everything else</span><span style="text-align:right">columns 1 d · 7 d</span></div>'
    '<sc-for list="{{ pathIn }}" as="r" hint-placeholder-count="8">'
    f'<div style="{PGRID};align-items:start;padding:12px 0;border-bottom:1px solid #DCD6C8;font-size:13px;line-height:1.45">'
    '<span><b style="font-weight:500">{{ r.n }}</b> <span style="color:#5E626B">{{ r.title }}</span></span>'
    '<span style="color:#3A3D44">{{ r.hr }}</span><span style="color:#3A3D44">{{ r.rest }}</span>'
    '<span style="font-family:\'Geist Mono\',monospace;text-align:right">{{ r.cols }}</span></div></sc-for>'
    f'<div style="{NOTE}">How the classifiers read the table · xgboost, catboost: every column as given, a blank '
    'goes down a learned branch · rnn, lstm: the days of the window are the time steps; each column scaled by its '
    'largest training value, plus a “present” flag, blanks set to 0 · mantis_clf: only the HRV, HR and temperature '
    'series of path 8 · always_no: nothing. Training and testing get the same columns; only the patients differ.</div>'
    f'<div style="{NOTE}"><b style="color:#15171C;font-weight:500">Why SpO2 is left out.</b> The export holds '
    f'{R["spo2"]["records"]:,} SpO2 records — {R["spo2"]["share_of_hr_records"]:.2f} % as many as heart rate — usually '
    f'one every {R["spo2"]["usual_min"]} min. After cleaning, {R["spo2"]["readings_after_cleaning"]} readings remain, in '
    f'{R["spo2"]["patients_after_cleaning"]} patients, on {R["spo2"]["days_share"]:.1f} % of the scored days. A day '
    'feature that is blank on more than 99 % of days cannot describe a day, and its presence would mark the few '
    'patients who used a spot check rather than anything about their breathing.</div>'
    f'<div style="{NOTE}"><b style="color:#15171C;font-weight:500">How much a day summary keeps.</b> One patient-day '
    f'holds a median of {R["per_day"]["hr"]["median"]:.0f} HR minutes, {R["per_day"]["hrv"]["median"]:.0f} HRV readings, '
    f'{R["per_day"]["temp"]["median"]:.0f} temperatures, {R["per_day"]["steps"]["median"]:.0f} walking minutes and '
    f'{R["per_day"]["sleep"]["median"]:.0f} sleep minutes, each with its time. Paths 1–8 give a model 26 numbers about that '
    'day’s physiology: the time and the order of the readings are gone. Path 9 keeps the shape of the day (hourly; '
    'asleep, at rest, walking); path 10 gives the models the series itself, 2,016 five-minute points a channel.</div>')
sub('</sc-for>\n    </div>\n    <div style="margin-top:16px;padding:18px 22px;background:#E8E3D6;font-size:14px;line-height:1.55"><span style="font-family:\'Geist Mono\',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#5E626B;margin-right:10px">Sleep stages</span>Light, deep and almost-awake minutes per record. REM = record length − (L + D + A). No stage timing.</div>',
    '</sc-for>\n    ' + paths_block + '\n    <div style="margin-top:16px;padding:18px 22px;background:#E8E3D6;font-size:14px;line-height:1.55"><span style="font-family:\'Geist Mono\',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#5E626B;margin-right:10px">Sleep stages</span>Light, deep and almost-awake minutes per record, spread evenly over the record’s minutes. REM = record length − (L + D + A). No stage timing. A day gets the minutes in each stage; its “bouts” column is the minutes with any sleep record, the same for all three stages.</div>')

# ---------------- processing ----------------
sub("· 0.10 % below, 0.0 % above", f"· {L['hr_below_pct']:.2f} % below, {L['hr_above_pct']:.2f} % above")
sub("· 21.9 % below, 0.19 % above", f"· {L['temp_below_pct']:.1f} % below, {L['temp_above_pct']:.2f} % above")
sub("· 47.3 % of records, 11.5 % of steps", f"· {L['ghost_chunks_pct']:.1f} % of records, {L['ghost_steps_pct']:.1f} % of steps")
sub('>to decide</span>', '>decided: applied</span>')
sub("A minute without valid HR is removed. HRV fills its 10 minutes.",
    "A minute without valid HR is removed, with every value in it. An HRV or temperature reading stays only if "
    "its own minute has valid HR.")
Af, Aa, Ap = R["after"]["All"], R["after"]["Adults"], R["after"]["Children"]
cut("9.23 M</span>", "temperature readings.",
    f"{M(Af['hr'])}</span> valid HR minutes (adults {M(Aa['hr'])} · paed. {M(Ap['hr'])}) · "
    f"<span style=\"font-family:'Geist Mono',monospace\">{k(Af['hrv'])}</span> HRV records · "
    f"<span style=\"font-family:'Geist Mono',monospace\">{k(Af['temp'])}</span> temperature readings.")
sub(">Gap filling · interpolation test<", ">Gap filling · holdout test, training patients only<")
tpl = tpl.replace("1 · CHUNK", "1 · SELECT", 1).replace("2 · MASK", "2 · HIDE", 1)
sub("Split each patient’s series at long gaps.", "Training patients only. A channel needs 20 or more readings.")
sub("Hide about 20 % of each chunk in contiguous blocks. Keep the originals as truth. Repeat with new seeds.",
    "Temporal: the last 20 % of the patient’s readings. Masking: a random 20 %. Lookahead: cut at 25, 50 and 75 % "
    "and add 0 h … 30 days of later data.")
sub("Give the same masked data, at the same masked times, to all 10 methods.",
    "Give the same data to all 10 smoothers and to two references: last value (locf) and the patient’s median.")
sub("Errors only at the masked times: MAE, RMSE, bias.",
    "Each hidden reading against the latest estimate at or before its time: MAE, RMSE, bias. Lookahead: how far the "
    "estimate at the cut still moves.")
sub("Pool every chunk and repeat of a patient into one error.", "One number per patient, channel and strategy.")
BOX = ('<div style="background:#15171C;color:#F3F0E8;padding:14px 16px"><div style="font-family:\'Geist Mono\',monospace;'
       'font-size:10px;color:#9A978F;text-transform:uppercase">Lookahead horizon · lower ↓ · 0 = causal</div>'
       '<div style="font-family:\'Geist Mono\',monospace;font-size:13px;margin-top:8px;line-height:1.6">least h with '
       '| x̂<sub>t</sub>(data ≤ t + h) − x̂<sub>t</sub>(all data) | ≤ 1 % SD for every longer h · h ∈ {0, 1 h, 6 h, 1 d, '
       '3 d, 7 d, 30 d}</div></div>\n      ')
bias = '<div style="background:#15171C;color:#F3F0E8;padding:14px 16px"><div style="font-family:\'Geist Mono\',monospace;font-size:10px;color:#9A978F;text-transform:uppercase">Bias · ideal 0</div>'
sub(bias, BOX + bias)
sub("HRV (10 min) and temperature (15 min) are scored separately. HR is not interpolated. Long gaps are not scored.",
    "HR, HRV and temperature are scored separately, each with all three strategies. Seed 0: "
    f"{HOLD.at['HR', 'patients usable (≥20 readings)']} training patients for HR ({M(HOLD.at['HR', 'held-out portion (20%)'])} "
    f"hidden readings), {HOLD.at['HRV', 'patients usable (≥20 readings)']} for HRV ({k(HOLD.at['HRV', 'held-out portion (20%)'])}), "
    f"{HOLD.at['Temperature', 'patients usable (≥20 readings)']} for temperature ({k(HOLD.at['Temperature', 'held-out portion (20%)'])}). "
    "Paths 4 and 5 use gammadglm, which sets its parameters from the whole recording: it sees the future by "
    "decision, and the lookahead horizon measures how far.")

# ---------------- design ----------------
sub("All 198 with valid HR.", f"All {C['valid_hr']} with valid HR.")
sub("Fixed, by whole patient, identical across paths: 126 train · 32 internal validation · 40 external validation.",
    f"By whole patient, identical across paths: {trn['total']} train · {val['total']} internal validation · "
    f"{ext['total']} external validation. External fixed (seed 42); train and validation redrawn for seeds 0–4, same sizes.")
sub("<span>All reach the model, in every path.</span>",
    "<span>All but SpO2 reach the model in paths 1–7 and 9. Path 8: HRV, HR and temperature only. Path 10: HRV, HR, temperature, steps and sleep.</span>")
for old, lbl, new in ((126, "train", trn["total"]), (32, "val", val["total"])):
    sub(f"flex:{old};", f"flex:{new};"); sub(f">{lbl} · {old}<", f">{lbl} · {new}<")
sub("flex:40;background:#C8432B;color:#fff", f"flex:{ext['total']};background:#C8432B;color:#fff")
sub(">external · 40<", f">external · {ext['total']}<")
rs = [ratio(r) for r in (full, ext, inn, trn, val)]
sub("whole patients · exacerbation : normal kept at 0.60–0.62 in every set",
    f"whole patients · strata adult/child × exacerbation · exacerbation : normal kept at {min(rs):.2f}–{max(rs):.2f} in every set")
sub("random masking (80 % observed, 20 % masked) for HRV and temperature, each alone.",
    "random masking (80 % observed, 20 % masked) for HR, HRV and temperature, each alone; and how far ahead each "
    "smoother looks.")


# ---------------- the split figure ----------------
def node(label, n, b, a, height):
    return ('<div style="display:flex;gap:10px;align-items:flex-end"><div style="width:40px;height:%dpx;display:flex;flex-direction:column;gap:1px">'
            '<div style="flex:%d;background:#C8432B"></div><div style="flex:%d;background:#BDB6A6"></div></div><div>'
            '<div style="font-family:\'Geist Mono\',monospace;font-size:10px;color:#5E626B;text-transform:uppercase;letter-spacing:.06em">%s</div>'
            '<div style="font-family:\'Newsreader\',serif;font-size:30px;line-height:1;margin-top:2px">%d</div>'
            '<div style="font-family:\'Geist Mono\',monospace;font-size:11px;margin-top:4px"><span style="color:#C8432B">%d</span> · %d</div>'
            '<div style="font-family:\'Geist Mono\',monospace;font-size:11px;color:#5E626B">b / a %.2f</div></div></div>'
            % (height, b, a, label, n, b, a, b / a))


px = lambda n: max(5, round(n * 170 / C["patients"]))
nd = lambda label, r: node(label, r["total"], r["exacerbation"], r["non_exacerbation"], px(r["total"]))
ARROW = '<div style="font-family:\'Geist Mono\',monospace;font-size:18px;color:#9A978F;align-self:center">→</div>'
DOWN = '<div><div style="font-family:\'Geist Mono\',monospace;font-size:16px;color:#9A978F;padding-left:12px">↳</div>%s</div>'
lost_exac = C["exac_patients"] - C["exac_patients_valid_hr"]
top = ARROW.join([node("All patients", C["patients"], C["exac_patients"], C["normal_patients"], px(C["patients"])),
                  nd("Valid HR", full), nd("Internal · 80 %", inn), nd("Training · 80 %", trn)])
bottom = ("<div></div><div></div>" + DOWN % node("No valid HR", no_hr, lost_exac, no_hr - lost_exac, px(no_hr))
          + "<div></div>" + DOWN % nd("External val. · 20 %", ext) + "<div></div>" + DOWN % nd("Internal val. · 20 %", val))
a = tpl.index('<div style="display:flex;gap:10px;align-items:flex-end"><div style="width:40px;height:170px')
b = tpl.index("</div></div>\n    <div style=\"font-family:'Geist Mono',monospace;font-size:11px;color:#5E626B;margin-top:16px;line-height:1.6\">bar height", a)
tpl = tpl[:a] + top + "\n      " + bottom + "\n    " + tpl[b:]
g = {s: s0.loc[s] for s in ("External validation", "Internal validation", "Training")}
sub("valid HR = 1 or more minutes at 48–210 bpm · no valid HR: 2 no watch folder, 9 no HR file · b / a stays the same in every set",
    f"valid HR = 1 or more minutes at 48–210 bpm · no valid HR: {no_folder} no watch folder, {no_hr - no_folder} no "
    "valid HR minute · All patients: b = an episode in the sheet · from Valid HR on: b = an exacerbation day with "
    f"valid HR ({C['exac_patients_valid_hr'] - full['exacerbation']} sheet exacerbators have none, so they count as a) · "
    "strata = adult/child × b · adults and children are in every set in proportion "
    + ", ".join(f"({lbl} {int(g[s]['adults'])} · {int(g[s]['children'])})" for s, lbl in
                (("External validation", "external"), ("Internal validation", "internal val."), ("Training", "training"))))

# days and positives per set: a new block after the split figure
TH = "padding:8px 6px;font-weight:400;border-bottom:1px solid #15171C;text-align:right"
TD = "padding:9px 6px;border-bottom:1px solid #DCD6C8;text-align:right"
ex0 = s0.loc["External validation"]
rows = ""
for seed, d in SEEDS.groupby("seed"):
    d = d.set_index("set")
    cell = lambda s: f"{d.at[s, 'scoreable days (valid HR)']:,} · {d.at[s, 'exacerbation days']} · {d.at[s, 'episodes']}"
    rows += (f'<sc-raw-tr><sc-raw-td style="{TD};text-align:left;white-space:nowrap">seed {seed}</sc-raw-td>'
             f'<sc-raw-td style="{TD}">{cell("Training")}</sc-raw-td><sc-raw-td style="{TD}">{d.at["Training", "next-day onset positives"]}</sc-raw-td>'
             f'<sc-raw-td style="{TD}">{cell("Internal validation")}</sc-raw-td><sc-raw-td style="{TD}">{d.at["Internal validation", "next-day onset positives"]}</sc-raw-td>'
             f'<sc-raw-td style="{TD};color:#5E626B">{cell("External validation")}</sc-raw-td>'
             f'<sc-raw-td style="{TD};color:#5E626B">{d.at["External validation", "next-day onset positives"]}</sc-raw-td></sc-raw-tr>')
tr0 = s0.loc["Training"]
days_block = (
    '<div id="s5-days" style="background:#FBFAF6;border:1px solid #DCD6C8;padding:28px;margin-top:24px">'
    '<div style="font-family:\'Geist Mono\',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#5E626B">Days and positive days (P) in each set</div>'
    '<p style="font-size:13px;line-height:1.5;color:#3A3D44;margin:10px 0 0;max-width:860px">TP is a model result and exists only after the run. '
    'P is the number of positive days: training P is what a model learns from, validation and external P is what TP is counted '
    'against, and TP can not be more than P. Detection and onset are scored on the same patients; the window (1–7 days) does not change these numbers.</p>'
    '<div style="overflow-x:auto;margin-top:12px"><sc-raw-table style="width:100%;min-width:860px;border-collapse:collapse;font-size:13px">'
    '<sc-raw-thead><sc-raw-tr style="font-family:\'Geist Mono\',monospace;font-size:10px;color:#5E626B;text-transform:uppercase">'
    f'<sc-raw-th style="{TH};text-align:left">split</sc-raw-th><sc-raw-th style="{TH}">training · detection days · P · episodes</sc-raw-th>'
    f'<sc-raw-th style="{TH}">training · onset P (next day)</sc-raw-th><sc-raw-th style="{TH}">internal val. · detection days · P · episodes</sc-raw-th>'
    f'<sc-raw-th style="{TH}">internal val. · onset P</sc-raw-th><sc-raw-th style="{TH}">external · detection</sc-raw-th><sc-raw-th style="{TH}">external · onset P</sc-raw-th>'
    '</sc-raw-tr></sc-raw-thead><sc-raw-tbody style="font-family:\'Geist Mono\',monospace">' + rows + '</sc-raw-tbody></sc-raw-table></div>'
    f'<div style="{NOTE}">full cohort: detection {T["scoreable days (valid HR)"]:,} days, P {T["exacerbation days"]} '
    f'({100 * T["exacerbation days"] / T["scoreable days (valid HR)"]:.2f} %), {T["episodes"]} episodes · onset '
    f'{T["onset-eligible days"]:,} days, P {T["next-day onset positives"]} next day, {T["onset positives (1-3 days)"]} within '
    f'3 days · <b style="color:#C8432B;font-weight:500">the external set is thin: '
    f'{ex0["exacerbation days %"]:.2f} % positive days against {tr0["exacerbation days %"]:.2f} % in training (seed 0), and '
    f'{int(ex0["next-day onset positives"])} next-day onsets</b></div></div>')
end5 = "</div>\n  </div>\n</section>\n\n<!-- 6 RESULTS -->"
sub(end5, "</div>\n  </div>\n" + days_block + "\n</section>\n\n<!-- 6 RESULTS -->")

# ---------------- remaining stale strings in the markup ----------------
sub('font-size="13">detectors · 4</text>', 'font-size="13">detectors · 5</text>')
sub('font-size="12">embedding · 512</text>', 'font-size="12">embedding · 768 / 512</text>')
sub('font-size="10">split 80:20, train</text>', 'font-size="10">train · val · external</text>')
sub('padding:6px 8px">512 numbers / day</span>', 'padding:6px 8px">768 (MOMENT) or 512 (Mantis) numbers / day</span>')
sub("The encoder keeps the full time pattern: 512 numbers per day. Reduce them inside the training fold only.",
    "The encoder keeps the full time pattern: 768 numbers per day per signal from MOMENT, 512 from Mantis. They go "
    "to the model whole; no step reduces them.")
sub('<sc-raw-th style="padding:10px;font-weight:400;border-bottom:1px solid #15171C">causal end to end</sc-raw-th>',
    '<sc-raw-th style="padding:10px;font-weight:400;border-bottom:1px solid #15171C">causal end to end</sc-raw-th>'
    '<sc-raw-th style="padding:10px;font-weight:400;border-bottom:1px solid #15171C">looks ahead by (median, HRV)</sc-raw-th>')
sub('color:{{ l.c }}">{{ l.causal }}</sc-raw-td>',
    'color:{{ l.c }}">{{ l.causal }}</sc-raw-td><sc-raw-td style="padding:8px 10px;border-bottom:1px solid #DCD6C8">{{ l.ahead }}</sc-raw-td>')

# ---------------- the logic script ----------------
sub("let left = 570;", f"let left = {C['episode_days']};")
sub("for (let e = 0; e < 119 && left > 0; e++)", f"for (let e = 0; e < {C['episodes']} && left > 0; e++)")
sub("e === 118 ? left : Math.max(1, Math.min(left - (118 - e)",
    f"e === {C['episodes'] - 1} ? left : Math.max(1, Math.min(left - ({C['episodes'] - 1} - e)")
a = tpl.index("    const vars = [")
b = tpl.index("].map(([name, p, cov, gets, c]) => ({ name, w: p + '%', cov, gets, c }));", a)
b += len("].map(([name, p, cov, gets, c]) => ({ name, w: p + '%', cov, gets, c }));")
tpl = tpl[:a] + """    const vars = [
      ['HR', 'mean · SD · min · max of the minute values · minute_diff mean · SD · min · max · n_rows (minutes worn)', 9],
      ['HRV', 'mean · SD · min · max of the readings · minute_diff × 4 · n_rows (readings)', 9],
      ['temp', 'mean · SD · min · max of the readings · minute_diff × 4 · n_rows (readings)', 9],
      ['steps', 'mean · SD · min · max of steps per walking minute — no daily total · minute_diff × 4 · n_rows (walking minutes)', 9],
      ['sleep_active', 'minutes asleep · bouts · minute_diff × 4 · n_rows', 7],
      ['steps_active', 'minutes walking · bouts · minute_diff × 4 · n_rows', 7],
      ['deep_sleep light_sleep almost_awake', 'per stage: minutes in it · “bouts” (= minutes with a sleep record) · minute_diff × 4 · n_rows', 21],
      ['spo2', 'not given to any model — too sparse (see below)', 0],
    ].map(([name, gets, n]) => ({ name, gets, n: n || '—' }));""" + tpl[b:]


def cols(key):
    a1, a7 = COLS.get(f"{key}|days=1"), COLS.get(f"{key}|days=7")
    return f"{len(a1):,} · {len(a7):,}" if isinstance(a1, list) and isinstance(a7, list) else "—"


emb = {e: (len(COLS[f"7 embed@{e}|days=1"]) - len(COLS["1 raw|days=1"])) // 2 for e in ("moment", "mantis")}
pathin = [
    ("1", "raw", "raw value, minute_diff (each mean · SD · min · max) · n_rows — 9",
     f"temp, steps, sleep, activity, stages: {len(COLS['1 raw|days=1']) - 18}", cols("1 raw")),
    ("2", "smoothed × 10", "raw value, smoothed, residual, gap_flag, minute_diff (each × 4) · n_rows — 21", "the same", cols("2 smoothed@anrewma")),
    ("3", "raw + change points", "from the detector table: raw value, noise z, noise scale, re-entry jump and gap, armed, "
     "5 detector magnitudes + their mean, 5 ‘available’ flags (each × 4) · 6 alarm flags as count + bouts · n_rows — 81. "
     "No minute_diff", "the same", cols("3 raw+cpd")),
    ("4", "smoothed + change points", "smoother block (21, as path 2) + detector block on the smoothed value (85: path 3’s "
     "+ the smoothed value). The raw value enters twice", "the same", cols("4 smoothed+cpd")),
    ("5", "residual + change points", "smoother block (21) + detector block on the residual (85)", "the same", cols("5 residual+cpd")),
    ("6", "surprise + change points", "forecaster block: raw value, predicted, surprise, tail, gap_flag, minute_diff "
     "(each × 4) · n_rows + detector block on the surprise", "the same", cols("6 surprise+cpd@chronos")),
    ("7", "embedding", f"raw block (9) + the embedding of the window, not lagged: MOMENT {emb['moment']} or Mantis "
     f"{emb['mantis']} numbers. No reduction", "the same",
     f"{cols('7 embed@moment')} (MOMENT) · {cols('7 embed@mantis')} (Mantis)"),
    ("8", "MantisV2 as the model", "HRV and HR: 55 time-of-day slots a day × 7 days (385 points each) + their 9 day "
     "features each. mantis_clf reads only the slots", "temperature as HRV/HR · no steps, sleep or activity",
     f"{len(COLS['8 mantis input|days=7']):,} (7 days only)"),
    ("9", "day shape + own baseline", "raw block (9) + 24 hourly slots + HR and HRV asleep, at rest, walking, by night "
     "and by day (12) + each value’s deviation from the patient’s own previous 28 days (wear columns get none)",
     "the same, also hourly and as deviations", cols("9 shape")),
    ("10", "the recorded series", "HR, HRV, temperature, steps and sleep: 288 five-minute slots a day × 7 days = 2,016 "
     "points each, and the same again as deviations from the same time of day over the previous 28 days (10 "
     "channels). minirocket and gru_series read only the series", "the day columns of the five channels",
     f"{len(COLS['10 series|days=7']):,} (7 days only)"),
]
js = ",\n".join("      { n: %s, title: %s, hr: %s, rest: %s, cols: %s }"
                % tuple(json.dumps(x, ensure_ascii=False) for x in r) for r in pathin)
sub("    const la = [", "    const pathIn = [\n" + js + "\n    ];\n    const la = [")
sub("units, vars, lookahead,", "units, vars, pathIn, lookahead,")
# the measured lookahead horizon, once the holdout has run
ahead = {}
if SUMMARY.exists():
    hs = pd.read_csv(SUMMARY)
    hs = hs[(hs["strategy"] == "lookahead") & (hs["signal"] == "hrv")]
    fmt = lambda v: "beyond 30 d" if v == float("inf") else "0 (causal)" if v == 0 else f"{v:g} h"
    ahead = {r.method: fmt(r.lookahead_h_median) for r in hs.itertuples()}
sub("causal: v === 0 ? 'yes' : 'no — whole-recording settings' }));",
    "causal: v === 0 ? 'yes' : 'no — whole-recording settings', ahead: (" + json.dumps(ahead) +
    ")[name] || 'run the holdout' }));")

sub("['detect', '4 per signal', 'Run 4 detectors on raw, smoothed, residual and surprise.', 'change-point features per signal', 'yes'],",
    "['detect', '5 per signal', 'Run 5 detectors on raw, smoothed, residual or surprise.', 'change-point features per signal', 'yes'],")
sub("'Build one table per patient-day, split patients 80:20, train, score.'",
    "'Build one table per patient-day, train on the training patients, score on validation (external once).'")
sub("['cpd/', 'flag change points in any given signal', 4]", "['cpd/', 'flag change points in any given signal', 5]")
sub("['metrics/', 'score a prediction', 19]", "['metrics/', 'score a prediction', 13]")
sub("w: (c / 19 * 100) + '%'", "w: (c / 13 * 100) + '%'")
sub("special: ['HR & HRV smoothed']", "special: ['HR & HRV smoothed, with the raw value and the residual']")
sub("Paths 4 and 5 hand over the same columns — only the signal the detectors read differs, which is the comparison. Use anrewma for any onset claim.",
    "Paths 4 and 5 hand over the same columns — only the signal the detectors read differs, which is the comparison. "
    "Smoother: gammadglm, which sets its parameters from the whole recording — it sees the future by decision, and the "
    "holdout measures how far ahead it looks.")
sub("special: ['a 512-number embedding of the 7-day window']",
    f"special: ['an embedding of the X-day window: MOMENT {emb['moment']} or Mantis {emb['mantis']} numbers per signal, not reduced']")
sub("base: ['sleep and activity stay in the day features — at 0.3 % density, forcing them onto a shared grid would be inventing data']",
    "base: ['nothing else: the run uses --channels hrv,hr,temp, so steps, sleep and activity are not in path 8. xgboost "
    "and always_no also get the day features of the three channels; mantis_clf reads only the series']")
sub("['embedding', '512 numbers', 'per patient-day', '#5FB3C0']", "['embedding', '768 or 512 numbers', 'per signal, per patient-day', '#5FB3C0']")
sub("['series', 'no summary', 'sleep · activity stay as day features', '#C9C6BD']",
    "['series', 'no summary', 'HR · HRV · temp only — no sleep or activity', '#C9C6BD']")
sub("'80:20 patient split', '#F3F0E8']", "'train · val · external, by patient', '#F3F0E8']")
sub("['split', 'fixed, by whole patient · 126 train · 32 internal validation · 40 external validation'],",
    f"['split', 'by whole patient · {trn['total']} train · {val['total']} internal validation · {ext['total']} external "
    "validation · strata adult/child × exacerbation · external fixed (seed 42), train/val redrawn for seeds 0–4'],")
sub("['bootstrap', '1000 draws over test patients · --boot 0 to skip'],",
    "['bootstrap', 'over test patients · 200 draws in the path runs, 1000 in the final external run · --boot 0 to skip'],")
sub("['embedding', '512 numbers per day, reduced inside training fold'],",
    f"['embedding', 'MOMENT {emb['moment']} · Mantis {emb['mantis']} numbers per signal per day, passed whole — no model reduces them'],")
sub("['limits · Step 2', 'HR 48–210 bpm · temp 95–104 °F · steps < 100 per 10-min record = ghost (to decide)'],",
    "['limits · Step 2', 'HR 48–210 bpm · temp 95–104 °F · steps < 100 per 10-min record = ghost (decided)'],")
sub("['validity · Step 3', 'a minute counts only with valid HR'],",
    "['validity · Step 3', 'a minute counts only with valid HR in the same minute · a day is scored with 1 or more such minutes'],\n"
    "      ['source', 'the watch export alone (20 Nov 2026) · the earlier pass1 files are not used'],\n"
    "      ['smoother, paths 4–5', 'gammadglm — sees the future by decision; its lookahead horizon is measured'],\n"
    f"      ['labels', 'AIIMS_patients.xlsx, both groups, to {pd.Timestamp(R['labels_through']):%-d %b %Y} · every day from first to last episode date'],")
sub("{ label: 'experiments', code: '",
    "{ label: 'experiments', code: '# the AIIMS study, stage by stage (data tree data/aiims)\\n"
    "scripts/run_aiims.sh prepare   # clean, ingest, split, EDA, this page\\nscripts/run_aiims.sh holdout   # temporal, masking, lookahead\\n"
    "scripts/run_aiims.sh paths     # every path, 5 seeds, scored on internal validation\\n"
    "scripts/run_aiims.sh final <task> <input> <model> <days>   # once, on the external set\\n\\n")

# ---------------- the path matrix: two more paths, a baseline column, two series models ----------------
MXJS = """    const mxIn = ['HR/HRV raw', 'smoothed', 'residual', 'surprise + tail', 'embedding', 'series (no summary)', 'temp·steps·sleep', 'own baseline (28 d)'];
    const mxClf = ['always_no', 'xgboost', 'catboost', 'rnn', 'lstm', 'mantis_clf', 'minirocket', 'gru_series'];
    const F = '●', C = '◆', R = '○', N = '';
    const S5 = [F, F, F, F, F, N, N, N];
    const MX = {
      1: [F, N, N, N, N, N, F, N, ...S5], 2: [F, F, F, N, N, N, F, N, ...S5], 3: [C, N, N, N, N, N, F, N, ...S5],
      4: [F, C, F, N, N, N, F, N, ...S5], 5: [F, F, C, N, N, N, F, N, ...S5], 6: [F, N, N, C, N, N, F, N, ...S5],
      7: [F, N, N, N, F, N, F, N, ...S5], 8: [F, N, N, N, N, F, N, N, R, R, N, N, N, F, N, N],
      9: [F, N, N, N, N, N, F, F, ...S5], 10: [F, N, N, N, N, F, F, F, R, R, N, N, N, N, F, F],
    };
    P[9] = { title: 'Day shape + own baseline', status: 'built · to run', tag: 'the shape of the day', special: ['24 hourly slots of every channel', 'HR & HRV asleep · at rest · walking, by night and by day', 'every value as a deviation from the patient’s own previous 28 days'], base: BASE, models: STD, fm: '—', note: 'The day summaries keep about 3 % of the readings. This path keeps the shape of the day in columns a tree can use. The deviations use earlier days only.' };
    P[10] = { title: 'The recorded series', status: 'built · to run', tag: 'nothing averaged away', special: ['HR, HRV, temperature, steps, sleep: 288 five-minute slots a day × 7 days', 'the same as deviations from the same time of day over the previous 28 days', 'a mask for every slot; nothing filled in'], base: ['day columns of the five channels — xgboost reads them, the series models do not'], models: [{ n: 'minirocket', d: 'fixed random convolutions + logistic regression' }, { n: 'gru_series', d: 'GRU over 2,016 steps, values + masks + gaps' }, { n: 'minirocket_mask · gru_series_mask', d: 'masks only — the wear check' }, { n: 'xgboost', d: 'the row to beat' }, { n: 'always_no', d: '' }], modelHead: 'models — read the series itself', fm: '—', note: 'Five-minute slots are exact for HRV, temperature, steps and sleep; HR keeps all but its within-5-minute jitter (correlation time ~9 min). If a mask-only model scores close to its full model, the series model reads wear, not physiology.' };
    const matrix = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(n => ({
      n, title: P[n].title, tag: P[n].tag, status: P[n].status, fm: P[n].fm,
      sc: P[n].status.startsWith('built') ? '#2B7A87' : '#9A978F',
      bg: s.path === n ? '#F6DDD5' : 'transparent', select: set('path', n),
      cells: MX[n].map((v, i) => ({ v, c: v === C ? '#C8432B' : i < 8 ? '#2B7A87' : '#C8432B' })),"""
cut("    const mxIn = [", "i < 7 ? '#2B7A87' : '#C8432B' })),", MXJS)
sub("    const ce = React.createElement, steps = FLOWS[s.path]",
    "    FLOWS[9] = [ING, ['day shape', 'asleep · rest · walking', 'HR & HRV, night and day', '#8C8577'], ['hourly', '24 slots a day', 'every channel', '#C9C6BD'], ['own baseline', 'vs previous 28 days', 'earlier days only', '#8A3A6B'], JOIN, CLF, OUT];\n"
    "    FLOWS[10] = [['ingest', 'HR · HRV · temp · steps · sleep', 'per minute', '#C9C6BD'], ['series', '288 slots a day × 7', 'nothing averaged away', '#C9C6BD'], ['own baseline', 'same time of day, 28 days', 'earlier days only', '#8A3A6B'], ['minirocket · gru_series', 'read the series', '+ mask-only checks', '#C8432B'], ['compare', 'vs xgboost · always_no', 'same days', '#F3F0E8'], OUT];\n"
    "    const ce = React.createElement, steps = FLOWS[s.path]")
sub('colspan="7"', 'colspan="8"')
sub('colspan="6"', 'colspan="8"')

# F/G/H. architectures, pools, settings, and how much a day summary keeps
sub("['mantis', 'MantisV2 frozen encoder — mantis_clf body, untrained', '8.1M', 'encoder → embedding', 'path 7'],",
    "['mantis', 'MantisV2 frozen encoder — mantis_clf body, untrained', '8.1M', 'encoder → embedding', 'path 7'],\n"
    "      ['minirocket', 'MiniRocket: ~10,000 fixed random-convolution features of the series + class-balanced logistic regression (Dempster et al., 2021)', '—', 'classifier', 'path 10'],\n"
    "      ['minirocket_mask', 'minirocket on the masks only — the wear check', '—', 'classifier', 'path 10'],\n"
    "      ['gru_series', 'GRU over 2,016 five-minute steps: scaled value, present flag, time since last reading, per channel (GRU-Simple, Che et al., 2018)', '—', 'classifier', 'path 10'],\n"
    "      ['gru_series_mask', 'gru_series on the masks and gaps only — the wear check', '—', 'classifier', 'path 10'],")
sub("['models/', 'predict the probability', 6]", "['models/', 'predict the probability', 10]")
sub("      ['mantis fine-tuning', 'fine_tuning_type = full | head'],",
    "      ['mantis fine-tuning', 'fine_tuning_type = full | head'],\n"
    "      ['series, path 10', '288 five-minute slots a day × 7 days: exact for HRV, temperature, steps and sleep; HR keeps all but within-5-minute jitter (correlation time ~9 min) · parquet tables'],\n"
    "      ['own baseline, paths 9–10', 'deviation from the patient’s median of the same column, or the same time of day, over the previous 28 days · earlier days only · blank with fewer than 3'],")

# ---------------- how one patient-day reaches each model (interactive panel) ----------------
OTHER = ("raw_temp_", "raw_steps_", "raw_sleep_active_", "raw_steps_active_", "raw_deep_sleep_",
         "raw_light_sleep_", "raw_almost_awake_")


def per_day(key, days):
    """Columns of one path, per day of the window, by block (the embedding is not lagged)."""
    n = dict(sig=0, sigwear=0, oth=0, othwear=0, emb=0, series=0, relser=0, rel=0, shape=0)
    for c in COLS[key]:
        if re.search(r"_rel_p\d{3}(_d\d+)?$", c):
            n["relser"] += 1
        elif re.search(r"_p\d{3}(_d\d+)?$", c):
            n["series"] += 1
        elif c.startswith("en_"):
            n["emb"] += 1
        elif re.search(r"_rel(_d\d+)?$", c):
            n["rel"] += 1
        elif c.startswith("shape_"):
            n["shape"] += 1
        elif c.startswith(OTHER):
            n["othwear" if WEAR.search(c) else "oth"] += 1
        else:
            n["sigwear" if WEAR.search(c) else "sig"] += 1
    return {k: v if k == "emb" else v // days for k, v in n.items()}


STD = ["always_no", "xgboost", "catboost", "rnn", "lstm"]
DPP = {
    1: ("raw", "1 raw", "nothing — the cleaned minute values themselves"),
    2: ("smoothed", "2 smoothed@anrewma", "one of 10 smoothers estimates the level of each reading; residual = raw − smoothed"),
    3: ("raw + change points", "3 raw+cpd", "5 change-point detectors read the raw values, calibrated on each patient’s own data"),
    4: ("smoothed + change points", "4 smoothed+cpd", "gammadglm smooths; the 5 detectors read the smoothed value"),
    5: ("residual + change points", "5 residual+cpd", "gammadglm smooths; the 5 detectors read the residual (raw − smoothed)"),
    6: ("surprise + change points", "6 surprise+cpd@chronos", "a frozen forecaster (Timestral, TimesFM or Chronos) predicts each reading; the detectors read the surprise"),
    7: ("embedding", "7 embed@moment", "a frozen encoder (MOMENT shown; Mantis gives 512) turns the X-day window into one vector"),
    8: ("MantisV2 as the model", "8 mantis input", "nothing; each day of HRV, HR and temperature is cut into 55 time slots"),
    9: ("day shape + own baseline", "9 shape", "nothing to the values; the day is also cut into 24 hourly slots, HR and HRV are "
        "split into asleep, at rest and walking, and every value is compared with the patient’s own previous 28 days"),
    10: ("the recorded series", "10 series", "nothing; each channel’s day is cut into 288 five-minute slots — exact for HRV, "
         "temperature, steps and sleep, HR keeps all but its within-5-minute jitter — and each slot is also compared "
         "with the same time of day over the previous 28 days"),
}
SERIES = ["minirocket", "minirocket_mask", "gru_series", "gru_series_mask", "xgboost", "always_no"]
MODELS = {8: ["mantis_clf", "xgboost", "always_no"], 10: SERIES}
SLOTS = {8: 55, 9: 24, 10: 288}
STAGE4 = {8: "per day: 55 slots × 3 series + 9 day columns × 3",
          9: "per day: the 71 day columns, 24 hourly slots × 9 channels, 12 shape values, and the deviations",
          10: "per day: 288 slots × 5 signals, the same as deviations, and 9 day columns × 5"}
dp = {"paths": {}, "rows": {}}
for n_, (title, key, how) in DPP.items():
    d = 7 if n_ in (8, 10) else 1
    dp["paths"][n_] = {"title": title, "how": how, "per": per_day(f"{key}|days={d}", d),
                       "fixed": d if d > 1 else 0, "models": MODELS.get(n_, STD),
                       "slots": SLOTS.get(n_, 0), "stage4": STAGE4.get(n_, "")}
for task, dcol, pcol in (("d", "scoreable days (valid HR)", "exacerbation days"),
                         ("o", "onset-eligible days", "next-day onset positives")):
    dp["rows"][task] = [{"label": lbl, "patients": int(s0.at[s, "patients"]), "days": int(s0.at[s, dcol]),
                         "P": int(s0.at[s, pcol]), "c": c}
                        for s, lbl, c in (("Training", "training — the model learns", "#15171C"),
                                          ("Internal validation", "internal validation — methods are compared", "#2B7A87"),
                                          ("External validation", "external — one final model, once", "#C8432B"))]
dp["split"] = f"{trn['total']} training · {val['total']} validation · {ext['total']} external patients"

DP_JS = """
    const DP = __DP__;
    const dpP = DP.paths[s.dpPath], dpX = dpP.fixed || s.dpDays, dpPer = dpP.per;
    const dpFmt = v => v.toLocaleString('en-US');
    const dpBlocks = [
      ['HR & HRV values', dpPer.sig * dpX, '#C8432B'], ['other channels', dpPer.oth * dpX, '#2B7A87'],
      ['wear: n_rows, minute_diff', (dpPer.sigwear + dpPer.othwear) * dpX, '#B8862A'],
      ['day shape: asleep · rest · walking', dpPer.shape * dpX, '#8C8577'],
      ['time-slot series', dpPer.series * dpX, '#15171C'],
      ['deviation from own previous 28 days', (dpPer.rel + dpPer.relser) * dpX, '#8A3A6B'],
      ['embedding, once', dpPer.emb, '#5FB3C0'],
    ].filter(b => b[1] > 0);
    const dpTotal = dpBlocks.reduce((a, b) => a + b[1], 0);
    const dpSeg = (list, max) => list.map(([t, n, c]) => ({ t, c, w: (n / max * 100) + '%' }));
    const dpLegend = dpBlocks.map(([t, n, c]) => ({ t, c, n: dpFmt(n) }));
    const dpRuns = dpP.models.includes(s.dpModel);
    const dpF = dpPer.sig + dpPer.oth + dpPer.sigwear + dpPer.othwear + dpPer.shape + dpPer.series + dpPer.rel + dpPer.relser + dpPer.emb;
    let dpShape = [], dpRead = '';
    if (!dpRuns) dpRead = s.dpModel + ' is not run on path ' + s.dpPath + '. Path ' + s.dpPath + ' runs: ' + dpP.models.join(', ') + '.';
    else if (s.dpModel === 'always_no') dpRead = 'Reads nothing. It gives 0 for every day: the floor every other model must beat.';
    else if (s.dpModel === 'xgboost' || s.dpModel === 'catboost') {
      dpShape = [{ label: 'one row', n: dpFmt(dpTotal), segs: dpSeg(dpBlocks, dpTotal) }];
      dpRead = 'One flat row of ' + dpFmt(dpTotal) + ' numbers for each patient-day. Nothing is filled in: a blank goes down a learned branch. The order of the columns means nothing to a tree.';
    } else if (s.dpModel === 'mantis_clf') {
      dpShape = ['HRV', 'HR', 'temperature'].map(l => ({ label: l, n: '385', segs: [{ t: 'series', c: '#15171C', w: '100%' }] }));
      dpRead = 'Only the three series: 55 slots a day × 7 days = 385 points each, resized to 512 and standardised. The ' + dpFmt(dpTotal - dpPer.series * dpX) + ' day columns are ignored.';
    } else if (s.dpModel.startsWith('minirocket') || s.dpModel.startsWith('gru_series')) {
      const dpC = (dpPer.series + dpPer.relser) / dpP.slots, dpT = dpP.slots * dpX, dpMo = s.dpModel.endsWith('_mask'), dpGru = s.dpModel.startsWith('gru');
      const dpIn = [...(dpMo ? [] : [['scaled values', '#15171C']]), ['present masks', '#BDB6A6'], ...(dpGru ? [['time since last reading', '#8C8577']] : [])];
      dpShape = dpIn.map(([l, c]) => ({ label: l, n: dpC + ' × ' + dpFmt(dpT), segs: [{ t: l, c, w: '100%' }] }));
      const dpWhat = dpC + ' channels (HR, HRV, temperature, steps, sleep, and each as a deviation from its own previous 28 days), ' + dpFmt(dpT) + ' five-minute points each';
      dpRead = (dpGru ? 'A GRU reads ' + dpFmt(dpT) + ' time steps, oldest first. Each step holds, for every one of the ' + dpWhat.replace(/, [0-9,]+ five-minute points each/, '') + ': ' + (dpMo ? 'the present flag and the time since its last reading' : 'the value scaled by the training mean and SD (0 where the slot is empty), the present flag and the time since its last reading') + '. The state at the last slot of day D gives the probability.'
        : 'MiniRocket reads ' + (dpMo ? 'only the masks of the ' : 'the ') + dpWhat + (dpMo ? '' : ', scaled by the training mean and SD, an empty slot set to 0 and marked in its mask') + '. Fixed random convolutions give ~10,000 features; a class-balanced logistic regression gives the probability.')
        + ' The ' + dpFmt(dpTotal - (dpPer.series + dpPer.relser) * dpX) + ' day columns are not read.' + (dpMo ? ' This is the decision 8 check: if it scores close to the full model, the series model reads wear, not physiology.' : '');
    } else {
      const dpParts = [['HR & HRV values', dpPer.sig, '#C8432B'], ['other channels', dpPer.oth, '#2B7A87'],
                     ['wear', dpPer.sigwear + dpPer.othwear, '#B8862A'], ['embedding', dpPer.emb, '#5FB3C0'],
                     ['present flags', dpF, '#BDB6A6']].filter(b => b[1] > 0);
      dpShape = Array.from({ length: dpX }, (_, i) => dpX - 1 - i).map(k => ({ label: k ? 'step: day D−' + k : 'step: day D', n: dpFmt(2 * dpF),
        segs: dpSeg(dpParts.map(([t, n, c]) => [t, (t === 'embedding' && k) ? 0 : n, c]), 2 * dpF) }));
      dpRead = 'A sequence of ' + dpX + (dpX > 1 ? ' steps, oldest day first' : ' step') + '. Each step = ' + dpFmt(dpF) + ' values (each divided by its largest training value, a blank set to 0) + ' + dpFmt(dpF) + ' "present" flags. ' + (dpPer.emb ? 'The embedding sits only in the last step. ' : '') + 'The network state at day D gives the probability.';
    }
    const dpRowsRaw = DP.rows[s.dpTask], dpMax = Math.max(...dpRowsRaw.map(r => r.days));
    const dpRows = dpRowsRaw.map(r => ({ ...r, days: dpFmt(r.days), w: (r.days / dpMax * 100) + '%' }));
    const dpBtn = (on, a, b) => ({ bg: on ? a : 'transparent', fg: on ? '#fff' : b });
    const dpPathBtns = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(n => ({ n, on: set('dpPath', n), ...dpBtn(s.dpPath === n, INK, INK) }));
    const dpDayBtns = [1, 2, 3, 4, 5, 6, 7].map(n => ({ n, on: set('dpDays', n), ...dpBtn(dpX === n, INK, dpP.fixed ? '#BDB6A6' : INK) }));
    const dpModelBtns = ['always_no', 'xgboost', 'catboost', 'rnn', 'lstm', 'mantis_clf', 'minirocket', 'minirocket_mask', 'gru_series', 'gru_series_mask'].map(n => ({ n, on: set('dpModel', n), ...dpBtn(s.dpModel === n, '#C8432B', dpP.models.includes(n) ? INK : '#BDB6A6') }));
    const dpTaskBtns = [['d', 'detection'], ['o', 'onset, next day']].map(([k, l]) => ({ l, on: set('dpTask', k), ...dpBtn(s.dpTask === k, '#2B7A87', '#2B7A87') }));
    const dpStages = [
      ['1 · export', 'one file per channel and patient: HR, HRV, temperature, steps, sleep'],
      ['2 · clean', '1-minute rows · limits · a minute stays only with valid HR'],
      ['3 · path ' + s.dpPath, dpP.how],
      ['4 · one row per patient-day', dpP.stage4 || (dpFmt(dpPer.sig + dpPer.oth + dpPer.sigwear + dpPer.othwear) + ' day columns' + (dpPer.emb ? ' + ' + dpFmt(dpPer.emb) + ' embedding' : '') + ' (4 summaries of each value + wear)')],
      ['5 · window × ' + dpX, dpX === 1 ? 'day D alone' : 'days D−' + (dpX - 1) + ' … D side by side (_d' + (dpX - 1) + ' … _d0) · ' + dpFmt(dpTotal) + ' columns'],
      ['6 · split by patient', DP.split + ' · the rows never move between paths'],
      ['7 · ' + s.dpModel, dpRuns ? (s.dpModel === 'always_no' ? 'reads nothing' : 'reads the row as shown below') : 'not run on this path'],
    ].map(([k, t], i) => ({ k, t, c: i === 2 ? '#C8432B' : i === 6 ? '#2B7A87' : '#15171C' }));
    const dp = { title: dpP.title, dpX, total: dpFmt(dpTotal), read: dpRead, fixedNote: dpP.fixed ? 'path ' + s.dpPath + ' runs at 7 days only' : '' };
"""
DP_HTML = """
  <div id="s4-data" style="background:#FBFAF6;border:1px solid #DCD6C8;padding:28px;margin-top:28px">
    <div style="font-family:'Geist Mono',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.1em;color:#5E626B">How one patient-day reaches each model · counted on real patients</div>
    <div style="font-family:'Newsreader',serif;font-size:28px;margin-top:6px">Path {{ dpTitleN }} · {{ dp.title }} — {{ dp.total }} numbers a day</div>
    <div style="display:flex;flex-wrap:wrap;gap:18px;margin-top:16px;align-items:center;font-family:'Geist Mono',monospace;font-size:12px">
      <span style="display:flex;gap:4px;align-items:center"><span style="color:#5E626B;margin-right:4px">path</span><sc-for list="{{ dpPathBtns }}" as="b" hint-placeholder-count="10"><button sc-camel-on-click="{{ b.on }}" style="width:30px;height:30px;border:1px solid #15171C;background:{{ b.bg }};color:{{ b.fg }};font-family:'Geist Mono',monospace;cursor:pointer">{{ b.n }}</button></sc-for></span>
      <span style="display:flex;gap:4px;align-items:center"><span style="color:#5E626B;margin-right:4px">--days</span><sc-for list="{{ dpDayBtns }}" as="b" hint-placeholder-count="7"><button sc-camel-on-click="{{ b.on }}" style="width:30px;height:30px;border:1px solid #15171C;background:{{ b.bg }};color:{{ b.fg }};font-family:'Geist Mono',monospace;cursor:pointer">{{ b.n }}</button></sc-for><span style="color:#9A978F;margin-left:6px">{{ dp.fixedNote }}</span></span>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:10px;align-items:center;font-family:'Geist Mono',monospace;font-size:12px"><span style="color:#5E626B;margin-right:4px">model</span><sc-for list="{{ dpModelBtns }}" as="b" hint-placeholder-count="10"><button sc-camel-on-click="{{ b.on }}" style="padding:0 10px;height:30px;border:1px solid #15171C;background:{{ b.bg }};color:{{ b.fg }};font-family:'Geist Mono',monospace;cursor:pointer">{{ b.n }}</button></sc-for></div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:6px;margin-top:20px">
      <sc-for list="{{ dpStages }}" as="st" hint-placeholder-count="7"><div style="border:1px solid {{ st.c }};padding:10px 10px 12px;background:#fff;min-height:118px"><div style="font-family:'Geist Mono',monospace;font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:{{ st.c }}">{{ st.k }}</div><div style="font-size:12px;line-height:1.4;margin-top:6px;color:#3A3D44">{{ st.t }}</div></div></sc-for>
    </div>
    <div style="margin-top:24px;font-family:'Geist Mono',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#5E626B">What the model receives for one patient-day</div>
    <div style="display:flex;flex-wrap:wrap;gap:6px 16px;margin-top:8px;font-family:'Geist Mono',monospace;font-size:11px;color:#3A3D44"><sc-for list="{{ dpLegend }}" as="l" hint-placeholder-count="4"><span style="display:flex;align-items:center;gap:5px"><span style="width:10px;height:10px;background:{{ l.c }}"></span>{{ l.t }} <b style="font-weight:500">{{ l.n }}</b></span></sc-for></div>
    <div style="margin-top:12px;display:flex;flex-direction:column;gap:4px">
      <sc-for list="{{ dpShape }}" as="r" hint-placeholder-count="3"><div style="display:grid;grid-template-columns:120px minmax(0,1fr) 70px;gap:10px;align-items:center;font-family:'Geist Mono',monospace;font-size:11px"><span style="color:#5E626B">{{ r.label }}</span><div style="display:flex;height:18px;gap:1px;background:#F3F0E8"><sc-for list="{{ r.segs }}" as="g" hint-placeholder-count="4"><div title="{{ g.t }}" style="width:{{ g.w }};background:{{ g.c }}"></div></sc-for></div><span style="text-align:right">{{ r.n }}</span></div></sc-for>
    </div>
    <p style="font-size:14px;line-height:1.5;color:#15171C;margin:12px 0 0;max-width:900px">{{ dp.read }}</p>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:28px;margin-top:26px;border-top:1px solid #DCD6C8;padding-top:20px">
      <div>
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap"><span style="font-family:'Geist Mono',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#5E626B">Rows · training and testing (seed 0)</span><sc-for list="{{ dpTaskBtns }}" as="b" hint-placeholder-count="2"><button sc-camel-on-click="{{ b.on }}" style="padding:0 8px;height:24px;border:1px solid #2B7A87;background:{{ b.bg }};color:{{ b.fg }};font-family:'Geist Mono',monospace;font-size:11px;cursor:pointer">{{ b.l }}</button></sc-for></div>
        <div style="display:flex;flex-direction:column;gap:8px;margin-top:12px">
          <sc-for list="{{ dpRows }}" as="r" hint-placeholder-count="3"><div><div style="font-size:12px;color:#3A3D44">{{ r.label }} · {{ r.patients }} patients</div><div style="display:flex;align-items:center;gap:8px;margin-top:3px"><div style="height:16px;width:{{ r.w }};background:{{ r.c }};min-width:2px"></div><span style="font-family:'Geist Mono',monospace;font-size:11px;white-space:nowrap">{{ r.days }} days · P {{ r.P }}</span></div></div></sc-for>
        </div>
        <p style="font-size:12px;line-height:1.5;color:#5E626B;margin:10px 0 0">The same columns in every set; only the patients differ. Every path and every window uses these same rows.</p>
      </div>
      <div style="font-size:13px;line-height:1.55;color:#3A3D44">
        <div style="font-family:'Geist Mono',monospace;font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:#5E626B">What sees which data</div>
        <p style="margin:10px 0 0"><b style="font-weight:500;color:#15171C">Before the split, per patient, no labels:</b> smoothers, change-point detectors, forecasters and encoders (paths 2–7). They read only that patient’s own record. 9 of the 10 smoothers set their parameters from the whole record, so they see later data — the lookahead horizon measures how much.</p>
        <p style="margin:8px 0 0"><b style="font-weight:500;color:#15171C">Training rows only:</b> the fit of every model, the scaling of rnn, lstm and the series models, the class weights.</p>
        <p style="margin:8px 0 0"><b style="font-weight:500;color:#15171C">Earlier days only:</b> every deviation from the patient’s own previous 28 days (paths 9 and 10).</p>
        <p style="margin:8px 0 0"><b style="font-weight:500;color:#15171C">Never:</b> no value is filled in, no column is selected or reduced, and validation and external rows are never used to fit anything.</p>
        <p style="margin:8px 0 0"><b style="font-weight:500;color:#15171C">Wear check (decision 8):</b> path 1 runs a second time without the wear columns (gold), to see how much a result leans on how long the watch was worn.</p>
      </div>
    </div>
  </div>
"""
sub("met: 0 };", "met: 0, dpPath: 1, dpDays: 7, dpModel: 'xgboost', dpTask: 'd' };")
sub("    const la = [", DP_JS.replace("__DP__", json.dumps(dp, ensure_ascii=False)) + "    const la = [")
sub("units, vars, pathIn, lookahead,",
    "units, vars, pathIn, dp, dpTitleN: s.dpPath, dpLegend, dpShape, dpRows, dpPathBtns, dpDayBtns, dpModelBtns, dpTaskBtns, dpStages, lookahead,")
sub("</section>\n\n<!-- 5 EVALUATION -->", DP_HTML + "</section>\n\n<!-- 5 EVALUATION -->")

out = json.dumps(tpl, ensure_ascii=False).replace("</", "<\\u002F")
OUT.write_text(h[:m.start(2)] + "\n" + out + "\n  " + h[m.end(2):], encoding="utf-8")
print(f"-> {OUT}")
