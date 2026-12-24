"""report.html, drawn from the counts pipeline.py saved. pipeline.py calls this at the end of a
run; to redraw the report alone:  python report.py <clean data folder>"""
from __future__ import annotations

import html
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import pandas as pd

from pipeline import HR_KEEP, HR_STUCK_MIN, HRV_HR_WINDOW, STEPS, STEPS_MIN, TEMP_KEEP

NAMES = {"minutes": "All rows", "hr": "HR", "hrv": "HRV", "temp": "Temperature",
         "spo2": "SpO2", "steps": "Steps", "sleep": "Sleep"}
VARS = list(NAMES)[1:]
SHORT = ["1 Grid", "2 Has both", "3 HR range", "4 Stuck HR", "5 Temp", "6 Steps", "7 HRV = final"]

CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#16191c);--ink:light-dark(#1b2126,#e6e9eb);--soft:light-dark(#5a656e,#9aa5ad);--line:light-dark(#dde2e6,#333a40);--accent:light-dark(#0b6158,#6cc7ba);--fill:light-dark(#e3f0ee,#1d3532);--out:light-dark(#a3391f,#f0987f)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:40px 20px 80px}h1{font-size:30px;line-height:1.2;margin:0 0 8px;text-wrap:balance}
h2{font-size:20px;margin:0 0 6px}h2 span{color:var(--accent);margin-right:10px}h3{font-size:17px;margin:32px 0 6px}section{margin-top:48px}p{margin:0 0 12px;max-width:72ch}
.note{color:var(--soft);font-size:14px;margin-top:8px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14.5px}
th,td{padding:7px 12px 7px 0;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--soft);font-weight:600}
.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}td.n,th.n{padding-left:12px}
a{color:var(--accent)}details{margin-top:14px}summary{cursor:pointer;color:var(--accent)}.wide td{white-space:nowrap}
svg{display:block;width:100%;min-width:640px;font:13px system-ui,sans-serif}svg text{fill:var(--soft)}svg .lab{fill:var(--ink);font-weight:600}.grid{stroke:var(--line)}.cutoff{stroke:var(--ink);stroke-width:1.5}.gone{fill:light-dark(#c2410c,#e0603a)}.keep{fill:light-dark(#00806b,#1fa68d)}#stepgraph+p{margin-top:20px}figure{margin:22px 0}figcaption{display:flex;flex-wrap:wrap;gap:2px 22px;font-size:14.5px;margin-bottom:8px}figcaption b{flex-basis:100%}figcaption i{display:inline-block;width:11px;height:11px;margin-right:7px}i.gone{background:light-dark(#c2410c,#e0603a)}i.keep{background:light-dark(#00806b,#1fa68d)}svg .val{fill:var(--ink)}svg g:hover rect{opacity:.7}
.flow{list-style:none;margin:20px 0 0;padding:0}.flow li{display:grid;grid-template-columns:minmax(0,11fr) 40px minmax(0,9fr);align-items:center;padding-bottom:30px;position:relative}
.flow li:not(:last-child)::after{content:"↓";position:absolute;bottom:1px;left:27.5%;transform:translateX(-50%);color:var(--soft);font-size:18px;line-height:28px}
.box{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:6px;padding:11px 14px}
.box i{position:absolute;inset:0 auto 0 0;background:var(--fill)}.box>div{position:relative}.box b{display:block}
.box .big{font-variant-numeric:tabular-nums}.box .big strong{font-size:21px}.last{border:2px solid var(--accent)}
.arm{height:1px;background:var(--line);margin:0 6px}.cut{font-size:14.5px;line-height:1.45}.cut strong{color:var(--out)}.cut small{color:var(--soft);display:block;font-size:13px}
@media(max-width:640px){.flow li{grid-template-columns:1fr}.arm{display:none}.cut{padding:6px 0 0 14px}.flow li:not(:last-child)::after{left:50%}}
"""


def table(head: list, rows: list, cls: str = "") -> str:
    """Text cells are escaped unless they are already markup (start with '<')."""
    if not rows:
        return "<p class=note>None.</p>"

    def cell(v):
        num = isinstance(v, (int, float))
        t = f"{v:,}" if num else v if v.startswith("<") else html.escape(v)
        return f"<td{' class=n' if num else ''}>{t}</td>"
    th = "".join(f"<th{' class=n' if isinstance(rows[0][i], (int, float)) else ''} scope=col>{html.escape(h)}</th>"
                 for i, h in enumerate(head))
    body = "".join("<tr>" + "".join(map(cell, r)) + "</tr>" for r in rows)
    return f"<div class=scroll><table class='{cls}'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


def graph(name: str, bars: list, ticks: list, cuts: list, x: str, y: str, gone: str, keep: str, note: str, label=False) -> str:
    """Bars split at a threshold. bars: (hover text, height, kept?); ticks: (bar position, text);
    cuts: (bar position, text, which side the text sits). `label` writes the value on each bar."""
    x0, y0, W, h = 66, 250, 840, 200
    top = max(1, *(n for _, n, _ in bars))
    size = 10 ** (len(str(top)) - 1)
    unit = next(u for u in (size // 5, size // 4, size // 2, size, size * 2) if u and top <= 5 * u)
    high, w = -(-top // unit) * unit, W / len(bars)
    X, Y = lambda i: x0 + i * w, lambda n: y0 - n / high * h
    out = [f"<line x1={x0} x2={x0 + W} y1={Y(n):.1f} y2={Y(n):.1f} class=grid /><text x={x0 - 8} y={Y(n) + 4:.1f} text-anchor=end>{n:,}</text>"
           for n in range(0, high + 1, unit)]
    gap = 24 if label else 2
    for i, (tip, n, ok) in enumerate(bars):
        out.append(f"<g><title>{tip}: {n:,}</title><rect x={X(i):.1f} y={y0 - h} width={w:.1f} height={h} fill=transparent />"
                   f"<rect class={'keep' if ok else 'gone'} x={X(i) + gap / 2:.1f} y={Y(n):.1f} width={w - gap:.1f} height={y0 - Y(n):.1f} />"
                   + (f"<text class=val x={X(i + .5):.1f} y={Y(n) - 6:.1f} text-anchor=middle>{n:,}</text>" if label else "") + "</g>")
    out += [f"<text x={X(i):.1f} y={y0 + 18} text-anchor=middle>{t}</text>" for i, t in ticks]
    for i, t, side in cuts:
        dx, anchor = (8, "start") if side == "right" else (-8, "end")
        out.append(f"<line x1={X(i):.1f} x2={X(i):.1f} y1=10 y2={y0} class=cutoff /><text class=lab x={X(i) + dx:.1f} y=20 text-anchor={anchor}>{t}</text>")
    out.append(f"<text x={x0 + W / 2} y={y0 + 40} text-anchor=middle>{x}</text>")
    return (f"<figure><figcaption><b>{name}</b><span><i class=gone></i>{gone}</span><span><i class=keep></i>{keep}</span></figcaption>"
            f"<div class=scroll><svg viewBox='0 0 920 298' role=img aria-label='{name}'><text x=0 y=20>{y}</text>{''.join(out)}</svg></div><p class=note>{note}</p></figure>")


def step_chart(c: dict, top: int = 600) -> str:
    """The 10-minute counts, one bar per 10 steps."""
    b = Counter()
    for v, n in c.items():
        b[v // 10 * 10] += n
    total, gone = sum(c.values()) or 1, sum(n for v, n in c.items() if v < STEPS_MIN)
    rest = sum(n for v, n in c.items() if v >= top)
    cuts = [[f"Under {k}" + (" (used)" if k == STEPS_MIN else ""), n := sum(x for v, x in c.items() if v < k), f"{100 * n / total:.0f}%"]
            for k in (20, 50, 100, 150, 200)]
    return graph("Steps in each 10-minute record", [(f"{v} to {v + 9} steps", b[v], v >= STEPS_MIN) for v in range(0, top, 10)],
                 [(v / 10, v) for v in range(0, top + 1, 100)], [(STEPS_MIN / 10, f"Threshold: {STEPS_MIN} steps in 10 minutes", "right")],
                 "Steps in one 10-minute record", "Records", f"Under {STEPS_MIN}: artifact, removed. {gone:,} records ({100 * gone / total:.0f}%)",
                 f"{STEPS_MIN} or more: kept. {total - gone:,} records ({100 * (total - gone) / total:.0f}%)",
                 f"Each bar is 10 steps wide. All {sum(c.values()):,} step records, before any patient is dropped. {rest:,} records of {top} steps or more are kept but not drawn."
                 ) + f"<details><summary>What other thresholds would remove</summary>{table(['Threshold', 'Records removed', 'Share'], cuts)}</details>"


def other_charts(j: dict, removed: dict) -> dict[str, str]:
    """One graph for each other threshold, drawn from the data going into its step. `removed`
    is the step table's number, which the graph's removed part must equal."""
    data = {k: {float(v): n for v, n in j[k].items()} for k in ("hr_value", "hr_run", "temp_value", "hrv_near")}
    (lo, hi), (tlo, thi) = HR_KEEP, TEMP_KEEP
    out = {}

    def legend(key, part, total, unit):
        assert part == removed[key], (key, part, removed[key])
        return f"Removed: {part:,} {unit} ({100 * part / (total or 1):.1f}%)", f"Kept: {total - part:,} {unit} ({100 * (total - part) / (total or 1):.1f}%)"

    v = data["hr_value"]
    first, last, wide = 45, 222, 3                          # both limits fall on a bar's edge
    assert (lo - first) % wide == 0 and (hi - first) % wide == 0
    b = [[f"{e} to {e + wide - 1} bpm", sum(n for x, n in v.items() if e <= x < e + wide), lo <= e < hi + 1] for e in range(first, last, wide)]
    b[0][1] += sum(n for x, n in v.items() if x < first)     # anything further out joins the end bars
    b[-1][1] += sum(n for x, n in v.items() if x >= last)
    out["hr"] = graph("HR values going into step 3", b, [((t - first + .5) / wide, t) for t in range(60, last, 30)],
                      [((lo - first) / wide, f"Lowest kept: {lo:g}", "right"), ((hi - first) / wide + 1, f"Highest kept: {hi:g}", "left")],
                      "HR, bpm", "Minutes", *legend("hr", sum(n for x, n in v.items() if not lo <= x <= hi), sum(v.values()), "values"),
                      f"Each bar is {wide} bpm wide. The lowest value in the data is {min(v):g} and the highest is {max(v):g}, before this filter. Values beyond the ends of the graph are counted in the first and last bars.")

    v = data["hr_run"]
    groups = [("10 to 29 min", 10, 30), ("30 to 59 min", 30, 60), ("1 to 2 h", 60, 120), ("2 to 4 h", 120, 240), ("4 to 8 h", 240, 480),
              ("8 to 24 h", 480, 1440), ("24 h or more", 1440, 10 ** 9)]
    assert HR_STUCK_MIN == 60
    mins = lambda a, z: int(sum(x * n for x, n in v.items() if a <= x < z))
    out["stuck"] = graph("How long HR stayed on one exact value", [(g, mins(a, z), a < HR_STUCK_MIN) for g, a, z in groups],
                         [(i + .5, g) for i, (g, _, _) in enumerate(groups)], [(2, "Threshold: 1 hour", "right")],
                         "Time HR stayed exactly the same", "Minutes of HR", *legend("stuck", mins(60, 10 ** 9), mins(0, 10 ** 9), "minutes"),
                         f"The {mins(0, 10):,} minutes where HR changed within 10 minutes are normal; they are kept but not drawn. "
                         f"The longest time on one value is {max(v):,.0f} minutes ({max(v) / 60:,.1f} hours).", True)

    v = data["temp_value"]
    first, last = 50, 130
    whole = lambda x: int(x) if x <= thi else int(-(-x // 1))   # 94.5 -> 94, 105.5 -> 106: no value crosses a threshold
    b = Counter()
    for x, n in v.items():
        b[whole(x)] += n
    out["temp"] = graph("Temperature values going into step 5", [(f"{e} °F", b[e], tlo <= e <= thi) for e in range(first, last + 1)],
                        [(t - first + .5, t) for t in range(first, last + 1, 10)],
                        [(tlo - first, f"Lowest kept: {tlo:g}", "left"), (thi - first + 1, f"Highest kept: {thi:g}", "right")],
                        "Temperature, °F", "Minutes", *legend("temp", sum(n for x, n in v.items() if not tlo <= x <= thi), sum(v.values()), "values"),
                        f"Each bar is 1 °F. {sum(n for e, n in b.items() if not first <= e <= last):,} values below {first} or above {last} are removed but not drawn.")

    v = data["hrv_near"]
    assert HRV_HR_WINDOW == 10
    groups = [("Same minute", 0, 0), ("1 to 5", 1, 5), ("6 to 10", 6, 10), ("11 to 15", 11, 15), ("16 to 30", 16, 30), ("31 to 60", 31, 60), ("Over 60", 61, 61)]
    near = lambda a, z: sum(n for x, n in v.items() if a <= x <= z)
    out["hrv"] = graph("How far each HRV value is from the nearest HR reading", [(g + ("" if a == 0 else " min"), near(a, z), z <= HRV_HR_WINDOW) for g, a, z in groups],
                       [(i + .5, g) for i, (g, _, _) in enumerate(groups)], [(3, f"Threshold: {HRV_HR_WINDOW} minutes", "right")],
                       "Minutes to the nearest HR reading, before or after", "HRV values", *legend("hrv", near(11, 61), near(0, 61), "values"),
                       "The nearest HR reading must have passed steps 3 and 4.", True)
    return out


def write(out: Path) -> None:
    d = pd.read_csv(out / "counts_by_patient.csv", dtype={"p_id": str})
    j = json.loads((out / "counts.json").read_text(encoding="utf-8"))
    f, win, days = j["facts"], j["hrv_window"], j["days"]
    T = d.groupby("step").sum(numeric_only=True).astype(int)
    by = {s: g.set_index("p_id") for s, g in d.groupby("step")}
    raw, grid, final = by["0_raw"], by["1_grid"], by[STEPS[-1]]
    has = lambda g, v: set(g.index[g[v] > 0])
    alive = {s: has(by[s], "minutes") for s in STEPS}
    at = lambda s, v="minutes": int(T.loc[s, v])
    lost = lambda i, v="minutes": at(STEPS[i - 1], v) - at(STEPS[i], v)
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "–"
    names = lambda p: ", ".join(sorted(p))
    n_all, n_data, n_final = len(raw), len(alive["1_grid"]), len(alive[STEPS[-1]])
    no_files, no_hr = set(raw.index) - alive["1_grid"], alive["1_grid"] - has(grid, "hr")
    no_hrv = alive["1_grid"] - no_hr - has(grid, "hrv")
    assert alive["1_grid"] - alive["2_has_both"] == no_hr | no_hrv
    lo, hi = HR_KEEP
    n_early = sum(j["early"].values())
    early = f"{n_early} record{'s' * (n_early != 1)} dated before {j['since']}, when the watch clock must have been wrong, " + ("were" if n_early != 1 else "was") + " left out." if n_early else ""

    # ---- the pipeline graph
    def box(title, patients, rows, cut, last=False):
        width = f"<i style='width:{100 * rows / at('1_grid'):.1f}%'></i>" if rows else ""
        size = f"<strong>{patients}</strong> patients" + (f" · {rows:,} rows" if rows else "")
        return (f"<li><div class='box{' last' if last else ''}'>{width}<div><b>{title}</b><span class=big>{size}</span></div></div>"
                + (f"<div class=arm></div><div class=cut>{cut}</div>" if cut else "") + "</li>")

    titles = ["Step 1. One-minute rows", "Step 2. Patient must have HR and HRV", f"Step 3. HR {lo:g} to {hi:g} bpm",
              f"Step 4. Stuck HR ({HR_STUCK_MIN} min or more)", f"Step 5. Temperature {TEMP_KEEP[0]:g} to {TEMP_KEEP[1]:g} °F",
              f"Step 6. Steps: {STEPS_MIN} or more in 10 min", f"Step 7. HRV has HR within {HRV_HR_WINDOW} min"]
    cuts = [f"Removes nothing<small>Repeats in the same minute are merged. <a href='#repeats'>How many</a>{' ' + early if early else ''}</small>",
            f"<strong>−{len(no_hr)} patients</strong> never had HR<br><strong>−{len(no_hrv)} patients</strong> had HR but never HRV<small><a href='#step2'>Who they are</a></small>",
            f"<strong>−{lost(2, 'hr'):,} HR values</strong><small>The whole minute goes, so these go with it: {lost(2, 'hrv'):,} HRV, {lost(2, 'temp'):,} temperature, {lost(2, 'steps'):,} steps, {lost(2, 'sleep'):,} sleep, {lost(2, 'spo2'):,} SpO2</small>",
            f"<strong>−{lost(3, 'hr'):,} HR values</strong> in {f['stuck_patients']} of {len(alive[STEPS[2]])} patients<small>The whole stuck part goes, so these go with it: {lost(3, 'hrv'):,} HRV, {lost(3, 'temp'):,} temperature, {lost(3, 'steps'):,} steps, {lost(3, 'sleep'):,} sleep, {lost(3, 'spo2'):,} SpO2</small>",
            f"<strong>−{lost(4, 'temp'):,} temperature values</strong><small>−{lost(4):,} rows left empty</small>",
            f"<strong>−{lost(5, 'steps'):,} minutes of steps</strong><small>−{lost(5):,} rows left empty</small>",
            f"<strong>−{lost(6, 'hrv'):,} HRV values</strong><small>−{lost(6):,} rows left empty</small>"]
    flow = [box("Patient list", n_all, 0, ""),
            box("Have watch data", n_data, 0, f"<strong>−{len(no_files)} patients</strong> have no watch data<small>{names(no_files)}</small>" if no_files else "")]
    flow += [box(t, len(alive[s]), at(s), c) for t, s, c in zip(titles, STEPS, cuts)]
    flow.append(box("Final sheets", n_final, at(STEPS[-1]), "One sheet per patient<small><a href='#final'>Open the sheets</a></small>", True))

    # ---- patients by variable, among those kept
    kept, var_rows, who = alive[STEPS[-1]], [], []
    for v in VARS:
        never, end = kept - has(grid, v), has(final, v)
        gone = kept - never - end
        var_rows.append([NAMES[v], n_final, len(never), len(gone), len(end)])
        who += [[NAMES[v], w, len(p), names(p)] for w, p in (("Never recorded", never), ("Lost in cleaning", gone)) if p]
    everything = set.intersection(*(has(final, v) for v in VARS if v != "spo2"))

    gone_hrv = sorted(has(grid, "hrv") & kept - has(final, "hrv"), key=lambda p: (-int(by["6_steps"].loc[p, "hrv"]), p))
    lost_hrv = table(["Patient", "HRV before step 7", "HRV", "HR", "Temperature", "SpO2", "Steps", "Sleep", "Rows"],
                     [[f"<a href='final/{p}.csv'>{p}</a>", int(by["6_steps"].loc[p, "hrv"]),
                       *(int(final.loc[p, v]) for v in ("hrv", "hr", "temp", "spo2", "steps", "sleep", "minutes"))] for p in gone_hrv])

    charts = other_charts(j, {"hr": lost(2, "hr"), "stuck": lost(3, "hr"), "temp": lost(4, "temp"), "hrv": lost(6, "hrv")})

    def step(i: int, title: str, rule: str, only=None, chart: str = "") -> str:
        a, b = T.loc[STEPS[i - 1]], T.loc[STEPS[i]]
        rows = [[NAMES[v], int(a[v]), int(a[v] - b[v]), int(b[v])] for v in NAMES if only is None or v in only]
        head = (f"<p class=note>Patients: {len(alive[STEPS[i - 1]])} before, "
                f"{len(alive[STEPS[i - 1]]) - len(alive[STEPS[i]])} dropped, {len(alive[STEPS[i]])} after.</p>")
        return f"<section id=step{i + 1}><h2><span>Step {i + 1}</span>{title}</h2><p>{rule}</p>{chart}{table(['Minutes with', 'Before', 'Removed', 'After'], rows)}{head}</section>"

    one_value = "One value at one moment"
    r, g = (lambda v: int(T.loc["0_raw", v])), (lambda v: at("1_grid", v))
    records = table(["Variable", "Raw records", "One raw record is", "Minutes with a value"], [
        *[[NAMES[v], r(v), one_value, g(v)] for v in ("hr", "hrv", "temp", "spo2")],
        ["Steps", r("steps"), "The step count of a 10-minute period", g("steps")],
        ["Sleep", r("sleep"), "One period of sleep", g("sleep")]])
    sums = table(["From records to minutes", "Steps", "Sleep"], [
        ["Raw records", r("steps"), r("sleep")],
        ["Repeated, unreadable or wrong-date records", r("steps") - f["step_records"], r("sleep") - f["nights"]],
        ["Records used", f["step_records"], f["nights"]],
        ["Minutes these records cover", f["step_minutes"], f["night_minutes"]],
        ["Minutes covered twice, counted once", f["step_minutes"] - g("steps"), f["night_minutes"] - g("sleep")],
        ["Minutes with a value", g("steps"), g("sleep")]])
    rep = pd.read_csv(out / "repeats_by_patient.csv", dtype={"p_id": str})
    for v in ("hr", "hrv", "temp", "spo2"):         # readings - unreadable - repeats = minutes
        x = rep[rep["variable"] == v]
        assert x["readings"].sum() - x["unreadable"].sum() - x["repeats"].sum() == g(v), v
    rep_rows = []
    for v in VARS:
        x = rep[rep["variable"] == v]
        rep_rows.append([NAMES[v], *(int(x[c].sum()) for c in ("readings", "repeats", "minutes_twice", "values_differ")),
                         f"<span class=n>{int((x['minutes_twice'] > 0).sum())} of {len(x)}</span>"])
    wide = rep.set_index(["p_id", "variable"])
    hit = sorted(set(rep.loc[rep["repeats"] > 0, "p_id"]))
    pair = lambda p, v: (f"<span class=n>{wide.loc[(p, v), 'repeats']:,} / {wide.loc[(p, v), 'readings']:,}</span>"
                         if (p, v) in wide.index else "no data")
    twice = f"""<h3 id=repeats>Two readings in the same minute</h3>
<p>Sometimes the watch file has more than one reading of a variable for the same minute.</p>
{table(["Variable", "Raw readings", "Repeats", "Minutes with 2 or more", "… values differ", "Patients"], rep_rows)}
<p class=note><b>Repeats</b> are the extra readings. For steps and sleep, a repeat is a second record for exactly the same period.
Records that only partly overlap are not repeats, but their shared minutes count as minutes with 2 or more.
<b>Patients</b> are those with at least one such minute, out of all who have that variable. Counted before any patient is dropped.</p>
<p><b>What we keep:</b> the average for HR, HRV, temperature and SpO2; the larger value for steps, and for sleep stages when the same period is recorded twice.</p>
<details><summary>Each patient with repeats ({len(hit)}): repeats / raw readings</summary>
{table(["Patient", *(NAMES[v] for v in VARS)], [[p, *(pair(p, v) for v in VARS)] for p in hit], "wide")}</details>
<p class=note>Also as a file: <a href="repeats_by_patient.csv">repeats_by_patient.csv</a>.</p>"""
    c = {int(float(v)): n for v, n in j["step_count"].items()}
    assert sum(c.values()) == f["step_records"]
    chart = step_chart(c)
    k = lambda x: f[x]
    assert k("nights_rem") + k("nights_full") + k("nights_over") == k("nights_three")
    rem = f"""<h3 id=rem>REM is calculated, not recorded</h3>
<p>This watch export gives only the total sleeping time, deep, light and almost awake. In many records these three do not add up to the total.
We take the time left over as REM:</p>
<p><b>REM = total − (deep + light + almost awake)</b></p>
<p>We do this only when all three stages are present (above 0), because the watch writes 0 when it did not score a stage.
Example: total 120, deep 40, light 50, almost awake 10. These add up to 100, so REM is 20 minutes.</p>
{table(["Sleep records", "Records", "REM in the sheet"], [
    ["All records used in step 1", k("nights"), ""],
    ["One or more stages is 0", k("nights") - k("nights_three"), "Empty, not calculated"],
    ["All three stages present", k("nights_three"), ""],
    ["… and time is left over", k("nights_rem"), "The time left over"],
    ["… and they add up to the total", k("nights_full"), "0"],
    ["… and they add up to more than the total", k("nights_over"), "Empty, not calculated"]])}
<p class=note>In the final sheets: {k("sheet_nights"):,} sleep records, of which {k("sheet_rem"):,} have REM, in {k("sheet_rem_patients")} patients.
REM here is an estimate: the watch did not confirm that the time left over was REM.</p>"""
    step1 = f"""<section><h2><span>Step 1</span>Put everything on 1-minute rows</h2>
<p>This step only rearranges the data. A <b>raw record</b> is one line in the watch file. A <b>minute with a value</b> is one row
of the new sheet where that variable is filled.</p>{records}
<p class=note>HR, HRV, temperature and SpO2: one record fills one minute. If a minute has two, we take the average, so minutes are slightly fewer than records.</p>
<p><b>Steps.</b> The watch gives one count at the end of every 10 minutes. We divide it evenly over those 10 minutes.
Example: 150 steps for 10:00 to 10:10 becomes 15 steps in each minute from 10:00 to 10:09. So one record fills 10 minutes.
{f["step_ten"]:,} of the {f["step_records"]:,} records used cover exactly 10 minutes.</p>
<p>While analysing, we respect the 10-minute order: we look at the total of each 10-minute record, not at single minutes, and the
threshold is decided on that total. If a 10-minute record has fewer than {STEPS_MIN} steps, it is an artifact. As with stuck HR, the whole section is removed: the steps of all 10 minutes go, not only some of them.
HR and the other variables in those minutes stay. This is done in <a href="#step6">step 6</a>.</p>
<div id=stepgraph>{chart}</div>
<p><b>Sleep.</b> The watch gives a start time, an end time, and how many minutes were light sleep, deep sleep and almost awake.
Every minute from start to end is marked asleep. Example: 04:00 to 06:00 is one record and fills 120 minutes.</p>
<p>The watch does not say when each stage happened. We do <b>not</b> divide the stages over the minutes, because that would create an artifact.
We only give, for that sleeping time, how many minutes were deep, light, almost awake and REM. These totals are written once per sleep record,
on its first minute in the sheet.</p>{sums}{rem}{twice}</section>"""

    steps = [
        step(1, "Drop patients with no HR or no HRV",
             f"The next filters depend on HR, and HRV is a main variable, so a patient who never had one of them is dropped with all their data.</p>"
             f"<p>Never had HR ({len(no_hr)}): {names(no_hr)}.</p><p>Had HR but never HRV ({len(no_hrv)}): {names(no_hrv)}."),
        step(2, f"HR filter: keep {lo:g} to {hi:g} bpm",
             f"If HR is outside the range, the whole minute is removed with everything in it. {f['hr_below']:,} values "
             f"were below {lo:g} and {f['hr_above']:,} above {hi:g}. A single minute with no HR reading stays, because other variables are recorded at different times.", chart=charts["hr"]),
        step(3, "Stuck HR: same value for 1 hour or more",
             f"If HR repeats one exact value for {HR_STUCK_MIN} or more minutes in a row, the whole stuck part is removed from "
             f"its first minute, with everything in it. Found {f['stuck_parts']:,} stuck parts in {f['stuck_patients']} patients.", chart=charts["stuck"]),
        step(4, f"Temperature filter: keep {TEMP_KEEP[0]:g} to {TEMP_KEEP[1]:g} °F",
             f"Only the temperature value is removed; the rest of the minute stays. {f['temp_below']:,} values "
             f"were below {TEMP_KEEP[0]:g} and {f['temp_above']:,} above {TEMP_KEEP[1]:g}. Rows left empty are dropped.", ("minutes", "temp"), charts["temp"]),
        step(5, f"Steps filter: 10-minute count under {STEPS_MIN}",
             f"A 10-minute record with fewer than {STEPS_MIN} steps is an artifact, so its steps are removed: "
             f"{f['step_records_artifact']:,} of {f['step_records_kept']:,} records. "
             "The graph is in <a href='#stepgraph'>step 1</a>. Rows left empty are dropped.", ("minutes", "steps")),
        step(6, f"HRV check: HR within {HRV_HR_WINDOW} minutes",
             f"An HRV value stays only if there is an HR reading from {HRV_HR_WINDOW} minutes before to {HRV_HR_WINDOW} minutes after it. "
             "Only HR that passed steps 3 and 4 counts. Rows left empty are dropped.", ("minutes", "hrv"), charts["hrv"])]
    b4 = at("6_steps", "hrv")
    window = table(["HR needed within", "HRV kept", "Share"],
                   [["Same minute" if w == "0" else f"{w} minutes" + (" (used)" if int(w) == HRV_HR_WINDOW else ""), n, pct(n, b4)]
                    for w, n in win.items()])
    steps[-1] = steps[-1].replace("</section>", f"<details><summary>What other time limits would keep</summary>{window}</details></section>")

    m_minutes = table(["Minutes with", *SHORT, "Kept"], [[NAMES[v], *(at(s, v) for s in STEPS), pct(at(STEPS[-1], v), g(v))] for v in NAMES])
    m_people = table(["Patients with", *SHORT], [["Any data" if v == "minutes" else NAMES[v], *(len(has(by[s], v)) for s in STEPS)] for v in NAMES])
    val = lambda t, p, v: int(t.loc[p, v]) if p in t.index else 0
    status = lambda p: "In final" if p in kept else "Dropped: no HR" if p in no_hr else "Dropped: no HRV" if p in no_hrv else "Dropped: no watch data"
    people = [[f"<a href='final/{p}.csv'>{p}</a>" if p in kept else p, status(p), *(days.get(p) or ("–", "–")), val(final, p, "minutes"),
               *(f"<span class=n>{val(grid, p, v):,} → {val(final, p, v):,}</span>" for v in VARS)] for p in raw.index]
    cols = table(["Column", "Meaning"], [
        ["time", "The minute"], ["hr", "Heart rate, bpm"], ["hrv", "Heart rate variability, as given by the watch"],
        ["temp", "Temperature, °F"], ["spo2", "Blood oxygen, %"], ["steps", "Steps in that minute (10-minute count ÷ 10)"],
        ["steps_active", "1 = inside a step record, 0 = not, empty = unknown"],
        ["sleep_active", "1 = asleep, 0 = not, empty = unknown"],
        ["sleep_total", "Length of the sleep record in minutes, written once, on its first minute in the sheet"],
        ["deep_sleep, light_sleep, almost_awake", "Minutes of that stage in the whole sleep record, on the same row as sleep_total"],
        ["rem_sleep", "Calculated REM minutes of that record; empty when not calculated"]])

    page = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Watch data: raw to final sheet</title><style>{CSS}</style></head><body><main>
<h1>Watch data: raw to final sheet</h1>
<p>We start with {n_all} patients and end with <a href="#final">{n_final} final sheets</a>, one per patient, one row per minute.</p>
<p class=note>Input folder: {html.escape(j["export"])}. Report made on {date.today():%d %B %Y}. How to read and use the sheets: <a href="README.md">README.md</a>.</p>
<section><h2>The pipeline, start to end</h2>
<p><b>Cleaning</b> means steps 2 to 7: dropping patients with no HR or no HRV, then removing values that are out of range, stuck or not supported by HR.
Step 1 only rearranges the data. No missing value is ever filled in.</p>
<ol class=flow>{"".join(flow)}</ol>
<p class=note>Left: what remains; the shaded part is the share of step 1 rows still there. Right: what that step removed.</p></section>
<section><h2>Patients, by variable</h2>
<p>All {n_final} final patients had both HR and HRV recorded. {len(gone_hrv)} of them lost all their HRV in cleaning (step 7); they stay,
and <a href="#nohrv">their points are listed below</a>. If a variable is missing, that column is empty in the sheet. {len(everything)} patients have HR, HRV, temperature, steps and sleep.</p>
{table(["Variable", "Final patients", "Never recorded", "Lost in cleaning", "Have it"], var_rows)}
<details><summary>Which patients are missing a variable</summary>{table(["Variable", "Why", "Patients", "Who"], who)}</details></section>
<section id=nohrv><h2>The {len(gone_hrv)} patients who lost all their HRV</h2>
<p>The watch recorded HRV for them, but none of it had an HR reading within {HRV_HR_WINDOW} minutes, so step 7 removed it all. They are kept.
Except for the “before” column, the numbers are points (minutes with a value) left after cleaning.</p>{lost_hrv}</section>
{step1}{"".join(steps)}
<section><h2>Everything in one place</h2><p>Minutes with a value after each step, all patients together.</p>{m_minutes}
<p style="margin-top:28px">Number of patients who have each variable after each step.</p>{m_people}</section>
<section id=final><h2>Final data</h2><p><a href="final/">Open the folder with the {n_final} final sheets</a>, or open one patient from the list below.
The count for every patient at every step is in <a href="counts_by_patient.csv">counts_by_patient.csv</a>.</p>
<details><summary>Columns in each sheet</summary>{cols}</details>
<details><summary>All {n_all} patients: minutes in step 1 → final</summary>{table(["Patient", "Status", "First day", "Last day", "Rows in sheet", *(NAMES[v] for v in VARS)], people, "wide")}</details></section>
</main></body></html>"""
    (out / "report.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
