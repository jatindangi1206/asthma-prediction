# AIIMS asthma study: evaluation protocol, processing check and numbers

Language: ASD-STE-100 Simplified Technical English.
Data: the watch export of 20 Nov 2026 only. Labels: `AIIMS_patients.xlsx` (built 26 Nov 2026, one date corrected on 2 Dec 2026).
Status: data is ready. Decisions 1–8 are applied. No model is trained. No path is run.
All numbers come from `scripts/run_aiims.sh prepare`. The tables are in `data/aiims/reports/eda/`.

---

## Part 1. Evaluation protocol

### 1.1 Scope

1. One model is trained on adults and children together.
2. The model gives one probability for each patient-day.
3. There are two tasks:
   - **Detection.** Is day D an exacerbation day?
   - **Onset.** Does a new episode start on the next day (`--horizon 1`)? The labels also hold 1 to 3 days.
4. Each task has its own tables. Do not put the two tasks in one table.

### 1.2 Which days are scored

1. A day is **scoreable** if it has at least one minute with valid heart rate (HR).
2. An exacerbation day is a day from the first date to the last date of an episode in the sheet. Both dates are exacerbation days.
   - Adults: start date to end date.
   - Children: onset date to visit date.
3. The sheet covers days up to 24 Nov 2026. The watch data stops on 19 Nov 2026. Thus every recorded day has a label.
4. An onset day is a scoreable day that is not in an episode. It is not one of the last 3 days of the patient's record.
5. An onset day is positive if a new episode starts on the next day.

### 1.3 Patient split

| Cohort | Exacerbation | Non-exacerbation | Total | Exacerbation ratio |
|---|---|---|---|---|
| Full cohort | 47 | 151 | 198 | 23.74% |
| External validation (20%) | 9 | 30 | 39 | 23.08% |
| Internal cohort (80%) | 38 | 121 | 159 | 23.90% |
| Training (80% of internal) | 31 | 97 | 128 | 24.22% |
| Internal validation (20% of internal) | 7 | 24 | 31 | 22.58% |

"Exacerbation" here means: the patient has one or more exacerbation days with valid HR.

| Set | Adults (exacerbation / total) | Children (exacerbation / total) |
|---|---|---|
| Full cohort | 26 / 127 | 21 / 71 |
| External validation | 5 / 25 | 4 / 14 |
| Internal cohort | 21 / 102 | 17 / 57 |
| Training | 17 / 82 | 14 / 46 |
| Internal validation | 4 / 20 | 3 / 11 |

### 1.4 Rules for the split

1. Split by patient. Do not put one patient in two sets.
2. Make the strata from two items: group (adult or child) and exacerbation status. This gives 4 strata.
3. In each stratum, put 20% of the patients in the test side. Round to the nearest whole patient. Round a half up.
4. Use seed 42 for the external split. Do not change this seed. The external set is the same in every run.
5. Use seeds 0, 1, 2, 3 and 4 for the training and internal validation split. Each seed gives a new split. The set sizes do not change.
6. Compare methods, windows and models on internal validation only.
7. Do not use the external set to select a method, a window or a model. Use the external set one time, for the one model that you selected.

### 1.5 Temporal and random masking

| Strategy | Training portion (80%) | Held-out portion (20%) |
|---|---|---|
| Temporal holdout | Past observations | Future observations |
| Random masking | Observed values | Randomly masked values |

Applied independently to HR, HRV and temperature.

1. Use the training patients only.
2. Use a patient's channel only if it has 20 or more readings.
3. Give the method the 80%. Compare each hidden reading with the latest estimate at or before its time.
4. Score with MAE, RMSE and bias. Compare with two references: the last shown reading (`locf`) and the patient's median.

### 1.6 Lookahead horizon (new smoothing metric)

This metric tells how far into the future a smoother looks. It uses the same patients and channels as 1.5.

1. Cut the patient's series at 25%, 50% and 75% of its readings.
2. For each cut t, run the smoother on the data up to t + h. Use h = 0 h, 1 h, 6 h, 1 day, 3 days, 7 days and 30 days.
3. Compare the estimate at t with the estimate at t from the run on all the data.
4. The **lookahead horizon** is the smallest h after which the estimate stays within 1% of the patient's SD.
5. A horizon of 0 h means that the smoother is causal. "Beyond 30 days" means that it uses data from more than 30 days later.

Paths 4 and 5 use `gammadglm`. It sets its parameters from the whole recording, so it sees future data. This is a decision. The lookahead horizon gives its size.

First measurement, 2 patients, HRV: `locf` 0 h; patient median beyond 30 days; `anrewma` 0 h and 24 h; `gammadglm` 0 h and 6 h; `kim` 30 days and beyond 30 days. The full run gives the cohort values.

`anrewma` is the only smoother that the selftest finds causal. On one real patient, its estimate at a cut changed when up to 6 h of later data were added. It became the same with 24 h. The probable cause is the minimum segment length: a segment that is cut short is processed differently. A system that runs in real time has the same short segment. Thus the metric shows a real effect. This is not examined yet.

### 1.7 Scoring

1. Flag a day if its probability is 0.5 or more.
2. Calculate TP, FP, TN and FN from the flags. Calculate AUROC, sensitivity, specificity, PPV and Brier score.
3. Calculate the 95% intervals by resampling test patients, not days. Use 200 resamples in the path runs. Use 1000 resamples in the final external run.
4. Calculate lead time (onset) and detection delay (detection) for each episode.
5. The run stops if two compared rows use different test days, positives or patients.

### 1.8 Procedure

1. Prepare the data: `scripts/run_aiims.sh prepare`. **Done.** This also fills the report.
2. Decision 8 is made (4.3).
3. Run the holdout: `scripts/run_aiims.sh holdout`. It runs temporal, masking and lookahead (approximately 1 h). It fills the lookahead column in the report.
4. Run the paths on internal validation: `scripts/run_aiims.sh paths`. After path 1, this also runs path 1 without the wear columns (decision 8).
5. Select one input, one window and one model from the validation results.
6. Run that one model on the external set: `scripts/run_aiims.sh final <task> <input> <model> <days>`.

---

## Part 2. Processing check

Status: **OK** = correct and verified. **CHANGED** = different from the report or the earlier setup; now correct. **DECIDED** = a person decided on 2 Dec 2026; now applied.

| # | Check | Status | Result |
|---|---|---|---|
| 1 | One 1-minute row for each minute | OK | HR, HRV, temperature and SpO2 go to the minute. Two readings in one minute give their mean. |
| 2 | Steps and sleep spread across their minutes | OK | A chunk covers start to end, without the end minute. Its count is divided equally. The selftest shows that the totals do not change. |
| 3 | HR limit 48–210 | OK | 0.10% of HR minutes are below 48. None are above 210. After cleaning, no HR value is out of range. |
| 4 | Temperature limit 95–104 °F | OK | 21.3% of readings are below 95. 0.19% are above 104. After cleaning, no value is out of range. |
| 5 | Steps: a chunk under 100 is ghost data | DECIDED | Applied. It removes 46.9% of step chunks and 11.4% of steps. |
| 6 | Keep a minute only if it has valid HR | DECIDED | The same minute. No window. After cleaning, no value of any channel is in a minute without HR. This keeps 460,208 of 737,959 HRV readings, and 553,561 of 1,067,219 temperature readings. |
| 7 | Order Step 1 → Step 2 → Step 3 | OK | The code runs the three steps in this order. The selftest checks it. |
| 8 | Source | DECIDED | The export only. The earlier pass1 files are not used. |
| 9 | Labels | CHANGED | Labels come from the sheet, for both groups. They agree with the sheet on all 338 scored exacerbation days (0 differences). For a child, every day from onset to visit is an exacerbation day. 333 other sheet exacerbation days have no valid HR. |
| 10 | Exacerbation day count | DECIDED | Both end dates count (see 4.1). 671 calendar days. |
| 11 | Onset after the visit | DECIDED | Corrected in the sheet: onset 28/11/26 is now 28-10-2026 (see 4.2). |
| 12 | Scoreable day | CHANGED | A day with valid HR, as the report says. The adult setup used "a day with HRV". |
| 13 | Split | CHANGED | Strata are group × exacerbation status. The sets add up. Each child set adds up to its parent. The external set is the same for all 5 seeds. |
| 14 | Holdout | OK | Temporal = the last 20% of a patient's readings. Masking = a random 20%. HR, HRV and temperature, each alone. Lookahead is added (1.6). |
| 15 | Stale results | OK | All old results are deleted. `data/aiims` has no stored results. Thus no old result can be used again by mistake. |
| 16 | SpO2 | DECIDED | It goes to no model (see 3.7). |
| 17 | Model inputs | CHANGED | The report's list of model inputs was not correct. Part 3.6 gives the correct list. |

### 2.1 Errors found in the report, now corrected

1. The table "VARIABLE / INTO MODEL, PER DAY" was not correct. Each channel also gives the gap between readings (`minute_diff`: mean, SD, min, max) and the number of readings in the day (`n_rows`). Steps give the mean, SD, min and max of steps **per walking minute**, not a daily total. For sleep stages, "count" is the minutes with a sleep record, not a count of bouts. The report now has the correct list for each path.
2. "All variables go to every model" was not true. SpO2 goes to no model. Path 8 gives only HRV, HR and temperature.
3. Path 2 ("smoothed") also gives the raw values, the residual and a gap flag.
4. Path 8 has no sleep or activity. `mantis_clf` reads only the three series.
5. No model reduces the embedding. MOMENT gives 768 numbers and Mantis 512, for each signal.
6. There are 5 change-point detectors, not 4, and 13 metrics, not 19.
7. The path runs use 200 bootstrap resamples, not 1000.
8. "HRV fills its 10 minutes" (Step 3) was not what the code does. An HRV reading stays only in its own minute.
9. The report counted 570 exacerbation days with End − Start. A one-day episode then has 0 days.

---

## Part 3. Numbers

### 3.1 Patients

| | All | Adults | Children |
|---|---|---|---|
| Patients in the sheet | 209 | 134 | 75 |
| Male · female (not recorded) | 105 · 103 (1) | 50 · 83 (1) | 55 · 20 |
| Age, years: range · median | 12–55 · 24 | 15–55 · 38 (2 not recorded) | 12–17 · 14 |
| Patients with an episode in the sheet | 77 | 46 | 31 |
| Episodes | 119 | 80 | 39 |
| Exacerbation days (both end dates) | 671 | 311 | 360 |
| Patients with a watch folder | 207 | 133 | 74 |
| Patients with valid HR (the cohort, N) | **198** | 127 | 71 |
| Patients with an exacerbation day that has valid HR | 47 | 26 | 21 |

11 patients are not in the cohort: 2 have no watch folder, 9 have no minute with valid HR.
28 patients have an episode in the sheet and valid HR, but no valid HR on an episode day. The split counts them as non-exacerbation.

### 3.2 Records through the three cleaning steps

| Stage | Rows | Patients | HR | HRV | Temperature | Steps | Sleep |
|---|---|---|---|---|---|---|---|
| Raw records | 12,243,118 | 207 | 9,277,466 | 738,991 | 1,374,600 | 790,854 | 61,207 |
| After Step 1 (1-minute rows) | 18,495,633 | 207 | 9,243,089 | 737,959 | 1,359,251 | 7,704,378 | 5,506,237 |
| After Step 2 (limits) | 18,495,633 | 207 | 9,234,097 | 737,959 | 1,067,219 | 4,094,968 | 5,506,237 |
| After Step 3 (HR filter) | 9,234,097 | 198 | 9,234,097 | 460,208 | 553,561 | 1,150,720 | 2,237,774 |

Raw step and sleep rows are chunks. After Step 1, a number is minutes with a value.
After Step 3: adults 6,396,034 minutes, children 2,838,063.

### 3.3 Task days (full cohort)

| | Detection | Onset (next day) |
|---|---|---|
| Days scored | 15,786 | 14,984 |
| Positive days | 338 (2.14%) | 51 (0.34%) |
| Episodes | 66 | 51 |
| Patients with a positive day | 47 | — |

Onset within 1 to 3 days: 152 positive days, 55 episodes.

### 3.4 Days and positive days in each set

**About TP.** TP (true positives) is a result of a model. It does not exist before the run. This table gives P, the number of positive days in each set. TP in a set can not be more than P. Training P is what the model learns from. Validation and external P is what TP is counted against.

Detection and onset are scored on the same patients. The window (1 to 7 days) does not change these numbers: `join` keeps every labelled day.

**Seed 0:**

| Set | Patients (adults / children) | Detection days | Detection P (episodes) | Onset days | Onset P, next day (episodes) |
|---|---|---|---|---|---|
| Training | 128 (82 / 46) | 9,973 | 280 (47) | 9,393 | 37 (37) |
| Internal validation | 31 (20 / 11) | 2,492 | 30 (7) | 2,389 | 7 (7) |
| External validation | 39 (25 / 14) | 3,321 | 28 (12) | 3,202 | 7 (7) |

**All seeds.** The external set does not change: 3,321 days, P = 28 (detection), P = 7 (onset).

| Seed | Training: detection days · P · episodes | Training: onset P | Validation: detection days · P · episodes | Validation: onset P |
|---|---|---|---|---|
| 0 | 9,973 · 280 · 47 | 37 | 2,492 · 30 · 7 | 7 |
| 1 | 10,095 · 226 · 46 | 39 | 2,370 · 84 · 8 | 5 |
| 2 | 9,837 · 218 · 39 | 30 | 2,628 · 92 · 15 | 14 |
| 3 | 10,594 · 220 · 44 | 35 | 1,871 · 90 · 10 | 9 |
| 4 | 9,831 · 274 · 43 | 37 | 2,634 · 36 · 11 | 7 |

**Caution.** The external set has a low rate of exacerbation days: 0.84%, against 2.81% in training (seed 0). The split makes the patients equal, not the days. The external onset result will come from 7 episodes. Its interval will be wide.

### 3.5 Holdout readings (training patients, seed 0)

| Signal | Training patients with the signal | Patients used (20+ readings) | Readings | Training portion (80%) | Held-out portion (20%) |
|---|---|---|---|---|---|
| HR | 128 | 116 | 5,339,459 | 4,271,572 | 1,067,887 |
| HRV | 90 | 80 | 269,411 | 215,530 | 53,881 |
| Temperature | 80 | 67 | 337,680 | 270,147 | 67,533 |

The same counts apply to temporal holdout and random masking. Lookahead uses the same patients and 3 cuts for each.

### 3.6 Inputs and outputs for each path

The columns were counted on real `join` tables. The check built every path on 4 patients (2 adults, 2 children). The columns do not change with the patients or with the source.

**The base table (path 1).** For each day, `join` gives these columns:

| Channel | Columns for each day | Number |
|---|---|---|
| HR | mean, SD, min, max of the minute values · `minute_diff` mean, SD, min, max · `n_rows` (minutes worn) | 9 |
| HRV | mean, SD, min, max of the readings · `minute_diff` × 4 · `n_rows` | 9 |
| Temperature | mean, SD, min, max of the readings · `minute_diff` × 4 · `n_rows` | 9 |
| Steps | mean, SD, min, max of steps per walking minute (no daily total) · `minute_diff` × 4 · `n_rows` (walking minutes) | 9 |
| `sleep_active` | minutes asleep · bouts · `minute_diff` × 4 · `n_rows` | 7 |
| `steps_active` | minutes walking · bouts · `minute_diff` × 4 · `n_rows` | 7 |
| Deep, light, almost-awake sleep | for each stage: minutes in the stage · "bouts" (= minutes with a sleep record, the same for all three) · `minute_diff` × 4 · `n_rows` | 21 |
| SpO2 | not given to any model (3.7) | 0 |
| **Total** | | **71** |

`minute_diff` = the minutes since the channel's previous reading. `n_rows` = the readings in that day.
With a window of X days, each column is repeated for each day (`_d0` … `_d6`). 7 days give 497 columns.

**Each path.** The path changes only the HR and HRV block. The other 53 columns are the same in paths 1 to 7. Paths 9 and 10 keep the time series (section 6 of `aiims_bias_and_data_use.md`).

| Path | Input artifacts | HR and HRV block, for each signal, for each day | Columns: 1 day · 7 days | Output |
|---|---|---|---|---|
| 1 raw | none | raw value, `minute_diff` (each mean, SD, min, max) · `n_rows` = 9 | 71 · 497 | one probability for each test day |
| 2 smoothed (× 10 smoothers) | smooth | raw value, smoothed, residual, `gap_flag`, `minute_diff` (each × 4) · `n_rows` = 21 | 95 · 665 | same |
| 3 raw + change points | detect on raw | from the detector table: raw value, noise z, noise scale, re-entry jump, re-entry gap, armed, 5 detector magnitudes and their mean, 5 "available" flags (each × 4) · 6 alarm flags as count and bouts · `n_rows` = 81. No `minute_diff` | 215 · 1,505 | same |
| 4 smoothed + change points | smooth + detect on smoothed | smoother block (21) + detector block (85: path 3's 81 + the smoothed value). The raw value comes in two times | 265 · 1,855 | same |
| 5 residual + change points | smooth + detect on residual | smoother block (21) + detector block on the residual (85) | 265 · 1,855 | same |
| 6 surprise + change points | forecast + detect on surprise | forecaster block: raw value, predicted, surprise, tail, `gap_flag`, `minute_diff` (each × 4) · `n_rows` + detector block on the surprise | 273 · 1,911 | same |
| 7 embedding | encode | raw block (9) + the embedding of the X-day window, not repeated for each day: MOMENT 768 or Mantis 512 numbers. No reduction | MOMENT 1,607 · 2,033; Mantis 1,095 · 1,521 | same |
| 8 MantisV2 as the model | none (`--profile 55 --channels hrv,hr,temp`) | HRV, HR and temperature: 55 time-of-day slots × 7 days each, + their 9 day columns each. No steps, sleep or activity | 1,344 (7 days only) | same |
| 9 day shape + own baseline | none (`--profile 24 --shape True --baseline 28`) | raw block (9) + 24 hourly slots + HR and HRV asleep, at rest, walking, by night and by day (12) + each value's deviation from the patient's own previous 28 days (wear columns get none). All channels also get hourly slots and deviations | 553 · 3,871 | same |
| 10 the recorded series | none (`--days 7 --profile 288 --baseline 28 --channels hrv,hr,temp,steps,sleep_active`) | HR, HRV, temperature, steps and sleep: 288 five-minute slots × 7 days = 2,016 points each, and the same as deviations from the same time of day over the previous 28 days. `minirocket` and `gru_series` read only these 10 series | 20,587 (7 days only) | same |

**How each classifier reads the table.**

| Model | Reads |
|---|---|
| `always_no` | nothing; it gives 0 for every day |
| `xgboost`, `catboost` | every column as given; a blank goes down a learned branch |
| `rnn`, `lstm` | the days of the window are the time steps; each column is scaled by its largest training value, with a "present" flag; a blank becomes 0 |
| `mantis_clf` (path 8) | only the three series (HRV, HR, temperature), 385 points each; it ignores the day columns |
| `minirocket` (path 10) | the 10 series (2,016 points each), scaled by the training mean and SD, an empty slot set to 0, and a mask channel for each; fixed random convolutions give ~10,000 features; a class-balanced logistic regression gives the probability |
| `gru_series` (path 10) | 2,016 time steps; each step holds, for every channel, the scaled value, a "present" flag and the time since its last reading. It trains on the GPU |
| `minirocket_mask`, `gru_series_mask` (path 10) | the masks (and gaps) only, no values: the decision 8 check for the series models |

### 3.7 Why SpO2 goes to no model

1. The export has 13,847 SpO2 records. This is 0.15% of the number of HR records.
2. The usual interval between two SpO2 records is 100 minutes.
3. After cleaning, 78 readings remain, in 34 patients, on 0.45% of the scored days.
4. A day column that is empty on more than 99% of days can not describe a day.
5. A value on the few other days shows that the patient did a spot check. It does not show the condition of the patient's breathing.

### 3.8 Inputs in training and in testing

1. Training and testing get **the same columns**. Only the rows are different: training-patient days, then validation-patient (or external-patient) days. Part 3.4 gives the row counts.
2. These items use **training rows only**:
   - the fit of every model;
   - the scale of `rnn` and `lstm` (the largest absolute value of each column in training);
   - the class weight (`scale_pos_weight` in `xgboost`, balanced in `catboost`, half-positive batches in `rnn` and `lstm`).
3. These items run on **each patient's own record, before the split**. They use no label:
   - the smoothers, the change-point detectors, the forecasters and the encoders.
   This is not a leak between patients. But 9 of the 10 smoothers use the whole record to set their parameters. Thus a value at day D has seen data after day D. The lookahead horizon (1.6) gives how far.
4. A missing value stays missing. `xgboost` and `catboost` send it down a learned branch. `rnn` and `lstm` get 0 and a "present" flag. No value is filled in.
5. The output of every model is one probability for each test day: `p_id, date, y, y_prob, event, group`. The evaluate step makes the metrics from this table.

---

## Part 4. Decisions

| # | Decision (2 Dec 2026) | Applied |
|---|---|---|
| 1 | A step chunk under 100 is ghost data | yes |
| 2 | HRV and temperature count only in a minute with valid HR (no ±10 / ±15 min window) | yes |
| 3 | The export only; the HR filter (wear time) as built | yes |
| 4 | Both end dates of an episode are exacerbation days | yes |
| 5 | Correct the onset that falls after the visit | yes: 28-10-2026 |
| 6 | Paths 4 and 5 keep `gammadglm` (it sees the future); measure the lookahead horizon | yes |
| 7 | SpO2 goes to no model; the reason is in the report | yes |
| 8 | Keep the wear-time columns; run path 1 again without them as a check | yes: `--wear False` (4.3) |

### 4.1 Decision 4, with an example

The sheet gives each episode two dates. The question was: how many days is an episode? (The dates below are examples.)

| Episode in the sheet | End − Start | Both end dates |
|---|---|---|
| One date only: 10-01-2026 (start = end) | 0 days | 1 day (10 Jan) |
| 10-01-2026 to 16-01-2026 | 6 days | 7 days (10, 11 … 16 Jan) |

The sheet's Notes use End − Start. That gives 0 days for a one-day episode, as if the patient was not ill on that day. The code marks each day from the first date to the last date, so both end dates are included. 553 days with End − Start; 671 with both end dates. This changes only the number in the report. The labels were always made with both end dates.

### 4.2 Decision 5

One child episode had its onset (28/11/26) 24 days after its visit (04-11-2026). An onset can not come after the visit. The month is the most probable error: 28-10-2026 is 7 days before the visit. The median time from onset to visit for children is also 7 days. The sheet now has 28-10-2026, with a cell comment and a line in its Notes. The old sheet is in `data/aiims/AIIMS_patients.before_2026-12-02.xlsx`. **Confirm this date with the source record.** The sheet's build script is not on this computer. Add the correction there too, or the next build will lose it.

### 4.3 Decision 8: the wear-time columns

**The fact.** Each channel gives the model `n_rows` (readings in the day; for HR, the minutes that the watch was worn) and `minute_diff` (the gaps between readings). These columns tell the model how much the patient wore the watch.

**The problem.** Patients with an exacerbation wore the watch more and for longer (internal cohort):

| | Exacerbation patients | Other patients |
|---|---|---|
| Adults: hours worn per day (median) | 11.3 | 5.8 |
| Children: hours worn per day (median) | 8.6 | 4.1 |
| Adults: labelled days (median) | 192 | 14 |
| Children: labelled days (median) | 163 | 17 |

Thus a model can learn "this patient wears the watch a lot, so this patient has exacerbations". This is about the patient's habit, not about the patient's breathing. It can make the AUROC look good for the wrong reason.

On the exacerbation days of the same patient, wear does not change much (adults +48 min per day, p = 0.26; children −57 min, p = 0.55). Thus the risk is between patients, not between days.

**The decision (2 Dec 2026).** Keep them in the main run, and add one check:
1. Run path 1 two times with the same split and models: with the wear columns, and without them (`n_rows` and `minute_diff` removed).
2. If the AUROC falls much without them, the model uses wear habit. Report this, and use the run without them as the main result.
3. If the AUROC stays the same, the model uses the signals. Keep the main run.

This costs one more path-1 run (minutes). It does not change the other paths. Without the wear columns, path 1 has 26 of its 71 day columns (182 of 497 at 7 days). `scripts/run_aiims.sh paths` runs it after path 1, with `--wear False`; `join` keys it separately, and the runs table marks it `wear = False`. Other columns also carry some wear; `aiims_bias_and_data_use.md` (3.4) lists them.

## Part 5. Deleted on 2 Dec 2026

`data/runs/` (83 GB), `data/reports/`, `data/processed/`, `data/logs/`, `data/aiims_adult/`, and the old result files `results_all_paths.md`, `table_5_5_per_seed.csv`, `aiims_adult_eda.md`, `aiims_adult_evaluation_plan.md`.
Kept: `data/raw/` (inputs), `data/old/` (results the code can not make again), `data/aiims/` (the study).
The old cohort-level smoothing files under `data/reports/smoothing/` were in git. Git shows them as deleted. They go out of the repository at the next commit.
