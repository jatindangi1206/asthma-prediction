# How to supply the data without bias, and how to use all of it

Language: ASD-STE-100 Simplified Technical English.
Scope: the AIIMS study, one combined model for adults and children, 198 patients, the watch export only. Section 6 is about the time series itself.
Status: research and recommendations. No model is run. Run time is not a limit.
The numbers come from `data/aiims/processed/` and `data/aiims/reports/eda/` (2 Dec 2026). The sources are at the end.

---

## 1. The principle

A result is correct only if the model gets the same data that it will get in use. In use, the model sees:

1. a patient that it did not see in training;
2. only the days up to today;
3. no label.

Each rule below keeps one of these three conditions. Saeb et al. (2017) found that almost half of the wearable studies they examined mixed the records of one person into training and test, and thus reported an accuracy that was too high. Kapoor and Narayanan (2023) found the same type of error ("leakage") in 294 papers in 17 fields. When they corrected it, complex models were not better than simple ones.

---

## 2. Status of each type of bias in this study

**OK** = the design already prevents it. **RISK** = the design permits it; do the action. **LIMIT** = the data causes it; report it.

| # | Bias | Status | In this study | Action |
|---|---|---|---|---|
| B1 | One patient in training and in test | OK | The split is by patient. | None. |
| B2 | A method selected on the test patients | OK | Methods are compared on internal validation. The external set is used one time. | Keep this rule. Do not run more than one model on the external set. |
| B3 | A feature that sees future data | RISK (by decision) | 9 of 10 smoothers set their parameters from the whole record. Paths 4 and 5 use `gammadglm`. | Measure it (lookahead horizon, done). Do 3.3. |
| B4 | Wear time instead of physiology | RISK | Median worn minutes: 898 on exacerbation days, 510 on other days. | Decision 8 check (done). Do 3.4. |
| B5 | Long follow-up gives more weight | RISK | Exacerbation patients: median 192 labelled days (adults); other patients: 14. | Do 3.5. |
| B6 | Different label rules for the two groups | RISK | Adult episode: median 1 day. Child episode: median 8 days. Positive days: adults 1.51%, children 3.25%. | Do 3.6. |
| B7 | Season | RISK | Positive days: January 6.9%, June 0.08%. | Do 3.7. |
| B8 | Thin external set | LIMIT | 9 exacerbating patients, 12 episodes, 28 positive days (detection); 7 onsets. | Do 3.8. |
| B9 | Model choice on few patients | RISK | Each validation set has 7 exacerbating patients. | Do 3.9. |
| B10 | Threshold and calibration | RISK | The flag threshold is 0.5. Class weights move the probabilities up. | Do 3.10. |
| B11 | A step that pools patients before the split | OK, keep it so | Smoothers, detectors, forecasters and encoders work on one patient at a time, with no label. The change-point detectors have no population prior. | Do not set any method's settings from the whole cohort. |
| B12 | The foundation models | OK | MOMENT, Mantis, Chronos, TimesFM and Timestral are pretrained on public data and frozen. They saw no label from this study. | None. |

---

## 3. Actions to supply the data without bias

### 3.1 Keep the split rules (B1, B2)

1. Split by patient. Keep the external set fixed (seed 42).
2. Fit every model, every scale and every class weight on training rows only. The code does this now.
3. Use the external set one time, for one selected model.
4. Report the study to the TRIPOD+AI checklist (Collins et al., 2024). It has 27 items and applies to regression and machine learning.

### 3.2 Do not fit anything on the pooled cohort (B11)

1. Do not set smoother settings from statistics of the whole cohort. `scripts/smoothing_study.py derive` does this. If you use it, use the training patients only.
2. Do not reduce the embedding (PCA) before the split. If you reduce it, do it inside the model fit, on training rows.

### 3.3 Future data in features (B3)

The decision of 2 Dec 2026 is: paths 4 and 5 keep `gammadglm`. This section does not change that decision. It tells how to report it correctly.

1. Run the holdout. Report the lookahead horizon of each smoother beside its result.
2. For the onset task, a feature that sees after day D can see the start of the episode. Thus an onset result with a smoother that looks ahead more than 1 day is not valid as a prediction. Write this in the report.
3. Run paths 4 and 5 one more time with `anrewma` (horizon 0–24 h on the first patients) as a sensitivity check. If the result falls, the first result used future data.
4. The detectors, forecasters and encoders use only earlier data. Path 3 (raw + change points) and path 6 (surprise) are thus the clean comparisons for onset.

### 3.4 Wear time (B4)

The decision 8 check removes `n_rows` and `minute_diff` (45 of the 71 day columns). Other columns also carry wear:

| Column | Why it carries wear |
|---|---|
| sleep minutes, step minutes, stage minutes, "bouts" | more worn minutes give more recorded minutes |
| `gap_flag` (paths 2, 4, 5, 6) | marks gaps in the record |
| `armed`, `*_available`, `reentry_gap_min` (paths 3–6) | depend on how long the watch was worn |

Actions:
1. Do the decision 8 check (path 1 with and without wear columns). It is ready in `scripts/run_aiims.sh paths`.
2. Add a second, stricter check: divide the duration columns by the worn minutes of the day (for example, sleep minutes per worn hour). This keeps the information and removes most of the wear. This needs a small change in `join`.
3. Compare the result per day with the result per episode. Wear changes between patients more than between days of one patient (adults +48 min on exacerbation days, p = 0.26). A per-episode result is less sensitive to wear.
4. Missing data is not random in wearable studies. It can be related to the health of the person (see the sources on compliance). Do not remove patients or days because of low wear only for one arm of a comparison. Apply any wear rule to all arms.

### 3.5 Long follow-up (B5)

A patient with 300 days has 300 rows. A patient with 14 days has 14. The patients with exacerbations have the most days. Thus they control the fit and the per-day metrics.

1. Report the metrics per day (now) and also with each patient at equal weight (mean of per-patient results).
2. As a sensitivity check, train with a sample weight of 1 / (days of the patient) on each row.
3. The bootstrap already resamples patients, not days. Keep this.

### 3.6 Different label rules in the two groups (B6)

The adult sheet gives start to end of the exacerbation. The child sheet gives onset to the doctor's visit. A child episode is thus approximately 8 times as long. A combined model can learn "child = more exacerbation days".

1. Report every result for adults and for children separately. The code does this (`group` column).
2. Compare the two tasks. The onset task has one onset per episode in both groups. Thus it is less sensitive to the two label rules than detection.
3. As a sensitivity check, make a harmonised detection label: only the first 3 days of each episode, in both groups. Compare the result.
4. Do not give the group (adult or child) to the model as an input in the main run. Give it in one extra run. If the result is much better with it, the model uses the label rule and not the physiology.

### 3.7 Season (B7)

Most exacerbations are in December to February. Temperature and steps change with the season. Thus they can show the season and not the disease.

1. Compare the months that each set covers (training, validation, external). Report the table.
2. Report the AUROC inside each season (winter: Dec–Feb; other months).
3. Do one temporal check: train on days before a date, test on later days of other patients. If the result falls, the model depends on the time of year.

### 3.8 The thin external set (B8)

Riley et al. (2021) show that a common rule (100 events and 100 non-events) is often not enough for a precise external result. In their example, approximately 100 to 180 events were necessary. This external set has 28 positive days from 12 episodes in 9 patients, and 7 onsets.

1. Report the external result with its 95% interval. Do not report the point value alone.
2. Count events as episodes and patients, not only as days. The days of one episode are not independent.
3. Give the internal estimate from 3.9 beside it. It uses all 159 internal patients.
4. When the sheet is updated and more patients are recorded, test the same locked model again on the new patients. This is the strongest external test.

Steyerberg and Harrell (2016) write that a single random split works only when it is not necessary, and they prefer resampling. Thus the external set alone is not sufficient evidence. 3.9 adds the resampling.

### 3.9 Model choice on few patients (B9)

Each validation set has 7 exacerbating patients. A model can win on 7 patients by chance. Varma and Simon (2006) show that an error estimate is biased when the same data selects the model and scores it.

1. Replace the 5 random 80:20 splits of the internal cohort with **repeated, stratified 5-fold cross-validation by patient** (5 folds × 5 repeats = 25 fits for each cell). Each internal patient is then in validation one time in each repeat. All 38 internal exacerbating patients are used for validation.
2. Select the input, window and model on the mean over the 25 folds.
3. If you tune a setting (for example the tree depth), tune it inside the training folds only (nested cross-validation).
4. Train the final model on **all 159 internal patients**, not only the 128 training patients. Then test it one time on the external set. The `final` stage now trains on the 128 training patients only. This needs a change to `join` (the `evaluate_on="external"` split).

### 3.10 Threshold and calibration (B10)

Van Calster et al. (2019) show that a model can rank well and still give wrong probabilities. Class weights move the probabilities up, so 0.5 is not a natural threshold.

1. Select the threshold on the validation folds, never on the external set. Use a clinical rule, for example "1 false alarm in 30 days" or a fixed sensitivity.
2. Report the calibration (calibration curve, Brier score, calibration slope).
3. If the probabilities are not calibrated, recalibrate on the validation folds (for example, Platt scaling) before the external test.

---

## 4. Actions to use all the data

Run time is not a limit. Each item gives the gain, the cost and the bias check.

### 4.1 A personal baseline for each patient

Mishra et al. (2020) found 63% of COVID-19 cases before symptoms from smartwatch data. They compared the resting heart rate of each person with that person's own normal. This study gives the model absolute values (for example, HR mean 84 bpm). Patients are different from each other.

1. For each day, calculate each value relative to the patient's own trailing baseline: the median and spread of the previous 14 to 28 days.
2. Use only earlier days (expanding or trailing window). Then this feature is causal.
3. This is the largest probable gain. It removes most of the difference between patients, including part of the wear difference (B4).

### 4.2 A longer history

1. The window is 1 to 7 days. Add a 28-day baseline summary (4.1) beside the 7-day window.
2. For the sequence models, try 14 and 28 days.

### 4.3 More positive examples for onset

The next-day onset task has 51 positive days. The 1-to-3-day label has 152.

1. Train on the 1-to-3-day label (or on both tasks together) and score on the next day. The model then learns from 3 times as many examples. The scored question does not change.
2. Report this as a separate row, because the training label is different.

### 4.4 The full minute record

Path 8 cuts each day into 55 slots. The watch gives HR every minute (1,440 points a day).

1. Give the sequence models the full minute series. Timestral takes up to 32,768 points: 7 days × 1,440 = 10,080 points fits.
2. Keep a "present" mask for each minute. Do not fill gaps.

### 4.5 Learn from the minutes that have no label

Self-supervised learning on unlabelled wearable data improved results in large studies: Yuan et al. (2024) used 700,000 person-days; Abbaspourazad et al. (2024) used data from approximately 141,000 people.

1. Pretrain (or adapt) an encoder on all minutes of the **128 training patients**, with no label (5.3 M HR minutes).
2. Do not use the validation or external patients' minutes for this. Their data must stay unseen.
3. Then fine-tune on the labelled days.

### 4.6 Many fits, one answer

1. Average the models of the 25 folds (an ensemble) for the internal estimate.
2. For the final model, train on all 159 internal patients (3.9, item 4).

### 4.7 Missing data as information

1. Keep the "present" flags for the sequence models (done).
2. For trees, a blank goes down a learned branch (done). Do not fill in values. In prediction, the fact that a value is missing can itself help the model, and new patients will also have missing values.
3. Because missingness carries wear (B4), always report the decision 8 check beside the result.

### 4.8 Days with little wear

35% of the scored days have less than 4 h of valid HR (21% of exacerbation days). The rule is "1 or more valid minute" (decision of 2 Dec 2026). Keep it. Add one sensitivity check with "4 h or more", applied to all arms.

---

## 5. Recommended order

| Step | Action | Cost |
|---|---|---|
| 1 | Holdout with lookahead (`scripts/run_aiims.sh holdout`) | approximately 1 h |
| 2 | Change the internal validation to repeated 5-fold patient CV (3.9) | code change; 5 × the run time of the paths |
| 3 | Add personal-baseline features (4.1) as a new input variant | code change; minutes |
| 4 | Run all paths on the CV folds, with the decision 8 check and the `anrewma` check (3.3) | hours to days |
| 5 | Sensitivity checks: group input (3.6), harmonised label (3.6), season (3.7), patient weights (3.5), ≥ 4 h days (4.8) | hours |
| 6 | Long minute series and self-supervised pretraining (4.4, 4.5) | days on CPU; less on GPU |
| 7 | Select one model; choose its threshold on the validation folds; calibrate (3.10) | minutes |
| 8 | Train the final model on all 159 internal patients; test it one time on the external set | minutes |
| 9 | When new data and labels arrive, test the locked model on the new patients | minutes |

Steps 2, 3 and 8 need code changes. They are not done. Tell me which to make.

---

## 6. The time series itself: do not throw it away

### 6.1 What the day summary removes

The paths give each channel to the model as day summaries (mean, SD, minimum, maximum). The table compares the readings in one patient-day with what the model gets.

| Channel | Readings in one patient-day (median · 90th percentile) | What path 1 gives the model for that day |
|---|---|---|
| HR | 516 · 1,270 (1 a minute) | 4 numbers + 5 wear numbers |
| HRV | 38 · 89 | 4 numbers + 5 wear numbers |
| Temperature | 49 · 88 | 4 numbers + 5 wear numbers |
| Steps (walking minutes) | 90 · 272 | 4 numbers + 5 wear numbers |
| Sleep (minutes asleep) | 154 · 457 | 2 numbers + 5 wear numbers |

A median patient-day has approximately 850 readings with a time. Path 1 gives the model 26 numbers that describe the physiology (approximately 3%). The other 45 numbers describe wear.

### 6.2 What a day summary can not show

The mean, SD, minimum and maximum do not keep the time of a reading or the order of the readings. Two very different days can have the same four numbers. These patterns are lost:

1. **Night against day.** HR and HRV during sleep, against HR and HRV when awake. A rise of HR at night is a common sign of illness. The day mean hides it in the daytime values.
2. **HR for the same effort.** HR during rest, against HR during walking. Mishra et al. (2020) used heart rate divided by steps (HROS) for this reason.
3. **The shape of the day.** The circadian rhythm: its amplitude, its time of peak, and how regular it is.
4. **Order and timing.** A night of high HR, then a day with fewer steps. A summary has no "then".
5. **The relation between channels at the same minute.** HR and steps, HR and sleep stage, HRV and sleep. Each channel is summarised alone, so the link is lost.
6. **Short events.** A 20-minute burst of high HR changes the maximum only. Its length and time are lost.

### 6.3 What each path keeps of the series now

| Path | Does it read the series? | What reaches the model |
|---|---|---|
| 1 raw | no | day summaries |
| 2 smoothed | the smoother reads every reading | day summaries of the smoothed value and the residual |
| 3, 4, 5 change points | the detectors read every reading | day summaries of the detector outputs (alarm counts, magnitudes) |
| 6 surprise | the forecaster reads every reading | day summaries of the surprise |
| 7 embedding | the encoder reads the window, averaged into 512 slots (7 days: one slot is approximately 20 min) | the embedding, from a frozen model that never saw a label |
| 8 MantisV2 | the model reads the window, averaged into 55 slots a day (one slot is approximately 26 min) | HR, HRV and temperature series; no steps, no sleep |
| `rnn`, `lstm` | no | the day summaries, one day for each step |

Thus in paths 2 to 6, the series is used, but its result is summarised again before the model. Only path 8 trains a model on a series. Path 8 still averages each 26 minutes and does not use steps or sleep.

### 6.4 How to give the series to the model

From the smallest change to the largest. Each item keeps more of the series.

| # | Method | What the model gets | Why |
|---|---|---|---|
| T1 | **Day-shape features** | For each channel: 24 hourly values; HR and HRV asleep, awake at rest, and walking; HR per step; circadian amplitude and time of peak; the longest high-HR burst. All relative to the patient's own baseline (4.1). | Keeps patterns 1 to 6 in 6.2. Works with `xgboost` and `catboost`. Small change. |
| T2 | **MiniRocket on the minute series** (Dempster et al., 2021) | Thousands of features from random convolutions of the full series, with a linear model on top | Strong on small labelled sets. Fast. It learns no deep weights, so it overfits less. |
| T3 | **Models for irregular series** (GRU-D, Che et al. 2018; mTAN, Shukla and Marlin 2021; Raindrop, Zhang et al. 2022) | Every reading with its exact time and a mask, for all channels together | No averaging, no resampling, no fill-in. Each channel keeps its own rhythm (HR every minute, HRV every 10 min). |
| T4 | **Two-level model** | A minute-level encoder for each day, then the day sequence model (`rnn`, `lstm`) over the window | Keeps the minutes and the days. Uses the full 7-day window. |
| T5 | **Foundation model at full resolution** | Timestral takes 32,768 points: 7 days × 1,440 minutes = 10,080 fits. Mantis and MOMENT fine-tuned on the training patients. Pretraining by masking, as in LSM (Narayanswamy et al., 2024: 40 million hours of minute data) | Uses all the minutes. Needs pretraining on the unlabelled minutes of the training patients (4.5), because 47 patients with an exacerbation are too few to train a large model alone. |

### 6.5 Rules to keep the series without bias

1. **Do not invent values.** Do not interpolate across a gap. The resampling mode `interpolate` invents values; use `pad` with a mask, or a model that takes the times (T3).
2. **The mask carries wear.** A model that sees where data is missing can learn the wear habit (B4). For each series model, train a **mask-only model** too: the same model, given only the mask and no values. If the mask-only model scores almost as well, the model reads wear, not physiology.
3. **Normalise to the patient's own past.** Compare each minute with the same time of day in the patient's previous 14 to 28 days. Use only earlier days. This removes the differences between people and keeps the change.
4. **Keep the time limit of each task.** For day D, the series ends at 23:59 of day D. It never includes a minute of day D+1. For onset, this is the rule that makes it a prediction.
5. **Keep the split by patient.** All windows of one patient stay in one set. Many windows from one patient are not many patients: the evidence is still 47 patients and 66 episodes. Keep the bootstrap by patient.
6. **Control the size of the model.** A large model can learn each patient by heart. Pretrain without labels on the training patients only. Regularise. Always compare with path 1 (day summaries) and with T2 (MiniRocket). A complex model that does not beat these is not better.
7. **Score the same days.** A series model must score the same patient-days as the other paths. A day with few readings gets a short or empty (masked) series. Do not remove it.
8. **Use the sleep and steps series too.** They are 1-minute series with the same clock as HR. Path 8 leaves them out now.

### 6.6 Recommendation

1. Keep path 1 (day summaries) as the baseline. Every series method must beat it on the same days.
2. Add T1 (day-shape features) first. It is a small change, and it tells how much the shape of the day adds.
3. Add T2 (MiniRocket) on the 1-minute HR, steps and sleep series and the native HRV and temperature series, 7 days, with masks.
4. Add T3 (GRU-D or mTAN) as the main deep model on the native series.
5. Run T5 (full-resolution foundation model with pretraining on the training patients) last. It has the highest cost.
6. For each of T2 to T5, run the mask-only check (6.5, rule 2).

### 6.7 What is built (2 Dec 2026)

| Item | Built as | Not built |
|---|---|---|
| T1 day shape + own baseline (4.1) | path 9: `join --profile 24 --shape True --baseline 28` | — |
| Own baseline for the series (6.5, rule 3) | `--baseline 28` also gives each time slot its deviation from the same slot over the previous 28 days | — |
| T2 MiniRocket | path 10, model `minirocket` (sktime) | — |
| T3 series model | path 10, model `gru_series`: GRU-Simple (value, mask, time since last reading). On the GPU | GRU-D decay, mTAN, Raindrop: add if `gru_series` is competitive |
| Mask-only check (6.5, rule 2) | `minirocket_mask`, `gru_series_mask` | — |
| T4 two-level model | — | add if T2 or T3 shows that the series adds signal |
| T5 full-resolution foundation model | — | same; it has the highest cost |

The series come through the existing `join` contract (time-of-day slot columns), so no new step was necessary. The slots are 5 minutes, not 1 minute. 5 minutes is exact for HRV (every 10 min), temperature (approximately every 15 min), steps (10-min records) and sleep. For HR it removes only the variation inside 5 minutes; the correlation time of HR is approximately 9 minutes. 1-minute slots (`--profile 1440`) work too, but the table becomes 5 times wider. Path 10 writes parquet tables. Nothing is run yet.

### Sources for section 6

14. Dempster A, Schmidt DF, Webb GI. MiniRocket: a very fast (almost) deterministic transform for time series classification. KDD, 2021. https://arxiv.org/abs/2012.08791
15. Che Z, Purushotham S, Cho K, Sontag D, Liu Y. Recurrent neural networks for multivariate time series with missing values (GRU-D). Scientific Reports, 2018. https://arxiv.org/abs/1606.01865
16. Shukla SN, Marlin BM. Multi-time attention networks for irregularly sampled time series (mTAN). ICLR, 2021. https://arxiv.org/abs/2101.10318
17. Zhang X, Zeman M, Tsiligkaridis T, Zitnik M. Graph-guided network for irregularly sampled multivariate time series (Raindrop). ICLR, 2022. https://arxiv.org/abs/2110.05357
18. Narayanswamy G, Liu X, et al. Scaling wearable foundation models (LSM). ICLR, 2025. https://arxiv.org/abs/2410.13638

---

## Sources

1. Saeb S, et al. The need to approximate the use-case in clinical machine learning. GigaScience, 2017. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5441397/
2. Little MA, Varoquaux G, et al. Using and understanding cross-validation strategies. Perspectives on Saeb et al. GigaScience, 2017. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5441396/
3. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 2023. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10499856/
4. Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics, 2006. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1397873/
5. Steyerberg EW, Harrell FE. Prediction models need appropriate internal, internal-external, and external validation. J Clin Epidemiol, 2016. https://pmc.ncbi.nlm.nih.gov/articles/PMC5578404
6. Riley RD, et al. Minimum sample size for external validation of a clinical prediction model with a binary outcome. Stat Med, 2021. https://pmc.ncbi.nlm.nih.gov/articles/PMC8352630
7. Collins GS, et al. TRIPOD+AI statement. BMJ, 2024. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11025451/
8. Van Calster B, et al. Calibration: the Achilles heel of predictive analytics. BMC Medicine, 2019. https://pubmed.ncbi.nlm.nih.gov/31842878/
9. Mishra T, et al. Pre-symptomatic detection of COVID-19 from smartwatch data. Nat Biomed Eng, 2020. https://www.nature.com/articles/s41551-020-00640-6
10. Yuan H, et al. Self-supervised learning for human activity recognition using 700,000 person-days of wearable data. npj Digit Med, 2024. https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11015005/
11. Abbaspourazad S, et al. Large-scale training of foundation models for wearable biosignals. ICLR, 2024. https://arxiv.org/abs/2312.05409
12. Wearable compliance and non-random missing data: Cho et al., JMIR mHealth 2025, https://mhealth.jmir.org/2025/1/e65350 ; data-quality approaches for wrist wearables, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11289092/
13. Shmueli G. To explain or to predict? (missing values in prediction). https://arxiv.org/pdf/1101.0891
