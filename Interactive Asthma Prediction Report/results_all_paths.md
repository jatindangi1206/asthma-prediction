# Asthma exacerbation prediction from smartwatch HRV and HR — results for all eight paths

Generated 6 Nov 2026 from `data/reports/experiments/summary_{detection,onset}.csv` (code at commit 6d74fe2 plus uncommitted changes). Every number below is copied from those files by script, none by hand. All values are cohort-level aggregates; no patient identifiers or readings appear.

## How to read this file

- **Metric:** AUROC on held-out patients, given as the mean ± standard deviation over 5 seeds (5 different 80:20 patient splits). 0.5 is chance, 1.0 is perfect.
- **Two tasks, never mixed:** *detection* asks "is today an exacerbation day?"; *onset* asks "does a new exacerbation episode start tomorrow?" (horizon 1 day).
- **Window:** the model sees the classified day plus the days before it, from 7 days down to 1.
- **Best cell:** for each input, the model × window with the highest mean AUROC. Picking the best of 35 cells flatters every row a little, so use best cells for ranking and the full grids (Appendix A) for the honest picture.
- **Seed SD is 0.02–0.10**, so differences under about 0.03 between inputs are not meaningful.
- Sensitivity, specificity and PPV are at a fixed probability threshold of 0.5; AUROC is threshold-free.

### Suggested charts

1. **Headline bar chart:** best AUROC per path, detection and onset side by side, with SD error bars (the overview table).
2. **Window ablation lines:** AUROC (y) against window length 7→1 days (x), one line per model, one panel per path (Appendix A grids).
3. **Smoother comparison:** the 10 smoothers as categories, with bars for smoother alone, + Mantis embedding and + MOMENT embedding (Path 2 table), one chart per task.
4. **Foundation-model scorecard:** mantis_clf against the best conventional model per input (Path 8 and the mantis_clf tables).
5. **Per-group breakdown:** adults, children and COPD for each path's best cell (Appendix B), with the small-sample warning shown.

## Study setup (common to every path)

| item | value |
|---|---|
| cohort | 191 labelled patients (AIIMS asthma adults, AIIMS asthma children, COPD) |
| sample days | 15,691, of which 144 are exacerbation days (base rate 0.92 %) |
| onset | 151 onset days, 100 episodes; tested at horizon = 1 day |
| signals | HRV (10-min SDNN) and heart rate, each as its own feature block |
| split | 80 % train / 20 % test **by patient**, stratified by cohort group × has-any-exacerbation |
| test set per fold | about 38 patients, about 2,700–3,000 days |
| seeds | 0, 1, 2, 3, 4 (the seed sets both the split and the model) |
| window ablation | 7, 6, 5, 4, 3, 2, 1 days of input |
| models | always_no (reference, predicts no exacerbation), xgboost, catboost, rnn, lstm |
| bootstrap | 200 resamples of **test patients** per fold for 95 % CIs (in `runs_*.csv`) |
| fairness | every input in a fold is scored on identical test patients, days, positives and episodes (asserted by the code) |

### Model settings

| model | settings |
|---|---|
| always_no | constant 0; AUROC is 0.5 by construction |
| xgboost | 400 trees, max depth 4, learning rate 0.05, positive class weighted |
| catboost | 400 iterations, depth 4, learning rate 0.05, classes balanced |
| rnn / lstm | 2 layers, 64 hidden, dropout 0.1, 600 steps, batch 32 (half exacerbation days), Adam lr 1e-3, gradient clip 1.0; input = scaled day features + a day-present flag per feature; no early stopping |
| mantis_clf | MantisV2 (8.1M params), full fine-tuning, 20 epochs, batch 64, lr 2e-4, 7-day window, 55 slots per day (385 points per channel), channels HRV + HR + temperature, interpolated to 512 |

### Change-point detection (CPD) settings — paths 3, 4, 5, 6

| item | setting |
|---|---|
| ensemble | 5 detectors voting: BOCPD, kernel CPD, Kalman-CUSUM, 2-state HMM, nightly drift |
| alarm budget | 1/3 alarm per worn day on no-change data, split evenly across detectors |
| calibration | `shuffle`: no labels used; thresholds set on a no-change twin built from the patient's own past days in shuffled order, rebuilt every 7 days |
| noise model | per patient and channel: hour-of-day × behavioural state (sleep / active / rest) centring and scaling, then a Huber-robust Kalman filter (OU + white noise); refitted daily from the trailing 14 days, skipping abnormal days (> 30 % of |z| > 3) |
| arming | nothing alarms before the patient's first full worn day (1,440 min); no population prior |
| HR handling | median-binned to 5 min before detection; re-entry gap 15 min |
| HRV handling | native ~10-min cadence; re-entry gap 60 min |
| BOCPD | expected run length 3 days (λ = 4,320 min), 60-min window, ≤ 300 hypotheses |
| kernel CPD | 180-min half-window, 30-min stride, ≥ 70 % coverage, 80 permutations |
| Kalman-CUSUM | k = 0.5, 120-min autocorrelation window |
| HMM | normal dwell 1 day, volatile dwell 2 h, volatile variance × 9 |
| drift | compares each night's sleep level (18:00–12:00) against the last 28 nights (≥ 3); HRV falls, HR rises |
| causality | every piece is causal (verified: running on a prefix reproduces the full run) |

### Smoothing and foundation-model settings

- **Paths 4 and 5** use `gammadglm` (Gamma conjugate-discount DGLM, discount 0.99), the pipeline default.
- **Path 2** runs all 10 smoothers at their defaults: anrewma, ctimm, gammadglm, gpssm, hrkf, kim, krlst, logmhw, ossa, rspf.
- **Encoders (paths 2, 3, 7):** MantisV2 and MOMENT, frozen. The window follows the day count, so each window is resampled into 512 slots.
- **Forecasters (paths 3, 6):** Chronos, TimesFM 2.5 and Timestral-209M, frozen and zero-shot; only the median forecast is used.

## Overview — best cell per path

For paths with several inputs, the best input is shown. Full detail is in each path's section.

| path | name | detection: best AUROC ± SD (input, model, days) | onset: best AUROC ± SD (input, model, days) |
|---|---|---|---|
| 1 | Raw signal | 0.667 ± 0.037 (raw, rnn, 2) | 0.650 ± 0.085 (raw, lstm, 2) |
| 2 | Every smoother | 0.710 ± 0.029 (smoothed@kim+embed@mantis, rnn, 2) | 0.686 ± 0.081 (smoothed@hrkf, rnn, 2) |
| 3 | Raw + CPD | 0.689 ± 0.059 (raw+cpd, lstm, 2) | 0.674 ± 0.024 (raw+cpd+forecast@timesfm, lstm, 5) |
| 4 | Smoothed + CPD | 0.673 ± 0.050 (smoothed+cpd, lstm, 6) | 0.649 ± 0.050 (smoothed+cpd, lstm, 5) |
| 5 | Residual + CPD | 0.631 ± 0.105 (residual+cpd, lstm, 6) | 0.648 ± 0.054 (residual+cpd, lstm, 5) |
| 6 | Forecast surprise + CPD | 0.640 ± 0.076 (surprise+cpd@timestral, rnn, 1) | 0.675 ± 0.027 (surprise+cpd@timesfm, lstm, 5) |
| 7 | Frozen embedding | 0.690 ± 0.035 (embed@mantis, lstm, 2) | 0.648 ± 0.050 (embed@moment, lstm, 5) |
| 8 | mantis_clf (foundation model as the classifier) | 0.528 ± 0.091 (raw, mantis_clf, 7) | 0.489 ± 0.036 (raw, mantis_clf, 7) |

### Key findings

1. **The best detection result is a smoother plus a frozen Mantis embedding** (kim + Mantis 0.710, logmhw + Mantis 0.708, rspf + Mantis 0.706). Most of that comes from the embedding: Mantis on raw data alone already reaches 0.690.
2. **For onset, a smoother on its own does best** (hrkf 0.686, kim 0.677, rspf 0.675), and adding the Mantis embedding *hurts* (0.60–0.65). TimesFM surprise is the most consistent onset input across seeds (0.675 ± 0.027).
3. **Every gain over raw (detection 0.667, onset 0.650) is 0.02–0.04, about one seed SD or less.** None is clearly significant.
4. **CPD on its own adds little:** raw+cpd 0.689 detection / 0.648 onset. On the residual (path 5, the original main hypothesis) it is the weakest detection input (0.631 ± 0.105).
5. **gammadglm, the default smoother used in paths 4 and 5, is the weakest smoother for detection** (0.647). kim, logmhw or rspf would be the stronger default.
6. **rnn and lstm win almost every row; the best window is short (2 days)**, with 5 days for some onset inputs.
7. **mantis_clf is weak.** It reaches 0.64 for detection on some smoothed series, is at chance on raw (0.53), and is at or below chance for onset (0.45–0.60).

## 5.5 What gets compared — one row per path × architecture, per task, per seed

This fills in the protocol's §5.5 table. **Window:** each architecture is shown at its own best window (the days of input with the highest mean AUROC over the 5 seeds); every window is in the CSV. **Counts** are test patient-days at the 0.5 probability threshold, recovered exactly from sensitivity × positives and specificity × negatives. A fold has about 2,700–3,000 test days, 27 exacerbation days (detection) or 8–13 onset days (onset). **DELAY / LEAD:** for detection it is the median number of days into an episode before the first flag (0 = caught on its first day; lower is better). For onset it is the median days of warning before the episode starts, which is always 1 at horizon 1. — means no episode was flagged at all. **PPV** — means nothing was flagged. **mean** rows average the 5 seeds.

**Read the counts with care: 0.5 means different things for different models.** The tree models and mantis_clf output low, roughly calibrated probabilities, so at 0.5 they flag almost no day (TP ≈ 0, sensitivity 0). rnn and lstm are trained on batches that are half exacerbation days, which inflates their probabilities, so at 0.5 they flag 25–35 % of days (hundreds of FP per fold). Neither is a usable operating point, and the counts are not comparable across architectures. AUROC is threshold-free and is the comparable column. A fair count comparison needs a threshold chosen per model, for example a fixed false-alarm rate.

Per-seed rows for every input × model × window × cohort group, with 95 % bootstrap CIs, are in `table_5_5_per_seed.csv` beside this file.

### Detection — per seed

| path | input | architecture | days | seed | TP | FP | TN | FN | AUROC | SENS | SPEC | PPV | BRIER | DELAY / LEAD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | raw | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 1 | raw | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 1 | raw | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 1 | raw | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 1 | raw | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 1 | raw | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 1 | raw | xgboost | 3 | 0 | 0 | 5 | 2777 | 20 | 0.600 | 0.000 | 0.998 | 0.000 | 0.0099 | — |
| 1 | raw | xgboost | 3 | 1 | 0 | 9 | 3070 | 19 | 0.618 | 0.000 | 0.997 | 0.000 | 0.0106 | — |
| 1 | raw | xgboost | 3 | 2 | 0 | 7 | 2980 | 35 | 0.620 | 0.000 | 0.998 | 0.000 | 0.0143 | — |
| 1 | raw | xgboost | 3 | 3 | 0 | 7 | 2780 | 29 | 0.628 | 0.000 | 0.997 | 0.000 | 0.0135 | — |
| 1 | raw | xgboost | 3 | 4 | 0 | 11 | 2666 | 30 | 0.601 | 0.000 | 0.996 | 0.000 | 0.0151 | — |
| 1 | raw | xgboost | 3 | **mean** | 0.0 | 7.8 | 2854.6 | 26.6 | 0.613 | 0.000 | 0.997 | 0.000 | 0.0127 | — |
| 1 | raw | catboost | 3 | 0 | 0 | 11 | 2771 | 20 | 0.604 | 0.000 | 0.996 | 0.000 | 0.0127 | — |
| 1 | raw | catboost | 3 | 1 | 0 | 25 | 3054 | 19 | 0.668 | 0.000 | 0.992 | 0.000 | 0.0179 | — |
| 1 | raw | catboost | 3 | 2 | 0 | 13 | 2974 | 35 | 0.615 | 0.000 | 0.996 | 0.000 | 0.0183 | — |
| 1 | raw | catboost | 3 | 3 | 0 | 5 | 2782 | 29 | 0.576 | 0.000 | 0.998 | 0.000 | 0.0150 | — |
| 1 | raw | catboost | 3 | 4 | 0 | 13 | 2664 | 30 | 0.648 | 0.000 | 0.995 | 0.000 | 0.0178 | — |
| 1 | raw | catboost | 3 | **mean** | 0.0 | 13.4 | 2849.0 | 26.6 | 0.622 | 0.000 | 0.995 | 0.000 | 0.0163 | — |
| 1 | raw | rnn | 2 | 0 | 13 | 1188 | 1594 | 7 | 0.658 | 0.650 | 0.573 | 0.011 | 0.2672 | 0.0 |
| 1 | raw | rnn | 2 | 1 | 7 | 697 | 2382 | 12 | 0.637 | 0.368 | 0.774 | 0.010 | 0.1514 | 0.0 |
| 1 | raw | rnn | 2 | 2 | 30 | 1996 | 991 | 5 | 0.727 | 0.857 | 0.332 | 0.015 | 0.3954 | 0.0 |
| 1 | raw | rnn | 2 | 3 | 22 | 1154 | 1633 | 7 | 0.676 | 0.759 | 0.586 | 0.019 | 0.2456 | 0.0 |
| 1 | raw | rnn | 2 | 4 | 11 | 410 | 2267 | 19 | 0.637 | 0.367 | 0.847 | 0.026 | 0.1282 | 0.0 |
| 1 | raw | rnn | 2 | **mean** | 16.6 | 1089.0 | 1773.4 | 10.0 | 0.667 | 0.600 | 0.622 | 0.016 | 0.2376 | 0.0 |
| 1 | raw | lstm | 2 | 0 | 9 | 478 | 2304 | 11 | 0.647 | 0.450 | 0.828 | 0.018 | 0.1305 | 0.0 |
| 1 | raw | lstm | 2 | 1 | 12 | 1262 | 1817 | 7 | 0.663 | 0.632 | 0.590 | 0.009 | 0.2526 | 0.0 |
| 1 | raw | lstm | 2 | 2 | 25 | 930 | 2057 | 10 | 0.701 | 0.714 | 0.689 | 0.026 | 0.1892 | 0.0 |
| 1 | raw | lstm | 2 | 3 | 23 | 1626 | 1161 | 6 | 0.682 | 0.793 | 0.417 | 0.014 | 0.3321 | 0.0 |
| 1 | raw | lstm | 2 | 4 | 16 | 650 | 2027 | 14 | 0.639 | 0.533 | 0.757 | 0.024 | 0.1670 | 0.0 |
| 1 | raw | lstm | 2 | **mean** | 17.0 | 989.2 | 1873.2 | 9.6 | 0.667 | 0.624 | 0.656 | 0.018 | 0.2143 | 0.0 |
| 3 | raw+cpd | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 3 | raw+cpd | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 3 | raw+cpd | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 3 | raw+cpd | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 3 | raw+cpd | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 3 | raw+cpd | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 3 | raw+cpd | xgboost | 7 | 0 | 0 | 2 | 2780 | 20 | 0.415 | 0.000 | 0.999 | 0.000 | 0.0086 | — |
| 3 | raw+cpd | xgboost | 7 | 1 | 0 | 3 | 3076 | 19 | 0.571 | 0.000 | 0.999 | 0.000 | 0.0071 | — |
| 3 | raw+cpd | xgboost | 7 | 2 | 0 | 3 | 2984 | 35 | 0.635 | 0.000 | 0.999 | 0.000 | 0.0125 | — |
| 3 | raw+cpd | xgboost | 7 | 3 | 0 | 3 | 2784 | 29 | 0.652 | 0.000 | 0.999 | 0.000 | 0.0112 | — |
| 3 | raw+cpd | xgboost | 7 | 4 | 0 | 0 | 2677 | 30 | 0.447 | 0.000 | 1.000 | — | 0.0122 | — |
| 3 | raw+cpd | xgboost | 7 | **mean** | 0.0 | 2.2 | 2860.2 | 26.6 | 0.544 | 0.000 | 0.999 | 0.000 | 0.0103 | — |
| 3 | raw+cpd | catboost | 4 | 0 | 0 | 11 | 2771 | 20 | 0.459 | 0.000 | 0.996 | 0.000 | 0.0123 | — |
| 3 | raw+cpd | catboost | 4 | 1 | 0 | 10 | 3069 | 19 | 0.579 | 0.000 | 0.997 | 0.000 | 0.0109 | — |
| 3 | raw+cpd | catboost | 4 | 2 | 0 | 8 | 2979 | 35 | 0.635 | 0.000 | 0.997 | 0.000 | 0.0151 | — |
| 3 | raw+cpd | catboost | 4 | 3 | 0 | 10 | 2777 | 29 | 0.570 | 0.000 | 0.996 | 0.000 | 0.0148 | — |
| 3 | raw+cpd | catboost | 4 | 4 | 0 | 3 | 2674 | 30 | 0.459 | 0.000 | 0.999 | 0.000 | 0.0152 | — |
| 3 | raw+cpd | catboost | 4 | **mean** | 0.0 | 8.4 | 2854.0 | 26.6 | 0.541 | 0.000 | 0.997 | 0.000 | 0.0137 | — |
| 3 | raw+cpd | rnn | 6 | 0 | 16 | 1505 | 1277 | 4 | 0.684 | 0.800 | 0.459 | 0.011 | 0.3560 | 0.0 |
| 3 | raw+cpd | rnn | 6 | 1 | 15 | 1572 | 1507 | 4 | 0.701 | 0.789 | 0.489 | 0.009 | 0.3817 | 0.0 |
| 3 | raw+cpd | rnn | 6 | 2 | 3 | 331 | 2656 | 32 | 0.659 | 0.086 | 0.889 | 0.009 | 0.1012 | 2.0 |
| 3 | raw+cpd | rnn | 6 | 3 | 8 | 241 | 2546 | 21 | 0.664 | 0.276 | 0.914 | 0.032 | 0.0638 | 0.5 |
| 3 | raw+cpd | rnn | 6 | 4 | 12 | 645 | 2032 | 18 | 0.692 | 0.400 | 0.759 | 0.018 | 0.1589 | 0.0 |
| 3 | raw+cpd | rnn | 6 | **mean** | 10.8 | 858.8 | 2003.6 | 15.8 | 0.680 | 0.470 | 0.702 | 0.016 | 0.2123 | 0.5 |
| 3 | raw+cpd | lstm | 2 | 0 | 12 | 947 | 1835 | 8 | 0.637 | 0.600 | 0.660 | 0.013 | 0.2330 | 0.0 |
| 3 | raw+cpd | lstm | 2 | 1 | 9 | 979 | 2100 | 10 | 0.649 | 0.474 | 0.682 | 0.009 | 0.2169 | 0.0 |
| 3 | raw+cpd | lstm | 2 | 2 | 32 | 1801 | 1186 | 3 | 0.742 | 0.914 | 0.397 | 0.017 | 0.3560 | 0.0 |
| 3 | raw+cpd | lstm | 2 | 3 | 8 | 344 | 2443 | 21 | 0.653 | 0.276 | 0.877 | 0.023 | 0.0928 | 0.0 |
| 3 | raw+cpd | lstm | 2 | 4 | 3 | 193 | 2484 | 27 | 0.762 | 0.100 | 0.928 | 0.015 | 0.0660 | 2.0 |
| 3 | raw+cpd | lstm | 2 | **mean** | 12.8 | 852.8 | 2009.6 | 13.8 | 0.689 | 0.473 | 0.709 | 0.015 | 0.1929 | 0.4 |
| 3 | raw+cpd | mantis_clf | 7 | 0 | 0 | 0 | 2782 | 20 | 0.589 | 0.000 | 1.000 | — | 0.0072 | — |
| 3 | raw+cpd | mantis_clf | 7 | 1 | 0 | 0 | 3079 | 19 | 0.632 | 0.000 | 1.000 | — | 0.0062 | — |
| 3 | raw+cpd | mantis_clf | 7 | 2 | 0 | 0 | 2987 | 35 | 0.509 | 0.000 | 1.000 | — | 0.0116 | — |
| 3 | raw+cpd | mantis_clf | 7 | 3 | 0 | 0 | 2787 | 29 | 0.538 | 0.000 | 1.000 | — | 0.0103 | — |
| 3 | raw+cpd | mantis_clf | 7 | 4 | 0 | 0 | 2677 | 30 | 0.648 | 0.000 | 1.000 | — | 0.0111 | — |
| 3 | raw+cpd | mantis_clf | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.583 | 0.000 | 1.000 | — | 0.0093 | — |
| 4 | smoothed+cpd | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 4 | smoothed+cpd | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 4 | smoothed+cpd | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 4 | smoothed+cpd | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 4 | smoothed+cpd | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 4 | smoothed+cpd | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 4 | smoothed+cpd | xgboost | 5 | 0 | 0 | 2 | 2780 | 20 | 0.464 | 0.000 | 0.999 | 0.000 | 0.0083 | — |
| 4 | smoothed+cpd | xgboost | 5 | 1 | 0 | 0 | 3079 | 19 | 0.587 | 0.000 | 1.000 | — | 0.0068 | — |
| 4 | smoothed+cpd | xgboost | 5 | 2 | 0 | 3 | 2984 | 35 | 0.473 | 0.000 | 0.999 | 0.000 | 0.0124 | — |
| 4 | smoothed+cpd | xgboost | 5 | 3 | 0 | 2 | 2785 | 29 | 0.599 | 0.000 | 0.999 | 0.000 | 0.0111 | — |
| 4 | smoothed+cpd | xgboost | 5 | 4 | 0 | 0 | 2677 | 30 | 0.466 | 0.000 | 1.000 | — | 0.0115 | — |
| 4 | smoothed+cpd | xgboost | 5 | **mean** | 0.0 | 1.4 | 2861.0 | 26.6 | 0.518 | 0.000 | 1.000 | 0.000 | 0.0100 | — |
| 4 | smoothed+cpd | catboost | 4 | 0 | 0 | 8 | 2774 | 20 | 0.443 | 0.000 | 0.997 | 0.000 | 0.0118 | — |
| 4 | smoothed+cpd | catboost | 4 | 1 | 0 | 3 | 3076 | 19 | 0.634 | 0.000 | 0.999 | 0.000 | 0.0093 | — |
| 4 | smoothed+cpd | catboost | 4 | 2 | 0 | 2 | 2985 | 35 | 0.515 | 0.000 | 0.999 | 0.000 | 0.0142 | — |
| 4 | smoothed+cpd | catboost | 4 | 3 | 0 | 4 | 2783 | 29 | 0.685 | 0.000 | 0.999 | 0.000 | 0.0139 | — |
| 4 | smoothed+cpd | catboost | 4 | 4 | 0 | 2 | 2675 | 30 | 0.533 | 0.000 | 0.999 | 0.000 | 0.0142 | — |
| 4 | smoothed+cpd | catboost | 4 | **mean** | 0.0 | 3.8 | 2858.6 | 26.6 | 0.562 | 0.000 | 0.999 | 0.000 | 0.0127 | — |
| 4 | smoothed+cpd | rnn | 4 | 0 | 7 | 757 | 2025 | 13 | 0.668 | 0.350 | 0.728 | 0.009 | 0.1696 | 0.0 |
| 4 | smoothed+cpd | rnn | 4 | 1 | 15 | 1137 | 1942 | 4 | 0.751 | 0.789 | 0.631 | 0.013 | 0.2392 | 0.0 |
| 4 | smoothed+cpd | rnn | 4 | 2 | 14 | 946 | 2041 | 21 | 0.514 | 0.400 | 0.683 | 0.015 | 0.2235 | 0.5 |
| 4 | smoothed+cpd | rnn | 4 | 3 | 10 | 454 | 2333 | 19 | 0.620 | 0.345 | 0.837 | 0.022 | 0.1095 | 0.0 |
| 4 | smoothed+cpd | rnn | 4 | 4 | 4 | 282 | 2395 | 26 | 0.626 | 0.133 | 0.895 | 0.014 | 0.0784 | 0.0 |
| 4 | smoothed+cpd | rnn | 4 | **mean** | 10.0 | 715.2 | 2147.2 | 16.6 | 0.636 | 0.404 | 0.755 | 0.014 | 0.1640 | 0.1 |
| 4 | smoothed+cpd | lstm | 6 | 0 | 14 | 1022 | 1760 | 6 | 0.741 | 0.700 | 0.633 | 0.014 | 0.2428 | 0.0 |
| 4 | smoothed+cpd | lstm | 6 | 1 | 9 | 507 | 2572 | 10 | 0.694 | 0.474 | 0.835 | 0.017 | 0.1216 | 0.0 |
| 4 | smoothed+cpd | lstm | 6 | 2 | 19 | 1307 | 1680 | 16 | 0.619 | 0.543 | 0.562 | 0.014 | 0.3010 | 0.0 |
| 4 | smoothed+cpd | lstm | 6 | 3 | 19 | 1462 | 1325 | 10 | 0.629 | 0.655 | 0.475 | 0.013 | 0.4023 | 0.0 |
| 4 | smoothed+cpd | lstm | 6 | 4 | 9 | 536 | 2141 | 21 | 0.682 | 0.300 | 0.800 | 0.017 | 0.1280 | 0.0 |
| 4 | smoothed+cpd | lstm | 6 | **mean** | 14.0 | 966.8 | 1895.6 | 12.6 | 0.673 | 0.534 | 0.661 | 0.015 | 0.2391 | 0.0 |
| 5 | residual+cpd | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 5 | residual+cpd | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 5 | residual+cpd | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 5 | residual+cpd | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 5 | residual+cpd | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 5 | residual+cpd | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 5 | residual+cpd | xgboost | 3 | 0 | 0 | 4 | 2778 | 20 | 0.433 | 0.000 | 0.999 | 0.000 | 0.0092 | — |
| 5 | residual+cpd | xgboost | 3 | 1 | 0 | 3 | 3076 | 19 | 0.510 | 0.000 | 0.999 | 0.000 | 0.0073 | — |
| 5 | residual+cpd | xgboost | 3 | 2 | 0 | 3 | 2984 | 35 | 0.589 | 0.000 | 0.999 | 0.000 | 0.0124 | — |
| 5 | residual+cpd | xgboost | 3 | 3 | 0 | 5 | 2782 | 29 | 0.554 | 0.000 | 0.998 | 0.000 | 0.0119 | — |
| 5 | residual+cpd | xgboost | 3 | 4 | 0 | 0 | 2677 | 30 | 0.529 | 0.000 | 1.000 | — | 0.0118 | — |
| 5 | residual+cpd | xgboost | 3 | **mean** | 0.0 | 3.0 | 2859.4 | 26.6 | 0.523 | 0.000 | 0.999 | 0.000 | 0.0105 | — |
| 5 | residual+cpd | catboost | 3 | 0 | 0 | 16 | 2766 | 20 | 0.432 | 0.000 | 0.994 | 0.000 | 0.0134 | — |
| 5 | residual+cpd | catboost | 3 | 1 | 0 | 3 | 3076 | 19 | 0.557 | 0.000 | 0.999 | 0.000 | 0.0102 | — |
| 5 | residual+cpd | catboost | 3 | 2 | 1 | 7 | 2980 | 34 | 0.628 | 0.029 | 0.998 | 0.125 | 0.0153 | 0.0 |
| 5 | residual+cpd | catboost | 3 | 3 | 1 | 12 | 2775 | 28 | 0.543 | 0.034 | 0.996 | 0.077 | 0.0165 | 0.0 |
| 5 | residual+cpd | catboost | 3 | 4 | 1 | 1 | 2676 | 29 | 0.472 | 0.033 | 1.000 | 0.500 | 0.0138 | 0.0 |
| 5 | residual+cpd | catboost | 3 | **mean** | 0.6 | 7.8 | 2854.6 | 26.0 | 0.527 | 0.019 | 0.997 | 0.140 | 0.0138 | 0.0 |
| 5 | residual+cpd | rnn | 6 | 0 | 13 | 1180 | 1602 | 7 | 0.693 | 0.650 | 0.576 | 0.011 | 0.2690 | 0.0 |
| 5 | residual+cpd | rnn | 6 | 1 | 0 | 23 | 3056 | 19 | 0.507 | 0.000 | 0.993 | 0.000 | 0.0154 | — |
| 5 | residual+cpd | rnn | 6 | 2 | 4 | 346 | 2641 | 31 | 0.556 | 0.114 | 0.884 | 0.011 | 0.0874 | 0.0 |
| 5 | residual+cpd | rnn | 6 | 3 | 17 | 684 | 2103 | 12 | 0.741 | 0.586 | 0.755 | 0.024 | 0.1679 | 0.0 |
| 5 | residual+cpd | rnn | 6 | 4 | 3 | 128 | 2549 | 27 | 0.600 | 0.100 | 0.952 | 0.023 | 0.0458 | 1.0 |
| 5 | residual+cpd | rnn | 6 | **mean** | 7.4 | 472.2 | 2390.2 | 19.2 | 0.619 | 0.290 | 0.832 | 0.014 | 0.1171 | 0.2 |
| 5 | residual+cpd | lstm | 6 | 0 | 8 | 443 | 2339 | 12 | 0.685 | 0.400 | 0.841 | 0.018 | 0.1220 | 0.0 |
| 5 | residual+cpd | lstm | 6 | 1 | 8 | 856 | 2223 | 11 | 0.517 | 0.421 | 0.722 | 0.009 | 0.1808 | 0.0 |
| 5 | residual+cpd | lstm | 6 | 2 | 8 | 571 | 2416 | 27 | 0.515 | 0.229 | 0.809 | 0.014 | 0.1439 | 0.0 |
| 5 | residual+cpd | lstm | 6 | 3 | 13 | 717 | 2070 | 16 | 0.709 | 0.448 | 0.743 | 0.018 | 0.1810 | 0.0 |
| 5 | residual+cpd | lstm | 6 | 4 | 16 | 696 | 1981 | 14 | 0.727 | 0.533 | 0.740 | 0.022 | 0.1655 | 0.0 |
| 5 | residual+cpd | lstm | 6 | **mean** | 10.6 | 656.6 | 2205.8 | 16.0 | 0.631 | 0.406 | 0.771 | 0.016 | 0.1586 | 0.0 |
| 6 | surprise+cpd@timestral | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 6 | surprise+cpd@timestral | xgboost | 4 | 0 | 0 | 7 | 2775 | 20 | 0.513 | 0.000 | 0.997 | 0.000 | 0.0100 | — |
| 6 | surprise+cpd@timestral | xgboost | 4 | 1 | 0 | 1 | 3078 | 19 | 0.512 | 0.000 | 1.000 | 0.000 | 0.0083 | — |
| 6 | surprise+cpd@timestral | xgboost | 4 | 2 | 0 | 2 | 2985 | 35 | 0.572 | 0.000 | 0.999 | 0.000 | 0.0127 | — |
| 6 | surprise+cpd@timestral | xgboost | 4 | 3 | 0 | 4 | 2783 | 29 | 0.601 | 0.000 | 0.999 | 0.000 | 0.0116 | — |
| 6 | surprise+cpd@timestral | xgboost | 4 | 4 | 0 | 1 | 2676 | 30 | 0.563 | 0.000 | 1.000 | 0.000 | 0.0125 | — |
| 6 | surprise+cpd@timestral | xgboost | 4 | **mean** | 0.0 | 3.0 | 2859.4 | 26.6 | 0.552 | 0.000 | 0.999 | 0.000 | 0.0110 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 0 | 0 | 14 | 2768 | 20 | 0.492 | 0.000 | 0.995 | 0.000 | 0.0139 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 1 | 1 | 11 | 3068 | 18 | 0.561 | 0.053 | 0.996 | 0.083 | 0.0123 | 1.0 |
| 6 | surprise+cpd@timestral | catboost | 4 | 2 | 0 | 8 | 2979 | 35 | 0.539 | 0.000 | 0.997 | 0.000 | 0.0173 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 3 | 0 | 12 | 2775 | 29 | 0.632 | 0.000 | 0.996 | 0.000 | 0.0150 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 4 | 0 | 6 | 2671 | 30 | 0.646 | 0.000 | 0.998 | 0.000 | 0.0159 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | **mean** | 0.2 | 10.2 | 2852.2 | 26.4 | 0.574 | 0.011 | 0.996 | 0.017 | 0.0149 | 1.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 0 | 9 | 744 | 2038 | 11 | 0.588 | 0.450 | 0.733 | 0.012 | 0.1765 | 0.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 1 | 12 | 1104 | 1975 | 7 | 0.719 | 0.632 | 0.641 | 0.011 | 0.2436 | 0.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 2 | 18 | 857 | 2130 | 17 | 0.662 | 0.514 | 0.713 | 0.021 | 0.1870 | 0.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 3 | 5 | 457 | 2330 | 24 | 0.535 | 0.172 | 0.836 | 0.011 | 0.1255 | 0.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 4 | 17 | 590 | 2087 | 13 | 0.695 | 0.567 | 0.780 | 0.028 | 0.1547 | 0.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | **mean** | 12.2 | 750.4 | 2112.0 | 14.4 | 0.640 | 0.467 | 0.741 | 0.016 | 0.1775 | 0.0 |
| 6 | surprise+cpd@timestral | lstm | 2 | 0 | 10 | 795 | 1987 | 10 | 0.571 | 0.500 | 0.714 | 0.012 | 0.1911 | 0.0 |
| 6 | surprise+cpd@timestral | lstm | 2 | 1 | 5 | 438 | 2641 | 14 | 0.596 | 0.263 | 0.858 | 0.011 | 0.1119 | 0.0 |
| 6 | surprise+cpd@timestral | lstm | 2 | 2 | 15 | 761 | 2226 | 20 | 0.662 | 0.429 | 0.745 | 0.019 | 0.1610 | 0.0 |
| 6 | surprise+cpd@timestral | lstm | 2 | 3 | 8 | 609 | 2178 | 21 | 0.582 | 0.276 | 0.781 | 0.013 | 0.1441 | 2.5 |
| 6 | surprise+cpd@timestral | lstm | 2 | 4 | 21 | 741 | 1936 | 9 | 0.753 | 0.700 | 0.723 | 0.028 | 0.1796 | 0.0 |
| 6 | surprise+cpd@timestral | lstm | 2 | **mean** | 11.8 | 668.8 | 2193.6 | 14.8 | 0.633 | 0.434 | 0.764 | 0.017 | 0.1575 | 0.5 |
| 6 | surprise+cpd@timesfm | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 6 | surprise+cpd@timesfm | xgboost | 4 | 0 | 0 | 8 | 2774 | 20 | 0.527 | 0.000 | 0.997 | 0.000 | 0.0096 | — |
| 6 | surprise+cpd@timesfm | xgboost | 4 | 1 | 0 | 3 | 3076 | 19 | 0.524 | 0.000 | 0.999 | 0.000 | 0.0080 | — |
| 6 | surprise+cpd@timesfm | xgboost | 4 | 2 | 0 | 4 | 2983 | 35 | 0.534 | 0.000 | 0.999 | 0.000 | 0.0133 | — |
| 6 | surprise+cpd@timesfm | xgboost | 4 | 3 | 0 | 4 | 2783 | 29 | 0.615 | 0.000 | 0.999 | 0.000 | 0.0118 | — |
| 6 | surprise+cpd@timesfm | xgboost | 4 | 4 | 0 | 0 | 2677 | 30 | 0.559 | 0.000 | 1.000 | — | 0.0122 | — |
| 6 | surprise+cpd@timesfm | xgboost | 4 | **mean** | 0.0 | 3.8 | 2858.6 | 26.6 | 0.552 | 0.000 | 0.999 | 0.000 | 0.0110 | — |
| 6 | surprise+cpd@timesfm | catboost | 4 | 0 | 0 | 12 | 2770 | 20 | 0.557 | 0.000 | 0.996 | 0.000 | 0.0128 | — |
| 6 | surprise+cpd@timesfm | catboost | 4 | 1 | 0 | 11 | 3068 | 19 | 0.598 | 0.000 | 0.996 | 0.000 | 0.0132 | — |
| 6 | surprise+cpd@timesfm | catboost | 4 | 2 | 0 | 13 | 2974 | 35 | 0.576 | 0.000 | 0.996 | 0.000 | 0.0182 | — |
| 6 | surprise+cpd@timesfm | catboost | 4 | 3 | 0 | 10 | 2777 | 29 | 0.689 | 0.000 | 0.996 | 0.000 | 0.0146 | — |
| 6 | surprise+cpd@timesfm | catboost | 4 | 4 | 1 | 8 | 2669 | 29 | 0.562 | 0.033 | 0.997 | 0.111 | 0.0163 | 5.0 |
| 6 | surprise+cpd@timesfm | catboost | 4 | **mean** | 0.2 | 10.8 | 2851.6 | 26.4 | 0.596 | 0.007 | 0.996 | 0.022 | 0.0150 | 5.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 0 | 8 | 657 | 2125 | 12 | 0.562 | 0.400 | 0.764 | 0.012 | 0.1585 | 0.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 1 | 15 | 1268 | 1811 | 4 | 0.732 | 0.789 | 0.588 | 0.012 | 0.2704 | 0.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 2 | 22 | 1253 | 1734 | 13 | 0.638 | 0.629 | 0.581 | 0.017 | 0.2502 | 0.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 3 | 8 | 497 | 2290 | 21 | 0.555 | 0.276 | 0.822 | 0.016 | 0.1353 | 0.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 4 | 16 | 576 | 2101 | 14 | 0.658 | 0.533 | 0.785 | 0.027 | 0.1538 | 0.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | **mean** | 13.8 | 850.2 | 2012.2 | 12.8 | 0.629 | 0.525 | 0.708 | 0.017 | 0.1936 | 0.0 |
| 6 | surprise+cpd@timesfm | lstm | 6 | 0 | 12 | 671 | 2111 | 8 | 0.682 | 0.600 | 0.759 | 0.018 | 0.1729 | 0.0 |
| 6 | surprise+cpd@timesfm | lstm | 6 | 1 | 9 | 711 | 2368 | 10 | 0.608 | 0.474 | 0.769 | 0.013 | 0.1566 | 0.0 |
| 6 | surprise+cpd@timesfm | lstm | 6 | 2 | 11 | 524 | 2463 | 24 | 0.619 | 0.314 | 0.825 | 0.021 | 0.1233 | 0.0 |
| 6 | surprise+cpd@timesfm | lstm | 6 | 3 | 7 | 248 | 2539 | 22 | 0.581 | 0.241 | 0.911 | 0.027 | 0.0645 | 0.0 |
| 6 | surprise+cpd@timesfm | lstm | 6 | 4 | 13 | 365 | 2312 | 17 | 0.695 | 0.433 | 0.864 | 0.034 | 0.1017 | 0.0 |
| 6 | surprise+cpd@timesfm | lstm | 6 | **mean** | 10.4 | 503.8 | 2358.6 | 16.2 | 0.637 | 0.413 | 0.825 | 0.022 | 0.1238 | 0.0 |
| 6 | surprise+cpd@chronos | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 0 | 0 | 3 | 2779 | 20 | 0.531 | 0.000 | 0.999 | 0.000 | 0.0099 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 1 | 0 | 10 | 3069 | 19 | 0.518 | 0.000 | 0.997 | 0.000 | 0.0100 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 2 | 0 | 3 | 2984 | 35 | 0.506 | 0.000 | 0.999 | 0.000 | 0.0139 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 3 | 0 | 7 | 2780 | 29 | 0.574 | 0.000 | 0.997 | 0.000 | 0.0126 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 4 | 0 | 2 | 2675 | 30 | 0.540 | 0.000 | 0.999 | 0.000 | 0.0128 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | **mean** | 0.0 | 5.0 | 2857.4 | 26.6 | 0.534 | 0.000 | 0.998 | 0.000 | 0.0118 | — |
| 6 | surprise+cpd@chronos | catboost | 3 | 0 | 1 | 9 | 2773 | 19 | 0.541 | 0.050 | 0.997 | 0.100 | 0.0136 | 10.0 |
| 6 | surprise+cpd@chronos | catboost | 3 | 1 | 0 | 16 | 3063 | 19 | 0.578 | 0.000 | 0.995 | 0.000 | 0.0146 | — |
| 6 | surprise+cpd@chronos | catboost | 3 | 2 | 0 | 9 | 2978 | 35 | 0.579 | 0.000 | 0.997 | 0.000 | 0.0170 | — |
| 6 | surprise+cpd@chronos | catboost | 3 | 3 | 0 | 12 | 2775 | 29 | 0.596 | 0.000 | 0.996 | 0.000 | 0.0163 | — |
| 6 | surprise+cpd@chronos | catboost | 3 | 4 | 0 | 7 | 2670 | 30 | 0.542 | 0.000 | 0.997 | 0.000 | 0.0159 | — |
| 6 | surprise+cpd@chronos | catboost | 3 | **mean** | 0.2 | 10.6 | 2851.8 | 26.4 | 0.567 | 0.010 | 0.996 | 0.020 | 0.0155 | 10.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | 0 | 9 | 916 | 1866 | 11 | 0.542 | 0.450 | 0.671 | 0.010 | 0.2086 | 0.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | 1 | 12 | 1072 | 2007 | 7 | 0.727 | 0.632 | 0.652 | 0.011 | 0.2298 | 0.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | 2 | 14 | 668 | 2319 | 21 | 0.636 | 0.400 | 0.776 | 0.021 | 0.1563 | 0.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | 3 | 10 | 726 | 2061 | 19 | 0.569 | 0.345 | 0.740 | 0.014 | 0.1720 | 2.5 |
| 6 | surprise+cpd@chronos | rnn | 1 | 4 | 9 | 435 | 2242 | 21 | 0.631 | 0.300 | 0.838 | 0.020 | 0.1233 | 0.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | **mean** | 10.8 | 763.4 | 2099.0 | 15.8 | 0.621 | 0.425 | 0.735 | 0.015 | 0.1780 | 0.5 |
| 6 | surprise+cpd@chronos | lstm | 1 | 0 | 10 | 863 | 1919 | 10 | 0.552 | 0.500 | 0.690 | 0.011 | 0.2011 | 0.0 |
| 6 | surprise+cpd@chronos | lstm | 1 | 1 | 13 | 1017 | 2062 | 6 | 0.729 | 0.684 | 0.670 | 0.013 | 0.2302 | 0.0 |
| 6 | surprise+cpd@chronos | lstm | 1 | 2 | 23 | 1366 | 1621 | 12 | 0.629 | 0.657 | 0.543 | 0.017 | 0.2878 | 0.0 |
| 6 | surprise+cpd@chronos | lstm | 1 | 3 | 10 | 658 | 2129 | 19 | 0.573 | 0.345 | 0.764 | 0.015 | 0.1622 | 0.0 |
| 6 | surprise+cpd@chronos | lstm | 1 | 4 | 20 | 1152 | 1525 | 10 | 0.635 | 0.667 | 0.570 | 0.017 | 0.2588 | 0.0 |
| 6 | surprise+cpd@chronos | lstm | 1 | **mean** | 15.2 | 1011.2 | 1851.2 | 11.4 | 0.624 | 0.571 | 0.647 | 0.015 | 0.2280 | 0.0 |
| 7 | embed@moment | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 7 | embed@moment | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 7 | embed@moment | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 7 | embed@moment | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 7 | embed@moment | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 7 | embed@moment | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 7 | embed@moment | xgboost | 5 | 0 | 0 | 3 | 2779 | 20 | 0.658 | 0.000 | 0.999 | 0.000 | 0.0077 | — |
| 7 | embed@moment | xgboost | 5 | 1 | 0 | 0 | 3079 | 19 | 0.604 | 0.000 | 1.000 | — | 0.0065 | — |
| 7 | embed@moment | xgboost | 5 | 2 | 0 | 1 | 2986 | 35 | 0.630 | 0.000 | 1.000 | 0.000 | 0.0118 | — |
| 7 | embed@moment | xgboost | 5 | 3 | 0 | 2 | 2785 | 29 | 0.690 | 0.000 | 0.999 | 0.000 | 0.0108 | — |
| 7 | embed@moment | xgboost | 5 | 4 | 0 | 1 | 2676 | 30 | 0.671 | 0.000 | 1.000 | 0.000 | 0.0112 | — |
| 7 | embed@moment | xgboost | 5 | **mean** | 0.0 | 1.4 | 2861.0 | 26.6 | 0.651 | 0.000 | 0.999 | 0.000 | 0.0096 | — |
| 7 | embed@moment | catboost | 5 | 0 | 0 | 2 | 2780 | 20 | 0.686 | 0.000 | 0.999 | 0.000 | 0.0085 | — |
| 7 | embed@moment | catboost | 5 | 1 | 0 | 0 | 3079 | 19 | 0.582 | 0.000 | 1.000 | — | 0.0081 | — |
| 7 | embed@moment | catboost | 5 | 2 | 0 | 1 | 2986 | 35 | 0.623 | 0.000 | 1.000 | 0.000 | 0.0122 | — |
| 7 | embed@moment | catboost | 5 | 3 | 0 | 1 | 2786 | 29 | 0.663 | 0.000 | 1.000 | 0.000 | 0.0114 | — |
| 7 | embed@moment | catboost | 5 | 4 | 0 | 1 | 2676 | 30 | 0.679 | 0.000 | 1.000 | 0.000 | 0.0115 | — |
| 7 | embed@moment | catboost | 5 | **mean** | 0.0 | 1.0 | 2861.4 | 26.6 | 0.647 | 0.000 | 1.000 | 0.000 | 0.0103 | — |
| 7 | embed@moment | rnn | 2 | 0 | 16 | 1626 | 1156 | 4 | 0.622 | 0.800 | 0.416 | 0.010 | 0.3616 | 0.0 |
| 7 | embed@moment | rnn | 2 | 1 | 9 | 887 | 2192 | 10 | 0.625 | 0.474 | 0.712 | 0.010 | 0.1791 | 0.0 |
| 7 | embed@moment | rnn | 2 | 2 | 22 | 723 | 2264 | 13 | 0.751 | 0.629 | 0.758 | 0.030 | 0.1487 | 0.0 |
| 7 | embed@moment | rnn | 2 | 3 | 23 | 1500 | 1287 | 6 | 0.675 | 0.793 | 0.462 | 0.015 | 0.3348 | 0.0 |
| 7 | embed@moment | rnn | 2 | 4 | 10 | 499 | 2178 | 20 | 0.707 | 0.333 | 0.814 | 0.020 | 0.1308 | 1.0 |
| 7 | embed@moment | rnn | 2 | **mean** | 16.0 | 1047.0 | 1815.4 | 10.6 | 0.676 | 0.606 | 0.632 | 0.017 | 0.2310 | 0.2 |
| 7 | embed@moment | lstm | 2 | 0 | 11 | 1022 | 1760 | 9 | 0.633 | 0.550 | 0.633 | 0.011 | 0.2221 | 0.0 |
| 7 | embed@moment | lstm | 2 | 1 | 2 | 372 | 2707 | 17 | 0.613 | 0.105 | 0.879 | 0.005 | 0.0876 | 0.0 |
| 7 | embed@moment | lstm | 2 | 2 | 30 | 1255 | 1732 | 5 | 0.756 | 0.857 | 0.580 | 0.023 | 0.2222 | 0.0 |
| 7 | embed@moment | lstm | 2 | 3 | 12 | 612 | 2175 | 17 | 0.675 | 0.414 | 0.780 | 0.019 | 0.1365 | 0.0 |
| 7 | embed@moment | lstm | 2 | 4 | 6 | 342 | 2335 | 24 | 0.691 | 0.200 | 0.872 | 0.017 | 0.0960 | 0.5 |
| 7 | embed@moment | lstm | 2 | **mean** | 12.2 | 720.6 | 2141.8 | 14.4 | 0.674 | 0.425 | 0.749 | 0.015 | 0.1529 | 0.1 |
| 7 | embed@mantis | always_no | 7 | 0 | 0 | 0 | 2782 | 20 | 0.500 | 0.000 | 1.000 | — | 0.0071 | — |
| 7 | embed@mantis | always_no | 7 | 1 | 0 | 0 | 3079 | 19 | 0.500 | 0.000 | 1.000 | — | 0.0061 | — |
| 7 | embed@mantis | always_no | 7 | 2 | 0 | 0 | 2987 | 35 | 0.500 | 0.000 | 1.000 | — | 0.0116 | — |
| 7 | embed@mantis | always_no | 7 | 3 | 0 | 0 | 2787 | 29 | 0.500 | 0.000 | 1.000 | — | 0.0103 | — |
| 7 | embed@mantis | always_no | 7 | 4 | 0 | 0 | 2677 | 30 | 0.500 | 0.000 | 1.000 | — | 0.0111 | — |
| 7 | embed@mantis | always_no | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 7 | embed@mantis | xgboost | 3 | 0 | 0 | 0 | 2782 | 20 | 0.597 | 0.000 | 1.000 | — | 0.0073 | — |
| 7 | embed@mantis | xgboost | 3 | 1 | 0 | 1 | 3078 | 19 | 0.665 | 0.000 | 1.000 | 0.000 | 0.0066 | — |
| 7 | embed@mantis | xgboost | 3 | 2 | 0 | 3 | 2984 | 35 | 0.589 | 0.000 | 0.999 | 0.000 | 0.0121 | — |
| 7 | embed@mantis | xgboost | 3 | 3 | 0 | 1 | 2786 | 29 | 0.667 | 0.000 | 1.000 | 0.000 | 0.0109 | — |
| 7 | embed@mantis | xgboost | 3 | 4 | 0 | 0 | 2677 | 30 | 0.679 | 0.000 | 1.000 | — | 0.0114 | — |
| 7 | embed@mantis | xgboost | 3 | **mean** | 0.0 | 1.0 | 2861.4 | 26.6 | 0.639 | 0.000 | 1.000 | 0.000 | 0.0096 | — |
| 7 | embed@mantis | catboost | 3 | 0 | 0 | 0 | 2782 | 20 | 0.561 | 0.000 | 1.000 | — | 0.0086 | — |
| 7 | embed@mantis | catboost | 3 | 1 | 0 | 1 | 3078 | 19 | 0.658 | 0.000 | 1.000 | 0.000 | 0.0075 | — |
| 7 | embed@mantis | catboost | 3 | 2 | 0 | 0 | 2987 | 35 | 0.606 | 0.000 | 1.000 | — | 0.0123 | — |
| 7 | embed@mantis | catboost | 3 | 3 | 0 | 0 | 2787 | 29 | 0.649 | 0.000 | 1.000 | — | 0.0113 | — |
| 7 | embed@mantis | catboost | 3 | 4 | 0 | 1 | 2676 | 30 | 0.670 | 0.000 | 1.000 | 0.000 | 0.0118 | — |
| 7 | embed@mantis | catboost | 3 | **mean** | 0.0 | 0.4 | 2862.0 | 26.6 | 0.629 | 0.000 | 1.000 | 0.000 | 0.0103 | — |
| 7 | embed@mantis | rnn | 2 | 0 | 9 | 640 | 2142 | 11 | 0.620 | 0.450 | 0.770 | 0.014 | 0.1573 | 0.0 |
| 7 | embed@mantis | rnn | 2 | 1 | 6 | 674 | 2405 | 13 | 0.667 | 0.316 | 0.781 | 0.009 | 0.1559 | 0.0 |
| 7 | embed@mantis | rnn | 2 | 2 | 30 | 1528 | 1459 | 5 | 0.755 | 0.857 | 0.488 | 0.019 | 0.3126 | 0.0 |
| 7 | embed@mantis | rnn | 2 | 3 | 18 | 770 | 2017 | 11 | 0.701 | 0.621 | 0.724 | 0.023 | 0.1817 | 0.0 |
| 7 | embed@mantis | rnn | 2 | 4 | 6 | 260 | 2417 | 24 | 0.655 | 0.200 | 0.903 | 0.023 | 0.0844 | 0.0 |
| 7 | embed@mantis | rnn | 2 | **mean** | 13.8 | 774.4 | 2088.0 | 12.8 | 0.680 | 0.489 | 0.733 | 0.017 | 0.1784 | 0.0 |
| 7 | embed@mantis | lstm | 2 | 0 | 13 | 1245 | 1537 | 7 | 0.667 | 0.650 | 0.552 | 0.010 | 0.2983 | 0.0 |
| 7 | embed@mantis | lstm | 2 | 1 | 7 | 718 | 2361 | 12 | 0.657 | 0.368 | 0.767 | 0.010 | 0.1749 | 0.0 |
| 7 | embed@mantis | lstm | 2 | 2 | 17 | 584 | 2403 | 18 | 0.731 | 0.486 | 0.804 | 0.028 | 0.1306 | 0.0 |
| 7 | embed@mantis | lstm | 2 | 3 | 17 | 781 | 2006 | 12 | 0.725 | 0.586 | 0.720 | 0.021 | 0.1755 | 0.0 |
| 7 | embed@mantis | lstm | 2 | 4 | 8 | 345 | 2332 | 22 | 0.671 | 0.267 | 0.871 | 0.023 | 0.1034 | 1.0 |
| 7 | embed@mantis | lstm | 2 | **mean** | 12.4 | 734.6 | 2127.8 | 14.2 | 0.690 | 0.471 | 0.743 | 0.018 | 0.1765 | 0.2 |
| 8 | raw | mantis_clf | 7 | 0 | 0 | 0 | 2782 | 20 | 0.415 | 0.000 | 1.000 | — | 0.0071 | — |
| 8 | raw | mantis_clf | 7 | 1 | 0 | 0 | 3079 | 19 | 0.669 | 0.000 | 1.000 | — | 0.0061 | — |
| 8 | raw | mantis_clf | 7 | 2 | 0 | 0 | 2987 | 35 | 0.508 | 0.000 | 1.000 | — | 0.0116 | — |
| 8 | raw | mantis_clf | 7 | 3 | 0 | 0 | 2787 | 29 | 0.520 | 0.000 | 1.000 | — | 0.0103 | — |
| 8 | raw | mantis_clf | 7 | 4 | 0 | 0 | 2677 | 30 | 0.525 | 0.000 | 1.000 | — | 0.0111 | — |
| 8 | raw | mantis_clf | 7 | **mean** | 0.0 | 0.0 | 2862.4 | 26.6 | 0.528 | 0.000 | 1.000 | — | 0.0092 | — |

### Detection — paths 2 and 3 extensions, mean over 5 seeds

| path | input | architecture | days | TP | FP | TN | FN | AUROC | SENS | SPEC | PPV | BRIER | DELAY / LEAD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | smoothed@anrewma | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@anrewma | xgboost | 3 | 0.0 | 4.0 | 2858.4 | 26.6 | 0.597 | 0.000 | 0.999 | 0.000 | 0.0113 | — |
| 2 | smoothed@anrewma | catboost | 5 | 0.0 | 5.2 | 2857.2 | 26.6 | 0.596 | 0.000 | 0.998 | 0.000 | 0.0129 | — |
| 2 | smoothed@anrewma | rnn | 2 | 16.4 | 923.6 | 1938.8 | 10.2 | 0.669 | 0.585 | 0.677 | 0.017 | 0.2135 | 0.0 |
| 2 | smoothed@anrewma | lstm | 2 | 17.6 | 982.2 | 1880.2 | 9.0 | 0.678 | 0.661 | 0.659 | 0.019 | 0.2157 | 0.0 |
| 2 | smoothed@anrewma | mantis_clf | 7 | 0.0 | 0.4 | 2862.0 | 26.6 | 0.524 | 0.000 | 1.000 | 0.000 | 0.0094 | — |
| 2 | smoothed@ctimm | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@ctimm | xgboost | 3 | 0.0 | 5.8 | 2856.6 | 26.6 | 0.576 | 0.000 | 0.998 | 0.000 | 0.0116 | — |
| 2 | smoothed@ctimm | catboost | 5 | 0.0 | 4.6 | 2857.8 | 26.6 | 0.600 | 0.000 | 0.998 | 0.000 | 0.0133 | — |
| 2 | smoothed@ctimm | rnn | 2 | 14.4 | 768.0 | 2094.4 | 12.2 | 0.667 | 0.530 | 0.735 | 0.019 | 0.1751 | 0.0 |
| 2 | smoothed@ctimm | lstm | 2 | 17.0 | 1111.8 | 1750.6 | 9.6 | 0.665 | 0.608 | 0.615 | 0.015 | 0.2327 | 0.0 |
| 2 | smoothed@ctimm | mantis_clf | 7 | 0.0 | 0.4 | 2862.0 | 26.6 | 0.621 | 0.000 | 1.000 | 0.000 | 0.0093 | — |
| 2 | smoothed@gammadglm | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@gammadglm | xgboost | 3 | 0.0 | 3.2 | 2859.2 | 26.6 | 0.576 | 0.000 | 0.999 | 0.000 | 0.0113 | — |
| 2 | smoothed@gammadglm | catboost | 3 | 0.0 | 7.4 | 2855.0 | 26.6 | 0.596 | 0.000 | 0.997 | 0.000 | 0.0147 | — |
| 2 | smoothed@gammadglm | rnn | 2 | 11.2 | 809.0 | 2053.4 | 15.4 | 0.643 | 0.447 | 0.720 | 0.014 | 0.1873 | 0.0 |
| 2 | smoothed@gammadglm | lstm | 2 | 15.2 | 1045.4 | 1817.0 | 11.4 | 0.647 | 0.579 | 0.638 | 0.014 | 0.2220 | 0.0 |
| 2 | smoothed@gammadglm | mantis_clf | 7 | 0.0 | 0.2 | 2862.2 | 26.6 | 0.635 | 0.000 | 1.000 | 0.000 | 0.0093 | — |
| 2 | smoothed@gpssm | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@gpssm | xgboost | 3 | 0.0 | 2.4 | 2860.0 | 26.6 | 0.602 | 0.000 | 0.999 | 0.000 | 0.0109 | — |
| 2 | smoothed@gpssm | catboost | 3 | 0.0 | 7.2 | 2855.2 | 26.6 | 0.619 | 0.000 | 0.997 | 0.000 | 0.0138 | — |
| 2 | smoothed@gpssm | rnn | 2 | 16.4 | 1110.4 | 1752.0 | 10.2 | 0.661 | 0.609 | 0.618 | 0.016 | 0.2424 | 0.0 |
| 2 | smoothed@gpssm | lstm | 2 | 16.4 | 970.6 | 1891.8 | 10.2 | 0.660 | 0.604 | 0.660 | 0.017 | 0.2122 | 0.0 |
| 2 | smoothed@gpssm | mantis_clf | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.577 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@hrkf | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@hrkf | xgboost | 3 | 0.0 | 3.2 | 2859.2 | 26.6 | 0.585 | 0.000 | 0.999 | 0.000 | 0.0114 | — |
| 2 | smoothed@hrkf | catboost | 3 | 0.2 | 8.8 | 2853.6 | 26.4 | 0.620 | 0.007 | 0.997 | 0.050 | 0.0149 | 1.0 |
| 2 | smoothed@hrkf | rnn | 2 | 17.4 | 1092.0 | 1770.4 | 9.2 | 0.658 | 0.658 | 0.619 | 0.017 | 0.2500 | 0.0 |
| 2 | smoothed@hrkf | lstm | 2 | 14.8 | 845.4 | 2017.0 | 11.8 | 0.664 | 0.539 | 0.704 | 0.018 | 0.1880 | 0.1 |
| 2 | smoothed@hrkf | mantis_clf | 7 | 0.0 | 0.6 | 2861.8 | 26.6 | 0.638 | 0.000 | 1.000 | 0.000 | 0.0094 | — |
| 2 | smoothed@kim | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@kim | xgboost | 3 | 0.0 | 4.2 | 2858.2 | 26.6 | 0.615 | 0.000 | 0.999 | 0.000 | 0.0112 | — |
| 2 | smoothed@kim | catboost | 5 | 0.2 | 4.0 | 2858.4 | 26.4 | 0.610 | 0.006 | 0.999 | 0.033 | 0.0131 | 2.0 |
| 2 | smoothed@kim | rnn | 2 | 14.2 | 770.2 | 2092.2 | 12.4 | 0.675 | 0.527 | 0.731 | 0.019 | 0.1787 | 0.0 |
| 2 | smoothed@kim | lstm | 2 | 13.6 | 812.0 | 2050.4 | 13.0 | 0.673 | 0.497 | 0.715 | 0.019 | 0.1859 | 0.2 |
| 2 | smoothed@kim | mantis_clf | 7 | 0.0 | 0.2 | 2862.2 | 26.6 | 0.585 | 0.000 | 1.000 | 0.000 | 0.0093 | — |
| 2 | smoothed@krlst | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@krlst | xgboost | 3 | 0.0 | 4.2 | 2858.2 | 26.6 | 0.577 | 0.000 | 0.999 | 0.000 | 0.0112 | — |
| 2 | smoothed@krlst | catboost | 1 | 0.2 | 20.4 | 2842.0 | 26.4 | 0.582 | 0.010 | 0.993 | 0.007 | 0.0199 | 0.0 |
| 2 | smoothed@krlst | rnn | 2 | 16.2 | 923.2 | 1939.2 | 10.4 | 0.666 | 0.605 | 0.678 | 0.018 | 0.2092 | 0.0 |
| 2 | smoothed@krlst | lstm | 2 | 15.0 | 974.0 | 1888.4 | 11.6 | 0.669 | 0.523 | 0.664 | 0.016 | 0.2045 | 0.0 |
| 2 | smoothed@krlst | mantis_clf | 7 | 0.0 | 0.2 | 2862.2 | 26.6 | 0.633 | 0.000 | 1.000 | 0.000 | 0.0093 | — |
| 2 | smoothed@logmhw | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@logmhw | xgboost | 3 | 0.0 | 6.0 | 2856.4 | 26.6 | 0.631 | 0.000 | 0.998 | 0.000 | 0.0116 | — |
| 2 | smoothed@logmhw | catboost | 3 | 0.2 | 9.0 | 2853.4 | 26.4 | 0.645 | 0.006 | 0.997 | 0.022 | 0.0141 | 11.0 |
| 2 | smoothed@logmhw | rnn | 2 | 15.4 | 819.2 | 2043.2 | 11.2 | 0.685 | 0.568 | 0.714 | 0.020 | 0.1896 | 0.0 |
| 2 | smoothed@logmhw | lstm | 2 | 18.8 | 1124.4 | 1738.0 | 7.8 | 0.686 | 0.658 | 0.604 | 0.018 | 0.2464 | 0.0 |
| 2 | smoothed@logmhw | mantis_clf | 7 | 0.2 | 0.0 | 2862.4 | 26.4 | 0.566 | 0.007 | 1.000 | 1.000 | 0.0092 | 0.0 |
| 2 | smoothed@ossa | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@ossa | xgboost | 3 | 0.0 | 3.4 | 2859.0 | 26.6 | 0.625 | 0.000 | 0.999 | 0.000 | 0.0112 | — |
| 2 | smoothed@ossa | catboost | 4 | 0.2 | 7.0 | 2855.4 | 26.4 | 0.622 | 0.006 | 0.998 | 0.025 | 0.0136 | 4.0 |
| 2 | smoothed@ossa | rnn | 2 | 15.4 | 990.8 | 1871.6 | 11.2 | 0.670 | 0.573 | 0.661 | 0.019 | 0.2179 | 0.0 |
| 2 | smoothed@ossa | lstm | 2 | 15.4 | 853.8 | 2008.6 | 11.2 | 0.669 | 0.576 | 0.702 | 0.018 | 0.1877 | 0.0 |
| 2 | smoothed@ossa | mantis_clf | 7 | 0.0 | 0.4 | 2862.0 | 26.6 | 0.612 | 0.000 | 1.000 | 0.000 | 0.0094 | — |
| 2 | smoothed@rspf | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@rspf | xgboost | 3 | 0.0 | 6.2 | 2856.2 | 26.6 | 0.615 | 0.000 | 0.998 | 0.000 | 0.0117 | — |
| 2 | smoothed@rspf | catboost | 3 | 0.2 | 12.6 | 2849.8 | 26.4 | 0.617 | 0.010 | 0.996 | 0.013 | 0.0151 | 10.0 |
| 2 | smoothed@rspf | rnn | 2 | 14.4 | 923.6 | 1938.8 | 12.2 | 0.677 | 0.570 | 0.681 | 0.019 | 0.2160 | 0.0 |
| 2 | smoothed@rspf | lstm | 2 | 15.4 | 750.0 | 2112.4 | 11.2 | 0.678 | 0.549 | 0.737 | 0.020 | 0.1704 | 0.0 |
| 2 | smoothed@rspf | mantis_clf | 7 | 0.0 | 1.0 | 2861.4 | 26.6 | 0.584 | 0.000 | 1.000 | 0.000 | 0.0094 | — |
| 2 | smoothed@anrewma+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@anrewma+embed@mantis | xgboost | 2 | 0.0 | 0.2 | 2862.2 | 26.6 | 0.626 | 0.000 | 1.000 | 0.000 | 0.0096 | — |
| 2 | smoothed@anrewma+embed@mantis | catboost | 2 | 0.0 | 2.2 | 2860.2 | 26.6 | 0.638 | 0.000 | 0.999 | 0.000 | 0.0106 | — |
| 2 | smoothed@anrewma+embed@mantis | rnn | 2 | 11.6 | 549.2 | 2313.2 | 15.0 | 0.686 | 0.401 | 0.807 | 0.019 | 0.1353 | 0.1 |
| 2 | smoothed@anrewma+embed@mantis | lstm | 2 | 12.2 | 605.6 | 2256.8 | 14.4 | 0.688 | 0.448 | 0.790 | 0.021 | 0.1460 | 0.1 |
| 2 | smoothed@ctimm+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@ctimm+embed@mantis | xgboost | 2 | 0.0 | 0.8 | 2861.6 | 26.6 | 0.634 | 0.000 | 1.000 | 0.000 | 0.0096 | — |
| 2 | smoothed@ctimm+embed@mantis | catboost | 2 | 0.0 | 2.2 | 2860.2 | 26.6 | 0.629 | 0.000 | 0.999 | 0.000 | 0.0107 | — |
| 2 | smoothed@ctimm+embed@mantis | rnn | 2 | 16.4 | 1000.4 | 1862.0 | 10.2 | 0.690 | 0.604 | 0.653 | 0.016 | 0.2188 | 0.0 |
| 2 | smoothed@ctimm+embed@mantis | lstm | 2 | 10.6 | 622.4 | 2240.0 | 16.0 | 0.682 | 0.383 | 0.785 | 0.016 | 0.1461 | 0.0 |
| 2 | smoothed@gammadglm+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@gammadglm+embed@mantis | xgboost | 2 | 0.0 | 2.0 | 2860.4 | 26.6 | 0.632 | 0.000 | 0.999 | 0.000 | 0.0100 | — |
| 2 | smoothed@gammadglm+embed@mantis | catboost | 6 | 0.0 | 2.2 | 2860.2 | 26.6 | 0.634 | 0.000 | 0.999 | 0.000 | 0.0107 | — |
| 2 | smoothed@gammadglm+embed@mantis | rnn | 6 | 11.6 | 693.8 | 2168.6 | 15.0 | 0.650 | 0.428 | 0.759 | 0.020 | 0.1816 | 0.2 |
| 2 | smoothed@gammadglm+embed@mantis | lstm | 2 | 13.8 | 932.4 | 1930.0 | 12.8 | 0.656 | 0.493 | 0.679 | 0.014 | 0.2183 | 0.0 |
| 2 | smoothed@gpssm+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@gpssm+embed@mantis | xgboost | 2 | 0.0 | 0.2 | 2862.2 | 26.6 | 0.615 | 0.000 | 1.000 | 0.000 | 0.0097 | — |
| 2 | smoothed@gpssm+embed@mantis | catboost | 1 | 0.2 | 1.6 | 2860.8 | 26.4 | 0.621 | 0.006 | 0.999 | 0.111 | 0.0108 | 4.0 |
| 2 | smoothed@gpssm+embed@mantis | rnn | 1 | 9.6 | 568.8 | 2293.6 | 17.0 | 0.656 | 0.330 | 0.803 | 0.016 | 0.1375 | 0.3 |
| 2 | smoothed@gpssm+embed@mantis | lstm | 2 | 14.2 | 907.6 | 1954.8 | 12.4 | 0.658 | 0.536 | 0.687 | 0.016 | 0.2078 | 0.0 |
| 2 | smoothed@hrkf+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@hrkf+embed@mantis | xgboost | 6 | 0.0 | 0.6 | 2861.8 | 26.6 | 0.662 | 0.000 | 1.000 | 0.000 | 0.0095 | — |
| 2 | smoothed@hrkf+embed@mantis | catboost | 5 | 0.0 | 2.2 | 2860.2 | 26.6 | 0.639 | 0.000 | 0.999 | 0.000 | 0.0103 | — |
| 2 | smoothed@hrkf+embed@mantis | rnn | 5 | 14.8 | 786.0 | 2076.4 | 11.8 | 0.683 | 0.518 | 0.726 | 0.018 | 0.1967 | 0.0 |
| 2 | smoothed@hrkf+embed@mantis | lstm | 2 | 10.4 | 637.2 | 2225.2 | 16.2 | 0.677 | 0.394 | 0.777 | 0.016 | 0.1532 | 0.6 |
| 2 | smoothed@kim+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@kim+embed@mantis | xgboost | 2 | 0.0 | 0.8 | 2861.6 | 26.6 | 0.647 | 0.000 | 1.000 | 0.000 | 0.0097 | — |
| 2 | smoothed@kim+embed@mantis | catboost | 5 | 0.0 | 0.6 | 2861.8 | 26.6 | 0.650 | 0.000 | 1.000 | 0.000 | 0.0099 | — |
| 2 | smoothed@kim+embed@mantis | rnn | 2 | 16.0 | 860.8 | 2001.6 | 10.6 | 0.710 | 0.599 | 0.702 | 0.019 | 0.1941 | 0.0 |
| 2 | smoothed@kim+embed@mantis | lstm | 2 | 12.8 | 591.0 | 2271.4 | 13.8 | 0.696 | 0.477 | 0.795 | 0.021 | 0.1419 | 0.0 |
| 2 | smoothed@krlst+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@krlst+embed@mantis | xgboost | 2 | 0.0 | 1.0 | 2861.4 | 26.6 | 0.636 | 0.000 | 1.000 | 0.000 | 0.0097 | — |
| 2 | smoothed@krlst+embed@mantis | catboost | 2 | 0.0 | 2.6 | 2859.8 | 26.6 | 0.634 | 0.000 | 0.999 | 0.000 | 0.0108 | — |
| 2 | smoothed@krlst+embed@mantis | rnn | 2 | 14.4 | 833.2 | 2029.2 | 12.2 | 0.698 | 0.556 | 0.706 | 0.019 | 0.2019 | 0.0 |
| 2 | smoothed@krlst+embed@mantis | lstm | 2 | 13.6 | 822.6 | 2039.8 | 13.0 | 0.683 | 0.488 | 0.712 | 0.017 | 0.1966 | 0.0 |
| 2 | smoothed@logmhw+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@logmhw+embed@mantis | xgboost | 3 | 0.0 | 1.0 | 2861.4 | 26.6 | 0.649 | 0.000 | 1.000 | 0.000 | 0.0097 | — |
| 2 | smoothed@logmhw+embed@mantis | catboost | 5 | 0.0 | 1.8 | 2860.6 | 26.6 | 0.609 | 0.000 | 0.999 | 0.000 | 0.0104 | — |
| 2 | smoothed@logmhw+embed@mantis | rnn | 2 | 15.8 | 828.2 | 2034.2 | 10.8 | 0.708 | 0.579 | 0.716 | 0.022 | 0.1898 | 0.0 |
| 2 | smoothed@logmhw+embed@mantis | lstm | 2 | 14.2 | 831.2 | 2031.2 | 12.4 | 0.692 | 0.535 | 0.717 | 0.019 | 0.1865 | 0.0 |
| 2 | smoothed@ossa+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@ossa+embed@mantis | xgboost | 2 | 0.0 | 0.8 | 2861.6 | 26.6 | 0.622 | 0.000 | 1.000 | 0.000 | 0.0096 | — |
| 2 | smoothed@ossa+embed@mantis | catboost | 4 | 0.0 | 1.2 | 2861.2 | 26.6 | 0.639 | 0.000 | 1.000 | 0.000 | 0.0101 | — |
| 2 | smoothed@ossa+embed@mantis | rnn | 2 | 16.4 | 981.8 | 1880.6 | 10.2 | 0.669 | 0.613 | 0.658 | 0.017 | 0.2214 | 0.0 |
| 2 | smoothed@ossa+embed@mantis | lstm | 4 | 11.8 | 910.4 | 1952.0 | 14.8 | 0.653 | 0.466 | 0.681 | 0.013 | 0.2053 | 0.0 |
| 2 | smoothed@rspf+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@rspf+embed@mantis | xgboost | 2 | 0.0 | 0.8 | 2861.6 | 26.6 | 0.654 | 0.000 | 1.000 | 0.000 | 0.0096 | — |
| 2 | smoothed@rspf+embed@mantis | catboost | 2 | 0.0 | 2.2 | 2860.2 | 26.6 | 0.646 | 0.000 | 0.999 | 0.000 | 0.0107 | — |
| 2 | smoothed@rspf+embed@mantis | rnn | 2 | 13.2 | 812.6 | 2049.8 | 13.4 | 0.706 | 0.497 | 0.713 | 0.018 | 0.1937 | 0.0 |
| 2 | smoothed@rspf+embed@mantis | lstm | 2 | 13.0 | 708.6 | 2153.8 | 13.6 | 0.693 | 0.483 | 0.755 | 0.021 | 0.1654 | 0.0 |
| 2 | smoothed@anrewma+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@anrewma+embed@moment | xgboost | 3 | 0.0 | 0.4 | 2862.0 | 26.6 | 0.662 | 0.000 | 1.000 | 0.000 | 0.0094 | — |
| 2 | smoothed@anrewma+embed@moment | catboost | 3 | 0.0 | 0.6 | 2861.8 | 26.6 | 0.664 | 0.000 | 1.000 | 0.000 | 0.0103 | — |
| 2 | smoothed@anrewma+embed@moment | rnn | 2 | 14.6 | 977.0 | 1885.4 | 12.0 | 0.689 | 0.540 | 0.664 | 0.015 | 0.2231 | 0.0 |
| 2 | smoothed@anrewma+embed@moment | lstm | 2 | 14.0 | 719.6 | 2142.8 | 12.6 | 0.688 | 0.527 | 0.748 | 0.020 | 0.1621 | 0.0 |
| 2 | smoothed@ctimm+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@ctimm+embed@moment | xgboost | 5 | 0.0 | 1.2 | 2861.2 | 26.6 | 0.633 | 0.000 | 1.000 | 0.000 | 0.0097 | — |
| 2 | smoothed@ctimm+embed@moment | catboost | 5 | 0.2 | 0.8 | 2861.6 | 26.4 | 0.653 | 0.010 | 1.000 | 0.125 | 0.0102 | 11.0 |
| 2 | smoothed@ctimm+embed@moment | rnn | 2 | 16.4 | 1068.4 | 1794.0 | 10.2 | 0.684 | 0.614 | 0.631 | 0.015 | 0.2353 | 0.0 |
| 2 | smoothed@ctimm+embed@moment | lstm | 2 | 15.2 | 801.4 | 2061.0 | 11.4 | 0.694 | 0.537 | 0.715 | 0.018 | 0.1809 | 0.1 |
| 2 | smoothed@gammadglm+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@gammadglm+embed@moment | xgboost | 5 | 0.0 | 1.6 | 2860.8 | 26.6 | 0.649 | 0.000 | 0.999 | 0.000 | 0.0097 | — |
| 2 | smoothed@gammadglm+embed@moment | catboost | 5 | 0.2 | 2.0 | 2860.4 | 26.4 | 0.632 | 0.007 | 0.999 | 0.100 | 0.0109 | 0.0 |
| 2 | smoothed@gammadglm+embed@moment | rnn | 2 | 12.6 | 764.4 | 2098.0 | 14.0 | 0.666 | 0.494 | 0.735 | 0.018 | 0.1651 | 0.0 |
| 2 | smoothed@gammadglm+embed@moment | lstm | 3 | 7.8 | 578.8 | 2283.6 | 18.8 | 0.663 | 0.315 | 0.802 | 0.012 | 0.1298 | 0.5 |
| 2 | smoothed@gpssm+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@gpssm+embed@moment | xgboost | 2 | 0.0 | 0.6 | 2861.8 | 26.6 | 0.638 | 0.000 | 1.000 | 0.000 | 0.0095 | — |
| 2 | smoothed@gpssm+embed@moment | catboost | 2 | 0.0 | 2.6 | 2859.8 | 26.6 | 0.658 | 0.000 | 0.999 | 0.000 | 0.0105 | — |
| 2 | smoothed@gpssm+embed@moment | rnn | 1 | 14.2 | 1005.2 | 1857.2 | 12.4 | 0.656 | 0.541 | 0.653 | 0.014 | 0.2117 | 0.2 |
| 2 | smoothed@gpssm+embed@moment | lstm | 2 | 13.4 | 921.6 | 1940.8 | 13.2 | 0.671 | 0.519 | 0.678 | 0.015 | 0.2022 | 0.4 |
| 2 | smoothed@hrkf+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@hrkf+embed@moment | xgboost | 4 | 0.0 | 0.4 | 2862.0 | 26.6 | 0.648 | 0.000 | 1.000 | 0.000 | 0.0094 | — |
| 2 | smoothed@hrkf+embed@moment | catboost | 4 | 0.0 | 0.6 | 2861.8 | 26.6 | 0.654 | 0.000 | 1.000 | 0.000 | 0.0100 | — |
| 2 | smoothed@hrkf+embed@moment | rnn | 2 | 15.8 | 1024.2 | 1838.2 | 10.8 | 0.686 | 0.605 | 0.647 | 0.016 | 0.2276 | 0.0 |
| 2 | smoothed@hrkf+embed@moment | lstm | 2 | 11.8 | 774.2 | 2088.2 | 14.8 | 0.681 | 0.447 | 0.736 | 0.015 | 0.1672 | 0.1 |
| 2 | smoothed@kim+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@kim+embed@moment | xgboost | 2 | 0.0 | 0.8 | 2861.6 | 26.6 | 0.667 | 0.000 | 1.000 | 0.000 | 0.0096 | — |
| 2 | smoothed@kim+embed@moment | catboost | 4 | 0.0 | 1.2 | 2861.2 | 26.6 | 0.646 | 0.000 | 1.000 | 0.000 | 0.0098 | — |
| 2 | smoothed@kim+embed@moment | rnn | 2 | 16.8 | 1091.6 | 1770.8 | 9.8 | 0.681 | 0.596 | 0.621 | 0.015 | 0.2359 | 0.0 |
| 2 | smoothed@kim+embed@moment | lstm | 2 | 13.4 | 807.8 | 2054.6 | 13.2 | 0.684 | 0.513 | 0.716 | 0.019 | 0.1861 | 0.0 |
| 2 | smoothed@krlst+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@krlst+embed@moment | xgboost | 2 | 0.0 | 0.2 | 2862.2 | 26.6 | 0.632 | 0.000 | 1.000 | 0.000 | 0.0095 | — |
| 2 | smoothed@krlst+embed@moment | catboost | 4 | 0.4 | 0.6 | 2861.8 | 26.2 | 0.652 | 0.016 | 1.000 | 0.500 | 0.0099 | 7.5 |
| 2 | smoothed@krlst+embed@moment | rnn | 2 | 14.8 | 901.8 | 1960.6 | 11.8 | 0.682 | 0.518 | 0.683 | 0.015 | 0.1981 | 0.0 |
| 2 | smoothed@krlst+embed@moment | lstm | 2 | 9.8 | 532.6 | 2329.8 | 16.8 | 0.692 | 0.378 | 0.816 | 0.021 | 0.1254 | 0.0 |
| 2 | smoothed@logmhw+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@logmhw+embed@moment | xgboost | 5 | 0.0 | 1.0 | 2861.4 | 26.6 | 0.661 | 0.000 | 1.000 | 0.000 | 0.0096 | — |
| 2 | smoothed@logmhw+embed@moment | catboost | 4 | 0.0 | 0.8 | 2861.6 | 26.6 | 0.692 | 0.000 | 1.000 | 0.000 | 0.0098 | — |
| 2 | smoothed@logmhw+embed@moment | rnn | 2 | 14.8 | 737.4 | 2125.0 | 11.8 | 0.700 | 0.548 | 0.743 | 0.020 | 0.1643 | 0.1 |
| 2 | smoothed@logmhw+embed@moment | lstm | 4 | 12.0 | 686.6 | 2175.8 | 14.6 | 0.702 | 0.462 | 0.762 | 0.019 | 0.1599 | 0.0 |
| 2 | smoothed@ossa+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@ossa+embed@moment | xgboost | 4 | 0.0 | 0.4 | 2862.0 | 26.6 | 0.653 | 0.000 | 1.000 | 0.000 | 0.0094 | — |
| 2 | smoothed@ossa+embed@moment | catboost | 4 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.650 | 0.000 | 1.000 | — | 0.0098 | — |
| 2 | smoothed@ossa+embed@moment | rnn | 2 | 13.2 | 786.2 | 2076.2 | 13.4 | 0.664 | 0.482 | 0.726 | 0.016 | 0.1750 | 0.0 |
| 2 | smoothed@ossa+embed@moment | lstm | 2 | 11.4 | 619.4 | 2243.0 | 15.2 | 0.671 | 0.419 | 0.786 | 0.018 | 0.1413 | 0.0 |
| 2 | smoothed@rspf+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 2 | smoothed@rspf+embed@moment | xgboost | 3 | 0.0 | 0.6 | 2861.8 | 26.6 | 0.650 | 0.000 | 1.000 | 0.000 | 0.0096 | — |
| 2 | smoothed@rspf+embed@moment | catboost | 3 | 0.0 | 2.2 | 2860.2 | 26.6 | 0.638 | 0.000 | 0.999 | 0.000 | 0.0106 | — |
| 2 | smoothed@rspf+embed@moment | rnn | 2 | 14.4 | 838.6 | 2023.8 | 12.2 | 0.687 | 0.504 | 0.708 | 0.017 | 0.1832 | 0.1 |
| 2 | smoothed@rspf+embed@moment | lstm | 2 | 11.2 | 581.4 | 2281.0 | 15.4 | 0.695 | 0.426 | 0.796 | 0.019 | 0.1340 | 0.0 |
| 3 | raw+cpd+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 3 | raw+cpd+embed@mantis | xgboost | 6 | 0.0 | 0.4 | 2862.0 | 26.6 | 0.625 | 0.000 | 1.000 | 0.000 | 0.0093 | — |
| 3 | raw+cpd+embed@mantis | catboost | 3 | 0.2 | 2.4 | 2860.0 | 26.4 | 0.607 | 0.006 | 0.999 | 0.050 | 0.0103 | 1.0 |
| 3 | raw+cpd+embed@mantis | rnn | 2 | 13.6 | 749.0 | 2113.4 | 13.0 | 0.688 | 0.507 | 0.737 | 0.018 | 0.1791 | 0.0 |
| 3 | raw+cpd+embed@mantis | lstm | 3 | 10.4 | 632.6 | 2229.8 | 16.2 | 0.674 | 0.404 | 0.781 | 0.020 | 0.1531 | 0.0 |
| 3 | raw+cpd+embed@moment | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 3 | raw+cpd+embed@moment | xgboost | 4 | 0.0 | 0.6 | 2861.8 | 26.6 | 0.655 | 0.000 | 1.000 | 0.000 | 0.0094 | — |
| 3 | raw+cpd+embed@moment | catboost | 5 | 0.0 | 1.2 | 2861.2 | 26.6 | 0.644 | 0.000 | 1.000 | 0.000 | 0.0103 | — |
| 3 | raw+cpd+embed@moment | rnn | 2 | 13.4 | 711.2 | 2151.2 | 13.2 | 0.674 | 0.464 | 0.749 | 0.017 | 0.1665 | 0.0 |
| 3 | raw+cpd+embed@moment | lstm | 2 | 9.6 | 476.0 | 2386.4 | 17.0 | 0.681 | 0.350 | 0.835 | 0.023 | 0.1175 | 0.1 |
| 3 | raw+cpd+forecast@chronos | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 3 | raw+cpd+forecast@chronos | xgboost | 7 | 0.0 | 2.4 | 2860.0 | 26.6 | 0.544 | 0.000 | 0.999 | 0.000 | 0.0102 | — |
| 3 | raw+cpd+forecast@chronos | catboost | 5 | 0.0 | 6.4 | 2856.0 | 26.6 | 0.559 | 0.000 | 0.998 | 0.000 | 0.0131 | — |
| 3 | raw+cpd+forecast@chronos | rnn | 2 | 10.0 | 712.8 | 2149.6 | 16.6 | 0.646 | 0.405 | 0.754 | 0.016 | 0.1753 | 0.1 |
| 3 | raw+cpd+forecast@chronos | lstm | 2 | 12.2 | 680.8 | 2181.6 | 14.4 | 0.670 | 0.450 | 0.763 | 0.018 | 0.1620 | 0.0 |
| 3 | raw+cpd+forecast@timesfm | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 3 | raw+cpd+forecast@timesfm | xgboost | 7 | 0.0 | 1.8 | 2860.6 | 26.6 | 0.545 | 0.000 | 0.999 | 0.000 | 0.0100 | — |
| 3 | raw+cpd+forecast@timesfm | catboost | 6 | 0.0 | 3.2 | 2859.2 | 26.6 | 0.567 | 0.000 | 0.999 | 0.000 | 0.0125 | — |
| 3 | raw+cpd+forecast@timesfm | rnn | 2 | 12.2 | 879.0 | 1983.4 | 14.4 | 0.655 | 0.477 | 0.694 | 0.017 | 0.2129 | 0.1 |
| 3 | raw+cpd+forecast@timesfm | lstm | 2 | 10.0 | 575.0 | 2287.4 | 16.6 | 0.666 | 0.371 | 0.801 | 0.019 | 0.1406 | 0.0 |
| 3 | raw+cpd+forecast@timestral | always_no | 7 | 0.0 | 0.0 | 2862.4 | 26.6 | 0.500 | 0.000 | 1.000 | — | 0.0092 | — |
| 3 | raw+cpd+forecast@timestral | xgboost | 7 | 0.0 | 1.8 | 2860.6 | 26.6 | 0.527 | 0.000 | 0.999 | 0.000 | 0.0103 | — |
| 3 | raw+cpd+forecast@timestral | catboost | 3 | 0.0 | 5.0 | 2857.4 | 26.6 | 0.562 | 0.000 | 0.998 | 0.000 | 0.0132 | — |
| 3 | raw+cpd+forecast@timestral | rnn | 2 | 11.8 | 718.4 | 2144.0 | 14.8 | 0.652 | 0.461 | 0.752 | 0.019 | 0.1735 | 0.0 |
| 3 | raw+cpd+forecast@timestral | lstm | 1 | 13.0 | 787.0 | 2075.4 | 13.6 | 0.648 | 0.469 | 0.722 | 0.016 | 0.1846 | 0.0 |

### Onset — per seed

| path | input | architecture | days | seed | TP | FP | TN | FN | AUROC | SENS | SPEC | PPV | BRIER | DELAY / LEAD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | raw | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 1 | raw | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 1 | raw | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 1 | raw | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 1 | raw | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 1 | raw | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 1 | raw | xgboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.554 | 0.000 | 1.000 | — | 0.0032 | — |
| 1 | raw | xgboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.609 | 0.000 | 1.000 | — | 0.0030 | — |
| 1 | raw | xgboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.651 | 0.000 | 1.000 | — | 0.0045 | — |
| 1 | raw | xgboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.483 | 0.000 | 1.000 | — | 0.0035 | — |
| 1 | raw | xgboost | 2 | 4 | 0 | 0 | 2596 | 10 | 0.711 | 0.000 | 1.000 | — | 0.0039 | — |
| 1 | raw | xgboost | 2 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.601 | 0.000 | 1.000 | — | 0.0036 | — |
| 1 | raw | catboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.581 | 0.000 | 1.000 | — | 0.0032 | — |
| 1 | raw | catboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.554 | 0.000 | 1.000 | — | 0.0032 | — |
| 1 | raw | catboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.665 | 0.000 | 1.000 | — | 0.0045 | — |
| 1 | raw | catboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.604 | 0.000 | 1.000 | — | 0.0036 | — |
| 1 | raw | catboost | 2 | 4 | 0 | 0 | 2596 | 10 | 0.734 | 0.000 | 1.000 | — | 0.0040 | — |
| 1 | raw | catboost | 2 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.628 | 0.000 | 1.000 | — | 0.0037 | — |
| 1 | raw | rnn | 2 | 0 | 5 | 1412 | 1287 | 3 | 0.615 | 0.625 | 0.477 | 0.004 | 0.3665 | 1.0 |
| 1 | raw | rnn | 2 | 1 | 2 | 609 | 2404 | 7 | 0.645 | 0.222 | 0.798 | 0.003 | 0.1399 | 1.0 |
| 1 | raw | rnn | 2 | 2 | 6 | 666 | 2236 | 7 | 0.668 | 0.462 | 0.771 | 0.009 | 0.1559 | 1.0 |
| 1 | raw | rnn | 2 | 3 | 2 | 428 | 2277 | 7 | 0.530 | 0.222 | 0.842 | 0.005 | 0.1095 | 1.0 |
| 1 | raw | rnn | 2 | 4 | 7 | 1221 | 1375 | 3 | 0.733 | 0.700 | 0.530 | 0.006 | 0.3067 | 1.0 |
| 1 | raw | rnn | 2 | **mean** | 4.4 | 867.2 | 1915.8 | 5.4 | 0.638 | 0.446 | 0.683 | 0.005 | 0.2157 | 1.0 |
| 1 | raw | lstm | 2 | 0 | 5 | 1090 | 1609 | 3 | 0.621 | 0.625 | 0.596 | 0.005 | 0.2875 | 1.0 |
| 1 | raw | lstm | 2 | 1 | 3 | 501 | 2512 | 6 | 0.674 | 0.333 | 0.834 | 0.006 | 0.1100 | 1.0 |
| 1 | raw | lstm | 2 | 2 | 6 | 631 | 2271 | 7 | 0.638 | 0.462 | 0.783 | 0.009 | 0.1483 | 1.0 |
| 1 | raw | lstm | 2 | 3 | 3 | 663 | 2042 | 6 | 0.541 | 0.333 | 0.755 | 0.005 | 0.1661 | 1.0 |
| 1 | raw | lstm | 2 | 4 | 7 | 521 | 2075 | 3 | 0.774 | 0.700 | 0.799 | 0.013 | 0.1306 | 1.0 |
| 1 | raw | lstm | 2 | **mean** | 4.8 | 681.2 | 2101.8 | 5.0 | 0.650 | 0.491 | 0.753 | 0.008 | 0.1685 | 1.0 |
| 3 | raw+cpd | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 3 | raw+cpd | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 3 | raw+cpd | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 3 | raw+cpd | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 3 | raw+cpd | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 3 | raw+cpd | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd | xgboost | 1 | 0 | 0 | 0 | 2699 | 8 | 0.542 | 0.000 | 1.000 | — | 0.0031 | — |
| 3 | raw+cpd | xgboost | 1 | 1 | 0 | 0 | 3013 | 9 | 0.617 | 0.000 | 1.000 | — | 0.0030 | — |
| 3 | raw+cpd | xgboost | 1 | 2 | 0 | 0 | 2902 | 13 | 0.732 | 0.000 | 1.000 | — | 0.0045 | — |
| 3 | raw+cpd | xgboost | 1 | 3 | 0 | 0 | 2705 | 9 | 0.533 | 0.000 | 1.000 | — | 0.0034 | — |
| 3 | raw+cpd | xgboost | 1 | 4 | 0 | 2 | 2594 | 10 | 0.573 | 0.000 | 0.999 | 0.000 | 0.0042 | — |
| 3 | raw+cpd | xgboost | 1 | **mean** | 0.0 | 0.4 | 2782.6 | 9.8 | 0.599 | 0.000 | 1.000 | 0.000 | 0.0037 | — |
| 3 | raw+cpd | catboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.518 | 0.000 | 1.000 | — | 0.0030 | — |
| 3 | raw+cpd | catboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.685 | 0.000 | 1.000 | — | 0.0030 | — |
| 3 | raw+cpd | catboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.546 | 0.000 | 1.000 | — | 0.0045 | — |
| 3 | raw+cpd | catboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.526 | 0.000 | 1.000 | — | 0.0034 | — |
| 3 | raw+cpd | catboost | 2 | 4 | 0 | 0 | 2596 | 10 | 0.709 | 0.000 | 1.000 | — | 0.0040 | — |
| 3 | raw+cpd | catboost | 2 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.597 | 0.000 | 1.000 | — | 0.0036 | — |
| 3 | raw+cpd | rnn | 1 | 0 | 5 | 1286 | 1413 | 3 | 0.668 | 0.625 | 0.524 | 0.004 | 0.3295 | 1.0 |
| 3 | raw+cpd | rnn | 1 | 1 | 1 | 431 | 2582 | 8 | 0.595 | 0.111 | 0.857 | 0.002 | 0.1027 | 1.0 |
| 3 | raw+cpd | rnn | 1 | 2 | 4 | 487 | 2415 | 9 | 0.667 | 0.308 | 0.832 | 0.008 | 0.1189 | 1.0 |
| 3 | raw+cpd | rnn | 1 | 3 | 0 | 413 | 2292 | 9 | 0.520 | 0.000 | 0.847 | 0.000 | 0.1027 | — |
| 3 | raw+cpd | rnn | 1 | 4 | 6 | 724 | 1872 | 4 | 0.714 | 0.600 | 0.721 | 0.008 | 0.1830 | 1.0 |
| 3 | raw+cpd | rnn | 1 | **mean** | 3.2 | 668.2 | 2114.8 | 6.6 | 0.633 | 0.329 | 0.756 | 0.005 | 0.1673 | 1.0 |
| 3 | raw+cpd | lstm | 5 | 0 | 3 | 538 | 2161 | 5 | 0.610 | 0.375 | 0.801 | 0.006 | 0.1261 | 1.0 |
| 3 | raw+cpd | lstm | 5 | 1 | 3 | 644 | 2369 | 6 | 0.644 | 0.333 | 0.786 | 0.005 | 0.1526 | 1.0 |
| 3 | raw+cpd | lstm | 5 | 2 | 4 | 283 | 2619 | 9 | 0.678 | 0.308 | 0.902 | 0.014 | 0.0636 | 1.0 |
| 3 | raw+cpd | lstm | 5 | 3 | 8 | 1333 | 1372 | 1 | 0.648 | 0.889 | 0.507 | 0.006 | 0.3660 | 1.0 |
| 3 | raw+cpd | lstm | 5 | 4 | 7 | 1111 | 1485 | 3 | 0.659 | 0.700 | 0.572 | 0.006 | 0.2980 | 1.0 |
| 3 | raw+cpd | lstm | 5 | **mean** | 5.0 | 781.8 | 2001.2 | 4.8 | 0.648 | 0.521 | 0.714 | 0.007 | 0.2013 | 1.0 |
| 3 | raw+cpd | mantis_clf | 7 | 0 | 0 | 0 | 2699 | 8 | 0.553 | 0.000 | 1.000 | — | 0.0030 | — |
| 3 | raw+cpd | mantis_clf | 7 | 1 | 0 | 0 | 3013 | 9 | 0.591 | 0.000 | 1.000 | — | 0.0030 | — |
| 3 | raw+cpd | mantis_clf | 7 | 2 | 0 | 0 | 2902 | 13 | 0.520 | 0.000 | 1.000 | — | 0.0045 | — |
| 3 | raw+cpd | mantis_clf | 7 | 3 | 0 | 0 | 2705 | 9 | 0.605 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd | mantis_clf | 7 | 4 | 0 | 0 | 2596 | 10 | 0.482 | 0.000 | 1.000 | — | 0.0038 | — |
| 3 | raw+cpd | mantis_clf | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.550 | 0.000 | 1.000 | — | 0.0035 | — |
| 4 | smoothed+cpd | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 4 | smoothed+cpd | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 4 | smoothed+cpd | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 4 | smoothed+cpd | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 4 | smoothed+cpd | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 4 | smoothed+cpd | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 4 | smoothed+cpd | xgboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.584 | 0.000 | 1.000 | — | 0.0029 | — |
| 4 | smoothed+cpd | xgboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.678 | 0.000 | 1.000 | — | 0.0030 | — |
| 4 | smoothed+cpd | xgboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.658 | 0.000 | 1.000 | — | 0.0045 | — |
| 4 | smoothed+cpd | xgboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.533 | 0.000 | 1.000 | — | 0.0033 | — |
| 4 | smoothed+cpd | xgboost | 2 | 4 | 0 | 0 | 2596 | 10 | 0.647 | 0.000 | 1.000 | — | 0.0039 | — |
| 4 | smoothed+cpd | xgboost | 2 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.620 | 0.000 | 1.000 | — | 0.0035 | — |
| 4 | smoothed+cpd | catboost | 4 | 0 | 0 | 0 | 2699 | 8 | 0.545 | 0.000 | 1.000 | — | 0.0031 | — |
| 4 | smoothed+cpd | catboost | 4 | 1 | 0 | 0 | 3013 | 9 | 0.620 | 0.000 | 1.000 | — | 0.0030 | — |
| 4 | smoothed+cpd | catboost | 4 | 2 | 0 | 0 | 2902 | 13 | 0.663 | 0.000 | 1.000 | — | 0.0044 | — |
| 4 | smoothed+cpd | catboost | 4 | 3 | 0 | 0 | 2705 | 9 | 0.700 | 0.000 | 1.000 | — | 0.0033 | — |
| 4 | smoothed+cpd | catboost | 4 | 4 | 0 | 0 | 2596 | 10 | 0.682 | 0.000 | 1.000 | — | 0.0039 | — |
| 4 | smoothed+cpd | catboost | 4 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.642 | 0.000 | 1.000 | — | 0.0035 | — |
| 4 | smoothed+cpd | rnn | 1 | 0 | 4 | 930 | 1769 | 4 | 0.529 | 0.500 | 0.655 | 0.004 | 0.2305 | 1.0 |
| 4 | smoothed+cpd | rnn | 1 | 1 | 3 | 530 | 2483 | 6 | 0.537 | 0.333 | 0.824 | 0.006 | 0.1144 | 1.0 |
| 4 | smoothed+cpd | rnn | 1 | 2 | 3 | 346 | 2556 | 10 | 0.666 | 0.231 | 0.881 | 0.009 | 0.0833 | 1.0 |
| 4 | smoothed+cpd | rnn | 1 | 3 | 1 | 344 | 2361 | 8 | 0.617 | 0.111 | 0.873 | 0.003 | 0.0863 | 1.0 |
| 4 | smoothed+cpd | rnn | 1 | 4 | 6 | 693 | 1903 | 4 | 0.757 | 0.600 | 0.733 | 0.009 | 0.1705 | 1.0 |
| 4 | smoothed+cpd | rnn | 1 | **mean** | 3.4 | 568.6 | 2214.4 | 6.4 | 0.621 | 0.355 | 0.793 | 0.006 | 0.1370 | 1.0 |
| 4 | smoothed+cpd | lstm | 5 | 0 | 5 | 1396 | 1303 | 3 | 0.594 | 0.625 | 0.483 | 0.004 | 0.3386 | 1.0 |
| 4 | smoothed+cpd | lstm | 5 | 1 | 4 | 859 | 2154 | 5 | 0.605 | 0.444 | 0.715 | 0.005 | 0.1938 | 1.0 |
| 4 | smoothed+cpd | lstm | 5 | 2 | 6 | 398 | 2504 | 7 | 0.655 | 0.462 | 0.863 | 0.015 | 0.0926 | 1.0 |
| 4 | smoothed+cpd | lstm | 5 | 3 | 3 | 574 | 2131 | 6 | 0.679 | 0.333 | 0.788 | 0.005 | 0.1608 | 1.0 |
| 4 | smoothed+cpd | lstm | 5 | 4 | 2 | 311 | 2285 | 8 | 0.713 | 0.200 | 0.880 | 0.006 | 0.0746 | 1.0 |
| 4 | smoothed+cpd | lstm | 5 | **mean** | 4.0 | 707.6 | 2075.4 | 5.8 | 0.649 | 0.413 | 0.746 | 0.007 | 0.1721 | 1.0 |
| 5 | residual+cpd | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 5 | residual+cpd | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 5 | residual+cpd | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 5 | residual+cpd | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 5 | residual+cpd | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 5 | residual+cpd | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 5 | residual+cpd | xgboost | 5 | 0 | 0 | 0 | 2699 | 8 | 0.620 | 0.000 | 1.000 | — | 0.0030 | — |
| 5 | residual+cpd | xgboost | 5 | 1 | 0 | 0 | 3013 | 9 | 0.662 | 0.000 | 1.000 | — | 0.0030 | — |
| 5 | residual+cpd | xgboost | 5 | 2 | 0 | 0 | 2902 | 13 | 0.564 | 0.000 | 1.000 | — | 0.0045 | — |
| 5 | residual+cpd | xgboost | 5 | 3 | 0 | 0 | 2705 | 9 | 0.606 | 0.000 | 1.000 | — | 0.0033 | — |
| 5 | residual+cpd | xgboost | 5 | 4 | 0 | 0 | 2596 | 10 | 0.660 | 0.000 | 1.000 | — | 0.0039 | — |
| 5 | residual+cpd | xgboost | 5 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.622 | 0.000 | 1.000 | — | 0.0035 | — |
| 5 | residual+cpd | catboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.669 | 0.000 | 1.000 | — | 0.0030 | — |
| 5 | residual+cpd | catboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.557 | 0.000 | 1.000 | — | 0.0030 | — |
| 5 | residual+cpd | catboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.620 | 0.000 | 1.000 | — | 0.0045 | — |
| 5 | residual+cpd | catboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.644 | 0.000 | 1.000 | — | 0.0035 | — |
| 5 | residual+cpd | catboost | 2 | 4 | 0 | 1 | 2595 | 10 | 0.664 | 0.000 | 1.000 | 0.000 | 0.0041 | — |
| 5 | residual+cpd | catboost | 2 | **mean** | 0.0 | 0.2 | 2782.8 | 9.8 | 0.631 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 5 | residual+cpd | rnn | 1 | 0 | 6 | 845 | 1854 | 2 | 0.683 | 0.750 | 0.687 | 0.007 | 0.2068 | 1.0 |
| 5 | residual+cpd | rnn | 1 | 1 | 1 | 539 | 2474 | 8 | 0.507 | 0.111 | 0.821 | 0.002 | 0.1242 | 1.0 |
| 5 | residual+cpd | rnn | 1 | 2 | 4 | 353 | 2549 | 9 | 0.657 | 0.308 | 0.878 | 0.011 | 0.0917 | 1.0 |
| 5 | residual+cpd | rnn | 1 | 3 | 3 | 982 | 1723 | 6 | 0.591 | 0.333 | 0.637 | 0.003 | 0.2541 | 1.0 |
| 5 | residual+cpd | rnn | 1 | 4 | 7 | 554 | 2042 | 3 | 0.790 | 0.700 | 0.787 | 0.012 | 0.1403 | 1.0 |
| 5 | residual+cpd | rnn | 1 | **mean** | 4.2 | 654.6 | 2128.4 | 5.6 | 0.646 | 0.440 | 0.762 | 0.007 | 0.1634 | 1.0 |
| 5 | residual+cpd | lstm | 5 | 0 | 2 | 390 | 2309 | 6 | 0.601 | 0.250 | 0.856 | 0.005 | 0.1005 | 1.0 |
| 5 | residual+cpd | lstm | 5 | 1 | 3 | 491 | 2522 | 6 | 0.580 | 0.333 | 0.837 | 0.006 | 0.1078 | 1.0 |
| 5 | residual+cpd | lstm | 5 | 2 | 1 | 70 | 2832 | 12 | 0.676 | 0.077 | 0.976 | 0.014 | 0.0173 | 1.0 |
| 5 | residual+cpd | lstm | 5 | 3 | 2 | 313 | 2392 | 7 | 0.700 | 0.222 | 0.884 | 0.006 | 0.0781 | 1.0 |
| 5 | residual+cpd | lstm | 5 | 4 | 3 | 416 | 2180 | 7 | 0.683 | 0.300 | 0.840 | 0.007 | 0.1053 | 1.0 |
| 5 | residual+cpd | lstm | 5 | **mean** | 2.2 | 336.0 | 2447.0 | 7.6 | 0.648 | 0.236 | 0.878 | 0.008 | 0.0818 | 1.0 |
| 6 | surprise+cpd@timestral | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 6 | surprise+cpd@timestral | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 6 | surprise+cpd@timestral | xgboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.404 | 0.000 | 1.000 | — | 0.0031 | — |
| 6 | surprise+cpd@timestral | xgboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.501 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@timestral | xgboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.656 | 0.000 | 1.000 | — | 0.0045 | — |
| 6 | surprise+cpd@timestral | xgboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.575 | 0.000 | 1.000 | — | 0.0034 | — |
| 6 | surprise+cpd@timestral | xgboost | 2 | 4 | 0 | 0 | 2596 | 10 | 0.548 | 0.000 | 1.000 | — | 0.0039 | — |
| 6 | surprise+cpd@timestral | xgboost | 2 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.537 | 0.000 | 1.000 | — | 0.0036 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 0 | 0 | 0 | 2699 | 8 | 0.439 | 0.000 | 1.000 | — | 0.0031 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 1 | 0 | 0 | 3013 | 9 | 0.550 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 2 | 0 | 0 | 2902 | 13 | 0.525 | 0.000 | 1.000 | — | 0.0045 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 3 | 0 | 0 | 2705 | 9 | 0.687 | 0.000 | 1.000 | — | 0.0035 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | 4 | 0 | 0 | 2596 | 10 | 0.615 | 0.000 | 1.000 | — | 0.0039 | — |
| 6 | surprise+cpd@timestral | catboost | 4 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.563 | 0.000 | 1.000 | — | 0.0036 | — |
| 6 | surprise+cpd@timestral | rnn | 1 | 0 | 3 | 808 | 1891 | 5 | 0.561 | 0.375 | 0.701 | 0.004 | 0.2088 | 1.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 1 | 2 | 240 | 2773 | 7 | 0.549 | 0.222 | 0.920 | 0.008 | 0.0600 | 1.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 2 | 2 | 356 | 2546 | 11 | 0.581 | 0.154 | 0.877 | 0.006 | 0.0932 | 1.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 3 | 1 | 539 | 2166 | 8 | 0.473 | 0.111 | 0.801 | 0.002 | 0.1363 | 1.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | 4 | 3 | 323 | 2273 | 7 | 0.615 | 0.300 | 0.876 | 0.009 | 0.0913 | 1.0 |
| 6 | surprise+cpd@timestral | rnn | 1 | **mean** | 2.2 | 453.2 | 2329.8 | 7.6 | 0.556 | 0.232 | 0.835 | 0.006 | 0.1179 | 1.0 |
| 6 | surprise+cpd@timestral | lstm | 4 | 0 | 3 | 420 | 2279 | 5 | 0.661 | 0.375 | 0.844 | 0.007 | 0.1186 | 1.0 |
| 6 | surprise+cpd@timestral | lstm | 4 | 1 | 0 | 312 | 2701 | 9 | 0.479 | 0.000 | 0.896 | 0.000 | 0.0724 | — |
| 6 | surprise+cpd@timestral | lstm | 4 | 2 | 4 | 512 | 2390 | 9 | 0.680 | 0.308 | 0.824 | 0.008 | 0.1196 | 1.0 |
| 6 | surprise+cpd@timestral | lstm | 4 | 3 | 1 | 209 | 2496 | 8 | 0.654 | 0.111 | 0.923 | 0.005 | 0.0597 | 1.0 |
| 6 | surprise+cpd@timestral | lstm | 4 | 4 | 1 | 123 | 2473 | 9 | 0.715 | 0.100 | 0.953 | 0.008 | 0.0373 | 1.0 |
| 6 | surprise+cpd@timestral | lstm | 4 | **mean** | 1.8 | 315.2 | 2467.8 | 8.0 | 0.638 | 0.179 | 0.888 | 0.006 | 0.0815 | 1.0 |
| 6 | surprise+cpd@timesfm | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 6 | surprise+cpd@timesfm | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 6 | surprise+cpd@timesfm | xgboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.481 | 0.000 | 1.000 | — | 0.0031 | — |
| 6 | surprise+cpd@timesfm | xgboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.486 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@timesfm | xgboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.661 | 0.000 | 1.000 | — | 0.0044 | — |
| 6 | surprise+cpd@timesfm | xgboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.542 | 0.000 | 1.000 | — | 0.0033 | — |
| 6 | surprise+cpd@timesfm | xgboost | 2 | 4 | 0 | 0 | 2596 | 10 | 0.572 | 0.000 | 1.000 | — | 0.0039 | — |
| 6 | surprise+cpd@timesfm | xgboost | 2 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.549 | 0.000 | 1.000 | — | 0.0036 | — |
| 6 | surprise+cpd@timesfm | catboost | 1 | 0 | 0 | 1 | 2698 | 8 | 0.353 | 0.000 | 1.000 | 0.000 | 0.0037 | — |
| 6 | surprise+cpd@timesfm | catboost | 1 | 1 | 0 | 0 | 3013 | 9 | 0.606 | 0.000 | 1.000 | — | 0.0032 | — |
| 6 | surprise+cpd@timesfm | catboost | 1 | 2 | 0 | 0 | 2902 | 13 | 0.623 | 0.000 | 1.000 | — | 0.0046 | — |
| 6 | surprise+cpd@timesfm | catboost | 1 | 3 | 0 | 0 | 2705 | 9 | 0.599 | 0.000 | 1.000 | — | 0.0040 | — |
| 6 | surprise+cpd@timesfm | catboost | 1 | 4 | 0 | 1 | 2595 | 10 | 0.634 | 0.000 | 1.000 | 0.000 | 0.0045 | — |
| 6 | surprise+cpd@timesfm | catboost | 1 | **mean** | 0.0 | 0.4 | 2782.6 | 9.8 | 0.563 | 0.000 | 1.000 | 0.000 | 0.0040 | — |
| 6 | surprise+cpd@timesfm | rnn | 1 | 0 | 3 | 879 | 1820 | 5 | 0.525 | 0.375 | 0.674 | 0.003 | 0.2195 | 1.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 1 | 3 | 602 | 2411 | 6 | 0.498 | 0.333 | 0.800 | 0.005 | 0.1426 | 1.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 2 | 2 | 404 | 2498 | 11 | 0.632 | 0.154 | 0.861 | 0.005 | 0.0993 | 1.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 3 | 1 | 529 | 2176 | 8 | 0.459 | 0.111 | 0.804 | 0.002 | 0.1340 | 1.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | 4 | 3 | 483 | 2113 | 7 | 0.629 | 0.300 | 0.814 | 0.006 | 0.1293 | 1.0 |
| 6 | surprise+cpd@timesfm | rnn | 1 | **mean** | 2.4 | 579.4 | 2203.6 | 7.4 | 0.549 | 0.255 | 0.791 | 0.004 | 0.1449 | 1.0 |
| 6 | surprise+cpd@timesfm | lstm | 5 | 0 | 2 | 242 | 2457 | 6 | 0.646 | 0.250 | 0.910 | 0.008 | 0.0691 | 1.0 |
| 6 | surprise+cpd@timesfm | lstm | 5 | 1 | 1 | 356 | 2657 | 8 | 0.649 | 0.111 | 0.882 | 0.003 | 0.0806 | 1.0 |
| 6 | surprise+cpd@timesfm | lstm | 5 | 2 | 4 | 587 | 2315 | 9 | 0.684 | 0.308 | 0.798 | 0.007 | 0.1498 | 1.0 |
| 6 | surprise+cpd@timesfm | lstm | 5 | 3 | 1 | 59 | 2646 | 8 | 0.705 | 0.111 | 0.978 | 0.017 | 0.0180 | 1.0 |
| 6 | surprise+cpd@timesfm | lstm | 5 | 4 | 1 | 175 | 2421 | 9 | 0.693 | 0.100 | 0.933 | 0.006 | 0.0535 | 1.0 |
| 6 | surprise+cpd@timesfm | lstm | 5 | **mean** | 1.8 | 283.8 | 2499.2 | 8.0 | 0.675 | 0.176 | 0.900 | 0.008 | 0.0742 | 1.0 |
| 6 | surprise+cpd@chronos | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 6 | surprise+cpd@chronos | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.475 | 0.000 | 1.000 | — | 0.0031 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.616 | 0.000 | 1.000 | — | 0.0030 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.668 | 0.000 | 1.000 | — | 0.0045 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.602 | 0.000 | 1.000 | — | 0.0034 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | 4 | 0 | 0 | 2596 | 10 | 0.493 | 0.000 | 1.000 | — | 0.0040 | — |
| 6 | surprise+cpd@chronos | xgboost | 2 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.571 | 0.000 | 1.000 | — | 0.0036 | — |
| 6 | surprise+cpd@chronos | catboost | 2 | 0 | 0 | 0 | 2699 | 8 | 0.474 | 0.000 | 1.000 | — | 0.0031 | — |
| 6 | surprise+cpd@chronos | catboost | 2 | 1 | 0 | 0 | 3013 | 9 | 0.648 | 0.000 | 1.000 | — | 0.0031 | — |
| 6 | surprise+cpd@chronos | catboost | 2 | 2 | 0 | 0 | 2902 | 13 | 0.665 | 0.000 | 1.000 | — | 0.0045 | — |
| 6 | surprise+cpd@chronos | catboost | 2 | 3 | 0 | 0 | 2705 | 9 | 0.710 | 0.000 | 1.000 | — | 0.0034 | — |
| 6 | surprise+cpd@chronos | catboost | 2 | 4 | 0 | 0 | 2596 | 10 | 0.563 | 0.000 | 1.000 | — | 0.0041 | — |
| 6 | surprise+cpd@chronos | catboost | 2 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.612 | 0.000 | 1.000 | — | 0.0036 | — |
| 6 | surprise+cpd@chronos | rnn | 1 | 0 | 4 | 1220 | 1479 | 4 | 0.538 | 0.500 | 0.548 | 0.003 | 0.3164 | 1.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | 1 | 2 | 301 | 2712 | 7 | 0.537 | 0.222 | 0.900 | 0.007 | 0.0738 | 1.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | 2 | 5 | 551 | 2351 | 8 | 0.640 | 0.385 | 0.810 | 0.009 | 0.1330 | 1.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | 3 | 1 | 492 | 2213 | 8 | 0.477 | 0.111 | 0.818 | 0.002 | 0.1267 | 1.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | 4 | 5 | 595 | 2001 | 5 | 0.647 | 0.500 | 0.771 | 0.008 | 0.1632 | 1.0 |
| 6 | surprise+cpd@chronos | rnn | 1 | **mean** | 3.4 | 631.8 | 2151.2 | 6.4 | 0.568 | 0.344 | 0.769 | 0.006 | 0.1626 | 1.0 |
| 6 | surprise+cpd@chronos | lstm | 5 | 0 | 2 | 406 | 2293 | 6 | 0.601 | 0.250 | 0.850 | 0.005 | 0.1100 | 1.0 |
| 6 | surprise+cpd@chronos | lstm | 5 | 1 | 2 | 763 | 2250 | 7 | 0.607 | 0.222 | 0.747 | 0.003 | 0.1697 | 1.0 |
| 6 | surprise+cpd@chronos | lstm | 5 | 2 | 5 | 619 | 2283 | 8 | 0.687 | 0.385 | 0.787 | 0.008 | 0.1640 | 1.0 |
| 6 | surprise+cpd@chronos | lstm | 5 | 3 | 2 | 273 | 2432 | 7 | 0.657 | 0.222 | 0.899 | 0.007 | 0.0740 | 1.0 |
| 6 | surprise+cpd@chronos | lstm | 5 | 4 | 3 | 430 | 2166 | 7 | 0.685 | 0.300 | 0.834 | 0.007 | 0.1243 | 1.0 |
| 6 | surprise+cpd@chronos | lstm | 5 | **mean** | 2.8 | 498.2 | 2284.8 | 7.0 | 0.647 | 0.276 | 0.823 | 0.006 | 0.1284 | 1.0 |
| 7 | embed@moment | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@moment | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@moment | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 7 | embed@moment | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 7 | embed@moment | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 7 | embed@moment | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 7 | embed@moment | xgboost | 4 | 0 | 0 | 0 | 2699 | 8 | 0.680 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@moment | xgboost | 4 | 1 | 0 | 0 | 3013 | 9 | 0.604 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@moment | xgboost | 4 | 2 | 0 | 0 | 2902 | 13 | 0.617 | 0.000 | 1.000 | — | 0.0045 | — |
| 7 | embed@moment | xgboost | 4 | 3 | 0 | 0 | 2705 | 9 | 0.600 | 0.000 | 1.000 | — | 0.0033 | — |
| 7 | embed@moment | xgboost | 4 | 4 | 0 | 0 | 2596 | 10 | 0.715 | 0.000 | 1.000 | — | 0.0038 | — |
| 7 | embed@moment | xgboost | 4 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.643 | 0.000 | 1.000 | — | 0.0035 | — |
| 7 | embed@moment | catboost | 5 | 0 | 0 | 0 | 2699 | 8 | 0.650 | 0.000 | 1.000 | — | 0.0029 | — |
| 7 | embed@moment | catboost | 5 | 1 | 0 | 0 | 3013 | 9 | 0.545 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@moment | catboost | 5 | 2 | 0 | 0 | 2902 | 13 | 0.553 | 0.000 | 1.000 | — | 0.0045 | — |
| 7 | embed@moment | catboost | 5 | 3 | 0 | 0 | 2705 | 9 | 0.626 | 0.000 | 1.000 | — | 0.0033 | — |
| 7 | embed@moment | catboost | 5 | 4 | 0 | 0 | 2596 | 10 | 0.629 | 0.000 | 1.000 | — | 0.0039 | — |
| 7 | embed@moment | catboost | 5 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.601 | 0.000 | 1.000 | — | 0.0035 | — |
| 7 | embed@moment | rnn | 1 | 0 | 3 | 348 | 2351 | 5 | 0.629 | 0.375 | 0.871 | 0.009 | 0.0932 | 1.0 |
| 7 | embed@moment | rnn | 1 | 1 | 8 | 1547 | 1466 | 1 | 0.767 | 0.889 | 0.487 | 0.005 | 0.3828 | 1.0 |
| 7 | embed@moment | rnn | 1 | 2 | 0 | 66 | 2836 | 13 | 0.642 | 0.000 | 0.977 | 0.000 | 0.0226 | — |
| 7 | embed@moment | rnn | 1 | 3 | 0 | 278 | 2427 | 9 | 0.516 | 0.000 | 0.897 | 0.000 | 0.0762 | — |
| 7 | embed@moment | rnn | 1 | 4 | 4 | 458 | 2138 | 6 | 0.645 | 0.400 | 0.824 | 0.009 | 0.1299 | 1.0 |
| 7 | embed@moment | rnn | 1 | **mean** | 3.0 | 539.4 | 2243.6 | 6.8 | 0.640 | 0.333 | 0.811 | 0.004 | 0.1409 | 1.0 |
| 7 | embed@moment | lstm | 5 | 0 | 1 | 31 | 2668 | 7 | 0.632 | 0.125 | 0.989 | 0.031 | 0.0116 | 1.0 |
| 7 | embed@moment | lstm | 5 | 1 | 1 | 348 | 2665 | 8 | 0.611 | 0.111 | 0.885 | 0.003 | 0.0827 | 1.0 |
| 7 | embed@moment | lstm | 5 | 2 | 1 | 104 | 2798 | 12 | 0.621 | 0.077 | 0.964 | 0.010 | 0.0281 | 1.0 |
| 7 | embed@moment | lstm | 5 | 3 | 2 | 340 | 2365 | 7 | 0.643 | 0.222 | 0.874 | 0.006 | 0.0933 | 1.0 |
| 7 | embed@moment | lstm | 5 | 4 | 5 | 314 | 2282 | 5 | 0.736 | 0.500 | 0.879 | 0.016 | 0.0906 | 1.0 |
| 7 | embed@moment | lstm | 5 | **mean** | 2.0 | 227.4 | 2555.6 | 7.8 | 0.648 | 0.207 | 0.918 | 0.013 | 0.0613 | 1.0 |
| 7 | embed@mantis | always_no | 7 | 0 | 0 | 0 | 2699 | 8 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@mantis | always_no | 7 | 1 | 0 | 0 | 3013 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@mantis | always_no | 7 | 2 | 0 | 0 | 2902 | 13 | 0.500 | 0.000 | 1.000 | — | 0.0045 | — |
| 7 | embed@mantis | always_no | 7 | 3 | 0 | 0 | 2705 | 9 | 0.500 | 0.000 | 1.000 | — | 0.0033 | — |
| 7 | embed@mantis | always_no | 7 | 4 | 0 | 0 | 2596 | 10 | 0.500 | 0.000 | 1.000 | — | 0.0038 | — |
| 7 | embed@mantis | always_no | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 7 | embed@mantis | xgboost | 3 | 0 | 0 | 0 | 2699 | 8 | 0.557 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@mantis | xgboost | 3 | 1 | 0 | 0 | 3013 | 9 | 0.555 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@mantis | xgboost | 3 | 2 | 0 | 0 | 2902 | 13 | 0.595 | 0.000 | 1.000 | — | 0.0045 | — |
| 7 | embed@mantis | xgboost | 3 | 3 | 0 | 0 | 2705 | 9 | 0.451 | 0.000 | 1.000 | — | 0.0034 | — |
| 7 | embed@mantis | xgboost | 3 | 4 | 0 | 0 | 2596 | 10 | 0.632 | 0.000 | 1.000 | — | 0.0038 | — |
| 7 | embed@mantis | xgboost | 3 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.558 | 0.000 | 1.000 | — | 0.0035 | — |
| 7 | embed@mantis | catboost | 3 | 0 | 0 | 0 | 2699 | 8 | 0.534 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@mantis | catboost | 3 | 1 | 0 | 0 | 3013 | 9 | 0.496 | 0.000 | 1.000 | — | 0.0030 | — |
| 7 | embed@mantis | catboost | 3 | 2 | 0 | 0 | 2902 | 13 | 0.551 | 0.000 | 1.000 | — | 0.0045 | — |
| 7 | embed@mantis | catboost | 3 | 3 | 0 | 0 | 2705 | 9 | 0.492 | 0.000 | 1.000 | — | 0.0033 | — |
| 7 | embed@mantis | catboost | 3 | 4 | 0 | 0 | 2596 | 10 | 0.566 | 0.000 | 1.000 | — | 0.0038 | — |
| 7 | embed@mantis | catboost | 3 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.528 | 0.000 | 1.000 | — | 0.0035 | — |
| 7 | embed@mantis | rnn | 3 | 0 | 2 | 705 | 1994 | 6 | 0.591 | 0.250 | 0.739 | 0.003 | 0.2001 | 1.0 |
| 7 | embed@mantis | rnn | 3 | 1 | 0 | 267 | 2746 | 9 | 0.723 | 0.000 | 0.911 | 0.000 | 0.0658 | — |
| 7 | embed@mantis | rnn | 3 | 2 | 1 | 48 | 2854 | 12 | 0.578 | 0.077 | 0.983 | 0.020 | 0.0165 | 1.0 |
| 7 | embed@mantis | rnn | 3 | 3 | 0 | 156 | 2549 | 9 | 0.433 | 0.000 | 0.942 | 0.000 | 0.0465 | — |
| 7 | embed@mantis | rnn | 3 | 4 | 1 | 57 | 2539 | 9 | 0.676 | 0.100 | 0.978 | 0.017 | 0.0201 | 1.0 |
| 7 | embed@mantis | rnn | 3 | **mean** | 0.8 | 246.6 | 2536.4 | 9.0 | 0.600 | 0.085 | 0.911 | 0.008 | 0.0698 | 1.0 |
| 7 | embed@mantis | lstm | 3 | 0 | 0 | 141 | 2558 | 8 | 0.665 | 0.000 | 0.948 | 0.000 | 0.0409 | — |
| 7 | embed@mantis | lstm | 3 | 1 | 2 | 356 | 2657 | 7 | 0.684 | 0.222 | 0.882 | 0.006 | 0.0858 | 1.0 |
| 7 | embed@mantis | lstm | 3 | 2 | 1 | 109 | 2793 | 12 | 0.586 | 0.077 | 0.962 | 0.009 | 0.0319 | 1.0 |
| 7 | embed@mantis | lstm | 3 | 3 | 0 | 101 | 2604 | 9 | 0.495 | 0.000 | 0.963 | 0.000 | 0.0301 | — |
| 7 | embed@mantis | lstm | 3 | 4 | 1 | 65 | 2531 | 9 | 0.651 | 0.100 | 0.975 | 0.015 | 0.0246 | 1.0 |
| 7 | embed@mantis | lstm | 3 | **mean** | 0.8 | 154.4 | 2628.6 | 9.0 | 0.616 | 0.080 | 0.946 | 0.006 | 0.0427 | 1.0 |
| 8 | raw | mantis_clf | 7 | 0 | 0 | 0 | 2699 | 8 | 0.521 | 0.000 | 1.000 | — | 0.0030 | — |
| 8 | raw | mantis_clf | 7 | 1 | 0 | 0 | 3013 | 9 | 0.481 | 0.000 | 1.000 | — | 0.0030 | — |
| 8 | raw | mantis_clf | 7 | 2 | 0 | 0 | 2902 | 13 | 0.430 | 0.000 | 1.000 | — | 0.0045 | — |
| 8 | raw | mantis_clf | 7 | 3 | 0 | 0 | 2705 | 9 | 0.501 | 0.000 | 1.000 | — | 0.0035 | — |
| 8 | raw | mantis_clf | 7 | 4 | 0 | 0 | 2596 | 10 | 0.513 | 0.000 | 1.000 | — | 0.0038 | — |
| 8 | raw | mantis_clf | 7 | **mean** | 0.0 | 0.0 | 2783.0 | 9.8 | 0.489 | 0.000 | 1.000 | — | 0.0035 | — |

### Onset — paths 2 and 3 extensions, mean over 5 seeds

| path | input | architecture | days | TP | FP | TN | FN | AUROC | SENS | SPEC | PPV | BRIER | DELAY / LEAD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | smoothed@anrewma | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@anrewma | xgboost | 1 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.625 | 0.000 | 1.000 | 0.000 | 0.0037 | — |
| 2 | smoothed@anrewma | catboost | 4 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.641 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@anrewma | rnn | 2 | 2.8 | 535.8 | 2247.2 | 7.0 | 0.650 | 0.300 | 0.806 | 0.007 | 0.1375 | 1.0 |
| 2 | smoothed@anrewma | lstm | 1 | 3.6 | 669.6 | 2113.4 | 6.2 | 0.648 | 0.359 | 0.759 | 0.005 | 0.1494 | 1.0 |
| 2 | smoothed@anrewma | mantis_clf | 7 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.519 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 2 | smoothed@ctimm | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ctimm | xgboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.610 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@ctimm | catboost | 2 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.623 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 2 | smoothed@ctimm | rnn | 2 | 3.8 | 604.2 | 2178.8 | 6.0 | 0.652 | 0.395 | 0.780 | 0.007 | 0.1557 | 1.0 |
| 2 | smoothed@ctimm | lstm | 2 | 3.0 | 528.6 | 2254.4 | 6.8 | 0.660 | 0.312 | 0.809 | 0.006 | 0.1273 | 1.0 |
| 2 | smoothed@ctimm | mantis_clf | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.539 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gammadglm | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gammadglm | xgboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.617 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@gammadglm | catboost | 4 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.629 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@gammadglm | rnn | 2 | 4.6 | 679.8 | 2103.2 | 5.2 | 0.658 | 0.468 | 0.752 | 0.007 | 0.1723 | 1.0 |
| 2 | smoothed@gammadglm | lstm | 2 | 2.8 | 424.0 | 2359.0 | 7.0 | 0.667 | 0.285 | 0.845 | 0.007 | 0.1036 | 1.0 |
| 2 | smoothed@gammadglm | mantis_clf | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.504 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gpssm | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gpssm | xgboost | 1 | 0.0 | 0.8 | 2782.2 | 9.8 | 0.645 | 0.000 | 1.000 | 0.000 | 0.0038 | — |
| 2 | smoothed@gpssm | catboost | 1 | 0.0 | 0.6 | 2782.4 | 9.8 | 0.632 | 0.000 | 1.000 | 0.000 | 0.0039 | — |
| 2 | smoothed@gpssm | rnn | 2 | 3.8 | 611.6 | 2171.4 | 6.0 | 0.646 | 0.404 | 0.784 | 0.007 | 0.1528 | 1.0 |
| 2 | smoothed@gpssm | lstm | 2 | 3.6 | 532.0 | 2251.0 | 6.2 | 0.651 | 0.389 | 0.806 | 0.007 | 0.1318 | 1.0 |
| 2 | smoothed@gpssm | mantis_clf | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.581 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@hrkf | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@hrkf | xgboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.624 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@hrkf | catboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.677 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@hrkf | rnn | 2 | 4.0 | 589.4 | 2193.6 | 5.8 | 0.686 | 0.423 | 0.785 | 0.006 | 0.1531 | 1.0 |
| 2 | smoothed@hrkf | lstm | 2 | 3.0 | 414.0 | 2369.0 | 6.8 | 0.674 | 0.313 | 0.848 | 0.007 | 0.1029 | 1.0 |
| 2 | smoothed@hrkf | mantis_clf | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.475 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@kim | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@kim | xgboost | 1 | 0.0 | 0.4 | 2782.6 | 9.8 | 0.677 | 0.000 | 1.000 | 0.000 | 0.0037 | — |
| 2 | smoothed@kim | catboost | 1 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.665 | 0.000 | 1.000 | 0.000 | 0.0039 | — |
| 2 | smoothed@kim | rnn | 1 | 4.2 | 751.6 | 2031.4 | 5.6 | 0.643 | 0.431 | 0.731 | 0.006 | 0.1720 | 1.0 |
| 2 | smoothed@kim | lstm | 2 | 4.2 | 635.4 | 2147.6 | 5.6 | 0.640 | 0.426 | 0.769 | 0.006 | 0.1533 | 1.0 |
| 2 | smoothed@kim | mantis_clf | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.449 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@krlst | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@krlst | xgboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.623 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@krlst | catboost | 4 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.617 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@krlst | rnn | 2 | 5.0 | 839.0 | 1944.0 | 4.8 | 0.662 | 0.508 | 0.700 | 0.006 | 0.2052 | 1.0 |
| 2 | smoothed@krlst | lstm | 2 | 3.4 | 586.0 | 2197.0 | 6.4 | 0.654 | 0.336 | 0.792 | 0.006 | 0.1405 | 1.0 |
| 2 | smoothed@krlst | mantis_clf | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.507 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@logmhw | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@logmhw | xgboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.613 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@logmhw | catboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.619 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@logmhw | rnn | 2 | 4.0 | 639.4 | 2143.6 | 5.8 | 0.656 | 0.409 | 0.769 | 0.007 | 0.1591 | 1.0 |
| 2 | smoothed@logmhw | lstm | 2 | 3.8 | 600.4 | 2182.6 | 6.0 | 0.657 | 0.377 | 0.783 | 0.007 | 0.1414 | 1.0 |
| 2 | smoothed@logmhw | mantis_clf | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.595 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ossa | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ossa | xgboost | 2 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.617 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 2 | smoothed@ossa | catboost | 2 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.611 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 2 | smoothed@ossa | rnn | 2 | 3.8 | 507.4 | 2275.6 | 6.0 | 0.657 | 0.407 | 0.813 | 0.007 | 0.1353 | 1.0 |
| 2 | smoothed@ossa | lstm | 2 | 2.4 | 382.0 | 2401.0 | 7.4 | 0.652 | 0.252 | 0.860 | 0.007 | 0.0957 | 1.0 |
| 2 | smoothed@ossa | mantis_clf | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.483 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@rspf | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@rspf | xgboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.675 | 0.000 | 1.000 | — | 0.0037 | — |
| 2 | smoothed@rspf | catboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.669 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@rspf | rnn | 1 | 4.6 | 935.2 | 1847.8 | 5.2 | 0.652 | 0.452 | 0.666 | 0.005 | 0.2078 | 1.0 |
| 2 | smoothed@rspf | lstm | 2 | 3.4 | 468.2 | 2314.8 | 6.4 | 0.657 | 0.350 | 0.834 | 0.009 | 0.1128 | 1.0 |
| 2 | smoothed@rspf | mantis_clf | 7 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.542 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 2 | smoothed@anrewma+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@anrewma+embed@mantis | xgboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.587 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@anrewma+embed@mantis | catboost | 2 | 0.0 | 0.4 | 2782.6 | 9.8 | 0.581 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 2 | smoothed@anrewma+embed@mantis | rnn | 2 | 1.4 | 290.4 | 2492.6 | 8.4 | 0.571 | 0.135 | 0.895 | 0.007 | 0.0803 | 1.0 |
| 2 | smoothed@anrewma+embed@mantis | lstm | 5 | 3.0 | 628.8 | 2154.2 | 6.8 | 0.600 | 0.305 | 0.773 | 0.005 | 0.1648 | 1.0 |
| 2 | smoothed@ctimm+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ctimm+embed@mantis | xgboost | 4 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.569 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ctimm+embed@mantis | catboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.573 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@ctimm+embed@mantis | rnn | 2 | 2.2 | 341.2 | 2441.8 | 7.6 | 0.584 | 0.237 | 0.877 | 0.008 | 0.0911 | 1.0 |
| 2 | smoothed@ctimm+embed@mantis | lstm | 5 | 3.2 | 451.8 | 2331.2 | 6.6 | 0.633 | 0.302 | 0.840 | 0.008 | 0.1237 | 1.0 |
| 2 | smoothed@gammadglm+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gammadglm+embed@mantis | xgboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.611 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gammadglm+embed@mantis | catboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.609 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gammadglm+embed@mantis | rnn | 2 | 2.6 | 412.6 | 2370.4 | 7.2 | 0.623 | 0.274 | 0.852 | 0.006 | 0.1100 | 1.0 |
| 2 | smoothed@gammadglm+embed@mantis | lstm | 2 | 3.0 | 490.2 | 2292.8 | 6.8 | 0.634 | 0.320 | 0.824 | 0.007 | 0.1288 | 1.0 |
| 2 | smoothed@gpssm+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gpssm+embed@mantis | xgboost | 4 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.554 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gpssm+embed@mantis | catboost | 2 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.597 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 2 | smoothed@gpssm+embed@mantis | rnn | 2 | 2.6 | 411.2 | 2371.8 | 7.2 | 0.640 | 0.252 | 0.852 | 0.008 | 0.1120 | 1.0 |
| 2 | smoothed@gpssm+embed@mantis | lstm | 2 | 1.6 | 353.2 | 2429.8 | 8.2 | 0.640 | 0.162 | 0.872 | 0.003 | 0.0943 | 1.0 |
| 2 | smoothed@hrkf+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@hrkf+embed@mantis | xgboost | 4 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.593 | 0.000 | 1.000 | 0.000 | 0.0035 | — |
| 2 | smoothed@hrkf+embed@mantis | catboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.579 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@hrkf+embed@mantis | rnn | 2 | 3.2 | 617.2 | 2165.8 | 6.6 | 0.624 | 0.317 | 0.782 | 0.005 | 0.1630 | 1.0 |
| 2 | smoothed@hrkf+embed@mantis | lstm | 2 | 2.0 | 345.8 | 2437.2 | 7.8 | 0.647 | 0.217 | 0.876 | 0.006 | 0.0918 | 1.0 |
| 2 | smoothed@kim+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@kim+embed@mantis | xgboost | 3 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.570 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@kim+embed@mantis | catboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.595 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@kim+embed@mantis | rnn | 2 | 2.4 | 456.2 | 2326.8 | 7.4 | 0.588 | 0.262 | 0.832 | 0.007 | 0.1274 | 1.0 |
| 2 | smoothed@kim+embed@mantis | lstm | 5 | 2.0 | 269.8 | 2513.2 | 7.8 | 0.616 | 0.209 | 0.902 | 0.007 | 0.0732 | 1.0 |
| 2 | smoothed@krlst+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@krlst+embed@mantis | xgboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.582 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@krlst+embed@mantis | catboost | 1 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.571 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 2 | smoothed@krlst+embed@mantis | rnn | 2 | 1.6 | 266.0 | 2517.0 | 8.2 | 0.582 | 0.172 | 0.905 | 0.005 | 0.0729 | 1.0 |
| 2 | smoothed@krlst+embed@mantis | lstm | 5 | 1.8 | 508.6 | 2274.4 | 8.0 | 0.631 | 0.217 | 0.822 | 0.002 | 0.1379 | 1.0 |
| 2 | smoothed@logmhw+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@logmhw+embed@mantis | xgboost | 3 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.559 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@logmhw+embed@mantis | catboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.570 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@logmhw+embed@mantis | rnn | 2 | 1.6 | 354.8 | 2428.2 | 8.2 | 0.623 | 0.160 | 0.868 | 0.003 | 0.0965 | 1.0 |
| 2 | smoothed@logmhw+embed@mantis | lstm | 5 | 2.2 | 201.8 | 2581.2 | 7.6 | 0.607 | 0.219 | 0.927 | 0.009 | 0.0551 | 1.0 |
| 2 | smoothed@ossa+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ossa+embed@mantis | xgboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.606 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ossa+embed@mantis | catboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.607 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ossa+embed@mantis | rnn | 2 | 2.6 | 499.4 | 2283.6 | 7.2 | 0.621 | 0.245 | 0.822 | 0.004 | 0.1350 | 1.0 |
| 2 | smoothed@ossa+embed@mantis | lstm | 2 | 1.2 | 318.2 | 2464.8 | 8.6 | 0.607 | 0.133 | 0.883 | 0.003 | 0.0861 | 1.0 |
| 2 | smoothed@rspf+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@rspf+embed@mantis | xgboost | 3 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.612 | 0.000 | 1.000 | 0.000 | 0.0035 | — |
| 2 | smoothed@rspf+embed@mantis | catboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.627 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@rspf+embed@mantis | rnn | 1 | 2.4 | 535.8 | 2247.2 | 7.4 | 0.599 | 0.251 | 0.805 | 0.004 | 0.1379 | 1.0 |
| 2 | smoothed@rspf+embed@mantis | lstm | 5 | 3.8 | 666.4 | 2116.6 | 6.0 | 0.620 | 0.404 | 0.757 | 0.006 | 0.1705 | 1.0 |
| 2 | smoothed@anrewma+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@anrewma+embed@moment | xgboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.596 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@anrewma+embed@moment | catboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.561 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@anrewma+embed@moment | rnn | 1 | 2.8 | 445.6 | 2337.4 | 7.0 | 0.628 | 0.304 | 0.839 | 0.007 | 0.1124 | 1.0 |
| 2 | smoothed@anrewma+embed@moment | lstm | 5 | 3.8 | 476.2 | 2306.8 | 6.0 | 0.634 | 0.413 | 0.828 | 0.011 | 0.1199 | 1.0 |
| 2 | smoothed@ctimm+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ctimm+embed@moment | xgboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.595 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ctimm+embed@moment | catboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.603 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@ctimm+embed@moment | rnn | 5 | 1.8 | 233.2 | 2549.8 | 8.0 | 0.611 | 0.183 | 0.914 | 0.009 | 0.0682 | 1.0 |
| 2 | smoothed@ctimm+embed@moment | lstm | 5 | 3.0 | 355.2 | 2427.8 | 6.8 | 0.632 | 0.317 | 0.870 | 0.013 | 0.0943 | 1.0 |
| 2 | smoothed@gammadglm+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gammadglm+embed@moment | xgboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.585 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gammadglm+embed@moment | catboost | 3 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.624 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gammadglm+embed@moment | rnn | 2 | 2.8 | 620.4 | 2162.6 | 7.0 | 0.617 | 0.307 | 0.772 | 0.005 | 0.1649 | 1.0 |
| 2 | smoothed@gammadglm+embed@moment | lstm | 5 | 2.2 | 259.4 | 2523.6 | 7.6 | 0.650 | 0.230 | 0.908 | 0.012 | 0.0678 | 1.0 |
| 2 | smoothed@gpssm+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gpssm+embed@moment | xgboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.589 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gpssm+embed@moment | catboost | 3 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.588 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@gpssm+embed@moment | rnn | 2 | 1.8 | 350.4 | 2432.6 | 8.0 | 0.597 | 0.204 | 0.872 | 0.005 | 0.0939 | 1.0 |
| 2 | smoothed@gpssm+embed@moment | lstm | 5 | 2.8 | 484.4 | 2298.6 | 7.0 | 0.639 | 0.299 | 0.827 | 0.006 | 0.1195 | 1.0 |
| 2 | smoothed@hrkf+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@hrkf+embed@moment | xgboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.649 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@hrkf+embed@moment | catboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.662 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@hrkf+embed@moment | rnn | 2 | 2.6 | 489.2 | 2293.8 | 7.2 | 0.617 | 0.289 | 0.825 | 0.006 | 0.1287 | 1.0 |
| 2 | smoothed@hrkf+embed@moment | lstm | 5 | 3.0 | 282.4 | 2500.6 | 6.8 | 0.658 | 0.296 | 0.899 | 0.011 | 0.0739 | 1.0 |
| 2 | smoothed@kim+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@kim+embed@moment | xgboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.607 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@kim+embed@moment | catboost | 4 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.597 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@kim+embed@moment | rnn | 2 | 2.6 | 469.0 | 2314.0 | 7.2 | 0.614 | 0.282 | 0.827 | 0.006 | 0.1229 | 1.0 |
| 2 | smoothed@kim+embed@moment | lstm | 5 | 3.0 | 335.2 | 2447.8 | 6.8 | 0.648 | 0.317 | 0.881 | 0.011 | 0.0855 | 1.0 |
| 2 | smoothed@krlst+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@krlst+embed@moment | xgboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.586 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@krlst+embed@moment | catboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.581 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@krlst+embed@moment | rnn | 2 | 2.4 | 403.4 | 2379.6 | 7.4 | 0.619 | 0.245 | 0.857 | 0.007 | 0.1024 | 1.0 |
| 2 | smoothed@krlst+embed@moment | lstm | 5 | 3.6 | 401.8 | 2381.2 | 6.2 | 0.650 | 0.367 | 0.856 | 0.011 | 0.1049 | 1.0 |
| 2 | smoothed@logmhw+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@logmhw+embed@moment | xgboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.572 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@logmhw+embed@moment | catboost | 4 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.565 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@logmhw+embed@moment | rnn | 1 | 3.4 | 547.4 | 2235.6 | 6.4 | 0.641 | 0.341 | 0.807 | 0.005 | 0.1358 | 1.0 |
| 2 | smoothed@logmhw+embed@moment | lstm | 5 | 2.0 | 219.0 | 2564.0 | 7.8 | 0.670 | 0.212 | 0.923 | 0.014 | 0.0576 | 1.0 |
| 2 | smoothed@ossa+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ossa+embed@moment | xgboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.593 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@ossa+embed@moment | catboost | 1 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.593 | 0.000 | 1.000 | 0.000 | 0.0037 | — |
| 2 | smoothed@ossa+embed@moment | rnn | 2 | 4.4 | 854.6 | 1928.4 | 5.4 | 0.637 | 0.455 | 0.699 | 0.008 | 0.2319 | 1.0 |
| 2 | smoothed@ossa+embed@moment | lstm | 5 | 2.0 | 174.4 | 2608.6 | 7.8 | 0.669 | 0.224 | 0.938 | 0.016 | 0.0458 | 1.0 |
| 2 | smoothed@rspf+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 2 | smoothed@rspf+embed@moment | xgboost | 2 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.577 | 0.000 | 1.000 | 0.000 | 0.0035 | — |
| 2 | smoothed@rspf+embed@moment | catboost | 2 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.587 | 0.000 | 1.000 | — | 0.0036 | — |
| 2 | smoothed@rspf+embed@moment | rnn | 2 | 4.4 | 752.8 | 2030.2 | 5.4 | 0.628 | 0.433 | 0.731 | 0.007 | 0.2014 | 1.0 |
| 2 | smoothed@rspf+embed@moment | lstm | 5 | 3.0 | 395.4 | 2387.6 | 6.8 | 0.638 | 0.327 | 0.857 | 0.009 | 0.1097 | 1.0 |
| 3 | raw+cpd+embed@mantis | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+embed@mantis | xgboost | 3 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.550 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+embed@mantis | catboost | 3 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.554 | 0.000 | 1.000 | — | 0.0036 | — |
| 3 | raw+cpd+embed@mantis | rnn | 6 | 0.4 | 86.6 | 2696.4 | 9.4 | 0.586 | 0.038 | 0.968 | 0.005 | 0.0277 | 1.0 |
| 3 | raw+cpd+embed@mantis | lstm | 5 | 1.6 | 216.4 | 2566.6 | 8.2 | 0.657 | 0.182 | 0.919 | 0.007 | 0.0597 | 1.0 |
| 3 | raw+cpd+embed@moment | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+embed@moment | xgboost | 4 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.602 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+embed@moment | catboost | 5 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.659 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+embed@moment | rnn | 1 | 3.0 | 535.0 | 2248.0 | 6.8 | 0.615 | 0.305 | 0.807 | 0.007 | 0.1389 | 1.0 |
| 3 | raw+cpd+embed@moment | lstm | 5 | 2.8 | 421.6 | 2361.4 | 7.0 | 0.668 | 0.285 | 0.847 | 0.007 | 0.1088 | 1.0 |
| 3 | raw+cpd+forecast@chronos | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+forecast@chronos | xgboost | 1 | 0.0 | 0.2 | 2782.8 | 9.8 | 0.554 | 0.000 | 1.000 | 0.000 | 0.0036 | — |
| 3 | raw+cpd+forecast@chronos | catboost | 3 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.562 | 0.000 | 1.000 | — | 0.0036 | — |
| 3 | raw+cpd+forecast@chronos | rnn | 1 | 3.6 | 602.0 | 2181.0 | 6.2 | 0.637 | 0.363 | 0.782 | 0.006 | 0.1530 | 1.0 |
| 3 | raw+cpd+forecast@chronos | lstm | 6 | 2.2 | 279.4 | 2503.6 | 7.6 | 0.660 | 0.225 | 0.901 | 0.011 | 0.0709 | 1.0 |
| 3 | raw+cpd+forecast@timesfm | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+forecast@timesfm | xgboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.576 | 0.000 | 1.000 | — | 0.0036 | — |
| 3 | raw+cpd+forecast@timesfm | catboost | 6 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.599 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+forecast@timesfm | rnn | 1 | 2.6 | 576.8 | 2206.2 | 7.2 | 0.633 | 0.268 | 0.789 | 0.005 | 0.1448 | 1.0 |
| 3 | raw+cpd+forecast@timesfm | lstm | 5 | 1.8 | 273.0 | 2510.0 | 8.0 | 0.674 | 0.178 | 0.903 | 0.006 | 0.0695 | 1.0 |
| 3 | raw+cpd+forecast@timestral | always_no | 7 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.500 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+forecast@timestral | xgboost | 1 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.558 | 0.000 | 1.000 | — | 0.0036 | — |
| 3 | raw+cpd+forecast@timestral | catboost | 6 | 0.0 | 0.0 | 2783.0 | 9.8 | 0.568 | 0.000 | 1.000 | — | 0.0035 | — |
| 3 | raw+cpd+forecast@timestral | rnn | 1 | 3.8 | 704.2 | 2078.8 | 6.0 | 0.629 | 0.356 | 0.745 | 0.005 | 0.1800 | 1.0 |
| 3 | raw+cpd+forecast@timestral | lstm | 6 | 3.2 | 368.8 | 2414.2 | 6.6 | 0.646 | 0.330 | 0.865 | 0.009 | 0.0984 | 1.0 |

## Path 1 — Raw signal

Day features from the raw HRV and HR readings. No smoothing, no change-point detection (CPD).

### Best cell per input

| input | task | best model | window (days) | AUROC mean ± SD | sensitivity | specificity | PPV | Brier |
|---|---|---|---|---|---|---|---|---|
| raw | detection | rnn | 2 | 0.667 ± 0.037 | 0.600 | 0.622 | 0.016 | 0.238 |
| raw | onset | lstm | 2 | 0.650 ± 0.085 | 0.491 | 0.753 | 0.008 | 0.169 |

Full model × window grids for every input of this path are in Appendix A (path 1).

## Path 2 — Every smoother

Each of the 10 smoothers in turn; the model sees day features of the smoothed HRV and HR. Foundation extension: each smoother's output embedded by MantisV2 and by MOMENT (frozen encoders), and mantis_clf trained end to end on each smoother's series.

### Smoother comparison (best cell per input)

| smoother | detection: alone | detection: + Mantis embed | detection: + MOMENT embed | detection: mantis_clf | onset: alone | onset: + Mantis embed | onset: + MOMENT embed | onset: mantis_clf |
|---|---|---|---|---|---|---|---|---|
| anrewma | 0.678 ± 0.029 | 0.688 ± 0.044 | 0.689 ± 0.029 | 0.524 ± 0.084 | 0.650 ± 0.092 | 0.600 ± 0.030 | 0.634 ± 0.072 | 0.519 ± 0.099 |
| ctimm | 0.667 ± 0.028 | 0.690 ± 0.031 | 0.694 ± 0.025 | 0.621 ± 0.095 | 0.660 ± 0.071 | 0.633 ± 0.033 | 0.632 ± 0.057 | 0.539 ± 0.080 |
| gammadglm | 0.647 ± 0.039 | 0.656 ± 0.036 | 0.666 ± 0.034 | 0.635 ± 0.040 | 0.667 ± 0.077 | 0.634 ± 0.065 | 0.650 ± 0.066 | 0.504 ± 0.022 |
| gpssm | 0.661 ± 0.029 | 0.658 ± 0.034 | 0.671 ± 0.035 | 0.577 ± 0.085 | 0.651 ± 0.068 | 0.640 ± 0.111 | 0.639 ± 0.064 | 0.581 ± 0.069 |
| hrkf | 0.664 ± 0.014 | 0.683 ± 0.062 | 0.686 ± 0.018 | 0.638 ± 0.097 | 0.686 ± 0.081 | 0.647 ± 0.035 | 0.662 ± 0.014 | 0.475 ± 0.093 |
| kim | 0.675 ± 0.018 | 0.710 ± 0.029 | 0.684 ± 0.039 | 0.585 ± 0.135 | 0.677 ± 0.037 | 0.616 ± 0.063 | 0.648 ± 0.059 | 0.449 ± 0.078 |
| krlst | 0.669 ± 0.035 | 0.698 ± 0.031 | 0.692 ± 0.035 | 0.633 ± 0.106 | 0.662 ± 0.079 | 0.631 ± 0.057 | 0.650 ± 0.042 | 0.507 ± 0.109 |
| logmhw | 0.686 ± 0.053 | 0.708 ± 0.047 | 0.702 ± 0.035 | 0.566 ± 0.101 | 0.657 ± 0.084 | 0.623 ± 0.107 | 0.670 ± 0.072 | 0.595 ± 0.060 |
| ossa | 0.670 ± 0.035 | 0.669 ± 0.047 | 0.671 ± 0.033 | 0.612 ± 0.112 | 0.657 ± 0.082 | 0.621 ± 0.076 | 0.669 ± 0.070 | 0.483 ± 0.089 |
| rspf | 0.678 ± 0.032 | 0.706 ± 0.016 | 0.695 ± 0.039 | 0.584 ± 0.085 | 0.675 ± 0.036 | 0.627 ± 0.042 | 0.638 ± 0.061 | 0.542 ± 0.052 |

Reference, raw (path 1): detection 0.667 ± 0.037, onset 0.650 ± 0.085.

### Best cell per input

| input | task | best model | window (days) | AUROC mean ± SD | sensitivity | specificity | PPV | Brier |
|---|---|---|---|---|---|---|---|---|
| smoothed@anrewma | detection | lstm | 2 | 0.678 ± 0.029 | 0.661 | 0.659 | 0.019 | 0.216 |
| smoothed@anrewma | onset | rnn | 2 | 0.650 ± 0.092 | 0.300 | 0.806 | 0.007 | 0.137 |
| smoothed@ctimm | detection | rnn | 2 | 0.667 ± 0.028 | 0.530 | 0.735 | 0.019 | 0.175 |
| smoothed@ctimm | onset | lstm | 2 | 0.660 ± 0.071 | 0.312 | 0.809 | 0.006 | 0.127 |
| smoothed@gammadglm | detection | lstm | 2 | 0.647 ± 0.039 | 0.579 | 0.638 | 0.014 | 0.222 |
| smoothed@gammadglm | onset | lstm | 2 | 0.667 ± 0.077 | 0.285 | 0.845 | 0.007 | 0.104 |
| smoothed@gpssm | detection | rnn | 2 | 0.661 ± 0.029 | 0.609 | 0.618 | 0.016 | 0.242 |
| smoothed@gpssm | onset | lstm | 2 | 0.651 ± 0.068 | 0.389 | 0.806 | 0.007 | 0.132 |
| smoothed@hrkf | detection | lstm | 2 | 0.664 ± 0.014 | 0.539 | 0.704 | 0.018 | 0.188 |
| smoothed@hrkf | onset | rnn | 2 | 0.686 ± 0.081 | 0.423 | 0.785 | 0.006 | 0.153 |
| smoothed@kim | detection | rnn | 2 | 0.675 ± 0.018 | 0.527 | 0.731 | 0.019 | 0.179 |
| smoothed@kim | onset | xgboost | 1 | 0.677 ± 0.037 | 0.000 | 1.000 | 0.000 | 0.004 |
| smoothed@krlst | detection | lstm | 2 | 0.669 ± 0.035 | 0.523 | 0.664 | 0.016 | 0.205 |
| smoothed@krlst | onset | rnn | 2 | 0.662 ± 0.079 | 0.508 | 0.700 | 0.006 | 0.205 |
| smoothed@logmhw | detection | lstm | 2 | 0.686 ± 0.053 | 0.658 | 0.604 | 0.018 | 0.246 |
| smoothed@logmhw | onset | lstm | 2 | 0.657 ± 0.084 | 0.377 | 0.783 | 0.007 | 0.141 |
| smoothed@ossa | detection | rnn | 2 | 0.670 ± 0.035 | 0.573 | 0.661 | 0.019 | 0.218 |
| smoothed@ossa | onset | rnn | 2 | 0.657 ± 0.082 | 0.407 | 0.813 | 0.007 | 0.135 |
| smoothed@rspf | detection | lstm | 2 | 0.678 ± 0.032 | 0.549 | 0.737 | 0.020 | 0.170 |
| smoothed@rspf | onset | xgboost | 1 | 0.675 ± 0.036 | 0.000 | 1.000 | — | 0.004 |
| smoothed@anrewma+embed@mantis | detection | lstm | 2 | 0.688 ± 0.044 | 0.448 | 0.790 | 0.021 | 0.146 |
| smoothed@anrewma+embed@mantis | onset | lstm | 5 | 0.600 ± 0.030 | 0.305 | 0.773 | 0.005 | 0.165 |
| smoothed@ctimm+embed@mantis | detection | rnn | 2 | 0.690 ± 0.031 | 0.604 | 0.653 | 0.016 | 0.219 |
| smoothed@ctimm+embed@mantis | onset | lstm | 5 | 0.633 ± 0.033 | 0.302 | 0.840 | 0.008 | 0.124 |
| smoothed@gammadglm+embed@mantis | detection | lstm | 2 | 0.656 ± 0.036 | 0.493 | 0.679 | 0.014 | 0.218 |
| smoothed@gammadglm+embed@mantis | onset | lstm | 2 | 0.634 ± 0.065 | 0.320 | 0.824 | 0.007 | 0.129 |
| smoothed@gpssm+embed@mantis | detection | lstm | 2 | 0.658 ± 0.034 | 0.536 | 0.687 | 0.016 | 0.208 |
| smoothed@gpssm+embed@mantis | onset | rnn | 2 | 0.640 ± 0.111 | 0.252 | 0.852 | 0.008 | 0.112 |
| smoothed@hrkf+embed@mantis | detection | rnn | 5 | 0.683 ± 0.062 | 0.518 | 0.726 | 0.018 | 0.197 |
| smoothed@hrkf+embed@mantis | onset | lstm | 2 | 0.647 ± 0.035 | 0.217 | 0.876 | 0.006 | 0.092 |
| smoothed@kim+embed@mantis | detection | rnn | 2 | 0.710 ± 0.029 | 0.599 | 0.702 | 0.019 | 0.194 |
| smoothed@kim+embed@mantis | onset | lstm | 5 | 0.616 ± 0.063 | 0.209 | 0.902 | 0.007 | 0.073 |
| smoothed@krlst+embed@mantis | detection | rnn | 2 | 0.698 ± 0.031 | 0.556 | 0.706 | 0.019 | 0.202 |
| smoothed@krlst+embed@mantis | onset | lstm | 5 | 0.631 ± 0.057 | 0.217 | 0.822 | 0.002 | 0.138 |
| smoothed@logmhw+embed@mantis | detection | rnn | 2 | 0.708 ± 0.047 | 0.579 | 0.716 | 0.022 | 0.190 |
| smoothed@logmhw+embed@mantis | onset | rnn | 2 | 0.623 ± 0.107 | 0.160 | 0.868 | 0.003 | 0.097 |
| smoothed@ossa+embed@mantis | detection | rnn | 2 | 0.669 ± 0.047 | 0.613 | 0.658 | 0.017 | 0.221 |
| smoothed@ossa+embed@mantis | onset | rnn | 2 | 0.621 ± 0.076 | 0.245 | 0.822 | 0.004 | 0.135 |
| smoothed@rspf+embed@mantis | detection | rnn | 2 | 0.706 ± 0.016 | 0.497 | 0.713 | 0.018 | 0.194 |
| smoothed@rspf+embed@mantis | onset | catboost | 1 | 0.627 ± 0.042 | 0.000 | 1.000 | — | 0.004 |
| smoothed@anrewma+embed@moment | detection | rnn | 2 | 0.689 ± 0.029 | 0.540 | 0.664 | 0.015 | 0.223 |
| smoothed@anrewma+embed@moment | onset | lstm | 5 | 0.634 ± 0.072 | 0.413 | 0.828 | 0.011 | 0.120 |
| smoothed@ctimm+embed@moment | detection | lstm | 2 | 0.694 ± 0.025 | 0.537 | 0.715 | 0.018 | 0.181 |
| smoothed@ctimm+embed@moment | onset | lstm | 5 | 0.632 ± 0.057 | 0.317 | 0.870 | 0.013 | 0.094 |
| smoothed@gammadglm+embed@moment | detection | rnn | 2 | 0.666 ± 0.034 | 0.494 | 0.735 | 0.018 | 0.165 |
| smoothed@gammadglm+embed@moment | onset | lstm | 5 | 0.650 ± 0.066 | 0.230 | 0.908 | 0.012 | 0.068 |
| smoothed@gpssm+embed@moment | detection | lstm | 2 | 0.671 ± 0.035 | 0.519 | 0.678 | 0.015 | 0.202 |
| smoothed@gpssm+embed@moment | onset | lstm | 5 | 0.639 ± 0.064 | 0.299 | 0.827 | 0.006 | 0.119 |
| smoothed@hrkf+embed@moment | detection | rnn | 2 | 0.686 ± 0.018 | 0.605 | 0.647 | 0.016 | 0.228 |
| smoothed@hrkf+embed@moment | onset | catboost | 5 | 0.662 ± 0.014 | 0.000 | 1.000 | — | 0.004 |
| smoothed@kim+embed@moment | detection | lstm | 2 | 0.684 ± 0.039 | 0.513 | 0.716 | 0.019 | 0.186 |
| smoothed@kim+embed@moment | onset | lstm | 5 | 0.648 ± 0.059 | 0.317 | 0.881 | 0.011 | 0.086 |
| smoothed@krlst+embed@moment | detection | lstm | 2 | 0.692 ± 0.035 | 0.378 | 0.816 | 0.021 | 0.125 |
| smoothed@krlst+embed@moment | onset | lstm | 5 | 0.650 ± 0.042 | 0.367 | 0.856 | 0.011 | 0.105 |
| smoothed@logmhw+embed@moment | detection | lstm | 4 | 0.702 ± 0.035 | 0.462 | 0.762 | 0.019 | 0.160 |
| smoothed@logmhw+embed@moment | onset | lstm | 5 | 0.670 ± 0.072 | 0.212 | 0.923 | 0.014 | 0.058 |
| smoothed@ossa+embed@moment | detection | lstm | 2 | 0.671 ± 0.033 | 0.419 | 0.786 | 0.018 | 0.141 |
| smoothed@ossa+embed@moment | onset | lstm | 5 | 0.669 ± 0.070 | 0.224 | 0.938 | 0.016 | 0.046 |
| smoothed@rspf+embed@moment | detection | lstm | 2 | 0.695 ± 0.039 | 0.426 | 0.796 | 0.019 | 0.134 |
| smoothed@rspf+embed@moment | onset | lstm | 5 | 0.638 ± 0.061 | 0.327 | 0.857 | 0.009 | 0.110 |

Full model × window grids for every input of this path are in Appendix A (path 2).

## Path 3 — Raw + CPD

Raw day features plus the CPD ensemble's flags computed on the raw signal. Foundation extension: + each encoder's embedding, + each forecaster's surprise features, and mantis_clf.

### Best cell per input

| input | task | best model | window (days) | AUROC mean ± SD | sensitivity | specificity | PPV | Brier |
|---|---|---|---|---|---|---|---|---|
| raw+cpd | detection | lstm | 2 | 0.689 ± 0.059 | 0.473 | 0.709 | 0.015 | 0.193 |
| raw+cpd | onset | lstm | 5 | 0.648 ± 0.025 | 0.521 | 0.714 | 0.007 | 0.201 |
| raw+cpd+embed@mantis | detection | rnn | 2 | 0.688 ± 0.044 | 0.507 | 0.737 | 0.018 | 0.179 |
| raw+cpd+embed@mantis | onset | lstm | 5 | 0.657 ± 0.044 | 0.182 | 0.919 | 0.007 | 0.060 |
| raw+cpd+embed@moment | detection | lstm | 2 | 0.681 ± 0.071 | 0.350 | 0.835 | 0.023 | 0.118 |
| raw+cpd+embed@moment | onset | lstm | 5 | 0.668 ± 0.035 | 0.285 | 0.847 | 0.007 | 0.109 |
| raw+cpd+forecast@chronos | detection | lstm | 2 | 0.670 ± 0.060 | 0.450 | 0.763 | 0.018 | 0.162 |
| raw+cpd+forecast@chronos | onset | lstm | 6 | 0.660 ± 0.067 | 0.225 | 0.901 | 0.011 | 0.071 |
| raw+cpd+forecast@timesfm | detection | lstm | 2 | 0.666 ± 0.069 | 0.371 | 0.801 | 0.019 | 0.141 |
| raw+cpd+forecast@timesfm | onset | lstm | 5 | 0.674 ± 0.024 | 0.178 | 0.903 | 0.006 | 0.069 |
| raw+cpd+forecast@timestral | detection | rnn | 2 | 0.652 ± 0.071 | 0.461 | 0.752 | 0.019 | 0.173 |
| raw+cpd+forecast@timestral | onset | lstm | 6 | 0.646 ± 0.050 | 0.330 | 0.865 | 0.009 | 0.098 |

### mantis_clf on the raw+cpd table

| input | task | AUROC mean ± SD (7-day window) | sensitivity | specificity |
|---|---|---|---|---|
| raw+cpd | detection | 0.583 ± 0.060 | 0.000 | 1.000 |
| raw+cpd | onset | 0.550 ± 0.051 | 0.000 | 1.000 |

Full model × window grids for every input of this path are in Appendix A (path 3).

## Path 4 — Smoothed + CPD

gammadglm-smoothed day features plus CPD flags computed on the smoothed signal.

### Best cell per input

| input | task | best model | window (days) | AUROC mean ± SD | sensitivity | specificity | PPV | Brier |
|---|---|---|---|---|---|---|---|---|
| smoothed+cpd | detection | lstm | 6 | 0.673 ± 0.050 | 0.534 | 0.661 | 0.015 | 0.239 |
| smoothed+cpd | onset | lstm | 5 | 0.649 ± 0.050 | 0.413 | 0.746 | 0.007 | 0.172 |

Full model × window grids for every input of this path are in Appendix A (path 4).

## Path 5 — Residual + CPD

gammadglm-smoothed day features plus CPD flags computed on the residual (raw − smoothed). The original main hypothesis.

### Best cell per input

| input | task | best model | window (days) | AUROC mean ± SD | sensitivity | specificity | PPV | Brier |
|---|---|---|---|---|---|---|---|---|
| residual+cpd | detection | lstm | 6 | 0.631 ± 0.105 | 0.406 | 0.771 | 0.016 | 0.159 |
| residual+cpd | onset | lstm | 5 | 0.648 ± 0.054 | 0.236 | 0.878 | 0.008 | 0.082 |

Full model × window grids for every input of this path are in Appendix A (path 5).

## Path 6 — Forecast surprise + CPD

A frozen forecaster predicts each reading; features are its surprise (observed − forecast) and tail position, plus CPD flags computed on the surprise.

### Best cell per input

| input | task | best model | window (days) | AUROC mean ± SD | sensitivity | specificity | PPV | Brier |
|---|---|---|---|---|---|---|---|---|
| surprise+cpd@chronos | detection | lstm | 1 | 0.624 ± 0.069 | 0.571 | 0.647 | 0.015 | 0.228 |
| surprise+cpd@chronos | onset | lstm | 5 | 0.647 ± 0.041 | 0.276 | 0.823 | 0.006 | 0.128 |
| surprise+cpd@timesfm | detection | lstm | 6 | 0.637 ± 0.049 | 0.413 | 0.825 | 0.022 | 0.124 |
| surprise+cpd@timesfm | onset | lstm | 5 | 0.675 ± 0.027 | 0.176 | 0.900 | 0.008 | 0.074 |
| surprise+cpd@timestral | detection | rnn | 1 | 0.640 ± 0.076 | 0.467 | 0.741 | 0.016 | 0.177 |
| surprise+cpd@timestral | onset | lstm | 4 | 0.638 ± 0.092 | 0.179 | 0.888 | 0.006 | 0.082 |

Full model × window grids for every input of this path are in Appendix A (path 6).

## Path 7 — Frozen embedding

Each day window embedded by a frozen encoder (MantisV2, MOMENT); the embedding vector is the input, beside the raw day features.

### Best cell per input

| input | task | best model | window (days) | AUROC mean ± SD | sensitivity | specificity | PPV | Brier |
|---|---|---|---|---|---|---|---|---|
| embed@mantis | detection | lstm | 2 | 0.690 ± 0.035 | 0.471 | 0.743 | 0.018 | 0.177 |
| embed@mantis | onset | lstm | 3 | 0.616 ± 0.077 | 0.080 | 0.946 | 0.006 | 0.043 |
| embed@moment | detection | rnn | 2 | 0.676 ± 0.055 | 0.606 | 0.632 | 0.017 | 0.231 |
| embed@moment | onset | lstm | 5 | 0.648 ± 0.050 | 0.207 | 0.918 | 0.013 | 0.061 |

Full model × window grids for every input of this path are in Appendix A (path 7).

## Path 8 — mantis_clf (foundation model as the classifier)

MantisV2 (8.1M parameters) fine-tuned end to end on the recorded HRV, HR and temperature series of the last 7 days; it outputs the probability itself.

| input | task | AUROC mean ± SD (7-day window) | sensitivity | specificity |
|---|---|---|---|---|
| raw | detection | 0.528 ± 0.091 | 0.000 | 1.000 |
| raw | onset | 0.489 ± 0.036 | 0.000 | 1.000 |

For comparison, the best conventional model on the same raw input: detection 0.667 ± 0.037, onset 0.650 ± 0.085 (path 1). mantis_clf on the other inputs is in the path 2 and path 3 sections.

Same-table comparison: conventional models handed mantis_clf's own input (the 7-day, 55-slot series of HRV, HR and temperature, 1,344 features):

| model | detection AUROC ± SD | onset AUROC ± SD |
|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.514 ± 0.088 | 0.468 ± 0.110 |

## Appendix A — full model × window AUROC grids

Each cell is mean ± SD over 5 seeds. Columns run from 7 days of input down to 1. mantis_clf was run at 7 days only.

### Path 1 — Raw signal

#### raw — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.552 ± 0.052 | 0.572 ± 0.038 | 0.593 ± 0.040 | 0.605 ± 0.015 | 0.613 ± 0.012 | 0.597 ± 0.038 | 0.574 ± 0.048 |
| catboost | 0.568 ± 0.038 | 0.567 ± 0.050 | 0.587 ± 0.061 | 0.599 ± 0.047 | 0.622 ± 0.036 | 0.591 ± 0.044 | 0.597 ± 0.032 |
| rnn | 0.587 ± 0.037 | 0.610 ± 0.029 | 0.617 ± 0.018 | 0.619 ± 0.028 | 0.641 ± 0.024 | 0.667 ± 0.037 | 0.655 ± 0.017 |
| lstm | 0.562 ± 0.068 | 0.608 ± 0.062 | 0.602 ± 0.050 | 0.639 ± 0.033 | 0.666 ± 0.037 | 0.667 ± 0.025 | 0.652 ± 0.018 |
| mantis_clf | 0.528 ± 0.091 | — | — | — | — | — | — |

#### raw — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.475 ± 0.026 | 0.538 ± 0.020 | 0.526 ± 0.026 | 0.549 ± 0.058 | 0.574 ± 0.053 | 0.601 ± 0.088 | 0.561 ± 0.074 |
| catboost | 0.525 ± 0.040 | 0.545 ± 0.089 | 0.545 ± 0.041 | 0.562 ± 0.026 | 0.551 ± 0.093 | 0.628 ± 0.072 | 0.561 ± 0.102 |
| rnn | 0.524 ± 0.064 | 0.518 ± 0.103 | 0.493 ± 0.072 | 0.541 ± 0.094 | 0.553 ± 0.099 | 0.638 ± 0.075 | 0.624 ± 0.042 |
| lstm | 0.526 ± 0.089 | 0.555 ± 0.065 | 0.548 ± 0.068 | 0.560 ± 0.046 | 0.628 ± 0.037 | 0.650 ± 0.085 | 0.632 ± 0.061 |
| mantis_clf | 0.489 ± 0.036 | — | — | — | — | — | — |

### Path 2 — Every smoother

#### smoothed@anrewma — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.538 ± 0.035 | 0.553 ± 0.030 | 0.566 ± 0.038 | 0.565 ± 0.040 | 0.597 ± 0.027 | 0.556 ± 0.043 | 0.522 ± 0.044 |
| catboost | 0.575 ± 0.015 | 0.570 ± 0.039 | 0.597 ± 0.024 | 0.584 ± 0.042 | 0.586 ± 0.035 | 0.533 ± 0.050 | 0.550 ± 0.039 |
| rnn | 0.589 ± 0.071 | 0.608 ± 0.035 | 0.624 ± 0.021 | 0.630 ± 0.026 | 0.644 ± 0.017 | 0.669 ± 0.038 | 0.651 ± 0.024 |
| lstm | 0.617 ± 0.074 | 0.639 ± 0.059 | 0.622 ± 0.043 | 0.628 ± 0.022 | 0.654 ± 0.028 | 0.678 ± 0.029 | 0.644 ± 0.035 |
| mantis_clf | 0.524 ± 0.084 | — | — | — | — | — | — |

#### smoothed@anrewma — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.509 ± 0.036 | 0.525 ± 0.043 | 0.543 ± 0.054 | 0.566 ± 0.031 | 0.573 ± 0.045 | 0.624 ± 0.049 | 0.625 ± 0.051 |
| catboost | 0.503 ± 0.043 | 0.557 ± 0.095 | 0.586 ± 0.075 | 0.641 ± 0.095 | 0.604 ± 0.081 | 0.631 ± 0.068 | 0.614 ± 0.051 |
| rnn | 0.528 ± 0.099 | 0.540 ± 0.105 | 0.549 ± 0.107 | 0.545 ± 0.117 | 0.571 ± 0.126 | 0.650 ± 0.092 | 0.641 ± 0.048 |
| lstm | 0.535 ± 0.087 | 0.566 ± 0.023 | 0.642 ± 0.059 | 0.569 ± 0.076 | 0.588 ± 0.056 | 0.646 ± 0.076 | 0.648 ± 0.041 |
| mantis_clf | 0.519 ± 0.099 | — | — | — | — | — | — |

#### smoothed@ctimm — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.544 ± 0.027 | 0.576 ± 0.019 | 0.574 ± 0.023 | 0.575 ± 0.031 | 0.576 ± 0.029 | 0.561 ± 0.026 | 0.555 ± 0.044 |
| catboost | 0.546 ± 0.033 | 0.597 ± 0.043 | 0.600 ± 0.020 | 0.595 ± 0.036 | 0.598 ± 0.018 | 0.599 ± 0.041 | 0.580 ± 0.041 |
| rnn | 0.600 ± 0.074 | 0.624 ± 0.038 | 0.570 ± 0.050 | 0.622 ± 0.009 | 0.626 ± 0.031 | 0.667 ± 0.028 | 0.651 ± 0.019 |
| lstm | 0.600 ± 0.063 | 0.600 ± 0.069 | 0.617 ± 0.048 | 0.609 ± 0.033 | 0.637 ± 0.029 | 0.665 ± 0.031 | 0.645 ± 0.032 |
| mantis_clf | 0.621 ± 0.095 | — | — | — | — | — | — |

#### smoothed@ctimm — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.490 ± 0.018 | 0.522 ± 0.028 | 0.527 ± 0.064 | 0.551 ± 0.057 | 0.551 ± 0.047 | 0.610 ± 0.063 | 0.605 ± 0.050 |
| catboost | 0.512 ± 0.052 | 0.529 ± 0.114 | 0.544 ± 0.058 | 0.557 ± 0.076 | 0.576 ± 0.115 | 0.623 ± 0.049 | 0.607 ± 0.059 |
| rnn | 0.519 ± 0.099 | 0.533 ± 0.090 | 0.546 ± 0.104 | 0.531 ± 0.106 | 0.555 ± 0.105 | 0.652 ± 0.080 | 0.633 ± 0.038 |
| lstm | 0.536 ± 0.070 | 0.582 ± 0.029 | 0.639 ± 0.050 | 0.576 ± 0.082 | 0.584 ± 0.049 | 0.660 ± 0.071 | 0.644 ± 0.053 |
| mantis_clf | 0.539 ± 0.080 | — | — | — | — | — | — |

#### smoothed@gammadglm — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.522 ± 0.051 | 0.534 ± 0.048 | 0.545 ± 0.033 | 0.553 ± 0.015 | 0.576 ± 0.033 | 0.549 ± 0.030 | 0.528 ± 0.037 |
| catboost | 0.523 ± 0.037 | 0.548 ± 0.025 | 0.559 ± 0.040 | 0.570 ± 0.040 | 0.596 ± 0.047 | 0.563 ± 0.031 | 0.546 ± 0.043 |
| rnn | 0.610 ± 0.067 | 0.584 ± 0.098 | 0.590 ± 0.048 | 0.607 ± 0.017 | 0.624 ± 0.084 | 0.643 ± 0.044 | 0.623 ± 0.048 |
| lstm | 0.584 ± 0.047 | 0.605 ± 0.069 | 0.595 ± 0.052 | 0.601 ± 0.040 | 0.636 ± 0.065 | 0.647 ± 0.039 | 0.622 ± 0.044 |
| mantis_clf | 0.635 ± 0.040 | — | — | — | — | — | — |

#### smoothed@gammadglm — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.562 ± 0.053 | 0.581 ± 0.045 | 0.613 ± 0.040 | 0.594 ± 0.036 | 0.608 ± 0.065 | 0.617 ± 0.048 | 0.611 ± 0.039 |
| catboost | 0.535 ± 0.071 | 0.551 ± 0.080 | 0.609 ± 0.076 | 0.629 ± 0.088 | 0.596 ± 0.060 | 0.627 ± 0.082 | 0.605 ± 0.083 |
| rnn | 0.513 ± 0.069 | 0.539 ± 0.091 | 0.563 ± 0.087 | 0.558 ± 0.111 | 0.584 ± 0.121 | 0.658 ± 0.081 | 0.649 ± 0.051 |
| lstm | 0.559 ± 0.103 | 0.605 ± 0.072 | 0.612 ± 0.064 | 0.593 ± 0.068 | 0.597 ± 0.039 | 0.667 ± 0.077 | 0.643 ± 0.057 |
| mantis_clf | 0.504 ± 0.022 | — | — | — | — | — | — |

#### smoothed@gpssm — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.533 ± 0.038 | 0.553 ± 0.040 | 0.579 ± 0.069 | 0.569 ± 0.031 | 0.602 ± 0.035 | 0.588 ± 0.021 | 0.534 ± 0.071 |
| catboost | 0.568 ± 0.032 | 0.565 ± 0.040 | 0.587 ± 0.028 | 0.604 ± 0.028 | 0.619 ± 0.030 | 0.568 ± 0.065 | 0.556 ± 0.063 |
| rnn | 0.591 ± 0.041 | 0.577 ± 0.040 | 0.598 ± 0.061 | 0.623 ± 0.017 | 0.637 ± 0.032 | 0.661 ± 0.029 | 0.653 ± 0.022 |
| lstm | 0.594 ± 0.044 | 0.634 ± 0.068 | 0.605 ± 0.042 | 0.623 ± 0.046 | 0.653 ± 0.049 | 0.660 ± 0.026 | 0.644 ± 0.043 |
| mantis_clf | 0.577 ± 0.085 | — | — | — | — | — | — |

#### smoothed@gpssm — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.520 ± 0.067 | 0.542 ± 0.058 | 0.539 ± 0.076 | 0.571 ± 0.076 | 0.592 ± 0.048 | 0.631 ± 0.063 | 0.645 ± 0.037 |
| catboost | 0.458 ± 0.079 | 0.512 ± 0.103 | 0.558 ± 0.062 | 0.573 ± 0.078 | 0.546 ± 0.082 | 0.579 ± 0.062 | 0.632 ± 0.054 |
| rnn | 0.516 ± 0.058 | 0.532 ± 0.115 | 0.546 ± 0.105 | 0.558 ± 0.112 | 0.586 ± 0.095 | 0.646 ± 0.056 | 0.638 ± 0.023 |
| lstm | 0.511 ± 0.070 | 0.562 ± 0.024 | 0.608 ± 0.047 | 0.566 ± 0.090 | 0.599 ± 0.025 | 0.651 ± 0.068 | 0.644 ± 0.032 |
| mantis_clf | 0.581 ± 0.069 | — | — | — | — | — | — |

#### smoothed@hrkf — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.543 ± 0.053 | 0.543 ± 0.046 | 0.545 ± 0.025 | 0.569 ± 0.022 | 0.585 ± 0.004 | 0.558 ± 0.028 | 0.538 ± 0.019 |
| catboost | 0.539 ± 0.039 | 0.562 ± 0.049 | 0.574 ± 0.059 | 0.613 ± 0.037 | 0.620 ± 0.048 | 0.592 ± 0.043 | 0.580 ± 0.027 |
| rnn | 0.613 ± 0.045 | 0.600 ± 0.056 | 0.591 ± 0.073 | 0.627 ± 0.027 | 0.654 ± 0.046 | 0.658 ± 0.029 | 0.653 ± 0.027 |
| lstm | 0.575 ± 0.039 | 0.607 ± 0.067 | 0.616 ± 0.047 | 0.634 ± 0.027 | 0.658 ± 0.055 | 0.664 ± 0.014 | 0.650 ± 0.033 |
| mantis_clf | 0.638 ± 0.097 | — | — | — | — | — | — |

#### smoothed@hrkf — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.555 ± 0.078 | 0.571 ± 0.082 | 0.598 ± 0.073 | 0.583 ± 0.050 | 0.574 ± 0.047 | 0.624 ± 0.057 | 0.601 ± 0.051 |
| catboost | 0.521 ± 0.065 | 0.522 ± 0.081 | 0.610 ± 0.087 | 0.593 ± 0.063 | 0.609 ± 0.087 | 0.677 ± 0.102 | 0.600 ± 0.076 |
| rnn | 0.513 ± 0.047 | 0.539 ± 0.112 | 0.579 ± 0.095 | 0.577 ± 0.084 | 0.590 ± 0.110 | 0.686 ± 0.081 | 0.619 ± 0.060 |
| lstm | 0.525 ± 0.090 | 0.578 ± 0.030 | 0.611 ± 0.056 | 0.581 ± 0.058 | 0.563 ± 0.058 | 0.674 ± 0.065 | 0.634 ± 0.052 |
| mantis_clf | 0.475 ± 0.093 | — | — | — | — | — | — |

#### smoothed@kim — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.580 ± 0.020 | 0.576 ± 0.046 | 0.597 ± 0.038 | 0.614 ± 0.054 | 0.615 ± 0.048 | 0.602 ± 0.070 | 0.574 ± 0.058 |
| catboost | 0.600 ± 0.019 | 0.608 ± 0.018 | 0.610 ± 0.044 | 0.593 ± 0.031 | 0.584 ± 0.060 | 0.589 ± 0.055 | 0.593 ± 0.063 |
| rnn | 0.616 ± 0.028 | 0.622 ± 0.041 | 0.617 ± 0.028 | 0.624 ± 0.012 | 0.640 ± 0.018 | 0.675 ± 0.018 | 0.657 ± 0.016 |
| lstm | 0.613 ± 0.077 | 0.635 ± 0.074 | 0.624 ± 0.060 | 0.613 ± 0.044 | 0.638 ± 0.030 | 0.673 ± 0.031 | 0.653 ± 0.034 |
| mantis_clf | 0.585 ± 0.135 | — | — | — | — | — | — |

#### smoothed@kim — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.497 ± 0.051 | 0.553 ± 0.045 | 0.594 ± 0.048 | 0.616 ± 0.033 | 0.626 ± 0.015 | 0.644 ± 0.058 | 0.677 ± 0.037 |
| catboost | 0.514 ± 0.034 | 0.546 ± 0.079 | 0.595 ± 0.069 | 0.613 ± 0.073 | 0.655 ± 0.070 | 0.648 ± 0.084 | 0.665 ± 0.095 |
| rnn | 0.524 ± 0.082 | 0.542 ± 0.105 | 0.556 ± 0.105 | 0.548 ± 0.122 | 0.574 ± 0.100 | 0.642 ± 0.073 | 0.643 ± 0.044 |
| lstm | 0.535 ± 0.128 | 0.588 ± 0.045 | 0.630 ± 0.059 | 0.553 ± 0.086 | 0.571 ± 0.046 | 0.640 ± 0.066 | 0.637 ± 0.053 |
| mantis_clf | 0.449 ± 0.078 | — | — | — | — | — | — |

#### smoothed@krlst — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.531 ± 0.045 | 0.556 ± 0.035 | 0.547 ± 0.055 | 0.573 ± 0.038 | 0.577 ± 0.037 | 0.559 ± 0.054 | 0.548 ± 0.063 |
| catboost | 0.547 ± 0.045 | 0.558 ± 0.041 | 0.547 ± 0.055 | 0.560 ± 0.058 | 0.569 ± 0.056 | 0.560 ± 0.060 | 0.583 ± 0.038 |
| rnn | 0.599 ± 0.044 | 0.627 ± 0.023 | 0.607 ± 0.067 | 0.640 ± 0.033 | 0.656 ± 0.040 | 0.666 ± 0.033 | 0.654 ± 0.018 |
| lstm | 0.603 ± 0.090 | 0.618 ± 0.051 | 0.586 ± 0.065 | 0.609 ± 0.027 | 0.650 ± 0.049 | 0.669 ± 0.035 | 0.639 ± 0.043 |
| mantis_clf | 0.633 ± 0.106 | — | — | — | — | — | — |

#### smoothed@krlst — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.503 ± 0.028 | 0.559 ± 0.054 | 0.560 ± 0.053 | 0.559 ± 0.040 | 0.599 ± 0.049 | 0.623 ± 0.077 | 0.607 ± 0.033 |
| catboost | 0.516 ± 0.087 | 0.556 ± 0.092 | 0.593 ± 0.053 | 0.617 ± 0.057 | 0.593 ± 0.088 | 0.585 ± 0.058 | 0.584 ± 0.082 |
| rnn | 0.520 ± 0.049 | 0.535 ± 0.083 | 0.540 ± 0.087 | 0.544 ± 0.102 | 0.584 ± 0.111 | 0.662 ± 0.079 | 0.636 ± 0.043 |
| lstm | 0.524 ± 0.055 | 0.600 ± 0.043 | 0.625 ± 0.060 | 0.597 ± 0.073 | 0.596 ± 0.026 | 0.654 ± 0.060 | 0.635 ± 0.036 |
| mantis_clf | 0.507 ± 0.109 | — | — | — | — | — | — |

#### smoothed@logmhw — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.574 ± 0.023 | 0.584 ± 0.021 | 0.593 ± 0.065 | 0.618 ± 0.034 | 0.631 ± 0.054 | 0.610 ± 0.067 | 0.590 ± 0.065 |
| catboost | 0.593 ± 0.063 | 0.595 ± 0.028 | 0.630 ± 0.021 | 0.620 ± 0.039 | 0.645 ± 0.035 | 0.598 ± 0.042 | 0.619 ± 0.034 |
| rnn | 0.630 ± 0.049 | 0.628 ± 0.051 | 0.619 ± 0.041 | 0.634 ± 0.036 | 0.665 ± 0.029 | 0.685 ± 0.021 | 0.676 ± 0.024 |
| lstm | 0.618 ± 0.082 | 0.629 ± 0.070 | 0.624 ± 0.056 | 0.624 ± 0.026 | 0.655 ± 0.022 | 0.686 ± 0.053 | 0.671 ± 0.041 |
| mantis_clf | 0.566 ± 0.101 | — | — | — | — | — | — |

#### smoothed@logmhw — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.532 ± 0.048 | 0.503 ± 0.074 | 0.541 ± 0.044 | 0.546 ± 0.041 | 0.535 ± 0.063 | 0.613 ± 0.070 | 0.611 ± 0.058 |
| catboost | 0.479 ± 0.109 | 0.515 ± 0.061 | 0.547 ± 0.079 | 0.567 ± 0.078 | 0.553 ± 0.090 | 0.619 ± 0.072 | 0.612 ± 0.087 |
| rnn | 0.495 ± 0.058 | 0.534 ± 0.095 | 0.549 ± 0.100 | 0.530 ± 0.114 | 0.546 ± 0.122 | 0.656 ± 0.083 | 0.643 ± 0.059 |
| lstm | 0.518 ± 0.059 | 0.576 ± 0.023 | 0.616 ± 0.074 | 0.566 ± 0.076 | 0.574 ± 0.050 | 0.657 ± 0.084 | 0.646 ± 0.052 |
| mantis_clf | 0.595 ± 0.060 | — | — | — | — | — | — |

#### smoothed@ossa — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.570 ± 0.036 | 0.607 ± 0.040 | 0.605 ± 0.037 | 0.620 ± 0.032 | 0.625 ± 0.035 | 0.610 ± 0.043 | 0.578 ± 0.044 |
| catboost | 0.575 ± 0.024 | 0.616 ± 0.026 | 0.615 ± 0.042 | 0.622 ± 0.019 | 0.607 ± 0.028 | 0.613 ± 0.046 | 0.585 ± 0.028 |
| rnn | 0.629 ± 0.046 | 0.634 ± 0.019 | 0.637 ± 0.024 | 0.634 ± 0.031 | 0.645 ± 0.049 | 0.670 ± 0.035 | 0.652 ± 0.018 |
| lstm | 0.614 ± 0.066 | 0.637 ± 0.067 | 0.629 ± 0.047 | 0.628 ± 0.014 | 0.657 ± 0.045 | 0.669 ± 0.034 | 0.648 ± 0.032 |
| mantis_clf | 0.612 ± 0.112 | — | — | — | — | — | — |

#### smoothed@ossa — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.503 ± 0.049 | 0.521 ± 0.034 | 0.530 ± 0.051 | 0.543 ± 0.075 | 0.556 ± 0.064 | 0.617 ± 0.069 | 0.602 ± 0.077 |
| catboost | 0.504 ± 0.087 | 0.523 ± 0.085 | 0.580 ± 0.074 | 0.600 ± 0.028 | 0.570 ± 0.063 | 0.611 ± 0.060 | 0.611 ± 0.054 |
| rnn | 0.514 ± 0.087 | 0.528 ± 0.085 | 0.565 ± 0.090 | 0.559 ± 0.103 | 0.564 ± 0.105 | 0.657 ± 0.082 | 0.638 ± 0.042 |
| lstm | 0.522 ± 0.103 | 0.583 ± 0.043 | 0.622 ± 0.066 | 0.584 ± 0.081 | 0.591 ± 0.065 | 0.652 ± 0.079 | 0.631 ± 0.059 |
| mantis_clf | 0.483 ± 0.089 | — | — | — | — | — | — |

#### smoothed@rspf — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.554 ± 0.031 | 0.570 ± 0.020 | 0.579 ± 0.021 | 0.587 ± 0.036 | 0.615 ± 0.031 | 0.572 ± 0.049 | 0.543 ± 0.052 |
| catboost | 0.557 ± 0.036 | 0.580 ± 0.059 | 0.552 ± 0.032 | 0.602 ± 0.057 | 0.617 ± 0.022 | 0.589 ± 0.028 | 0.563 ± 0.025 |
| rnn | 0.621 ± 0.048 | 0.631 ± 0.034 | 0.645 ± 0.028 | 0.660 ± 0.028 | 0.657 ± 0.037 | 0.677 ± 0.022 | 0.661 ± 0.026 |
| lstm | 0.615 ± 0.081 | 0.637 ± 0.075 | 0.617 ± 0.048 | 0.630 ± 0.025 | 0.673 ± 0.039 | 0.678 ± 0.032 | 0.651 ± 0.034 |
| mantis_clf | 0.584 ± 0.085 | — | — | — | — | — | — |

#### smoothed@rspf — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.557 ± 0.071 | 0.623 ± 0.054 | 0.604 ± 0.028 | 0.634 ± 0.042 | 0.642 ± 0.056 | 0.666 ± 0.046 | 0.675 ± 0.036 |
| catboost | 0.590 ± 0.064 | 0.581 ± 0.061 | 0.633 ± 0.078 | 0.655 ± 0.093 | 0.604 ± 0.092 | 0.669 ± 0.059 | 0.667 ± 0.050 |
| rnn | 0.519 ± 0.086 | 0.513 ± 0.097 | 0.542 ± 0.125 | 0.543 ± 0.096 | 0.572 ± 0.115 | 0.647 ± 0.084 | 0.652 ± 0.051 |
| lstm | 0.537 ± 0.107 | 0.607 ± 0.018 | 0.656 ± 0.081 | 0.574 ± 0.055 | 0.605 ± 0.049 | 0.657 ± 0.070 | 0.652 ± 0.040 |
| mantis_clf | 0.542 ± 0.052 | — | — | — | — | — | — |

#### smoothed@anrewma+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.527 ± 0.055 | 0.571 ± 0.078 | 0.562 ± 0.066 | 0.569 ± 0.088 | 0.612 ± 0.017 | 0.625 ± 0.071 | 0.560 ± 0.073 |
| catboost | 0.501 ± 0.041 | 0.541 ± 0.055 | 0.559 ± 0.043 | 0.555 ± 0.075 | 0.596 ± 0.037 | 0.638 ± 0.038 | 0.554 ± 0.069 |
| rnn | 0.634 ± 0.066 | 0.647 ± 0.071 | 0.646 ± 0.018 | 0.660 ± 0.036 | 0.643 ± 0.038 | 0.686 ± 0.056 | 0.629 ± 0.052 |
| lstm | 0.593 ± 0.063 | 0.604 ± 0.043 | 0.599 ± 0.044 | 0.667 ± 0.029 | 0.663 ± 0.024 | 0.688 ± 0.044 | 0.636 ± 0.056 |

#### smoothed@anrewma+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.456 ± 0.063 | 0.434 ± 0.087 | 0.522 ± 0.084 | 0.498 ± 0.081 | 0.533 ± 0.036 | 0.525 ± 0.064 | 0.587 ± 0.060 |
| catboost | 0.443 ± 0.081 | 0.412 ± 0.068 | 0.518 ± 0.104 | 0.514 ± 0.027 | 0.517 ± 0.036 | 0.581 ± 0.074 | 0.578 ± 0.098 |
| rnn | 0.490 ± 0.029 | 0.534 ± 0.087 | 0.519 ± 0.113 | 0.540 ± 0.096 | 0.539 ± 0.093 | 0.571 ± 0.083 | 0.549 ± 0.085 |
| lstm | 0.517 ± 0.058 | 0.562 ± 0.064 | 0.600 ± 0.030 | 0.554 ± 0.099 | 0.535 ± 0.046 | 0.588 ± 0.091 | 0.541 ± 0.099 |

#### smoothed@ctimm+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.585 ± 0.086 | 0.603 ± 0.034 | 0.613 ± 0.054 | 0.582 ± 0.087 | 0.609 ± 0.042 | 0.634 ± 0.056 | 0.538 ± 0.057 |
| catboost | 0.582 ± 0.070 | 0.617 ± 0.056 | 0.616 ± 0.043 | 0.611 ± 0.063 | 0.629 ± 0.012 | 0.629 ± 0.055 | 0.554 ± 0.065 |
| rnn | 0.644 ± 0.051 | 0.660 ± 0.055 | 0.648 ± 0.039 | 0.637 ± 0.014 | 0.677 ± 0.028 | 0.690 ± 0.031 | 0.626 ± 0.045 |
| lstm | 0.629 ± 0.082 | 0.648 ± 0.059 | 0.659 ± 0.036 | 0.656 ± 0.046 | 0.663 ± 0.024 | 0.682 ± 0.047 | 0.630 ± 0.051 |

#### smoothed@ctimm+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.440 ± 0.090 | 0.444 ± 0.037 | 0.461 ± 0.095 | 0.569 ± 0.140 | 0.505 ± 0.093 | 0.480 ± 0.049 | 0.527 ± 0.105 |
| catboost | 0.438 ± 0.067 | 0.435 ± 0.073 | 0.486 ± 0.071 | 0.569 ± 0.056 | 0.444 ± 0.090 | 0.501 ± 0.083 | 0.573 ± 0.038 |
| rnn | 0.479 ± 0.036 | 0.513 ± 0.092 | 0.541 ± 0.072 | 0.528 ± 0.111 | 0.560 ± 0.086 | 0.584 ± 0.067 | 0.565 ± 0.075 |
| lstm | 0.527 ± 0.052 | 0.571 ± 0.075 | 0.633 ± 0.033 | 0.557 ± 0.081 | 0.569 ± 0.055 | 0.593 ± 0.084 | 0.556 ± 0.063 |

#### smoothed@gammadglm+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.611 ± 0.051 | 0.621 ± 0.043 | 0.612 ± 0.053 | 0.609 ± 0.048 | 0.592 ± 0.034 | 0.632 ± 0.059 | 0.581 ± 0.045 |
| catboost | 0.602 ± 0.061 | 0.634 ± 0.030 | 0.600 ± 0.085 | 0.579 ± 0.055 | 0.630 ± 0.045 | 0.620 ± 0.036 | 0.561 ± 0.016 |
| rnn | 0.616 ± 0.074 | 0.650 ± 0.067 | 0.648 ± 0.047 | 0.612 ± 0.052 | 0.640 ± 0.043 | 0.648 ± 0.036 | 0.630 ± 0.029 |
| lstm | 0.594 ± 0.059 | 0.634 ± 0.050 | 0.654 ± 0.039 | 0.643 ± 0.021 | 0.639 ± 0.044 | 0.656 ± 0.036 | 0.624 ± 0.034 |

#### smoothed@gammadglm+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.538 ± 0.091 | 0.547 ± 0.103 | 0.611 ± 0.113 | 0.598 ± 0.081 | 0.548 ± 0.053 | 0.569 ± 0.036 | 0.518 ± 0.072 |
| catboost | 0.492 ± 0.060 | 0.505 ± 0.066 | 0.609 ± 0.086 | 0.557 ± 0.083 | 0.532 ± 0.101 | 0.592 ± 0.029 | 0.549 ± 0.038 |
| rnn | 0.522 ± 0.033 | 0.540 ± 0.051 | 0.571 ± 0.064 | 0.573 ± 0.121 | 0.570 ± 0.097 | 0.623 ± 0.054 | 0.540 ± 0.056 |
| lstm | 0.501 ± 0.041 | 0.571 ± 0.040 | 0.614 ± 0.053 | 0.620 ± 0.121 | 0.604 ± 0.062 | 0.634 ± 0.065 | 0.557 ± 0.067 |

#### smoothed@gpssm+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.588 ± 0.050 | 0.550 ± 0.076 | 0.506 ± 0.128 | 0.572 ± 0.073 | 0.534 ± 0.032 | 0.615 ± 0.052 | 0.603 ± 0.067 |
| catboost | 0.552 ± 0.063 | 0.564 ± 0.052 | 0.537 ± 0.065 | 0.603 ± 0.068 | 0.596 ± 0.020 | 0.598 ± 0.044 | 0.621 ± 0.077 |
| rnn | 0.599 ± 0.044 | 0.592 ± 0.048 | 0.636 ± 0.046 | 0.606 ± 0.032 | 0.622 ± 0.032 | 0.652 ± 0.017 | 0.656 ± 0.029 |
| lstm | 0.557 ± 0.048 | 0.575 ± 0.082 | 0.609 ± 0.082 | 0.600 ± 0.044 | 0.642 ± 0.032 | 0.658 ± 0.034 | 0.653 ± 0.033 |

#### smoothed@gpssm+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.547 ± 0.090 | 0.494 ± 0.076 | 0.500 ± 0.090 | 0.554 ± 0.039 | 0.490 ± 0.072 | 0.547 ± 0.061 | 0.547 ± 0.063 |
| catboost | 0.495 ± 0.063 | 0.547 ± 0.045 | 0.453 ± 0.051 | 0.551 ± 0.063 | 0.506 ± 0.080 | 0.597 ± 0.071 | 0.596 ± 0.056 |
| rnn | 0.500 ± 0.045 | 0.523 ± 0.067 | 0.537 ± 0.085 | 0.537 ± 0.076 | 0.515 ± 0.072 | 0.640 ± 0.111 | 0.615 ± 0.104 |
| lstm | 0.500 ± 0.051 | 0.533 ± 0.068 | 0.595 ± 0.059 | 0.512 ± 0.075 | 0.552 ± 0.057 | 0.640 ± 0.107 | 0.581 ± 0.083 |

#### smoothed@hrkf+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.623 ± 0.034 | 0.662 ± 0.042 | 0.655 ± 0.054 | 0.606 ± 0.055 | 0.611 ± 0.046 | 0.602 ± 0.056 | 0.556 ± 0.063 |
| catboost | 0.588 ± 0.052 | 0.621 ± 0.031 | 0.639 ± 0.089 | 0.578 ± 0.051 | 0.628 ± 0.045 | 0.593 ± 0.047 | 0.560 ± 0.041 |
| rnn | 0.640 ± 0.067 | 0.669 ± 0.037 | 0.683 ± 0.062 | 0.662 ± 0.028 | 0.681 ± 0.038 | 0.659 ± 0.025 | 0.632 ± 0.044 |
| lstm | 0.612 ± 0.074 | 0.645 ± 0.038 | 0.634 ± 0.058 | 0.674 ± 0.025 | 0.666 ± 0.022 | 0.677 ± 0.019 | 0.637 ± 0.046 |

#### smoothed@hrkf+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.439 ± 0.061 | 0.519 ± 0.084 | 0.470 ± 0.077 | 0.593 ± 0.044 | 0.571 ± 0.040 | 0.573 ± 0.113 | 0.544 ± 0.091 |
| catboost | 0.465 ± 0.095 | 0.443 ± 0.071 | 0.534 ± 0.052 | 0.525 ± 0.077 | 0.555 ± 0.032 | 0.579 ± 0.067 | 0.559 ± 0.082 |
| rnn | 0.497 ± 0.036 | 0.535 ± 0.088 | 0.559 ± 0.080 | 0.580 ± 0.096 | 0.557 ± 0.047 | 0.624 ± 0.033 | 0.548 ± 0.055 |
| lstm | 0.478 ± 0.048 | 0.542 ± 0.007 | 0.569 ± 0.022 | 0.575 ± 0.093 | 0.590 ± 0.044 | 0.647 ± 0.035 | 0.544 ± 0.060 |

#### smoothed@kim+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.611 ± 0.086 | 0.622 ± 0.060 | 0.622 ± 0.046 | 0.584 ± 0.053 | 0.631 ± 0.046 | 0.647 ± 0.045 | 0.588 ± 0.054 |
| catboost | 0.612 ± 0.071 | 0.628 ± 0.077 | 0.650 ± 0.042 | 0.581 ± 0.067 | 0.636 ± 0.075 | 0.641 ± 0.065 | 0.574 ± 0.072 |
| rnn | 0.629 ± 0.052 | 0.650 ± 0.045 | 0.660 ± 0.031 | 0.633 ± 0.043 | 0.667 ± 0.012 | 0.710 ± 0.029 | 0.643 ± 0.045 |
| lstm | 0.624 ± 0.087 | 0.657 ± 0.061 | 0.621 ± 0.083 | 0.629 ± 0.042 | 0.676 ± 0.016 | 0.696 ± 0.037 | 0.654 ± 0.044 |

#### smoothed@kim+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.469 ± 0.080 | 0.516 ± 0.063 | 0.480 ± 0.096 | 0.557 ± 0.077 | 0.570 ± 0.043 | 0.494 ± 0.085 | 0.529 ± 0.081 |
| catboost | 0.398 ± 0.092 | 0.466 ± 0.082 | 0.493 ± 0.109 | 0.504 ± 0.074 | 0.505 ± 0.034 | 0.526 ± 0.081 | 0.595 ± 0.026 |
| rnn | 0.470 ± 0.020 | 0.543 ± 0.060 | 0.538 ± 0.059 | 0.546 ± 0.087 | 0.586 ± 0.071 | 0.588 ± 0.078 | 0.524 ± 0.034 |
| lstm | 0.509 ± 0.065 | 0.598 ± 0.067 | 0.616 ± 0.063 | 0.575 ± 0.069 | 0.577 ± 0.076 | 0.597 ± 0.079 | 0.530 ± 0.035 |

#### smoothed@krlst+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.562 ± 0.091 | 0.597 ± 0.055 | 0.636 ± 0.055 | 0.564 ± 0.075 | 0.575 ± 0.067 | 0.636 ± 0.049 | 0.563 ± 0.040 |
| catboost | 0.601 ± 0.073 | 0.599 ± 0.053 | 0.633 ± 0.061 | 0.560 ± 0.075 | 0.559 ± 0.076 | 0.634 ± 0.057 | 0.559 ± 0.078 |
| rnn | 0.670 ± 0.058 | 0.649 ± 0.052 | 0.670 ± 0.047 | 0.654 ± 0.027 | 0.661 ± 0.044 | 0.698 ± 0.031 | 0.627 ± 0.057 |
| lstm | 0.621 ± 0.032 | 0.652 ± 0.060 | 0.669 ± 0.055 | 0.641 ± 0.046 | 0.659 ± 0.048 | 0.683 ± 0.034 | 0.636 ± 0.055 |

#### smoothed@krlst+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.445 ± 0.072 | 0.458 ± 0.062 | 0.462 ± 0.049 | 0.542 ± 0.075 | 0.500 ± 0.063 | 0.475 ± 0.092 | 0.582 ± 0.052 |
| catboost | 0.454 ± 0.056 | 0.428 ± 0.091 | 0.447 ± 0.034 | 0.526 ± 0.043 | 0.508 ± 0.052 | 0.535 ± 0.089 | 0.571 ± 0.063 |
| rnn | 0.503 ± 0.036 | 0.536 ± 0.106 | 0.543 ± 0.094 | 0.546 ± 0.104 | 0.565 ± 0.072 | 0.582 ± 0.079 | 0.560 ± 0.054 |
| lstm | 0.533 ± 0.082 | 0.542 ± 0.068 | 0.631 ± 0.057 | 0.562 ± 0.104 | 0.572 ± 0.062 | 0.578 ± 0.053 | 0.530 ± 0.056 |

#### smoothed@logmhw+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.602 ± 0.056 | 0.599 ± 0.085 | 0.618 ± 0.063 | 0.596 ± 0.049 | 0.649 ± 0.032 | 0.597 ± 0.043 | 0.540 ± 0.062 |
| catboost | 0.577 ± 0.082 | 0.594 ± 0.048 | 0.609 ± 0.034 | 0.576 ± 0.041 | 0.608 ± 0.056 | 0.593 ± 0.036 | 0.522 ± 0.074 |
| rnn | 0.642 ± 0.062 | 0.619 ± 0.095 | 0.638 ± 0.035 | 0.624 ± 0.041 | 0.674 ± 0.029 | 0.708 ± 0.047 | 0.632 ± 0.059 |
| lstm | 0.619 ± 0.079 | 0.630 ± 0.049 | 0.656 ± 0.046 | 0.672 ± 0.026 | 0.685 ± 0.028 | 0.692 ± 0.058 | 0.634 ± 0.058 |

#### smoothed@logmhw+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.504 ± 0.062 | 0.497 ± 0.101 | 0.535 ± 0.040 | 0.551 ± 0.081 | 0.559 ± 0.040 | 0.521 ± 0.080 | 0.515 ± 0.111 |
| catboost | 0.454 ± 0.074 | 0.439 ± 0.072 | 0.511 ± 0.061 | 0.527 ± 0.064 | 0.544 ± 0.056 | 0.526 ± 0.035 | 0.570 ± 0.121 |
| rnn | 0.490 ± 0.057 | 0.528 ± 0.078 | 0.531 ± 0.048 | 0.538 ± 0.086 | 0.537 ± 0.097 | 0.623 ± 0.107 | 0.577 ± 0.067 |
| lstm | 0.573 ± 0.060 | 0.601 ± 0.070 | 0.607 ± 0.050 | 0.605 ± 0.099 | 0.573 ± 0.093 | 0.606 ± 0.093 | 0.568 ± 0.087 |

#### smoothed@ossa+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.574 ± 0.028 | 0.557 ± 0.023 | 0.582 ± 0.047 | 0.621 ± 0.034 | 0.615 ± 0.071 | 0.622 ± 0.052 | 0.543 ± 0.038 |
| catboost | 0.583 ± 0.050 | 0.565 ± 0.066 | 0.586 ± 0.059 | 0.639 ± 0.039 | 0.630 ± 0.043 | 0.627 ± 0.064 | 0.552 ± 0.053 |
| rnn | 0.602 ± 0.046 | 0.627 ± 0.066 | 0.614 ± 0.043 | 0.643 ± 0.051 | 0.650 ± 0.062 | 0.669 ± 0.047 | 0.606 ± 0.040 |
| lstm | 0.614 ± 0.057 | 0.584 ± 0.053 | 0.624 ± 0.033 | 0.653 ± 0.031 | 0.641 ± 0.059 | 0.649 ± 0.047 | 0.605 ± 0.056 |

#### smoothed@ossa+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.403 ± 0.056 | 0.466 ± 0.072 | 0.494 ± 0.040 | 0.560 ± 0.052 | 0.452 ± 0.055 | 0.525 ± 0.103 | 0.606 ± 0.091 |
| catboost | 0.465 ± 0.050 | 0.407 ± 0.077 | 0.515 ± 0.027 | 0.553 ± 0.086 | 0.461 ± 0.037 | 0.523 ± 0.060 | 0.607 ± 0.071 |
| rnn | 0.464 ± 0.066 | 0.535 ± 0.072 | 0.533 ± 0.088 | 0.522 ± 0.100 | 0.545 ± 0.103 | 0.621 ± 0.076 | 0.565 ± 0.079 |
| lstm | 0.529 ± 0.036 | 0.531 ± 0.046 | 0.601 ± 0.052 | 0.539 ± 0.084 | 0.578 ± 0.073 | 0.607 ± 0.065 | 0.562 ± 0.085 |

#### smoothed@rspf+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.589 ± 0.027 | 0.581 ± 0.068 | 0.550 ± 0.056 | 0.603 ± 0.074 | 0.632 ± 0.061 | 0.654 ± 0.055 | 0.566 ± 0.055 |
| catboost | 0.589 ± 0.069 | 0.534 ± 0.078 | 0.565 ± 0.075 | 0.633 ± 0.064 | 0.638 ± 0.049 | 0.646 ± 0.062 | 0.592 ± 0.033 |
| rnn | 0.628 ± 0.072 | 0.651 ± 0.053 | 0.643 ± 0.030 | 0.677 ± 0.025 | 0.689 ± 0.024 | 0.706 ± 0.016 | 0.631 ± 0.027 |
| lstm | 0.637 ± 0.051 | 0.629 ± 0.061 | 0.652 ± 0.033 | 0.683 ± 0.025 | 0.688 ± 0.027 | 0.693 ± 0.028 | 0.623 ± 0.033 |

#### smoothed@rspf+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.555 ± 0.077 | 0.529 ± 0.090 | 0.523 ± 0.092 | 0.562 ± 0.024 | 0.612 ± 0.075 | 0.580 ± 0.117 | 0.576 ± 0.068 |
| catboost | 0.498 ± 0.070 | 0.524 ± 0.108 | 0.533 ± 0.105 | 0.504 ± 0.088 | 0.544 ± 0.077 | 0.567 ± 0.132 | 0.627 ± 0.042 |
| rnn | 0.475 ± 0.027 | 0.525 ± 0.055 | 0.566 ± 0.086 | 0.526 ± 0.096 | 0.548 ± 0.078 | 0.587 ± 0.085 | 0.599 ± 0.054 |
| lstm | 0.552 ± 0.045 | 0.573 ± 0.089 | 0.620 ± 0.087 | 0.551 ± 0.087 | 0.546 ± 0.057 | 0.571 ± 0.072 | 0.609 ± 0.075 |

#### smoothed@anrewma+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.564 ± 0.044 | 0.585 ± 0.053 | 0.621 ± 0.046 | 0.622 ± 0.034 | 0.662 ± 0.040 | 0.645 ± 0.049 | 0.655 ± 0.025 |
| catboost | 0.581 ± 0.047 | 0.538 ± 0.053 | 0.611 ± 0.040 | 0.622 ± 0.076 | 0.664 ± 0.067 | 0.626 ± 0.044 | 0.644 ± 0.037 |
| rnn | 0.615 ± 0.061 | 0.635 ± 0.044 | 0.634 ± 0.037 | 0.647 ± 0.044 | 0.643 ± 0.038 | 0.689 ± 0.029 | 0.633 ± 0.026 |
| lstm | 0.567 ± 0.064 | 0.621 ± 0.054 | 0.614 ± 0.045 | 0.644 ± 0.031 | 0.644 ± 0.035 | 0.688 ± 0.039 | 0.633 ± 0.024 |

#### smoothed@anrewma+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.521 ± 0.057 | 0.472 ± 0.066 | 0.596 ± 0.094 | 0.544 ± 0.040 | 0.557 ± 0.077 | 0.519 ± 0.103 | 0.526 ± 0.063 |
| catboost | 0.533 ± 0.055 | 0.503 ± 0.100 | 0.561 ± 0.094 | 0.552 ± 0.110 | 0.535 ± 0.075 | 0.529 ± 0.076 | 0.514 ± 0.051 |
| rnn | 0.472 ± 0.066 | 0.528 ± 0.080 | 0.574 ± 0.070 | 0.529 ± 0.092 | 0.562 ± 0.102 | 0.585 ± 0.093 | 0.628 ± 0.079 |
| lstm | 0.538 ± 0.043 | 0.548 ± 0.062 | 0.634 ± 0.072 | 0.574 ± 0.100 | 0.575 ± 0.060 | 0.597 ± 0.090 | 0.602 ± 0.101 |

#### smoothed@ctimm+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.557 ± 0.046 | 0.566 ± 0.045 | 0.633 ± 0.044 | 0.591 ± 0.058 | 0.609 ± 0.066 | 0.599 ± 0.038 | 0.598 ± 0.033 |
| catboost | 0.562 ± 0.031 | 0.557 ± 0.013 | 0.653 ± 0.020 | 0.626 ± 0.082 | 0.636 ± 0.056 | 0.618 ± 0.073 | 0.589 ± 0.029 |
| rnn | 0.620 ± 0.041 | 0.632 ± 0.036 | 0.616 ± 0.032 | 0.664 ± 0.015 | 0.647 ± 0.026 | 0.684 ± 0.024 | 0.654 ± 0.014 |
| lstm | 0.601 ± 0.072 | 0.612 ± 0.054 | 0.608 ± 0.043 | 0.669 ± 0.021 | 0.646 ± 0.027 | 0.694 ± 0.025 | 0.635 ± 0.039 |

#### smoothed@ctimm+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.458 ± 0.035 | 0.511 ± 0.089 | 0.578 ± 0.053 | 0.514 ± 0.075 | 0.570 ± 0.102 | 0.500 ± 0.032 | 0.595 ± 0.082 |
| catboost | 0.459 ± 0.049 | 0.551 ± 0.147 | 0.602 ± 0.057 | 0.463 ± 0.056 | 0.575 ± 0.052 | 0.510 ± 0.068 | 0.603 ± 0.081 |
| rnn | 0.486 ± 0.070 | 0.527 ± 0.057 | 0.611 ± 0.078 | 0.540 ± 0.091 | 0.537 ± 0.104 | 0.601 ± 0.088 | 0.592 ± 0.085 |
| lstm | 0.542 ± 0.040 | 0.569 ± 0.069 | 0.632 ± 0.057 | 0.560 ± 0.058 | 0.531 ± 0.057 | 0.607 ± 0.099 | 0.587 ± 0.102 |

#### smoothed@gammadglm+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.535 ± 0.030 | 0.596 ± 0.065 | 0.649 ± 0.031 | 0.593 ± 0.027 | 0.606 ± 0.010 | 0.618 ± 0.032 | 0.552 ± 0.068 |
| catboost | 0.546 ± 0.040 | 0.593 ± 0.081 | 0.632 ± 0.022 | 0.596 ± 0.083 | 0.608 ± 0.030 | 0.600 ± 0.024 | 0.560 ± 0.042 |
| rnn | 0.579 ± 0.055 | 0.605 ± 0.034 | 0.607 ± 0.039 | 0.625 ± 0.039 | 0.652 ± 0.074 | 0.666 ± 0.034 | 0.636 ± 0.031 |
| lstm | 0.584 ± 0.039 | 0.626 ± 0.062 | 0.603 ± 0.064 | 0.618 ± 0.053 | 0.663 ± 0.070 | 0.654 ± 0.037 | 0.643 ± 0.019 |

#### smoothed@gammadglm+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.452 ± 0.055 | 0.499 ± 0.075 | 0.585 ± 0.085 | 0.530 ± 0.085 | 0.576 ± 0.044 | 0.544 ± 0.054 | 0.484 ± 0.064 |
| catboost | 0.454 ± 0.074 | 0.500 ± 0.029 | 0.587 ± 0.069 | 0.533 ± 0.086 | 0.624 ± 0.064 | 0.501 ± 0.100 | 0.453 ± 0.085 |
| rnn | 0.520 ± 0.056 | 0.572 ± 0.075 | 0.589 ± 0.084 | 0.562 ± 0.094 | 0.596 ± 0.105 | 0.617 ± 0.091 | 0.546 ± 0.059 |
| lstm | 0.525 ± 0.067 | 0.595 ± 0.053 | 0.650 ± 0.066 | 0.592 ± 0.114 | 0.583 ± 0.048 | 0.632 ± 0.102 | 0.556 ± 0.069 |

#### smoothed@gpssm+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.567 ± 0.083 | 0.570 ± 0.104 | 0.608 ± 0.081 | 0.561 ± 0.054 | 0.620 ± 0.042 | 0.638 ± 0.036 | 0.575 ± 0.056 |
| catboost | 0.575 ± 0.057 | 0.571 ± 0.041 | 0.622 ± 0.071 | 0.520 ± 0.067 | 0.602 ± 0.032 | 0.658 ± 0.038 | 0.557 ± 0.061 |
| rnn | 0.637 ± 0.041 | 0.620 ± 0.041 | 0.625 ± 0.030 | 0.615 ± 0.034 | 0.628 ± 0.003 | 0.648 ± 0.044 | 0.656 ± 0.028 |
| lstm | 0.567 ± 0.054 | 0.610 ± 0.057 | 0.629 ± 0.050 | 0.644 ± 0.046 | 0.632 ± 0.041 | 0.671 ± 0.035 | 0.663 ± 0.034 |

#### smoothed@gpssm+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.455 ± 0.056 | 0.529 ± 0.061 | 0.553 ± 0.080 | 0.548 ± 0.100 | 0.576 ± 0.083 | 0.499 ± 0.060 | 0.589 ± 0.034 |
| catboost | 0.409 ± 0.033 | 0.511 ± 0.031 | 0.562 ± 0.094 | 0.566 ± 0.060 | 0.588 ± 0.052 | 0.461 ± 0.058 | 0.575 ± 0.041 |
| rnn | 0.494 ± 0.038 | 0.558 ± 0.095 | 0.561 ± 0.091 | 0.540 ± 0.082 | 0.522 ± 0.090 | 0.597 ± 0.047 | 0.567 ± 0.068 |
| lstm | 0.516 ± 0.072 | 0.560 ± 0.074 | 0.639 ± 0.064 | 0.560 ± 0.106 | 0.520 ± 0.054 | 0.599 ± 0.082 | 0.550 ± 0.109 |

#### smoothed@hrkf+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.524 ± 0.046 | 0.605 ± 0.068 | 0.632 ± 0.037 | 0.648 ± 0.021 | 0.593 ± 0.036 | 0.613 ± 0.022 | 0.560 ± 0.047 |
| catboost | 0.538 ± 0.046 | 0.637 ± 0.072 | 0.618 ± 0.036 | 0.654 ± 0.037 | 0.590 ± 0.039 | 0.618 ± 0.045 | 0.596 ± 0.029 |
| rnn | 0.633 ± 0.044 | 0.610 ± 0.025 | 0.627 ± 0.055 | 0.672 ± 0.012 | 0.658 ± 0.024 | 0.686 ± 0.018 | 0.608 ± 0.034 |
| lstm | 0.586 ± 0.061 | 0.625 ± 0.072 | 0.632 ± 0.075 | 0.667 ± 0.050 | 0.654 ± 0.046 | 0.681 ± 0.016 | 0.623 ± 0.039 |

#### smoothed@hrkf+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.531 ± 0.079 | 0.516 ± 0.055 | 0.649 ± 0.034 | 0.596 ± 0.084 | 0.570 ± 0.060 | 0.522 ± 0.073 | 0.464 ± 0.059 |
| catboost | 0.518 ± 0.111 | 0.511 ± 0.063 | 0.662 ± 0.014 | 0.568 ± 0.031 | 0.534 ± 0.065 | 0.506 ± 0.079 | 0.452 ± 0.076 |
| rnn | 0.518 ± 0.038 | 0.533 ± 0.035 | 0.604 ± 0.074 | 0.537 ± 0.072 | 0.540 ± 0.088 | 0.617 ± 0.080 | 0.504 ± 0.056 |
| lstm | 0.530 ± 0.075 | 0.558 ± 0.059 | 0.658 ± 0.028 | 0.570 ± 0.095 | 0.533 ± 0.039 | 0.617 ± 0.082 | 0.501 ± 0.073 |

#### smoothed@kim+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.552 ± 0.082 | 0.600 ± 0.041 | 0.628 ± 0.042 | 0.654 ± 0.050 | 0.639 ± 0.042 | 0.667 ± 0.042 | 0.638 ± 0.089 |
| catboost | 0.557 ± 0.073 | 0.627 ± 0.059 | 0.620 ± 0.035 | 0.646 ± 0.036 | 0.617 ± 0.060 | 0.633 ± 0.062 | 0.599 ± 0.073 |
| rnn | 0.635 ± 0.029 | 0.634 ± 0.042 | 0.633 ± 0.016 | 0.662 ± 0.034 | 0.632 ± 0.028 | 0.681 ± 0.048 | 0.680 ± 0.019 |
| lstm | 0.563 ± 0.081 | 0.620 ± 0.073 | 0.617 ± 0.045 | 0.670 ± 0.031 | 0.646 ± 0.043 | 0.684 ± 0.039 | 0.678 ± 0.022 |

#### smoothed@kim+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.489 ± 0.061 | 0.507 ± 0.074 | 0.585 ± 0.073 | 0.557 ± 0.064 | 0.536 ± 0.090 | 0.607 ± 0.054 | 0.543 ± 0.064 |
| catboost | 0.515 ± 0.143 | 0.560 ± 0.094 | 0.594 ± 0.048 | 0.597 ± 0.046 | 0.573 ± 0.113 | 0.551 ± 0.080 | 0.557 ± 0.037 |
| rnn | 0.486 ± 0.044 | 0.530 ± 0.037 | 0.602 ± 0.069 | 0.552 ± 0.109 | 0.538 ± 0.098 | 0.614 ± 0.071 | 0.596 ± 0.053 |
| lstm | 0.537 ± 0.087 | 0.564 ± 0.072 | 0.648 ± 0.059 | 0.597 ± 0.064 | 0.532 ± 0.049 | 0.613 ± 0.086 | 0.566 ± 0.089 |

#### smoothed@krlst+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.595 ± 0.025 | 0.573 ± 0.045 | 0.613 ± 0.053 | 0.609 ± 0.077 | 0.596 ± 0.066 | 0.632 ± 0.044 | 0.616 ± 0.038 |
| catboost | 0.563 ± 0.014 | 0.621 ± 0.039 | 0.616 ± 0.047 | 0.652 ± 0.043 | 0.611 ± 0.059 | 0.633 ± 0.052 | 0.591 ± 0.045 |
| rnn | 0.619 ± 0.021 | 0.624 ± 0.060 | 0.623 ± 0.033 | 0.663 ± 0.025 | 0.655 ± 0.036 | 0.682 ± 0.037 | 0.639 ± 0.026 |
| lstm | 0.596 ± 0.086 | 0.642 ± 0.059 | 0.614 ± 0.034 | 0.649 ± 0.047 | 0.640 ± 0.051 | 0.692 ± 0.035 | 0.635 ± 0.019 |

#### smoothed@krlst+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.517 ± 0.037 | 0.481 ± 0.032 | 0.586 ± 0.050 | 0.557 ± 0.043 | 0.534 ± 0.093 | 0.496 ± 0.087 | 0.534 ± 0.062 |
| catboost | 0.549 ± 0.094 | 0.491 ± 0.040 | 0.581 ± 0.071 | 0.576 ± 0.083 | 0.542 ± 0.077 | 0.523 ± 0.068 | 0.535 ± 0.062 |
| rnn | 0.481 ± 0.069 | 0.553 ± 0.064 | 0.618 ± 0.062 | 0.535 ± 0.103 | 0.548 ± 0.110 | 0.619 ± 0.075 | 0.615 ± 0.064 |
| lstm | 0.532 ± 0.055 | 0.556 ± 0.041 | 0.650 ± 0.042 | 0.539 ± 0.059 | 0.552 ± 0.065 | 0.616 ± 0.090 | 0.612 ± 0.086 |

#### smoothed@logmhw+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.599 ± 0.054 | 0.604 ± 0.044 | 0.661 ± 0.034 | 0.650 ± 0.049 | 0.609 ± 0.061 | 0.609 ± 0.043 | 0.621 ± 0.025 |
| catboost | 0.606 ± 0.019 | 0.618 ± 0.070 | 0.660 ± 0.019 | 0.692 ± 0.071 | 0.594 ± 0.048 | 0.636 ± 0.056 | 0.604 ± 0.038 |
| rnn | 0.629 ± 0.028 | 0.630 ± 0.051 | 0.635 ± 0.039 | 0.683 ± 0.052 | 0.642 ± 0.027 | 0.700 ± 0.033 | 0.645 ± 0.023 |
| lstm | 0.609 ± 0.056 | 0.629 ± 0.045 | 0.630 ± 0.063 | 0.702 ± 0.035 | 0.652 ± 0.019 | 0.691 ± 0.035 | 0.648 ± 0.011 |

#### smoothed@logmhw+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.486 ± 0.064 | 0.507 ± 0.067 | 0.572 ± 0.101 | 0.547 ± 0.094 | 0.511 ± 0.091 | 0.522 ± 0.108 | 0.570 ± 0.036 |
| catboost | 0.537 ± 0.117 | 0.435 ± 0.096 | 0.546 ± 0.108 | 0.565 ± 0.102 | 0.473 ± 0.142 | 0.554 ± 0.076 | 0.551 ± 0.048 |
| rnn | 0.460 ± 0.053 | 0.527 ± 0.050 | 0.570 ± 0.080 | 0.547 ± 0.076 | 0.493 ± 0.100 | 0.618 ± 0.096 | 0.641 ± 0.064 |
| lstm | 0.525 ± 0.082 | 0.562 ± 0.057 | 0.670 ± 0.072 | 0.603 ± 0.058 | 0.497 ± 0.062 | 0.617 ± 0.102 | 0.617 ± 0.075 |

#### smoothed@ossa+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.578 ± 0.037 | 0.627 ± 0.046 | 0.637 ± 0.066 | 0.653 ± 0.064 | 0.615 ± 0.049 | 0.622 ± 0.046 | 0.588 ± 0.035 |
| catboost | 0.559 ± 0.045 | 0.603 ± 0.056 | 0.604 ± 0.046 | 0.650 ± 0.038 | 0.588 ± 0.055 | 0.629 ± 0.016 | 0.621 ± 0.021 |
| rnn | 0.627 ± 0.031 | 0.615 ± 0.073 | 0.622 ± 0.042 | 0.660 ± 0.011 | 0.646 ± 0.021 | 0.664 ± 0.037 | 0.655 ± 0.035 |
| lstm | 0.596 ± 0.050 | 0.628 ± 0.025 | 0.626 ± 0.054 | 0.662 ± 0.027 | 0.643 ± 0.041 | 0.671 ± 0.033 | 0.653 ± 0.031 |

#### smoothed@ossa+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.485 ± 0.030 | 0.565 ± 0.017 | 0.593 ± 0.074 | 0.522 ± 0.065 | 0.453 ± 0.104 | 0.535 ± 0.063 | 0.556 ± 0.073 |
| catboost | 0.493 ± 0.070 | 0.575 ± 0.118 | 0.586 ± 0.054 | 0.537 ± 0.047 | 0.495 ± 0.110 | 0.558 ± 0.080 | 0.593 ± 0.071 |
| rnn | 0.498 ± 0.036 | 0.570 ± 0.068 | 0.584 ± 0.093 | 0.551 ± 0.090 | 0.534 ± 0.114 | 0.637 ± 0.057 | 0.595 ± 0.063 |
| lstm | 0.544 ± 0.095 | 0.596 ± 0.068 | 0.669 ± 0.070 | 0.556 ± 0.098 | 0.534 ± 0.073 | 0.628 ± 0.083 | 0.583 ± 0.084 |

#### smoothed@rspf+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.587 ± 0.019 | 0.579 ± 0.074 | 0.593 ± 0.049 | 0.628 ± 0.061 | 0.650 ± 0.050 | 0.594 ± 0.063 | 0.632 ± 0.028 |
| catboost | 0.587 ± 0.029 | 0.600 ± 0.068 | 0.575 ± 0.053 | 0.614 ± 0.054 | 0.638 ± 0.048 | 0.627 ± 0.037 | 0.611 ± 0.040 |
| rnn | 0.642 ± 0.060 | 0.648 ± 0.040 | 0.660 ± 0.044 | 0.664 ± 0.042 | 0.679 ± 0.050 | 0.687 ± 0.040 | 0.625 ± 0.047 |
| lstm | 0.597 ± 0.066 | 0.629 ± 0.039 | 0.634 ± 0.037 | 0.688 ± 0.027 | 0.667 ± 0.061 | 0.695 ± 0.039 | 0.637 ± 0.046 |

#### smoothed@rspf+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.554 ± 0.063 | 0.519 ± 0.073 | 0.563 ± 0.034 | 0.548 ± 0.032 | 0.557 ± 0.099 | 0.577 ± 0.079 | 0.575 ± 0.061 |
| catboost | 0.535 ± 0.077 | 0.581 ± 0.087 | 0.563 ± 0.042 | 0.561 ± 0.083 | 0.584 ± 0.087 | 0.587 ± 0.084 | 0.530 ± 0.070 |
| rnn | 0.483 ± 0.075 | 0.527 ± 0.068 | 0.585 ± 0.110 | 0.522 ± 0.056 | 0.570 ± 0.114 | 0.628 ± 0.093 | 0.614 ± 0.104 |
| lstm | 0.571 ± 0.091 | 0.553 ± 0.040 | 0.638 ± 0.061 | 0.539 ± 0.066 | 0.566 ± 0.075 | 0.628 ± 0.078 | 0.600 ± 0.114 |

### Path 3 — Raw + CPD

#### raw+cpd — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.544 ± 0.108 | 0.531 ± 0.109 | 0.519 ± 0.099 | 0.542 ± 0.103 | 0.537 ± 0.091 | 0.501 ± 0.097 | 0.473 ± 0.094 |
| catboost | 0.531 ± 0.115 | 0.537 ± 0.120 | 0.538 ± 0.131 | 0.541 ± 0.078 | 0.539 ± 0.097 | 0.540 ± 0.058 | 0.516 ± 0.095 |
| rnn | 0.640 ± 0.040 | 0.680 ± 0.018 | 0.655 ± 0.038 | 0.625 ± 0.042 | 0.655 ± 0.027 | 0.663 ± 0.043 | 0.669 ± 0.052 |
| lstm | 0.614 ± 0.106 | 0.679 ± 0.041 | 0.672 ± 0.014 | 0.644 ± 0.044 | 0.660 ± 0.044 | 0.689 ± 0.059 | 0.673 ± 0.043 |
| mantis_clf | 0.583 ± 0.060 | — | — | — | — | — | — |

#### raw+cpd — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.462 ± 0.073 | 0.518 ± 0.036 | 0.524 ± 0.062 | 0.515 ± 0.041 | 0.510 ± 0.103 | 0.539 ± 0.083 | 0.599 ± 0.081 |
| catboost | 0.441 ± 0.065 | 0.509 ± 0.047 | 0.533 ± 0.090 | 0.539 ± 0.088 | 0.547 ± 0.067 | 0.597 ± 0.092 | 0.518 ± 0.070 |
| rnn | 0.482 ± 0.130 | 0.568 ± 0.093 | 0.562 ± 0.096 | 0.586 ± 0.120 | 0.531 ± 0.096 | 0.608 ± 0.079 | 0.633 ± 0.076 |
| lstm | 0.586 ± 0.058 | 0.604 ± 0.070 | 0.648 ± 0.025 | 0.602 ± 0.079 | 0.588 ± 0.041 | 0.606 ± 0.059 | 0.636 ± 0.080 |
| mantis_clf | 0.550 ± 0.051 | — | — | — | — | — | — |

#### raw+cpd+embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.567 ± 0.103 | 0.625 ± 0.071 | 0.593 ± 0.069 | 0.570 ± 0.077 | 0.595 ± 0.017 | 0.588 ± 0.084 | 0.520 ± 0.058 |
| catboost | 0.582 ± 0.086 | 0.598 ± 0.085 | 0.592 ± 0.091 | 0.586 ± 0.052 | 0.607 ± 0.050 | 0.601 ± 0.095 | 0.530 ± 0.079 |
| rnn | 0.609 ± 0.070 | 0.655 ± 0.036 | 0.657 ± 0.071 | 0.658 ± 0.036 | 0.685 ± 0.042 | 0.688 ± 0.044 | 0.626 ± 0.051 |
| lstm | 0.652 ± 0.072 | 0.663 ± 0.059 | 0.644 ± 0.048 | 0.622 ± 0.066 | 0.674 ± 0.039 | 0.670 ± 0.037 | 0.635 ± 0.051 |

#### raw+cpd+embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.512 ± 0.070 | 0.520 ± 0.093 | 0.480 ± 0.067 | 0.534 ± 0.065 | 0.550 ± 0.104 | 0.468 ± 0.057 | 0.493 ± 0.140 |
| catboost | 0.485 ± 0.113 | 0.467 ± 0.099 | 0.526 ± 0.139 | 0.473 ± 0.072 | 0.554 ± 0.088 | 0.460 ± 0.065 | 0.497 ± 0.131 |
| rnn | 0.553 ± 0.102 | 0.586 ± 0.074 | 0.572 ± 0.116 | 0.560 ± 0.066 | 0.570 ± 0.046 | 0.579 ± 0.082 | 0.471 ± 0.087 |
| lstm | 0.601 ± 0.080 | 0.639 ± 0.039 | 0.657 ± 0.044 | 0.594 ± 0.068 | 0.613 ± 0.036 | 0.604 ± 0.091 | 0.515 ± 0.090 |

#### raw+cpd+embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.577 ± 0.047 | 0.574 ± 0.069 | 0.626 ± 0.064 | 0.655 ± 0.076 | 0.602 ± 0.091 | 0.601 ± 0.092 | 0.550 ± 0.056 |
| catboost | 0.569 ± 0.056 | 0.574 ± 0.068 | 0.644 ± 0.045 | 0.640 ± 0.087 | 0.616 ± 0.097 | 0.600 ± 0.092 | 0.546 ± 0.053 |
| rnn | 0.622 ± 0.033 | 0.635 ± 0.078 | 0.625 ± 0.034 | 0.634 ± 0.072 | 0.634 ± 0.062 | 0.674 ± 0.079 | 0.633 ± 0.016 |
| lstm | 0.600 ± 0.078 | 0.642 ± 0.043 | 0.615 ± 0.061 | 0.650 ± 0.068 | 0.641 ± 0.072 | 0.681 ± 0.071 | 0.656 ± 0.017 |

#### raw+cpd+embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.515 ± 0.022 | 0.517 ± 0.050 | 0.587 ± 0.048 | 0.602 ± 0.064 | 0.504 ± 0.101 | 0.534 ± 0.097 | 0.546 ± 0.085 |
| catboost | 0.543 ± 0.023 | 0.595 ± 0.055 | 0.659 ± 0.058 | 0.616 ± 0.064 | 0.594 ± 0.096 | 0.528 ± 0.088 | 0.584 ± 0.084 |
| rnn | 0.531 ± 0.081 | 0.544 ± 0.031 | 0.597 ± 0.055 | 0.584 ± 0.120 | 0.494 ± 0.088 | 0.571 ± 0.091 | 0.615 ± 0.081 |
| lstm | 0.580 ± 0.029 | 0.553 ± 0.050 | 0.668 ± 0.035 | 0.645 ± 0.072 | 0.558 ± 0.045 | 0.590 ± 0.081 | 0.595 ± 0.087 |

#### raw+cpd+forecast@chronos — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.544 ± 0.090 | 0.511 ± 0.096 | 0.532 ± 0.072 | 0.516 ± 0.081 | 0.517 ± 0.075 | 0.501 ± 0.068 | 0.487 ± 0.073 |
| catboost | 0.505 ± 0.127 | 0.542 ± 0.065 | 0.559 ± 0.092 | 0.518 ± 0.095 | 0.515 ± 0.095 | 0.558 ± 0.038 | 0.500 ± 0.060 |
| rnn | 0.610 ± 0.076 | 0.585 ± 0.047 | 0.589 ± 0.071 | 0.588 ± 0.079 | 0.610 ± 0.062 | 0.646 ± 0.053 | 0.644 ± 0.079 |
| lstm | 0.592 ± 0.093 | 0.655 ± 0.060 | 0.629 ± 0.059 | 0.628 ± 0.086 | 0.621 ± 0.056 | 0.670 ± 0.060 | 0.648 ± 0.072 |

#### raw+cpd+forecast@chronos — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.451 ± 0.041 | 0.502 ± 0.024 | 0.489 ± 0.082 | 0.515 ± 0.093 | 0.495 ± 0.077 | 0.526 ± 0.086 | 0.554 ± 0.036 |
| catboost | 0.475 ± 0.072 | 0.515 ± 0.044 | 0.485 ± 0.041 | 0.550 ± 0.060 | 0.562 ± 0.088 | 0.514 ± 0.051 | 0.497 ± 0.058 |
| rnn | 0.431 ± 0.116 | 0.515 ± 0.108 | 0.496 ± 0.111 | 0.521 ± 0.092 | 0.510 ± 0.099 | 0.600 ± 0.067 | 0.637 ± 0.077 |
| lstm | 0.593 ± 0.076 | 0.660 ± 0.067 | 0.656 ± 0.031 | 0.608 ± 0.087 | 0.616 ± 0.072 | 0.589 ± 0.063 | 0.620 ± 0.084 |

#### raw+cpd+forecast@timesfm — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.545 ± 0.080 | 0.511 ± 0.100 | 0.536 ± 0.091 | 0.524 ± 0.088 | 0.535 ± 0.080 | 0.505 ± 0.108 | 0.490 ± 0.064 |
| catboost | 0.529 ± 0.136 | 0.567 ± 0.079 | 0.562 ± 0.081 | 0.519 ± 0.096 | 0.558 ± 0.065 | 0.536 ± 0.097 | 0.525 ± 0.062 |
| rnn | 0.623 ± 0.080 | 0.621 ± 0.053 | 0.615 ± 0.076 | 0.580 ± 0.075 | 0.618 ± 0.069 | 0.655 ± 0.059 | 0.651 ± 0.082 |
| lstm | 0.619 ± 0.110 | 0.655 ± 0.062 | 0.642 ± 0.086 | 0.619 ± 0.092 | 0.612 ± 0.094 | 0.666 ± 0.069 | 0.654 ± 0.074 |

#### raw+cpd+forecast@timesfm — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.500 ± 0.042 | 0.542 ± 0.027 | 0.511 ± 0.027 | 0.534 ± 0.021 | 0.512 ± 0.076 | 0.537 ± 0.102 | 0.576 ± 0.048 |
| catboost | 0.519 ± 0.038 | 0.599 ± 0.084 | 0.561 ± 0.043 | 0.531 ± 0.047 | 0.529 ± 0.083 | 0.521 ± 0.056 | 0.555 ± 0.082 |
| rnn | 0.450 ± 0.127 | 0.487 ± 0.102 | 0.486 ± 0.126 | 0.526 ± 0.108 | 0.482 ± 0.107 | 0.601 ± 0.073 | 0.633 ± 0.071 |
| lstm | 0.607 ± 0.024 | 0.640 ± 0.052 | 0.674 ± 0.024 | 0.640 ± 0.065 | 0.607 ± 0.061 | 0.590 ± 0.072 | 0.623 ± 0.064 |

#### raw+cpd+forecast@timestral — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.527 ± 0.091 | 0.524 ± 0.094 | 0.515 ± 0.102 | 0.527 ± 0.106 | 0.527 ± 0.092 | 0.487 ± 0.107 | 0.486 ± 0.081 |
| catboost | 0.518 ± 0.122 | 0.540 ± 0.112 | 0.543 ± 0.110 | 0.538 ± 0.111 | 0.562 ± 0.091 | 0.530 ± 0.085 | 0.487 ± 0.099 |
| rnn | 0.599 ± 0.073 | 0.577 ± 0.031 | 0.598 ± 0.069 | 0.603 ± 0.065 | 0.615 ± 0.074 | 0.652 ± 0.071 | 0.642 ± 0.085 |
| lstm | 0.614 ± 0.092 | 0.627 ± 0.060 | 0.618 ± 0.079 | 0.641 ± 0.083 | 0.598 ± 0.054 | 0.648 ± 0.046 | 0.648 ± 0.076 |

#### raw+cpd+forecast@timestral — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.471 ± 0.042 | 0.513 ± 0.027 | 0.505 ± 0.053 | 0.524 ± 0.055 | 0.514 ± 0.073 | 0.517 ± 0.119 | 0.558 ± 0.065 |
| catboost | 0.504 ± 0.080 | 0.568 ± 0.026 | 0.511 ± 0.054 | 0.523 ± 0.068 | 0.562 ± 0.059 | 0.532 ± 0.020 | 0.547 ± 0.064 |
| rnn | 0.471 ± 0.079 | 0.502 ± 0.106 | 0.490 ± 0.130 | 0.510 ± 0.107 | 0.481 ± 0.098 | 0.592 ± 0.070 | 0.629 ± 0.067 |
| lstm | 0.616 ± 0.026 | 0.646 ± 0.050 | 0.638 ± 0.047 | 0.622 ± 0.079 | 0.601 ± 0.077 | 0.590 ± 0.065 | 0.615 ± 0.069 |

### Path 4 — Smoothed + CPD

#### smoothed+cpd — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.505 ± 0.096 | 0.506 ± 0.073 | 0.518 ± 0.069 | 0.507 ± 0.074 | 0.488 ± 0.096 | 0.476 ± 0.086 | 0.444 ± 0.055 |
| catboost | 0.527 ± 0.083 | 0.537 ± 0.088 | 0.532 ± 0.096 | 0.562 ± 0.097 | 0.529 ± 0.077 | 0.542 ± 0.079 | 0.502 ± 0.053 |
| rnn | 0.621 ± 0.078 | 0.626 ± 0.092 | 0.634 ± 0.079 | 0.636 ± 0.086 | 0.608 ± 0.087 | 0.621 ± 0.056 | 0.599 ± 0.086 |
| lstm | 0.619 ± 0.069 | 0.673 ± 0.050 | 0.623 ± 0.114 | 0.621 ± 0.094 | 0.620 ± 0.053 | 0.614 ± 0.056 | 0.596 ± 0.086 |

#### smoothed+cpd — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.568 ± 0.085 | 0.595 ± 0.058 | 0.617 ± 0.058 | 0.600 ± 0.045 | 0.552 ± 0.043 | 0.620 ± 0.060 | 0.603 ± 0.064 |
| catboost | 0.598 ± 0.103 | 0.624 ± 0.064 | 0.621 ± 0.147 | 0.642 ± 0.062 | 0.580 ± 0.036 | 0.600 ± 0.072 | 0.582 ± 0.062 |
| rnn | 0.545 ± 0.070 | 0.579 ± 0.093 | 0.617 ± 0.094 | 0.555 ± 0.084 | 0.538 ± 0.097 | 0.604 ± 0.087 | 0.621 ± 0.095 |
| lstm | 0.588 ± 0.105 | 0.579 ± 0.038 | 0.649 ± 0.050 | 0.614 ± 0.060 | 0.585 ± 0.062 | 0.624 ± 0.087 | 0.610 ± 0.104 |

### Path 5 — Residual + CPD

#### residual+cpd — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.510 ± 0.027 | 0.521 ± 0.051 | 0.518 ± 0.073 | 0.523 ± 0.093 | 0.523 ± 0.058 | 0.500 ± 0.105 | 0.477 ± 0.061 |
| catboost | 0.514 ± 0.082 | 0.523 ± 0.088 | 0.505 ± 0.069 | 0.525 ± 0.092 | 0.527 ± 0.077 | 0.488 ± 0.101 | 0.476 ± 0.094 |
| rnn | 0.584 ± 0.092 | 0.619 ± 0.096 | 0.566 ± 0.095 | 0.578 ± 0.070 | 0.609 ± 0.042 | 0.596 ± 0.047 | 0.548 ± 0.079 |
| lstm | 0.593 ± 0.049 | 0.631 ± 0.105 | 0.606 ± 0.113 | 0.605 ± 0.049 | 0.604 ± 0.060 | 0.605 ± 0.052 | 0.536 ± 0.066 |

#### residual+cpd — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.537 ± 0.050 | 0.593 ± 0.054 | 0.622 ± 0.041 | 0.580 ± 0.019 | 0.571 ± 0.055 | 0.607 ± 0.091 | 0.603 ± 0.075 |
| catboost | 0.529 ± 0.076 | 0.548 ± 0.061 | 0.615 ± 0.067 | 0.567 ± 0.100 | 0.605 ± 0.038 | 0.631 ± 0.045 | 0.618 ± 0.062 |
| rnn | 0.535 ± 0.057 | 0.604 ± 0.091 | 0.581 ± 0.101 | 0.568 ± 0.094 | 0.539 ± 0.098 | 0.600 ± 0.107 | 0.646 ± 0.106 |
| lstm | 0.590 ± 0.060 | 0.595 ± 0.039 | 0.648 ± 0.054 | 0.606 ± 0.096 | 0.593 ± 0.086 | 0.594 ± 0.118 | 0.623 ± 0.133 |

### Path 6 — Forecast surprise + CPD

#### surprise+cpd@chronos — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.507 ± 0.080 | 0.503 ± 0.052 | 0.528 ± 0.054 | 0.526 ± 0.046 | 0.524 ± 0.042 | 0.534 ± 0.026 | 0.504 ± 0.048 |
| catboost | 0.540 ± 0.052 | 0.529 ± 0.093 | 0.560 ± 0.067 | 0.564 ± 0.071 | 0.567 ± 0.024 | 0.562 ± 0.043 | 0.512 ± 0.055 |
| rnn | 0.569 ± 0.057 | 0.575 ± 0.057 | 0.559 ± 0.061 | 0.549 ± 0.081 | 0.567 ± 0.094 | 0.616 ± 0.080 | 0.621 ± 0.072 |
| lstm | 0.590 ± 0.084 | 0.612 ± 0.048 | 0.551 ± 0.083 | 0.598 ± 0.061 | 0.580 ± 0.096 | 0.612 ± 0.078 | 0.624 ± 0.069 |

#### surprise+cpd@chronos — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.469 ± 0.046 | 0.515 ± 0.067 | 0.495 ± 0.035 | 0.516 ± 0.022 | 0.519 ± 0.074 | 0.571 ± 0.083 | 0.537 ± 0.073 |
| catboost | 0.480 ± 0.074 | 0.439 ± 0.093 | 0.487 ± 0.080 | 0.523 ± 0.066 | 0.551 ± 0.080 | 0.612 ± 0.094 | 0.544 ± 0.090 |
| rnn | 0.441 ± 0.074 | 0.440 ± 0.048 | 0.452 ± 0.114 | 0.508 ± 0.055 | 0.470 ± 0.063 | 0.542 ± 0.100 | 0.568 ± 0.073 |
| lstm | 0.561 ± 0.069 | 0.638 ± 0.035 | 0.647 ± 0.041 | 0.592 ± 0.087 | 0.562 ± 0.093 | 0.544 ± 0.088 | 0.594 ± 0.069 |

#### surprise+cpd@timesfm — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.542 ± 0.048 | 0.545 ± 0.045 | 0.545 ± 0.059 | 0.552 ± 0.038 | 0.552 ± 0.040 | 0.550 ± 0.047 | 0.528 ± 0.039 |
| catboost | 0.567 ± 0.049 | 0.585 ± 0.054 | 0.574 ± 0.086 | 0.596 ± 0.054 | 0.582 ± 0.056 | 0.555 ± 0.053 | 0.541 ± 0.061 |
| rnn | 0.568 ± 0.051 | 0.613 ± 0.053 | 0.534 ± 0.107 | 0.590 ± 0.075 | 0.557 ± 0.084 | 0.615 ± 0.077 | 0.629 ± 0.073 |
| lstm | 0.566 ± 0.056 | 0.637 ± 0.049 | 0.556 ± 0.097 | 0.554 ± 0.117 | 0.577 ± 0.084 | 0.616 ± 0.074 | 0.623 ± 0.068 |

#### surprise+cpd@timesfm — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.498 ± 0.057 | 0.497 ± 0.019 | 0.505 ± 0.028 | 0.512 ± 0.033 | 0.507 ± 0.066 | 0.549 ± 0.074 | 0.534 ± 0.068 |
| catboost | 0.528 ± 0.082 | 0.522 ± 0.081 | 0.548 ± 0.078 | 0.541 ± 0.099 | 0.550 ± 0.087 | 0.532 ± 0.087 | 0.563 ± 0.118 |
| rnn | 0.429 ± 0.079 | 0.477 ± 0.094 | 0.443 ± 0.065 | 0.499 ± 0.032 | 0.494 ± 0.103 | 0.547 ± 0.088 | 0.549 ± 0.078 |
| lstm | 0.615 ± 0.070 | 0.634 ± 0.075 | 0.675 ± 0.027 | 0.633 ± 0.058 | 0.573 ± 0.101 | 0.526 ± 0.083 | 0.561 ± 0.080 |

#### surprise+cpd@timestral — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.519 ± 0.038 | 0.509 ± 0.044 | 0.527 ± 0.064 | 0.552 ± 0.039 | 0.544 ± 0.042 | 0.530 ± 0.036 | 0.489 ± 0.053 |
| catboost | 0.540 ± 0.069 | 0.553 ± 0.031 | 0.559 ± 0.065 | 0.574 ± 0.065 | 0.553 ± 0.077 | 0.556 ± 0.076 | 0.542 ± 0.055 |
| rnn | 0.610 ± 0.086 | 0.585 ± 0.086 | 0.589 ± 0.072 | 0.596 ± 0.101 | 0.595 ± 0.065 | 0.614 ± 0.068 | 0.640 ± 0.076 |
| lstm | 0.616 ± 0.079 | 0.605 ± 0.070 | 0.595 ± 0.078 | 0.611 ± 0.109 | 0.576 ± 0.113 | 0.633 ± 0.076 | 0.631 ± 0.068 |

#### surprise+cpd@timestral — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.485 ± 0.066 | 0.461 ± 0.069 | 0.468 ± 0.045 | 0.499 ± 0.068 | 0.497 ± 0.075 | 0.537 ± 0.093 | 0.508 ± 0.102 |
| catboost | 0.524 ± 0.110 | 0.488 ± 0.039 | 0.535 ± 0.066 | 0.563 ± 0.094 | 0.535 ± 0.102 | 0.540 ± 0.072 | 0.557 ± 0.111 |
| rnn | 0.465 ± 0.038 | 0.456 ± 0.041 | 0.471 ± 0.038 | 0.512 ± 0.047 | 0.492 ± 0.065 | 0.546 ± 0.070 | 0.556 ± 0.052 |
| lstm | 0.572 ± 0.069 | 0.631 ± 0.074 | 0.623 ± 0.042 | 0.638 ± 0.092 | 0.601 ± 0.100 | 0.556 ± 0.063 | 0.581 ± 0.054 |

### Path 7 — Frozen embedding

#### embed@mantis — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.598 ± 0.095 | 0.622 ± 0.057 | 0.586 ± 0.077 | 0.562 ± 0.056 | 0.639 ± 0.043 | 0.629 ± 0.042 | 0.539 ± 0.097 |
| catboost | 0.562 ± 0.076 | 0.613 ± 0.066 | 0.587 ± 0.047 | 0.569 ± 0.056 | 0.629 ± 0.045 | 0.606 ± 0.031 | 0.537 ± 0.043 |
| rnn | 0.653 ± 0.056 | 0.646 ± 0.037 | 0.587 ± 0.045 | 0.614 ± 0.046 | 0.675 ± 0.051 | 0.680 ± 0.051 | 0.612 ± 0.050 |
| lstm | 0.635 ± 0.088 | 0.637 ± 0.065 | 0.619 ± 0.067 | 0.622 ± 0.058 | 0.671 ± 0.027 | 0.690 ± 0.035 | 0.612 ± 0.068 |

#### embed@mantis — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.489 ± 0.060 | 0.491 ± 0.126 | 0.519 ± 0.095 | 0.521 ± 0.058 | 0.558 ± 0.068 | 0.497 ± 0.071 | 0.502 ± 0.107 |
| catboost | 0.441 ± 0.036 | 0.453 ± 0.068 | 0.449 ± 0.046 | 0.494 ± 0.070 | 0.528 ± 0.033 | 0.485 ± 0.081 | 0.522 ± 0.087 |
| rnn | 0.547 ± 0.048 | 0.597 ± 0.068 | 0.518 ± 0.021 | 0.532 ± 0.094 | 0.600 ± 0.111 | 0.590 ± 0.117 | 0.495 ± 0.091 |
| lstm | 0.600 ± 0.065 | 0.614 ± 0.050 | 0.587 ± 0.054 | 0.538 ± 0.064 | 0.616 ± 0.077 | 0.580 ± 0.100 | 0.477 ± 0.085 |

#### embed@moment — detection

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.570 ± 0.022 | 0.581 ± 0.040 | 0.651 ± 0.034 | 0.645 ± 0.038 | 0.610 ± 0.063 | 0.627 ± 0.059 | 0.599 ± 0.046 |
| catboost | 0.560 ± 0.034 | 0.554 ± 0.049 | 0.647 ± 0.043 | 0.635 ± 0.070 | 0.617 ± 0.093 | 0.608 ± 0.059 | 0.596 ± 0.045 |
| rnn | 0.584 ± 0.026 | 0.595 ± 0.043 | 0.593 ± 0.047 | 0.628 ± 0.056 | 0.643 ± 0.041 | 0.676 ± 0.055 | 0.632 ± 0.037 |
| lstm | 0.585 ± 0.053 | 0.609 ± 0.049 | 0.625 ± 0.058 | 0.665 ± 0.049 | 0.642 ± 0.044 | 0.674 ± 0.056 | 0.624 ± 0.028 |

#### embed@moment — onset

| model | 7 d | 6 d | 5 d | 4 d | 3 d | 2 d | 1 d |
|---|---|---|---|---|---|---|---|
| always_no | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0.500 ± 0.000 |
| xgboost | 0.523 ± 0.062 | 0.535 ± 0.051 | 0.608 ± 0.064 | 0.643 ± 0.052 | 0.538 ± 0.118 | 0.535 ± 0.097 | 0.568 ± 0.064 |
| catboost | 0.549 ± 0.071 | 0.545 ± 0.050 | 0.601 ± 0.048 | 0.600 ± 0.103 | 0.577 ± 0.100 | 0.532 ± 0.085 | 0.552 ± 0.083 |
| rnn | 0.510 ± 0.048 | 0.492 ± 0.047 | 0.578 ± 0.059 | 0.577 ± 0.108 | 0.507 ± 0.113 | 0.567 ± 0.111 | 0.640 ± 0.089 |
| lstm | 0.528 ± 0.027 | 0.540 ± 0.048 | 0.648 ± 0.050 | 0.629 ± 0.063 | 0.544 ± 0.072 | 0.565 ± 0.125 | 0.614 ± 0.086 |

## Appendix B — per cohort group, for each path's best cell

**Read with caution:** each test fold holds on average about 23 adult, 1.4 paediatric and 2.2 COPD exacerbation days, so the paediatric and COPD AUROCs rest on one to three positive days and swing widely.

| path | task | input | model | days | all | aiims_adult | aiims_paed | copd |
|---|---|---|---|---|---|---|---|---|
| 1 | detection | raw | rnn | 2 | 0.667 ± 0.037 | 0.668 ± 0.033 | 0.473 ± 0.248 | 0.414 ± 0.147 |
| 1 | onset | raw | lstm | 2 | 0.650 ± 0.085 | 0.670 ± 0.119 | 0.424 ± 0.356 | 0.561 ± 0.164 |
| 2 | detection | smoothed@kim+embed@mantis | rnn | 2 | 0.710 ± 0.029 | 0.710 ± 0.030 | 0.482 ± 0.291 | 0.539 ± 0.128 |
| 2 | onset | smoothed@hrkf | rnn | 2 | 0.686 ± 0.081 | 0.687 ± 0.121 | 0.538 ± 0.290 | 0.682 ± 0.096 |
| 3 | detection | raw+cpd | lstm | 2 | 0.689 ± 0.059 | 0.678 ± 0.077 | 0.513 ± 0.284 | 0.536 ± 0.130 |
| 3 | onset | raw+cpd+forecast@timesfm | lstm | 5 | 0.674 ± 0.024 | 0.640 ± 0.035 | 0.523 ± 0.262 | 0.811 ± 0.116 |
| 4 | detection | smoothed+cpd | lstm | 6 | 0.673 ± 0.050 | 0.663 ± 0.075 | 0.560 ± 0.191 | 0.441 ± 0.232 |
| 4 | onset | smoothed+cpd | lstm | 5 | 0.649 ± 0.050 | 0.673 ± 0.106 | 0.429 ± 0.318 | 0.617 ± 0.263 |
| 5 | detection | residual+cpd | lstm | 6 | 0.631 ± 0.105 | 0.627 ± 0.075 | 0.599 ± 0.314 | 0.491 ± 0.216 |
| 5 | onset | residual+cpd | lstm | 5 | 0.648 ± 0.054 | 0.690 ± 0.079 | 0.442 ± 0.181 | 0.605 ± 0.098 |
| 6 | detection | surprise+cpd@timestral | rnn | 1 | 0.640 ± 0.076 | 0.644 ± 0.077 | 0.604 ± 0.193 | 0.238 ± 0.222 |
| 6 | onset | surprise+cpd@timesfm | lstm | 5 | 0.675 ± 0.027 | 0.675 ± 0.033 | 0.502 ± 0.096 | 0.765 ± 0.113 |
| 7 | detection | embed@mantis | lstm | 2 | 0.690 ± 0.035 | 0.672 ± 0.038 | 0.639 ± 0.273 | 0.586 ± 0.058 |
| 7 | onset | embed@moment | lstm | 5 | 0.648 ± 0.050 | 0.606 ± 0.097 | 0.503 ± 0.219 | 0.866 ± 0.072 |
| 8 | detection | raw | mantis_clf | 7 | 0.528 ± 0.091 | 0.546 ± 0.120 | 0.305 ± 0.113 | 0.530 ± 0.129 |
| 8 | onset | raw | mantis_clf | 7 | 0.489 ± 0.036 | 0.492 ± 0.058 | 0.563 ± 0.143 | 0.476 ± 0.137 |

## Appendix C — source files

| file | content |
|---|---|
| `data/reports/experiments/runs_{detection,onset}.csv` | every fold (input × model × window × seed × group), with bootstrap 95 % CIs for AUROC, sensitivity, specificity, PPV and Brier |
| `data/reports/experiments/summary_{detection,onset}.csv` | mean and SD over the 5 seeds — the source of every number here |
| `data/reports/experiments/best_by_input.csv` | the best cell per input, both tasks |
| `table_5_5_per_seed.csv` (this folder) | the §5.5 table at every window and cohort group: TP/FP/TN/FN, AUROC, sensitivity, specificity, PPV, Brier, delay/lead, bootstrap CIs |
