# AIIMS cohort (adults + children): exploratory data analysis

Wearable data through 19 Nov 2026; exacerbation labels through 24 Nov 2026. Every number is computed by `scripts/aiims_eda.py` from the cleaned data. Patients are shown only as ranks, never by id.

## 1. Summary

- **Final cohort: 198 patients** (127 adults, 71 children), 47 with a scoreable exacerbation day (23.7%) and 151 without. One combined model is trained on both groups.
- **Cleaning kept 9,234,097 of 18,495,633 one-minute rows (49.9%).** The rest had no valid heart rate.
- **15,786 scoreable days (a day with valid HR), 338 exacerbation days (2.14%), 66 episodes.**
- **Thresholds:** the HR rule removes 0.10% of HR values and the temperature rule 21.5% of temperature values.
- **Ghost steps (decided 2 Dec 2026: applied).** It removes 46.9% of step chunks and 11.4% of steps, but 29.6% of those chunk minutes have a heart rate (section 8).
- **Exacerbation patients were followed longer and wore the watch more** in both groups (section 7). A model can pick this up as a proxy, so it must not be read as a physiological signal.

## 2. Cleaning, in the order applied

| step | rule |
|---|---|
| 1. One timescale | 1-minute rows. HR, HRV, temperature: the reading in that minute. Steps and sleep chunks (start, end, count) are spread evenly across their minutes |
| 2. Thresholds | HR kept 48–210. Temperature kept 95–104. A step chunk with fewer than 100 steps is ghost data. HRV and sleep: no filter. Invalid values become missing |
| 3. HR filter | A minute is kept only if it has a valid HR. Otherwise HRV, temperature, steps and sleep for that minute are removed |

## 3. Records and patients before and after each step

Raw rows are the source records (a step or sleep row is one chunk). From Step 1 on, a row is one minute and a variable's count is the minutes holding a value. Steps count minutes inside a chunk; sleep counts minutes inside a sleep block. The source is the export alone.

| stage | rows | patients | HR | HRV | Temperature | Steps | Sleep |
|---|---|---|---|---|---|---|---|
| Raw records | 12,243,118 | 207 | 9,277,466 | 738,991 | 1,374,600 | 790,854 | 61,207 |
| After Step 1 (1-minute rows) | 18,495,633 | 207 | 9,243,089 | 737,959 | 1,359,251 | 7,704,378 | 5,506,237 |
| After Step 2 (thresholds) | 18,495,633 | 207 | 9,234,097 | 737,959 | 1,067,219 | 4,094,968 | 5,506,237 |
| After Step 3 (HR filter) | 9,234,097 | 198 | 9,234,097 | 460,208 | 553,561 | 1,150,720 | 2,237,774 |

### By group

| group | stage | rows | patients | HR | HRV | Temperature | Steps | Sleep |
|---|---|---|---|---|---|---|---|---|
| Adults | Raw records | 8,386,044 | 133 | 6,423,202 | 507,754 | 903,123 | 513,818 | 38,147 |
| Adults | After Step 1 (1-minute rows) | 12,059,427 | 133 | 6,400,708 | 506,989 | 893,624 | 5,032,181 | 3,371,726 |
| Adults | After Step 2 (thresholds) | 12,059,427 | 133 | 6,396,034 | 506,989 | 701,054 | 2,607,896 | 3,371,726 |
| Adults | After Step 3 (HR filter) | 6,396,034 | 127 | 6,396,034 | 326,936 | 378,283 | 829,269 | 1,448,687 |
| Children | Raw records | 3,857,074 | 74 | 2,854,264 | 231,237 | 471,477 | 277,036 | 23,060 |
| Children | After Step 1 (1-minute rows) | 6,436,206 | 74 | 2,842,381 | 230,970 | 465,627 | 2,672,197 | 2,134,511 |
| Children | After Step 2 (thresholds) | 6,436,206 | 74 | 2,838,063 | 230,970 | 366,165 | 1,487,072 | 2,134,511 |
| Children | After Step 3 (HR filter) | 2,838,063 | 71 | 2,838,063 | 133,272 | 175,278 | 321,451 | 789,087 |

### Patients with at least one value

| stage | any | HR | HRV | Temperature | Steps | Sleep |
|---|---|---|---|---|---|---|
| Raw records | 207 | 198 | 182 | 201 | 170 | 197 |
| After Step 1 (1-minute rows) | 207 | 198 | 182 | 201 | 170 | 197 |
| After Step 2 (thresholds) | 207 | 198 | 182 | 135 | 169 | 197 |
| After Step 3 (HR filter) | 198 | 198 | 143 | 124 | 116 | 157 |

## 4. Missing-data rate

### Final cleaned data (after Step 3)

For steps and sleep, a minute outside any chunk during a recorded period is *recorded as none*. *Missing* means the status is unknown.

| variable | minutes with a value | value % | recorded as none % | missing % |
|---|---|---|---|---|
| HR | 9,234,097 | 100 | 0 | 0 |
| HRV | 460,208 | 4.98 | 0 | 95.02 |
| Temperature | 553,561 | 5.99 | 0 | 94.01 |
| Steps (inside a kept chunk) | 1,150,720 | 12.46 | 62.3 | 25.24 |
| Sleep (inside a sleep block) | 2,237,774 | 24.23 | 69.35 | 6.42 |

### By stage

| stage | minute rows | HR missing % | HRV missing % | Temperature missing % | Steps status unknown % | Sleep status unknown % |
|---|---|---|---|---|---|---|
| After Step 1 (1-minute rows) | 18,495,633 | 50.03 | 96.01 | 92.65 | 15.26 | 17.76 |
| After Step 2 (thresholds) | 18,495,633 | 50.07 | 96.01 | 94.23 | 34.77 | 17.76 |
| After Step 3 (HR filter) | 9,234,097 | 0 | 95.02 | 94.01 | 25.24 | 6.42 |

## 5. Distribution of each variable (final cleaned data)

| variable | n | min | p1 | p5 | p25 | p50 | p75 | p95 | p99 | max | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HR (bpm) | 9,234,097 | 48 | 55 | 60 | 71 | 84 | 98 | 119 | 136 | 204 | 85.99 |
| HRV (device units) | 460,208 | 22 | 27 | 32 | 55 | 88 | 121 | 128 | 129 | 129 | 86.28 |
| Temperature (°F) | 553,561 | 95 | 95 | 95 | 96 | 97 | 98 | 98.5 | 100 | 104 | 96.98 |
| Steps per minute (kept chunks) | 1,150,720 | 10 | 10.1 | 10.8 | 14.9 | 22.7 | 38.1 | 78 | 103.2 | 194.4 | 30.27 |

### Daily totals

| variable | patient-days | p5 | p25 | median | p75 | p95 |
|---|---|---|---|---|---|---|
| Worn minutes per day | 15,786 | 4 | 144 | 516 | 1,010 | 1,351 |
| Steps per day (kept chunks) | 11,818 | 0 | 114 | 1,553.5 | 4,609.72 | 10,095.34 |
| Sleep hours per day (worn minutes) | 14,580 | 0 | 0 | 1.05 | 5.08 | 8.12 |

### Histograms

| variable | bin | minutes | share % |
|---|---|---|---|
| HR (bpm) | 45–55 | 70,500 | 0.76 |
| HR (bpm) | 55–65 | 1,165,368 | 12.62 |
| HR (bpm) | 65–75 | 1,604,757 | 17.38 |
| HR (bpm) | 75–85 | 1,798,586 | 19.48 |
| HR (bpm) | 85–95 | 1,764,058 | 19.1 |
| HR (bpm) | 95–105 | 1,327,433 | 14.38 |
| HR (bpm) | 105–115 | 770,509 | 8.34 |
| HR (bpm) | 115–125 | 510,057 | 5.52 |
| HR (bpm) | 125–135 | 118,172 | 1.28 |
| HR (bpm) | 135–145 | 56,265 | 0.61 |
| HR (bpm) | 145–155 | 20,363 | 0.22 |
| HR (bpm) | 155–165 | 11,833 | 0.13 |
| HR (bpm) | 165–175 | 7,949 | 0.09 |
| HR (bpm) | 175–185 | 3,963 | 0.04 |
| HR (bpm) | 185–195 | 3,237 | 0.04 |
| HR (bpm) | 195–205 | 1,047 | 0.01 |
| HR (bpm) | 205–206 | 0 | 0 |
| HRV (device units) | 0–10 | 0 | 0 |
| HRV (device units) | 10–20 | 0 | 0 |
| HRV (device units) | 20–30 | 11,589 | 2.52 |
| HRV (device units) | 30–40 | 45,394 | 9.86 |
| HRV (device units) | 40–50 | 39,132 | 8.5 |
| HRV (device units) | 50–60 | 32,542 | 7.07 |
| HRV (device units) | 60–70 | 33,864 | 7.36 |
| HRV (device units) | 70–80 | 36,451 | 7.92 |
| HRV (device units) | 80–90 | 34,958 | 7.6 |
| HRV (device units) | 90–100 | 29,702 | 6.45 |
| HRV (device units) | 100–110 | 26,529 | 5.76 |
| HRV (device units) | 110–120 | 26,410 | 5.74 |
| HRV (device units) | 120–130 | 143,637 | 31.21 |
| HRV (device units) | 130–131 | 0 | 0 |
| Temperature (°F) | 95–96 | 51,940 | 9.38 |
| Temperature (°F) | 96–97 | 93,127 | 16.82 |
| Temperature (°F) | 97–98 | 267,088 | 48.25 |
| Temperature (°F) | 98–99 | 113,754 | 20.55 |
| Temperature (°F) | 99–100 | 20,157 | 3.64 |
| Temperature (°F) | 100–101 | 2,976 | 0.54 |
| Temperature (°F) | 101–102 | 1,708 | 0.31 |
| Temperature (°F) | 102–103 | 1,763 | 0.32 |
| Temperature (°F) | 103–104 | 596 | 0.11 |
| Temperature (°F) | 104–105 | 452 | 0.08 |
| Steps per minute (kept chunks) | 10–15 | 290,960 | 25.29 |
| Steps per minute (kept chunks) | 15–20 | 201,490 | 17.51 |
| Steps per minute (kept chunks) | 20–30 | 247,480 | 21.51 |
| Steps per minute (kept chunks) | 30–40 | 144,055 | 12.52 |
| Steps per minute (kept chunks) | 40–60 | 147,081 | 12.78 |
| Steps per minute (kept chunks) | 60–80 | 67,319 | 5.85 |
| Steps per minute (kept chunks) | 80–100 | 36,261 | 3.15 |
| Steps per minute (kept chunks) | 100–130 | 15,598 | 1.36 |
| Steps per minute (kept chunks) | 130–200 | 476 | 0.04 |
| Steps per minute (kept chunks) | 200–201 | 0 | 0 |

## 6. Wear time

Wear is a kept minute (valid HR). Enrolled time runs from a patient's first to last kept minute. One row per patient is in Appendix A.

| cohort | measure | median (IQR) | min | max |
|---|---|---|---|---|
| All | Worn hours, total | 211.3 (8.6–1,322.0) | 0.03 | 6,488.97 |
| All | Days worn | 44.0 (4.0–138.2) | 1 | 375 |
| All | Hours per worn day | 7.5 (1.3–11.4) | 0.03 | 20.56 |
| All | Wear % of enrolled time | 17.2 (2.2–33.3) | 0 | 85.68 |
| All | Days with 8+ hours | 9.0 (0.0–66.8) | 0 | 350 |
| Adults | Worn hours, total | 245.2 (11.7–1,264.1) | 0.03 | 6,488.97 |
| Adults | Days worn | 37.0 (3.5–124.5) | 1 | 375 |
| Adults | Hours per worn day | 8.5 (2.5–12.2) | 0.03 | 20.56 |
| Adults | Wear % of enrolled time | 19.2 (3.9–36.0) | 0 | 85.68 |
| Adults | Days with 8+ hours | 10.0 (0.0–67.5) | 0 | 350 |
| Children | Worn hours, total | 72.4 (5.8–1,333.1) | 0.03 | 3,785.5 |
| Children | Days worn | 50.0 (5.0–145.5) | 1 | 314 |
| Children | Hours per worn day | 5.9 (0.9–10.1) | 0.03 | 15.17 |
| Children | Wear % of enrolled time | 14.0 (1.5–23.4) | 0.06 | 59.69 |
| Children | Days with 8+ hours | 5.0 (0.0–65.5) | 0 | 239 |

## 7. Exacerbation vs non-exacerbation

**Internal cohort only (159 patients)**, so the external set stays unseen, and **per group**, because adults and children differ in age and habits. Labelled days only. Values are median (IQR) of each patient's mean. These comparisons are exploratory and not corrected for multiple testing. Adults: 21 vs 81. Children: 17 vs 40.

| cohort | measure | exacerbation | non-exacerbation | patients with data | p |
|---|---|---|---|---|---|
| Adults | Age, years | 37.5 (28.0–44.5) | 38.0 (24.0–48.0) | 20 / 81 | 0.946 |
| Adults | Labelled days recorded | 192.0 (92.0–242.0) | 14.0 (3.0–86.0) | 21 / 81 | <0.001 |
| Adults | Worn hours per day | 11.3 (8.4–12.7) | 5.8 (0.1–10.4) | 21 / 81 | 0.003 |
| Adults | HR, bpm | 83.5 (80.8–88.8) | 84.5 (79.3–90.5) | 21 / 81 | 0.836 |
| Adults | HRV, device units | 81.4 (78.1–90.4) | 80.4 (74.4–85.9) | 19 / 55 | 0.407 |
| Adults | Temperature, °F | 97.0 (96.7–97.1) | 97.2 (96.8–97.7) | 20 / 46 | 0.082 |
| Adults | Steps per day (kept chunks) | 3,013.0 (1,629.6–4,133.7) | 1,989.7 (980.6–2,959.3) | 20 / 40 | 0.049 |
| Adults | Sleep hours per day | 2.8 (1.2–3.8) | 1.0 (0.1–2.5) | 19 / 63 | 0.011 |
| Adults | Female, % | 76.2 | 56.8 | 21 / 81 | 0.135 |
| Children | Age, years | 14.0 (13.0–15.0) | 14.0 (13.0–15.0) | 17 / 40 | 0.617 |
| Children | Labelled days recorded | 163.0 (68.0–192.0) | 17.0 (3.8–106.8) | 17 / 40 | <0.001 |
| Children | Worn hours per day | 8.6 (6.4–11.2) | 4.1 (0.9–7.5) | 17 / 40 | 0.006 |
| Children | HR, bpm | 85.3 (82.7–91.8) | 83.8 (77.8–88.3) | 17 / 40 | 0.160 |
| Children | HRV, device units | 83.3 (80.1–88.2) | 91.2 (86.8–95.2) | 16 / 25 | 0.029 |
| Children | Temperature, °F | 96.9 (96.7–97.2) | 97.2 (97.0–97.5) | 15 / 18 | 0.063 |
| Children | Steps per day (kept chunks) | 2,568.3 (829.1–2,967.8) | 963.6 (588.8–3,367.7) | 16 / 15 | 0.567 |
| Children | Sleep hours per day | 2.1 (0.6–2.9) | 1.1 (0.1–2.5) | 17 / 27 | 0.177 |
| Children | Female, % | 29.4 | 30.0 | 17 / 40 | 1.000 |

**Read this first.** The two groups differ most in how long they were followed and how much they wore the watch. A patient followed for longer has more chance of a recorded exacerbation, so this is expected, and differences in sleep or steps per day may reflect wear rather than disease.

### Within exacerbation patients: exacerbation days vs their other days

| cohort | measure | patients | other days, median | exacerbation days, median | paired change, median | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| Adults | HR, bpm | 21 | 83.55 | 84.05 | 1.14 | 0.191 |
| Adults | HRV, device units | 16 | 80.55 | 87.03 | 1.17 | 0.404 |
| Adults | Temperature, °F | 17 | 96.94 | 96.65 | -0.11 | 0.854 |
| Adults | Steps per day | 18 | 2,923.22 | 2,665.82 | -100.78 | 0.799 |
| Adults | Sleep hours per day | 18 | 2.93 | 3.66 | 0.1 | 0.523 |
| Adults | Worn minutes per day | 21 | 664.72 | 896.57 | 48.19 | 0.257 |
| Children | HR, bpm | 17 | 85.59 | 88.86 | 0.43 | 0.747 |
| Children | HRV, device units | 11 | 83.56 | 80.01 | -0.16 | 0.898 |
| Children | Temperature, °F | 10 | 96.79 | 96.91 | 0.08 | 0.160 |
| Children | Steps per day | 9 | 2,955.34 | 3,096.85 | 725.94 | 0.496 |
| Children | Sleep hours per day | 16 | 1.98 | 1.04 | 0.48 | 0.274 |
| Children | Worn minutes per day | 17 | 519.33 | 462.25 | -57.08 | 0.548 |

## 8. Data quality problems

### The ghost-step rule, on the evidence

| chunks | count | share of chunks % | share of all steps % | minutes with HR % | HR above non-step minutes, bpm (patient median) |
|---|---|---|---|---|---|
| Below 100 (ghost) | 361,561 | 46.88 | 11.37 | 29.57 | 6.75 |
| 100 or more (kept) | 409,684 | 53.12 | 88.63 | 28.11 | 13.95 |

Chunks are all 10 minutes long, so 100 steps means 10 steps per minute. If low-count chunks carry a heart rate about as often as high-count ones and it is raised above non-step minutes, they look like light real activity rather than ghost data. **The rule is applied, by decision of 2 Dec 2026.**

### All problems found

| problem | what was found | handling |
|---|---|---|
| Export is partial | The earlier files (pass1) hold minutes the export no longer has, for about a third of the earlier patients | Not used: the study uses the export only (decision of 2 Dec 2026) |
| Sheet day count | The sheet's Notes count an episode as End − Start days, so a one-day episode counts 0. 553 by that rule; 672 counting both end days | Both end days are exacerbation days |
| Onset after visit | One child episode had its onset 24 days after the visit | Corrected in the sheet to 7 days before the visit (decision of 2 Dec 2026; confirm with the source) |
| HR out of range | 8,992 minutes (0.10%) outside 48–210 | Set missing, minute removed |
| Temperature out of range | 292,032 readings (21.5%) outside 95–104 | Set missing |
| Ghost step chunks | 3,609,410 step minutes (46.8%) | Set missing (decided) |
| HRV not in an HR minute | 277,751 of 737,959 HRV readings have no valid HR in the same minute; 166,634 have none within 10 minutes | Removed: same-minute rule (decided) |
| Temperature not in an HR minute | 513,658 of 1,067,219 readings; 327,672 have none within 15 minutes | Removed: same-minute rule (decided) |
| HRV device ceiling | Values pile up at the device cap of 129 | Kept, no filter by rule |
| Patients with no usable HR | 11 | Not in the cohort |
| Real-time spot checks | 4 patients have a real-time temperature + HR file (9.6 k readings) | Not used: a different kind of measurement |
| SpO2 too sparse | 13,847 records (0.15% as many as HR), usual gap 100 min; 0.4% of scored days have a reading after cleaning | Not given to any model |
| Patient id format | The export drops the leading zero from some ids | Restored |
| Malformed rows | A few rows with a blank timestamp or value | Dropped |

### Recording over time

| month | patients | recorded_days | labelled_days | scoreable_days | exacerbation_days |
|---|---|---|---|---|---|
| 2025-10 | 16 | 205 | 205 | 205 | 0 |
| 2025-11 | 29 | 642 | 642 | 642 | 8 |
| 2025-12 | 54 | 1,250 | 1,250 | 1,250 | 21 |
| 2026-01 | 67 | 1,673 | 1,673 | 1,673 | 115 |
| 2026-02 | 68 | 1,604 | 1,604 | 1,604 | 83 |
| 2026-03 | 69 | 1,672 | 1,672 | 1,672 | 17 |
| 2026-04 | 79 | 1,518 | 1,518 | 1,518 | 24 |
| 2026-05 | 72 | 1,412 | 1,412 | 1,412 | 3 |
| 2026-06 | 66 | 1,281 | 1,281 | 1,281 | 1 |
| 2026-07 | 78 | 911 | 911 | 911 | 5 |
| 2026-08 | 83 | 1,029 | 1,029 | 1,029 | 21 |
| 2026-09 | 89 | 1,172 | 1,172 | 1,172 | 22 |
| 2026-10 | 80 | 944 | 944 | 944 | 16 |
| 2026-11 | 103 | 473 | 473 | 473 | 2 |

## Appendix A. Wear time per patient

Ranked by total worn hours. W-numbers are not patient ids.

| patient | worn hours | days worn | days enrolled | hours per worn day | wear % of enrolled time | days with 8+ h | cohort | group |
|---|---|---|---|---|---|---|---|---|
| W001 | 6,488.97 | 375 | 378 | 17.3 | 71.53 | 350 | Adults | Exacerbation |
| W002 | 5,442.25 | 306 | 375 | 17.79 | 60.47 | 285 | Adults | Exacerbation |
| W003 | 3,785.5 | 302 | 331 | 12.53 | 47.65 | 239 | Children | Exacerbation |
| W004 | 3,574.18 | 227 | 379 | 15.75 | 39.29 | 174 | Adults | Exacerbation |
| W005 | 3,546.2 | 233 | 401 | 15.22 | 36.85 | 188 | Adults | Non-exacerbation |
| W006 | 3,285.57 | 267 | 387 | 12.31 | 35.37 | 181 | Adults | Non-exacerbation |
| W007 | 3,237.28 | 291 | 376 | 11.12 | 35.87 | 157 | Adults | Exacerbation |
| W008 | 3,228.83 | 201 | 364 | 16.06 | 36.96 | 155 | Adults | Non-exacerbation |
| W009 | 3,225.28 | 246 | 276 | 13.11 | 48.69 | 167 | Adults | Exacerbation |
| W010 | 3,107.67 | 206 | 330 | 15.09 | 39.24 | 172 | Adults | Exacerbation |
| W011 | 3,081 | 307 | 375 | 10.04 | 34.23 | 156 | Adults | Exacerbation |
| W012 | 3,022.95 | 256 | 347 | 11.81 | 36.3 | 161 | Adults | Exacerbation |
| W013 | 2,990.75 | 254 | 370 | 11.77 | 33.68 | 178 | Adults | Exacerbation |
| W014 | 2,696.85 | 228 | 321 | 11.83 | 35.01 | 139 | Adults | Exacerbation |
| W015 | 2,458.17 | 162 | 190 | 15.17 | 53.91 | 155 | Children | Non-exacerbation |
| W016 | 2,447.83 | 192 | 313 | 12.75 | 32.59 | 128 | Adults | Exacerbation |
| W017 | 2,443.57 | 214 | 306 | 11.42 | 33.27 | 146 | Children | Exacerbation |
| W018 | 2,207.32 | 163 | 164 | 13.54 | 56.08 | 129 | Children | Exacerbation |
| W019 | 2,197.48 | 176 | 366 | 12.49 | 25.02 | 110 | Adults | Non-exacerbation |
| W020 | 2,167.42 | 188 | 350 | 11.53 | 25.8 | 123 | Children | Non-exacerbation |
| W021 | 2,137.83 | 188 | 222 | 11.37 | 40.12 | 130 | Adults | Non-exacerbation |
| W022 | 2,104.42 | 197 | 338 | 10.68 | 25.94 | 135 | Adults | Non-exacerbation |
| W023 | 2,095.45 | 181 | 190 | 11.58 | 45.95 | 110 | Adults | Exacerbation |
| W024 | 2,058.85 | 109 | 164 | 18.89 | 52.31 | 100 | Adults | Non-exacerbation |
| W025 | 2,042.57 | 229 | 370 | 8.92 | 23 | 98 | Adults | Non-exacerbation |
| W026 | 1,906.55 | 255 | 262 | 7.48 | 30.32 | 103 | Adults | Non-exacerbation |
| W027 | 1,860.52 | 173 | 343 | 10.75 | 22.6 | 112 | Children | Non-exacerbation |
| W028 | 1,838.68 | 164 | 287 | 11.21 | 26.69 | 106 | Children | Exacerbation |
| W029 | 1,830.13 | 89 | 89 | 20.56 | 85.68 | 89 | Adults | Exacerbation |
| W030 | 1,817.68 | 144 | 268 | 12.62 | 28.26 | 91 | Children | Exacerbation |
| W031 | 1,807.53 | 212 | 374 | 8.53 | 20.14 | 80 | Adults | Exacerbation |
| W032 | 1,766.07 | 124 | 130 | 14.24 | 56.6 | 103 | Adults | Non-exacerbation |
| W033 | 1,744.17 | 214 | 295 | 8.15 | 24.64 | 100 | Children | Exacerbation |
| W034 | 1,701.22 | 95 | 309 | 17.91 | 22.94 | 81 | Adults | Exacerbation |
| W035 | 1,679.77 | 147 | 312 | 11.43 | 22.43 | 105 | Children | Exacerbation |
| W036 | 1,672.25 | 121 | 199 | 13.82 | 35.01 | 86 | Adults | Non-exacerbation |
| W037 | 1,663.83 | 246 | 327 | 6.76 | 21.2 | 88 | Adults | Non-exacerbation |
| W038 | 1,643.77 | 141 | 177 | 11.66 | 38.7 | 99 | Adults | Non-exacerbation |
| W039 | 1,591.52 | 197 | 272 | 8.08 | 24.38 | 68 | Adults | Exacerbation |
| W040 | 1,570.98 | 97 | 163 | 16.2 | 40.16 | 79 | Adults | Non-exacerbation |
| W041 | 1,559.37 | 192 | 293 | 8.12 | 22.18 | 96 | Children | Exacerbation |
| W042 | 1,545.43 | 208 | 219 | 7.43 | 29.4 | 83 | Children | Non-exacerbation |
| W043 | 1,528.15 | 181 | 212 | 8.44 | 30.03 | 92 | Adults | Exacerbation |
| W044 | 1,519.97 | 188 | 315 | 8.08 | 20.11 | 85 | Children | Exacerbation |
| W045 | 1,468.75 | 109 | 282 | 13.47 | 21.7 | 84 | Children | Non-exacerbation |
| W046 | 1,402.97 | 238 | 342 | 5.89 | 17.09 | 66 | Children | Exacerbation |
| W047 | 1,372.38 | 141 | 315 | 9.73 | 18.15 | 81 | Children | Exacerbation |
| W048 | 1,341.4 | 179 | 344 | 7.49 | 16.25 | 58 | Children | Non-exacerbation |
| W049 | 1,334 | 129 | 310 | 10.34 | 17.93 | 79 | Children | Non-exacerbation |
| W050 | 1,332.18 | 93 | 93 | 14.32 | 59.69 | 84 | Children | Non-exacerbation |
| W051 | 1,291.37 | 105 | 163 | 12.3 | 33.01 | 70 | Adults | Non-exacerbation |
| W052 | 1,256.13 | 314 | 374 | 4 | 13.99 | 41 | Children | Non-exacerbation |
| W053 | 1,236.87 | 136 | 143 | 9.09 | 36.04 | 67 | Adults | Non-exacerbation |
| W054 | 1,163.42 | 86 | 156 | 13.53 | 31.07 | 65 | Adults | Non-exacerbation |
| W055 | 1,156.72 | 242 | 256 | 4.78 | 18.83 | 32 | Adults | Exacerbation |
| W056 | 1,155 | 115 | 250 | 10.04 | 19.25 | 63 | Adults | Non-exacerbation |
| W057 | 1,132.53 | 76 | 104 | 14.9 | 45.37 | 55 | Adults | Non-exacerbation |
| W058 | 1,121.53 | 97 | 270 | 11.56 | 17.31 | 63 | Adults | Non-exacerbation |
| W059 | 1,120.43 | 176 | 251 | 6.37 | 18.6 | 57 | Children | Exacerbation |
| W060 | 1,069.47 | 124 | 173 | 8.62 | 25.76 | 55 | Children | Exacerbation |
| W061 | 1,045.62 | 75 | 147 | 13.94 | 29.64 | 59 | Adults | Non-exacerbation |
| W062 | 1,023.53 | 57 | 104 | 17.96 | 41.01 | 55 | Adults | Exacerbation |
| W063 | 984.12 | 91 | 259 | 10.81 | 15.83 | 65 | Children | Exacerbation |
| W064 | 975.17 | 94 | 204 | 10.37 | 19.92 | 64 | Children | Non-exacerbation |
| W065 | 949.9 | 77 | 297 | 12.34 | 13.33 | 51 | Adults | Non-exacerbation |
| W066 | 909.6 | 248 | 314 | 3.67 | 12.07 | 27 | Adults | Non-exacerbation |
| W067 | 891.68 | 125 | 168 | 7.13 | 22.12 | 33 | Adults | Non-exacerbation |
| W068 | 889.73 | 175 | 193 | 5.08 | 19.21 | 39 | Adults | Non-exacerbation |
| W069 | 853.25 | 68 | 83 | 12.55 | 42.83 | 53 | Children | Exacerbation |
| W070 | 851.3 | 88 | 266 | 9.67 | 13.33 | 54 | Children | Non-exacerbation |
| W071 | 832.35 | 139 | 269 | 5.99 | 12.89 | 38 | Children | Non-exacerbation |
| W072 | 790.58 | 92 | 176 | 8.59 | 18.72 | 40 | Adults | Exacerbation |
| W073 | 751.7 | 182 | 290 | 4.13 | 10.8 | 33 | Children | Non-exacerbation |
| W074 | 742.02 | 106 | 199 | 7 | 15.54 | 37 | Adults | Non-exacerbation |
| W075 | 734.52 | 106 | 173 | 6.93 | 17.69 | 41 | Children | Non-exacerbation |
| W076 | 716.9 | 66 | 129 | 10.86 | 23.16 | 38 | Adults | Exacerbation |
| W077 | 705.6 | 76 | 139 | 9.28 | 21.15 | 39 | Adults | Non-exacerbation |
| W078 | 651.6 | 155 | 295 | 4.2 | 9.2 | 21 | Adults | Non-exacerbation |
| W079 | 587.1 | 37 | 40 | 15.87 | 61.16 | 34 | Adults | Non-exacerbation |
| W080 | 586.82 | 52 | 164 | 11.28 | 14.91 | 28 | Adults | Exacerbation |
| W081 | 566.8 | 130 | 189 | 4.36 | 12.5 | 30 | Adults | Non-exacerbation |
| W082 | 552.35 | 55 | 207 | 10.04 | 11.12 | 27 | Adults | Non-exacerbation |
| W083 | 519.85 | 49 | 262 | 10.61 | 8.27 | 27 | Children | Exacerbation |
| W084 | 506.62 | 34 | 272 | 14.9 | 7.76 | 23 | Adults | Non-exacerbation |
| W085 | 455.87 | 26 | 41 | 17.53 | 46.33 | 24 | Adults | Non-exacerbation |
| W086 | 448.17 | 69 | 116 | 6.5 | 16.1 | 23 | Children | Non-exacerbation |
| W087 | 438.35 | 89 | 201 | 4.93 | 9.09 | 28 | Children | Non-exacerbation |
| W088 | 438.05 | 35 | 219 | 12.52 | 8.33 | 24 | Adults | Exacerbation |
| W089 | 434.85 | 171 | 178 | 2.54 | 10.18 | 14 | Children | Non-exacerbation |
| W090 | 433 | 27 | 30 | 16.04 | 60.14 | 21 | Adults | Non-exacerbation |
| W091 | 428.83 | 61 | 154 | 7.03 | 11.6 | 18 | Adults | Non-exacerbation |
| W092 | 411.75 | 94 | 94 | 4.38 | 18.25 | 14 | Adults | Non-exacerbation |
| W093 | 382.32 | 60 | 66 | 6.37 | 24.14 | 20 | Children | Non-exacerbation |
| W094 | 339.52 | 69 | 276 | 4.92 | 5.13 | 24 | Adults | Exacerbation |
| W095 | 335.88 | 40 | 221 | 8.4 | 6.33 | 18 | Adults | Non-exacerbation |
| W096 | 253.92 | 93 | 196 | 2.73 | 5.4 | 9 | Adults | Non-exacerbation |
| W097 | 252.65 | 29 | 103 | 8.71 | 10.22 | 12 | Adults | Non-exacerbation |
| W098 | 245.18 | 25 | 104 | 9.81 | 9.82 | 15 | Adults | Non-exacerbation |
| W099 | 212.17 | 50 | 213 | 4.24 | 4.15 | 6 | Children | Exacerbation |
| W100 | 210.42 | 11 | 11 | 19.13 | 79.7 | 10 | Adults | Non-exacerbation |
| W101 | 187.88 | 21 | 182 | 8.95 | 4.3 | 9 | Adults | Non-exacerbation |
| W102 | 162.57 | 46 | 117 | 3.53 | 5.79 | 5 | Adults | Non-exacerbation |
| W103 | 120.08 | 15 | 15 | 8.01 | 33.36 | 7 | Adults | Non-exacerbation |
| W104 | 110.42 | 11 | 113 | 10.04 | 4.07 | 5 | Adults | Non-exacerbation |
| W105 | 107 | 7 | 7 | 15.29 | 63.69 | 6 | Adults | Non-exacerbation |
| W106 | 103.77 | 8 | 52 | 12.97 | 8.31 | 6 | Adults | Non-exacerbation |
| W107 | 88.95 | 16 | 160 | 5.56 | 2.32 | 3 | Adults | Non-exacerbation |
| W108 | 87.42 | 8 | 8 | 10.93 | 45.53 | 6 | Adults | Non-exacerbation |
| W109 | 85.58 | 13 | 95 | 6.58 | 3.75 | 4 | Adults | Non-exacerbation |
| W110 | 77.87 | 60 | 122 | 1.3 | 2.66 | 5 | Adults | Non-exacerbation |
| W111 | 72.42 | 6 | 8 | 12.07 | 37.72 | 5 | Children | Non-exacerbation |
| W112 | 66.05 | 16 | 22 | 4.13 | 12.51 | 2 | Children | Non-exacerbation |
| W113 | 54.25 | 6 | 6 | 9.04 | 37.67 | 3 | Adults | Non-exacerbation |
| W114 | 50.03 | 46 | 174 | 1.09 | 1.2 | 2 | Children | Exacerbation |
| W115 | 45.25 | 3 | 3 | 15.08 | 62.85 | 3 | Adults | Non-exacerbation |
| W116 | 41.45 | 7 | 10 | 5.92 | 17.27 | 2 | Children | Non-exacerbation |
| W117 | 41.35 | 5 | 21 | 8.27 | 8.2 | 2 | Adults | Non-exacerbation |
| W118 | 40.7 | 4 | 4 | 10.18 | 42.4 | 2 | Children | Non-exacerbation |
| W119 | 38.25 | 2 | 2 | 19.12 | 79.69 | 2 | Adults | Non-exacerbation |
| W120 | 36.57 | 3 | 3 | 12.19 | 50.79 | 3 | Adults | Non-exacerbation |
| W121 | 32.45 | 4 | 4 | 8.11 | 33.8 | 2 | Adults | Non-exacerbation |
| W122 | 32.27 | 3 | 3 | 10.76 | 44.81 | 2 | Adults | Non-exacerbation |
| W123 | 31 | 30 | 72 | 1.03 | 1.79 | 2 | Children | Non-exacerbation |
| W124 | 30.5 | 3 | 3 | 10.17 | 42.36 | 2 | Adults | Non-exacerbation |
| W125 | 30.25 | 3 | 3 | 10.08 | 42.01 | 2 | Children | Non-exacerbation |
| W126 | 28.23 | 3 | 3 | 9.41 | 39.21 | 3 | Adults | Non-exacerbation |
| W127 | 27.48 | 3 | 3 | 9.16 | 38.17 | 2 | Children | Non-exacerbation |
| W128 | 26.47 | 106 | 111 | 0.25 | 0.99 | 0 | Children | Exacerbation |
| W129 | 25.35 | 3 | 3 | 8.45 | 35.21 | 2 | Adults | Non-exacerbation |
| W130 | 23.02 | 3 | 3 | 7.67 | 31.97 | 1 | Children | Non-exacerbation |
| W131 | 21.33 | 16 | 47 | 1.33 | 1.89 | 0 | Children | Non-exacerbation |
| W132 | 20.75 | 2 | 2 | 10.38 | 43.23 | 2 | Adults | Non-exacerbation |
| W133 | 20 | 4 | 4 | 5 | 20.83 | 0 | Children | Non-exacerbation |
| W134 | 18.97 | 5 | 8 | 3.79 | 9.88 | 1 | Children | Non-exacerbation |
| W135 | 18.77 | 50 | 99 | 0.38 | 0.79 | 0 | Children | Non-exacerbation |
| W136 | 17.63 | 2 | 3 | 8.82 | 24.49 | 1 | Adults | Non-exacerbation |
| W137 | 17.5 | 3 | 3 | 5.83 | 24.31 | 0 | Adults | Non-exacerbation |
| W138 | 16.03 | 3 | 3 | 5.34 | 22.27 | 1 | Adults | Non-exacerbation |
| W139 | 15.78 | 50 | 50 | 0.32 | 1.32 | 0 | Adults | Non-exacerbation |
| W140 | 15.65 | 43 | 93 | 0.36 | 0.7 | 0 | Children | Non-exacerbation |
| W141 | 15.1 | 3 | 3 | 5.03 | 20.97 | 0 | Adults | Non-exacerbation |
| W142 | 15.07 | 7 | 12 | 2.15 | 5.23 | 0 | Adults | Non-exacerbation |
| W143 | 14.18 | 2 | 2 | 7.09 | 29.55 | 0 | Adults | Non-exacerbation |
| W144 | 13.07 | 3 | 3 | 4.36 | 18.15 | 0 | Adults | Non-exacerbation |
| W145 | 11.75 | 3 | 3 | 3.92 | 16.32 | 0 | Adults | Non-exacerbation |
| W146 | 11.57 | 3 | 3 | 3.86 | 16.06 | 0 | Adults | Non-exacerbation |
| W147 | 10.5 | 3 | 3 | 3.5 | 14.58 | 0 | Adults | Non-exacerbation |
| W148 | 8.82 | 5 | 8 | 1.76 | 4.59 | 0 | Children | Non-exacerbation |
| W149 | 8.5 | 97 | 125 | 0.09 | 0.28 | 0 | Adults | Exacerbation |
| W150 | 7.57 | 3 | 3 | 2.52 | 10.51 | 0 | Adults | Non-exacerbation |
| W151 | 7.5 | 3 | 4 | 2.5 | 7.81 | 0 | Adults | Non-exacerbation |
| W152 | 7.15 | 2 | 2 | 3.58 | 14.9 | 0 | Children | Non-exacerbation |
| W153 | 6.5 | 3 | 3 | 2.17 | 9.03 | 0 | Children | Non-exacerbation |
| W154 | 5.03 | 2 | 2 | 2.52 | 10.49 | 0 | Children | Non-exacerbation |
| W155 | 4.72 | 7 | 9 | 0.67 | 2.18 | 0 | Children | Non-exacerbation |
| W156 | 4 | 14 | 73 | 0.29 | 0.23 | 0 | Adults | Non-exacerbation |
| W157 | 3.72 | 12 | 46 | 0.31 | 0.34 | 0 | Children | Exacerbation |
| W158 | 3.72 | 39 | 82 | 0.1 | 0.19 | 0 | Children | Non-exacerbation |
| W159 | 3.5 | 2 | 19 | 1.75 | 0.77 | 0 | Adults | Non-exacerbation |
| W160 | 3.28 | 29 | 45 | 0.11 | 0.3 | 0 | Children | Non-exacerbation |
| W161 | 3.2 | 40 | 64 | 0.08 | 0.21 | 0 | Adults | Non-exacerbation |
| W162 | 3.12 | 45 | 117 | 0.07 | 0.11 | 0 | Adults | Non-exacerbation |
| W163 | 2.93 | 33 | 76 | 0.09 | 0.16 | 0 | Adults | Non-exacerbation |
| W164 | 2.85 | 2 | 2 | 1.43 | 5.94 | 0 | Children | Non-exacerbation |
| W165 | 2.57 | 23 | 92 | 0.11 | 0.12 | 0 | Adults | Non-exacerbation |
| W166 | 2.28 | 2 | 2 | 1.14 | 4.76 | 0 | Children | Non-exacerbation |
| W167 | 1.7 | 8 | 8 | 0.21 | 0.89 | 0 | Adults | Non-exacerbation |
| W168 | 1.62 | 20 | 74 | 0.08 | 0.09 | 0 | Adults | Non-exacerbation |
| W169 | 1.58 | 27 | 76 | 0.06 | 0.09 | 0 | Adults | Non-exacerbation |
| W170 | 1.48 | 2 | 7 | 0.74 | 0.88 | 0 | Children | Exacerbation |
| W171 | 1.23 | 18 | 34 | 0.07 | 0.15 | 0 | Children | Non-exacerbation |
| W172 | 1.07 | 13 | 21 | 0.08 | 0.21 | 0 | Adults | Exacerbation |
| W173 | 0.8 | 14 | 34 | 0.06 | 0.1 | 0 | Children | Non-exacerbation |
| W174 | 0.78 | 13 | 55 | 0.06 | 0.06 | 0 | Children | Non-exacerbation |
| W175 | 0.77 | 5 | 5 | 0.15 | 0.64 | 0 | Children | Non-exacerbation |
| W176 | 0.63 | 6 | 24 | 0.11 | 0.11 | 0 | Children | Non-exacerbation |
| W177 | 0.62 | 7 | 110 | 0.09 | 0.02 | 0 | Adults | Non-exacerbation |
| W178 | 0.4 | 11 | 82 | 0.04 | 0.02 | 0 | Adults | Non-exacerbation |
| W179 | 0.37 | 4 | 4 | 0.09 | 0.38 | 0 | Adults | Non-exacerbation |
| W180 | 0.35 | 3 | 3 | 0.12 | 0.49 | 0 | Adults | Non-exacerbation |
| W181 | 0.3 | 2 | 2 | 0.15 | 0.62 | 0 | Adults | Non-exacerbation |
| W182 | 0.3 | 3 | 3 | 0.1 | 0.42 | 0 | Adults | Non-exacerbation |
| W183 | 0.3 | 5 | 15 | 0.06 | 0.08 | 0 | Adults | Non-exacerbation |
| W184 | 0.2 | 4 | 4 | 0.05 | 0.21 | 0 | Adults | Non-exacerbation |
| W185 | 0.2 | 3 | 3 | 0.07 | 0.28 | 0 | Adults | Non-exacerbation |
| W186 | 0.17 | 2 | 2 | 0.08 | 0.35 | 0 | Adults | Non-exacerbation |
| W187 | 0.13 | 2 | 5 | 0.07 | 0.11 | 0 | Children | Non-exacerbation |
| W188 | 0.12 | 2 | 135 | 0.06 | 0 | 0 | Adults | Non-exacerbation |
| W189 | 0.1 | 2 | 2 | 0.05 | 0.21 | 0 | Children | Non-exacerbation |
| W190 | 0.1 | 1 | 1 | 0.1 | 0.42 | 0 | Adults | Non-exacerbation |
| W191 | 0.07 | 1 | 1 | 0.07 | 0.28 | 0 | Adults | Non-exacerbation |
| W192 | 0.03 | 1 | 1 | 0.03 | 0.14 | 0 | Adults | Non-exacerbation |
| W193 | 0.03 | 1 | 1 | 0.03 | 0.14 | 0 | Children | Non-exacerbation |
| W194 | 0.03 | 1 | 1 | 0.03 | 0.14 | 0 | Children | Non-exacerbation |
| W195 | 0.03 | 1 | 1 | 0.03 | 0.14 | 0 | Adults | Non-exacerbation |
| W196 | 0.03 | 1 | 1 | 0.03 | 0.14 | 0 | Children | Non-exacerbation |
| W197 | 0.03 | 1 | 1 | 0.03 | 0.14 | 0 | Adults | Non-exacerbation |
| W198 | 0.03 | 1 | 1 | 0.03 | 0.14 | 0 | Adults | Non-exacerbation |
