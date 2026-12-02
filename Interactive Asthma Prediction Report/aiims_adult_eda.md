# AIIMS adult cohort: exploratory data analysis

Wearable data through 19 Nov 2026; exacerbation labels through 14 Sep 2026. Every number is computed by `scripts/aiims_eda.py` from the cleaned data. Patients are shown only as ranks, never by id.

## 1. Summary

- **Final cohort: 130 AIIMS adults**, 26 with a scoreable exacerbation (20.0%) and 104 without.
- **Cleaning kept 9,375,938 of 14,208,856 one-minute rows (66.0%).** The rest had no valid heart rate.
- **9,652 scoreable days, 125 exacerbation days (1.30%), 38 episodes.**
- **Thresholds:** the HR rule removes 0.06% of HR values and the temperature rule 19.3% of temperature values.
- **The ghost-step rule needs a decision.** It removes 48.2% of step chunks and 12.1% of steps, but 51.1% of those chunk minutes have a heart rate (section 8).
- **Exacerbation patients were followed longer and wore the watch more** (internal cohort): median 190 vs 46 labelled days, 12.7 vs 9.0 worn hours a day. A model can pick this up as a proxy, so it must not be read as a physiological signal (section 7).
- **1,185 recorded days (93 patients) fall after the exacerbation sheet ends** and cannot be scored until it is updated.

### Suggested charts

1. Records through Steps 1–3 as a funnel (section 3).
2. Missing-data rate per variable as bars (section 4).
3. A histogram per variable (section 5).
4. Hours per worn day across patients, sorted (Appendix A).
5. Exacerbation vs non-exacerbation group, one small panel per measure (section 7).
6. The patient split as a tree (`aiims_adult_evaluation_plan.md`).

## 2. Cleaning, in the order applied

| step | rule |
|---|---|
| 1. One timescale | 1-minute rows. HR, HRV, temperature: the reading in that minute. Steps and sleep chunks (start, end, count) are spread evenly across their minutes |
| 2. Thresholds | HR kept 48–210. Temperature kept 95–104. A step chunk with fewer than 100 steps is ghost data. HRV and sleep: no filter. Invalid values become missing |
| 3. HR filter | A minute is kept only if it has a valid HR. Otherwise HRV, temperature, steps and sleep for that minute are removed |

## 3. Records and patients before and after each step

Raw rows are the source records (a step or sleep row is one chunk). From Step 1 on, a row is one minute and a variable's count is the minutes holding a value. Steps count minutes inside a chunk; sleep counts minutes inside a sleep block. 2,980,602 minutes exist only in the earlier files, which had already dropped minutes without HR, so the true number of no-HR minutes is higher than Step 3 shows.

| stage | rows | patients | HR | HRV | Temperature | Steps | Sleep |
|---|---|---|---|---|---|---|---|
| Raw records | 11,753,122 | 133 | 9,403,804 | 676,590 | 1,120,763 | 513,818 | 38,147 |
| After Step 1 (1-minute rows) | 14,208,856 | 133 | 9,381,310 | 675,825 | 1,111,264 | 5,032,181 | 3,371,726 |
| After Step 2 (thresholds) | 14,208,856 | 133 | 9,375,938 | 675,825 | 897,076 | 2,607,896 | 3,371,726 |
| After Step 3 (HR filter) | 9,375,938 | 132 | 9,375,938 | 511,478 | 574,083 | 1,205,111 | 1,451,379 |

### Patients with at least one value

| stage | any | HR | HRV | Temperature | Steps | Sleep |
|---|---|---|---|---|---|---|
| Raw records | 133 | 132 | 116 | 133 | 115 | 125 |
| After Step 1 (1-minute rows) | 133 | 132 | 116 | 133 | 115 | 125 |
| After Step 2 (thresholds) | 133 | 132 | 116 | 123 | 114 | 125 |
| After Step 3 (HR filter) | 132 | 132 | 111 | 118 | 113 | 110 |

## 4. Missing-data rate

### Final cleaned data (after Step 3)

For steps and sleep, a minute outside any chunk during a recorded period is *recorded as none*. *Missing* means the status is unknown.

| variable | minutes with a value | value % | recorded as none % | missing % |
|---|---|---|---|---|
| HR | 9,375,938 | 100 | 0 | 0 |
| HRV | 511,478 | 5.46 | 0 | 94.54 |
| Temperature | 574,083 | 6.12 | 0 | 93.88 |
| Steps (inside a kept chunk) | 1,205,111 | 12.85 | 64.88 | 22.27 |
| Sleep (inside a sleep block) | 1,451,379 | 15.48 | 48.18 | 36.34 |

### By stage

| stage | minute rows | HR missing % | HRV missing % | Temperature missing % | Steps status unknown % | Sleep status unknown % |
|---|---|---|---|---|---|---|
| After Step 1 (1-minute rows) | 14,208,856 | 33.98 | 95.24 | 92.18 | 12.41 | 30.61 |
| After Step 2 (thresholds) | 14,208,856 | 34.01 | 95.24 | 93.69 | 29.47 | 30.61 |
| After Step 3 (HR filter) | 9,375,938 | 0 | 94.54 | 93.88 | 22.27 | 36.34 |

## 5. Distribution of each variable (final cleaned data)

| variable | n | min | p1 | p5 | p25 | p50 | p75 | p95 | p99 | max | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HR (bpm) | 9,375,938 | 48 | 56 | 60 | 72 | 85 | 97 | 118 | 133 | 203 | 86.02 |
| HRV (device units) | 511,478 | 22 | 27 | 31 | 48 | 85 | 121 | 128 | 129 | 129 | 83.46 |
| Temperature (°F) | 574,083 | 95 | 95 | 95 | 97 | 97 | 98 | 99 | 100 | 104 | 97.06 |
| Steps per minute (kept chunks) | 1,205,111 | 10 | 10.1 | 10.7 | 14.5 | 22 | 37.6 | 80.8 | 104.8 | 194.4 | 30.2 |

### Daily totals

| variable | patient-days | p5 | p25 | median | p75 | p95 |
|---|---|---|---|---|---|---|
| Worn minutes per day | 13,724 | 6 | 187 | 694 | 1,146 | 1,370 |
| Steps per day (kept chunks) | 11,392 | 0 | 142.97 | 1,953.25 | 4,952.23 | 10,375.02 |
| Sleep hours per day (worn minutes) | 9,329 | 0 | 0 | 1.08 | 5.22 | 8.08 |

### Histograms

| variable | bin | minutes | share % |
|---|---|---|---|
| HR (bpm) | 45–55 | 56,372 | 0.6 |
| HR (bpm) | 55–65 | 1,025,651 | 10.94 |
| HR (bpm) | 65–75 | 1,637,468 | 17.46 |
| HR (bpm) | 75–85 | 1,931,628 | 20.6 |
| HR (bpm) | 85–95 | 1,914,167 | 20.42 |
| HR (bpm) | 95–105 | 1,409,039 | 15.03 |
| HR (bpm) | 105–115 | 759,592 | 8.1 |
| HR (bpm) | 115–125 | 456,682 | 4.87 |
| HR (bpm) | 125–135 | 99,145 | 1.06 |
| HR (bpm) | 135–145 | 49,054 | 0.52 |
| HR (bpm) | 145–155 | 18,284 | 0.2 |
| HR (bpm) | 155–165 | 9,688 | 0.1 |
| HR (bpm) | 165–175 | 4,422 | 0.05 |
| HR (bpm) | 175–185 | 2,487 | 0.03 |
| HR (bpm) | 185–195 | 1,682 | 0.02 |
| HR (bpm) | 195–205 | 577 | 0.01 |
| HR (bpm) | 205–206 | 0 | 0 |
| HRV (device units) | 0–10 | 0 | 0 |
| HRV (device units) | 10–20 | 0 | 0 |
| HRV (device units) | 20–30 | 17,566 | 3.43 |
| HRV (device units) | 30–40 | 69,007 | 13.49 |
| HRV (device units) | 40–50 | 46,658 | 9.12 |
| HRV (device units) | 50–60 | 34,235 | 6.69 |
| HRV (device units) | 60–70 | 33,558 | 6.56 |
| HRV (device units) | 70–80 | 35,402 | 6.92 |
| HRV (device units) | 80–90 | 34,290 | 6.7 |
| HRV (device units) | 90–100 | 30,004 | 5.87 |
| HRV (device units) | 100–110 | 27,765 | 5.43 |
| HRV (device units) | 110–120 | 28,072 | 5.49 |
| HRV (device units) | 120–130 | 154,921 | 30.29 |
| HRV (device units) | 130–131 | 0 | 0 |
| Temperature (°F) | 95–96 | 44,463 | 7.75 |
| Temperature (°F) | 96–97 | 84,244 | 14.67 |
| Temperature (°F) | 97–98 | 288,246 | 50.21 |
| Temperature (°F) | 98–99 | 123,831 | 21.57 |
| Temperature (°F) | 99–100 | 24,135 | 4.2 |
| Temperature (°F) | 100–101 | 3,817 | 0.66 |
| Temperature (°F) | 101–102 | 2,151 | 0.37 |
| Temperature (°F) | 102–103 | 2,035 | 0.35 |
| Temperature (°F) | 103–104 | 707 | 0.12 |
| Temperature (°F) | 104–105 | 454 | 0.08 |
| Steps per minute (kept chunks) | 10–15 | 322,956 | 26.8 |
| Steps per minute (kept chunks) | 15–20 | 213,302 | 17.7 |
| Steps per minute (kept chunks) | 20–30 | 251,126 | 20.84 |
| Steps per minute (kept chunks) | 30–40 | 143,512 | 11.91 |
| Steps per minute (kept chunks) | 40–60 | 143,865 | 11.94 |
| Steps per minute (kept chunks) | 60–80 | 67,772 | 5.62 |
| Steps per minute (kept chunks) | 80–100 | 40,870 | 3.39 |
| Steps per minute (kept chunks) | 100–130 | 21,266 | 1.76 |
| Steps per minute (kept chunks) | 130–200 | 442 | 0.04 |
| Steps per minute (kept chunks) | 200–201 | 0 | 0 |

## 6. Wear time

Wear is a kept minute (valid HR). Enrolled time runs from a patient's first to last kept minute. One row per patient is in Appendix A.

| measure | median (IQR) | min | max |
|---|---|---|---|
| Worn hours, total | 766.3 (113.0–1,779.7) | 0.1 | 6,488.97 |
| Days worn | 78.0 (26.8–177.2) | 2 | 375 |
| Hours per worn day | 10.0 (5.0–13.6) | 0.04 | 21.1 |
| Wear % of enrolled time | 19.0 (5.9–35.5) | 0 | 85.68 |
| Days with 8+ hours | 35.5 (5.8–98.2) | 0 | 350 |

## 7. Exacerbation vs non-exacerbation

**Internal cohort only (104 patients)**, so the external set stays unseen. Labelled days only. 5 patient(s) had an exacerbation day with no HRV reading, so they fit neither group and are left out here. Values are median (IQR) of each patient's mean. These comparisons are exploratory and not corrected for multiple testing.

| measure | Exacerbation (n=21) | Non-exacerbation (n=78) | patients with data | p |
|---|---|---|---|---|
| Age, years | 38.0 (31.0–42.5) | 37.0 (25.0–48.0) | 19 / 71 | 0.976 |
| Labelled days recorded | 190.0 (135.0–212.0) | 46.0 (14.0–101.0) | 21 / 78 | <0.001 |
| Worn hours per day | 12.7 (10.4–14.9) | 9.0 (2.8–13.2) | 21 / 78 | 0.004 |
| HR, bpm | 84.8 (82.2–88.8) | 84.8 (79.0–89.9) | 21 / 78 | 0.409 |
| HRV, device units | 81.4 (72.0–91.2) | 78.9 (73.5–83.1) | 21 / 60 | 0.329 |
| Temperature, °F | 97.0 (96.8–97.2) | 97.2 (96.9–97.5) | 21 / 65 | 0.091 |
| Steps per day (kept chunks) | 2,830.0 (1,695.5–3,291.5) | 2,029.3 (866.7–3,553.0) | 21 / 66 | 0.206 |
| Sleep hours per day | 3.1 (2.0–4.2) | 1.1 (0.1–3.3) | 15 / 54 | 0.016 |
| Female, % | 73.7 | 62.0 | 19 / 71 | 0.425 |

**Read this first.** The two groups differ most in how long they were followed and how much they wore the watch. A patient followed for longer has more chance of a recorded exacerbation, so this is expected, and differences in sleep or steps per day may reflect wear rather than disease.

### Within exacerbation patients: exacerbation days vs their other days

| measure | patients | other days, median | exacerbation days, median | paired change, median | p (Wilcoxon) |
|---|---|---|---|---|---|
| HR, bpm | 21 | 84.67 | 84.73 | 1.53 | 0.216 |
| HRV, device units | 21 | 81.47 | 86.16 | -0.01 | 0.432 |
| Temperature, °F | 21 | 96.98 | 96.96 | -0.07 | 0.812 |
| Steps per day | 21 | 2,818.5 | 3,474.57 | 511.4 | 0.168 |
| Sleep hours per day | 13 | 3.22 | 4.76 | 1.19 | 0.127 |
| Worn minutes per day | 21 | 750.32 | 951 | 119.8 | 0.014 |

The within-patient view removes differences between people. Worn minutes per day is the variable to watch: if the watch is worn differently on exacerbation days, wear itself can predict the label.

## 8. Data quality problems

### The ghost-step rule, on the evidence

| chunks | count | share of chunks % | share of all steps % | minutes with HR % | HR above non-step minutes, bpm (patient median) |
|---|---|---|---|---|---|
| Below 100 (ghost) | 242,897 | 48.21 | 12.13 | 51.11 | 6.27 |
| 100 or more (kept) | 260,942 | 51.79 | 87.87 | 46.22 | 13.93 |

Chunks are all 10 minutes long, so 100 steps means 10 steps per minute. Compare the two rows above: if low-count chunks carry a heart rate about as often as high-count ones and it is raised above non-step minutes, they look like light real activity rather than ghost data. **The rule is applied as written, and it needs confirming.**

### All problems found

| problem | what was found | handling |
|---|---|---|
| Labels end before the data | Sheet ends 14 Sep 2026; data run to 19 Nov 2026: 1,185 days | Unlabelled, never scored |
| New export is partial | 39 earlier adults have none of their old minutes in it; 2,980,602 minutes exist only in the earlier files | Earlier minutes kept |
| Earlier steps clock | 5 h 30 min late against HR; moved back, matches the export on all 4.1M shared minutes | Corrected |
| Earlier sleep clock | Late for part of the study, with no clean boundary | Export sleep only; otherwise unknown |
| Steps export ends early | No step chunk after 25 Aug 2026 for any patient | Treated as unknown, not zero |
| HR out of range | 5,372 minutes (0.06%) outside 48–210 | Set missing, minute removed |
| Temperature out of range | 214,188 readings (19.3%) outside 95–104 | Set missing |
| Ghost step chunks | 2,424,285 step minutes (48.2%) | Set missing; rule to confirm |
| Follow-up differs by group | Exacerbation patients: median 190 labelled days; others: 46 | Reported; a model can use it as a proxy |
| HRV device ceiling | Values pile up at the device cap of 129 | Kept, no filter by rule |
| Patients with no usable HR | 1 | Not in the cohort |
| Patients recorded only after the sheet ends | 2 | Status unknown, not in the cohort |
| New patients | 7 in this export, none with HRV yet | Stay in the cohort if labelled, with no scoreable day |
| Patient id format | The export drops the leading zero from some ids | Restored |
| Malformed rows | A few rows with a blank timestamp or value | Dropped |

### Recording over time

| month | patients | recorded_days | labelled_days | scoreable_days | exacerbation_days |
|---|---|---|---|---|---|
| 2025-10 | 20 | 264 | 264 | 255 | 0 |
| 2025-11 | 30 | 729 | 729 | 683 | 5 |
| 2025-12 | 43 | 1,078 | 1,078 | 909 | 1 |
| 2026-01 | 52 | 1,361 | 1,361 | 1,155 | 66 |
| 2026-02 | 52 | 1,199 | 1,199 | 955 | 34 |
| 2026-03 | 52 | 1,264 | 1,264 | 955 | 8 |
| 2026-04 | 69 | 1,336 | 1,336 | 1,111 | 6 |
| 2026-05 | 69 | 1,417 | 1,417 | 1,168 | 3 |
| 2026-06 | 71 | 1,506 | 1,506 | 1,229 | 1 |
| 2026-07 | 84 | 1,247 | 1,247 | 737 | 1 |
| 2026-08 | 79 | 797 | 797 | 358 | 0 |
| 2026-09 | 51 | 684 | 341 | 137 | 0 |
| 2026-10 | 45 | 569 | 0 | 0 | 0 |
| 2026-11 | 61 | 273 | 0 | 0 | 0 |

## Appendix A. Wear time per patient

Ranked by total worn hours. W-numbers are not patient ids.

| patient | worn hours | days worn | days enrolled | hours per worn day | wear % of enrolled time | days with 8+ h | group |
|---|---|---|---|---|---|---|---|
| W001 | 6,488.97 | 375 | 378 | 17.3 | 71.53 | 350 | Non-exacerbation |
| W002 | 5,442.25 | 306 | 375 | 17.79 | 60.47 | 285 | Exacerbation |
| W003 | 5,147.35 | 289 | 387 | 17.81 | 55.42 | 247 | Exacerbation |
| W004 | 4,909.13 | 291 | 400 | 16.87 | 51.14 | 275 | Exacerbation |
| W005 | 4,209.35 | 240 | 346 | 17.54 | 50.69 | 218 | Non-exacerbation |
| W006 | 3,580.87 | 205 | 370 | 17.47 | 40.33 | 193 | Non-exacerbation |
| W007 | 3,574.18 | 227 | 379 | 15.75 | 39.29 | 174 | Exacerbation |
| W008 | 3,546.2 | 233 | 401 | 15.22 | 36.85 | 188 | Non-exacerbation |
| W009 | 3,285.57 | 267 | 387 | 12.31 | 35.37 | 181 | Non-exacerbation |
| W010 | 3,237.28 | 291 | 376 | 11.12 | 35.87 | 157 | Exacerbation |
| W011 | 3,228.83 | 201 | 364 | 16.06 | 36.96 | 155 | Non-exacerbation |
| W012 | 3,225.28 | 246 | 276 | 13.11 | 48.69 | 167 | Exacerbation |
| W013 | 3,193.4 | 223 | 324 | 14.32 | 41.07 | 169 | Exacerbation |
| W014 | 3,107.67 | 206 | 330 | 15.09 | 39.24 | 172 | Exacerbation |
| W015 | 3,081 | 307 | 375 | 10.04 | 34.23 | 156 | Non-exacerbation |
| W016 | 3,022.95 | 256 | 347 | 11.81 | 36.3 | 161 | Exacerbation |
| W017 | 2,990.75 | 254 | 370 | 11.77 | 33.68 | 178 | Exacerbation |
| W018 | 2,846.28 | 296 | 401 | 9.62 | 29.57 | 152 | Non-exacerbation |
| W019 | 2,771.88 | 192 | 345 | 14.44 | 33.48 | 139 | Exacerbation |
| W020 | 2,696.85 | 228 | 321 | 11.83 | 35.01 | 139 | Exacerbation |
| W021 | 2,447.83 | 192 | 313 | 12.75 | 32.59 | 128 | Exacerbation |
| W022 | 2,197.48 | 176 | 366 | 12.49 | 25.02 | 110 | Non-exacerbation |
| W023 | 2,137.83 | 188 | 222 | 11.37 | 40.12 | 130 | Non-exacerbation |
| W024 | 2,135.32 | 207 | 331 | 10.32 | 26.88 | 103 | Exacerbation |
| W025 | 2,104.42 | 197 | 338 | 10.68 | 25.94 | 135 | Non-exacerbation |
| W026 | 2,095.45 | 181 | 190 | 11.58 | 45.95 | 110 | Exacerbation |
| W027 | 2,058.85 | 109 | 164 | 18.89 | 52.31 | 100 | Non-exacerbation |
| W028 | 2,042.57 | 229 | 370 | 8.92 | 23 | 98 | Non-exacerbation |
| W029 | 1,942.12 | 98 | 195 | 19.82 | 41.5 | 97 | Non-exacerbation |
| W030 | 1,906.55 | 255 | 262 | 7.48 | 30.32 | 103 | Non-exacerbation |
| W031 | 1,856.85 | 123 | 223 | 15.1 | 34.69 | 105 | Non-exacerbation |
| W032 | 1,830.13 | 89 | 89 | 20.56 | 85.68 | 89 | Exacerbation |
| W033 | 1,807.53 | 212 | 374 | 8.53 | 20.14 | 80 | Non-exacerbation |
| W034 | 1,770.45 | 136 | 401 | 13.02 | 18.4 | 101 | Exacerbation |
| W035 | 1,766.07 | 124 | 130 | 14.24 | 56.6 | 103 | Non-exacerbation |
| W036 | 1,739.68 | 101 | 104 | 17.22 | 69.7 | 96 | Non-exacerbation |
| W037 | 1,733.77 | 141 | 281 | 12.3 | 25.71 | 95 | Exacerbation |
| W038 | 1,701.22 | 95 | 309 | 17.91 | 22.94 | 81 | Exacerbation |
| W039 | 1,672.25 | 121 | 199 | 13.82 | 35.01 | 86 | Non-exacerbation |
| W040 | 1,663.83 | 246 | 327 | 6.76 | 21.2 | 88 | Non-exacerbation |
| W041 | 1,643.77 | 141 | 177 | 11.66 | 38.7 | 99 | Non-exacerbation |
| W042 | 1,591.52 | 197 | 272 | 8.08 | 24.38 | 68 | Exacerbation |
| W043 | 1,570.98 | 97 | 163 | 16.2 | 40.16 | 79 | Non-exacerbation |
| W044 | 1,559.92 | 125 | 129 | 12.48 | 50.38 | 116 | Non-exacerbation |
| W045 | 1,528.15 | 181 | 212 | 8.44 | 30.03 | 92 | Exacerbation |
| W046 | 1,478.73 | 89 | 186 | 16.61 | 33.13 | 83 | Non-exacerbation |
| W047 | 1,416.58 | 133 | 244 | 10.65 | 24.19 | 77 | Non-exacerbation |
| W048 | 1,291.37 | 105 | 163 | 12.3 | 33.01 | 70 | Non-exacerbation |
| W049 | 1,236.87 | 136 | 143 | 9.09 | 36.04 | 67 | Non-exacerbation |
| W050 | 1,163.42 | 86 | 156 | 13.53 | 31.07 | 65 | Non-exacerbation |
| W051 | 1,156.72 | 242 | 256 | 4.78 | 18.83 | 32 | Exacerbation |
| W052 | 1,155 | 115 | 250 | 10.04 | 19.25 | 63 | Non-exacerbation |
| W053 | 1,132.53 | 76 | 104 | 14.9 | 45.37 | 55 | Non-exacerbation |
| W054 | 1,121.53 | 97 | 270 | 11.56 | 17.31 | 63 | Non-exacerbation |
| W055 | 1,045.62 | 75 | 147 | 13.94 | 29.64 | 59 | Non-exacerbation |
| W056 | 1,040.72 | 63 | 317 | 16.52 | 13.68 | 61 | Non-exacerbation |
| W057 | 1,023.53 | 57 | 104 | 17.96 | 41.01 | 55 | Exacerbation |
| W058 | 949.9 | 77 | 297 | 12.34 | 13.33 | 51 | Non-exacerbation |
| W059 | 909.6 | 248 | 314 | 3.67 | 12.07 | 27 | Non-exacerbation |
| W060 | 891.68 | 125 | 168 | 7.13 | 22.12 | 33 | Non-exacerbation |
| W061 | 889.73 | 175 | 193 | 5.08 | 19.21 | 39 | Non-exacerbation |
| W062 | 859.87 | 106 | 209 | 8.11 | 17.14 | 40 | Non-exacerbation |
| W063 | 855.58 | 79 | 286 | 10.83 | 12.46 | 40 | Non-exacerbation |
| W064 | 841.37 | 69 | 204 | 12.19 | 17.18 | 43 | Non-exacerbation |
| W065 | 797.58 | 79 | 187 | 10.1 | 17.77 | 43 | Exacerbation |
| W066 | 790.58 | 92 | 176 | 8.59 | 18.72 | 40 | Exacerbation |
| W067 | 742.02 | 106 | 199 | 7 | 15.54 | 37 | Non-exacerbation |
| W068 | 716.9 | 66 | 129 | 10.86 | 23.16 | 38 | Non-exacerbation |
| W069 | 705.6 | 76 | 139 | 9.28 | 21.15 | 39 | Non-exacerbation |
| W070 | 651.6 | 155 | 295 | 4.2 | 9.2 | 21 | Non-exacerbation |
| W071 | 587.1 | 37 | 40 | 15.87 | 61.16 | 34 | Non-exacerbation |
| W072 | 586.82 | 52 | 164 | 11.28 | 14.91 | 28 | Non-exacerbation |
| W073 | 566.8 | 130 | 189 | 4.36 | 12.5 | 30 | Non-exacerbation |
| W074 | 552.35 | 55 | 207 | 10.04 | 11.12 | 27 | Non-exacerbation |
| W075 | 506.62 | 34 | 272 | 14.9 | 7.76 | 23 | Non-exacerbation |
| W076 | 492.77 | 52 | 154 | 9.48 | 13.33 | 34 | Non-exacerbation |
| W077 | 464.28 | 22 | 23 | 21.1 | 84.11 | 22 | Non-exacerbation |
| W078 | 455.87 | 26 | 41 | 17.53 | 46.33 | 24 | Non-exacerbation |
| W079 | 449.17 | 44 | 142 | 10.21 | 13.18 | 28 | Non-exacerbation |
| W080 | 442.8 | 35 | 133 | 12.65 | 13.87 | 25 | Non-exacerbation |
| W081 | 438.05 | 35 | 219 | 12.52 | 8.33 | 24 | Exacerbation |
| W082 | 433 | 27 | 30 | 16.04 | 60.14 | 21 | Non-exacerbation |
| W083 | 429.33 | 46 | 180 | 9.33 | 9.94 | 23 | Non-exacerbation |
| W084 | 428.83 | 61 | 154 | 7.03 | 11.6 | 18 | Non-exacerbation |
| W085 | 411.75 | 94 | 94 | 4.38 | 18.25 | 14 | Non-exacerbation |
| W086 | 365.23 | 29 | 215 | 12.59 | 7.08 | 19 | Non-exacerbation |
| W087 | 339.52 | 69 | 276 | 4.92 | 5.13 | 24 | Non-exacerbation |
| W088 | 335.88 | 40 | 221 | 8.4 | 6.33 | 18 | Non-exacerbation |
| W089 | 275.68 | 55 | 154 | 5.01 | 7.46 | 5 | Non-exacerbation |
| W090 | 253.92 | 93 | 196 | 2.73 | 5.4 | 9 | Non-exacerbation |
| W091 | 252.65 | 29 | 103 | 8.71 | 10.22 | 12 | Non-exacerbation |
| W092 | 245.18 | 25 | 104 | 9.81 | 9.82 | 15 | Non-exacerbation |
| W093 | 210.42 | 11 | 11 | 19.13 | 79.7 | 10 | Non-exacerbation |
| W094 | 187.88 | 21 | 182 | 8.95 | 4.3 | 9 | Non-exacerbation |
| W095 | 167.33 | 14 | 134 | 11.95 | 5.2 | 10 | Non-exacerbation |
| W096 | 162.57 | 46 | 117 | 3.53 | 5.79 | 5 | Non-exacerbation |
| W097 | 161.85 | 26 | 140 | 6.22 | 4.82 | 7 | Non-exacerbation |
| W098 | 120.08 | 15 | 15 | 8.01 | 33.36 | 7 | Non-exacerbation |
| W099 | 113.85 | 17 | 232 | 6.7 | 2.04 | 7 | Non-exacerbation |
| W100 | 110.42 | 11 | 113 | 10.04 | 4.07 | 5 | Non-exacerbation |
| W101 | 107 | 7 | 7 | 15.29 | 63.69 | 6 | Non-exacerbation |
| W102 | 103.77 | 8 | 52 | 12.97 | 8.31 | 6 | Non-exacerbation |
| W103 | 88.95 | 16 | 160 | 5.56 | 2.32 | 3 | Non-exacerbation |
| W104 | 85.58 | 13 | 95 | 6.58 | 3.75 | 4 | Non-exacerbation |
| W105 | 82.43 | 31 | 58 | 2.66 | 5.92 | 5 | Non-exacerbation |
| W106 | 77.87 | 60 | 122 | 1.3 | 2.66 | 5 | Non-exacerbation |
| W107 | 51.27 | 77 | 190 | 0.67 | 1.12 | 0 | Non-exacerbation |
| W108 | 41.35 | 5 | 21 | 8.27 | 8.2 | 2 | Non-exacerbation |
| W109 | 35.47 | 5 | 5 | 7.09 | 29.56 | 3 | Non-exacerbation |
| W110 | 18.07 | 9 | 107 | 2.01 | 0.7 | 0 | Non-exacerbation |
| W111 | 15.78 | 50 | 50 | 0.32 | 1.32 | 0 | Non-exacerbation |
| W112 | 14.18 | 2 | 2 | 7.09 | 29.55 | 0 | Non-exacerbation |
| W113 | 8.5 | 97 | 125 | 0.09 | 0.28 | 0 | Non-exacerbation |
| W114 | 7.57 | 3 | 3 | 2.52 | 10.51 | 0 | Non-exacerbation |
| W115 | 4 | 14 | 73 | 0.29 | 0.23 | 0 | Non-exacerbation |
| W116 | 3.2 | 40 | 64 | 0.08 | 0.21 | 0 | Non-exacerbation |
| W117 | 3.12 | 45 | 117 | 0.07 | 0.11 | 0 | Non-exacerbation |
| W118 | 2.93 | 33 | 76 | 0.09 | 0.16 | 0 | Non-exacerbation |
| W119 | 2.57 | 23 | 92 | 0.11 | 0.12 | 0 | Non-exacerbation |
| W120 | 1.92 | 14 | 112 | 0.14 | 0.07 | 0 | Non-exacerbation |
| W121 | 1.62 | 20 | 74 | 0.08 | 0.09 | 0 | Non-exacerbation |
| W122 | 1.58 | 27 | 76 | 0.06 | 0.09 | 0 | Non-exacerbation |
| W123 | 1.07 | 13 | 21 | 0.08 | 0.21 | 0 | Non-exacerbation |
| W124 | 0.62 | 7 | 110 | 0.09 | 0.02 | 0 | Non-exacerbation |
| W125 | 0.4 | 11 | 82 | 0.04 | 0.02 | 0 | Non-exacerbation |
| W126 | 0.37 | 4 | 4 | 0.09 | 0.38 | 0 | Unlabelled |
| W127 | 0.3 | 2 | 2 | 0.15 | 0.62 | 0 | Unlabelled |
| W128 | 0.3 | 5 | 15 | 0.06 | 0.08 | 0 | Non-exacerbation |
| W129 | 0.27 | 3 | 109 | 0.09 | 0.01 | 0 | Non-exacerbation |
| W130 | 0.17 | 4 | 102 | 0.04 | 0.01 | 0 | Non-exacerbation |
| W131 | 0.12 | 2 | 135 | 0.06 | 0 | 0 | Non-exacerbation |
| W132 | 0.1 | 2 | 104 | 0.05 | 0 | 0 | Non-exacerbation |
