# AIIMS cohort (adults + children): evaluation plan

## 1. Cohort split logic

- Full cohort (198 patients): Stratified 80:20 patient-level split. Keep the exacerbation proportions. Strata are group (adult, child) × exacerbation, so both groups are in every set.
- External validation (20%): 39 patients. Completely held out for final independent evaluation. Same exacerbation ratio as the full cohort.
- Internal cohort (80%): 159 patients. Same exacerbation ratio as the external set. Do a further stratified 80:20 split:
  - Training: 127 patients. Same ratio.
  - Validation: 32 patients. Same ratio.
- Within training (127 patients): Two separate evaluation strategies:
  - Temporal holdout: 80% past data, 20% future data.
  - Random masking: 80% observed values, 20% randomly masked values.
- Apply both strategies separately to HR, HRV and temperature.

## 2. Patient split numbers

| Cohort | Exacerbation | Non-exacerbation | Total | Exacerbation ratio |
|---|---|---|---|---|
| Full cohort | 47 | 151 | 198 | 23.74% |
| External validation (20%) | 9 | 30 | 39 | 23.08% |
| Internal cohort (80%) | 38 | 121 | 159 | 23.90% |
| Training (80% of internal) | 31 | 96 | 127 | 24.41% |
| Internal validation (20% of internal) | 7 | 25 | 32 | 21.88% |

**Real ratios.** Whole patients cannot hit 23.74% exactly in every set. The largest difference from the full cohort is 1.86 percentage points (Internal validation (20% of internal)).

Every row adds up (Exacerbation + Non-exacerbation = Total), and each pair of child sets adds up to its parent.

### By group

| group | cohort | exacerbation | non_exacerbation | total | ratio |
|---|---|---|---|---|---|
| Adults | Full cohort | 26 | 101 | 127 | 20.47% |
| Adults | External validation (20%) | 5 | 20 | 25 | 20.00% |
| Adults | Internal cohort (80%) | 21 | 81 | 102 | 20.59% |
| Adults | Training (80% of internal) | 17 | 64 | 81 | 20.99% |
| Adults | Internal validation (20% of internal) | 4 | 17 | 21 | 19.05% |
| Children | Full cohort | 21 | 50 | 71 | 29.58% |
| Children | External validation (20%) | 4 | 10 | 14 | 28.57% |
| Children | Internal cohort (80%) | 17 | 40 | 57 | 29.82% |
| Children | Training (80% of internal) | 14 | 32 | 46 | 30.43% |
| Children | Internal validation (20% of internal) | 3 | 8 | 11 | 27.27% |

## 3. Temporal and random masking

| Strategy | Training portion (80%) | Held-out portion (20%) |
|---|---|---|
| Temporal holdout | Past observations | Future observations |
| Random masking | Observed values | Randomly masked values |

Applied independently to HR, HRV and temperature.

## Assumptions and rounding choices

### Rounding

1. Patients are rounded to the nearest whole patient, with halves rounded up, separately within each stratum (adult or child × exacerbation or not). A set's size is the sum of its four strata, so it can sit one patient off 20% of its parent.
2. Within a patient and channel, the held-out count is 20% of that patient's readings, rounded to the nearest whole reading.

### Cohort

3. **Population:** AIIMS adults and children together. Of 209 patients in the sheet, 11 had no valid HR. That leaves N = 198.
4. **Exacerbation patient:** at least one exacerbation day with valid HR (a scoreable day). 77 patients have an episode in the sheet; 47 of them have one on a day with valid HR.
5. **Scoreable day:** a day with at least one valid HR minute. Days after 24 Nov 2026 would be unlabelled; the data end on 19 Nov 2026, so there are none.
6. **The external set is fixed.** Training and validation are redrawn for each of 5 seeds; their sizes do not change.
7. **Stratifying balances patients, not days.** The number of exacerbation days in each set still varies:

| set | patients | scoreable days (valid HR) | exacerbation days | episodes | exacerbation days % | onset positives (1-3 days) | next-day onset positives |
|---|---|---|---|---|---|---|---|
| Full cohort | 198 | 15,786 | 338 | 66 | 2.14 | 152 | 51 |
| External validation | 39 | 3,321 | 28 | 12 | 0.84 | 20 | 7 |
| Internal cohort | 159 | 12,465 | 310 | 54 | 2.49 | 132 | 44 |
| Training | 127 | 9,436 | 242 | 42 | 2.56 | 102 | 34 |
| Internal validation | 32 | 3,029 | 68 | 12 | 2.24 | 30 | 10 |

### Data and cleaning

8. **Source:** the watch export alone (dated 20 Nov 2026). The earlier files are not used.
9. **Time:** timestamps are floored to the minute, on the exported clock (+05:30). Several readings in one minute are averaged.
10. **Chunks** cover start up to, but not including, end. A chunk's count is divided evenly across its minutes. Re-uploaded chunks keep the largest count. Overlapping chunks take the larger per-minute value.
11. **Ghost steps (decided):** a chunk under 100 steps has its steps set to missing. HR and other variables in those minutes are kept. It is applied per chunk, not per day.
12. **Sleep stages** are spread as a share of each block's minutes, because the device gives no stage order.
13. **SpO2 goes to no model.** It is too sparse to describe a day (section 8 of the EDA has the numbers).
14. **Thresholds are inclusive** (48 and 210 for HR; 95 and 104 for temperature). Temperature is taken as °F.
15. **Episodes** run from the earlier to the later of their two sheet dates, both days included (adults: start to end; children: onset to visit).
16. **Holdouts** need at least 20 readings of a channel. A hidden reading is scored against the method's latest estimate at or before its time.
17. **Group comparisons** use the internal cohort only, so the external set stays unseen.

Readings available for the two holdout strategies in the training patients (the same counts apply to each strategy):

| signal | training patients with the signal | patients usable (≥20 readings) | readings | training portion (80%) | held-out portion (20%) |
|---|---|---|---|---|---|
| HR | 127 | 116 | 5,243,275 | 4,194,625 | 1,048,650 |
| HRV | 91 | 77 | 264,608 | 211,688 | 52,920 |
| Temperature | 77 | 66 | 331,400 | 265,120 | 66,280 |
