# AIIMS adults: evaluation plan

## 1. Cohort split logic

- Full cohort (130 patients): Stratified 80:20 patient-level split. Keep the exacerbation proportions.
- External validation (20%): 26 patients. Completely held out for final independent evaluation. Same exacerbation ratio as the full cohort.
- Internal cohort (80%): 104 patients. Same exacerbation ratio as the external set. Do a further stratified 80:20 split:
  - Training: 83 patients. Same ratio.
  - Validation: 21 patients. Same ratio.
- Within training (83 patients): Two separate evaluation strategies:
  - Temporal holdout: 80% past data, 20% future data.
  - Random masking: 80% observed values, 20% randomly masked values.
- Apply both strategies separately to HR, HRV and temperature.

## 2. Patient split numbers

| Cohort | Exacerbation | Non-exacerbation | Total | Exacerbation ratio |
|---|---|---|---|---|
| Full cohort | 26 | 104 | 130 | 20.00% |
| External validation (20%) | 5 | 21 | 26 | 19.23% |
| Internal cohort (80%) | 21 | 83 | 104 | 20.19% |
| Training (80% of internal) | 17 | 66 | 83 | 20.48% |
| Internal validation (20% of internal) | 4 | 17 | 21 | 19.05% |

**Real ratios.** Whole patients cannot hit 20.00% exactly in every set. The largest difference from the full cohort is 0.95 percentage points (Internal validation (20% of internal)). In every set the exacerbation count is the whole number closest to the parent's ratio.

Every row adds up (Exacerbation + Non-exacerbation = Total), and each pair of child sets adds up to its parent.

## 3. Temporal and random masking

| Strategy | Training portion (80%) | Held-out portion (20%) |
|---|---|---|
| Temporal holdout | Past observations | Future observations |
| Random masking | Observed values | Randomly masked values |

Applied independently to HR, HRV and temperature.

## Assumptions and rounding choices

### Rounding

1. Patients are rounded to the nearest whole patient, with halves rounded up, separately within the exacerbation and non-exacerbation groups. The set size is the sum of the two.
2. External: 26 × 20% = 5.2 → 5; 104 × 20% = 20.8 → 21. The internal cohort is the remainder.
3. Validation: 21 × 20% = 4.2 → 4; 83 × 20% = 16.6 → 17. Training is the remainder.
4. Within a patient and channel, the held-out count is 20% of that patient's readings, rounded to the nearest whole reading.

### Cohort

5. **Population:** AIIMS adults only. Of 133 adults, 1 had no valid HR and 2 were recorded only after the exacerbation sheet ends, so their status is unknown. That leaves N = 130.
6. **Exacerbation patient:** at least one exacerbation day with an HRV reading (a scoreable day), the definition the earlier split used. 32 patients have any exacerbation day in their cleaned record; 6 of them have none with HRV and are counted as non-exacerbation for the split.
7. **Patients with HR but no HRV stay in the split**, as before, but have no scoreable day. 110 of the 130 patients have scoreable days.
8. **Labels:** days after 14 Sep 2026 are unlabelled and never scored, rather than counted as non-exacerbation.
9. **The external set is fixed.** Training and validation are redrawn for each of 5 seeds; their sizes and ratios do not change.
10. **Stratifying balances patients, not days.** The number of exacerbation days in each set still varies:

| set | patients | patients with scoreable days | scoreable days (has HRV) | exacerbation days | episodes | exacerbation days % | next-day onset positives |
|---|---|---|---|---|---|---|---|
| Full cohort | 130 | 110 | 9,652 | 125 | 38 | 1.3 | 33 |
| External validation | 26 | 25 | 2,271 | 7 | 6 | 0.31 | 5 |
| Internal cohort | 104 | 85 | 7,381 | 118 | 32 | 1.6 | 28 |
| Training | 83 | 67 | 6,000 | 88 | 27 | 1.47 | 24 |
| Internal validation | 21 | 18 | 1,381 | 30 | 5 | 2.17 | 4 |

### Data and cleaning

11. **Source:** the new export, plus earlier minutes that it no longer holds (2,980,602 minutes). Where both have a minute, they agree.
12. **Time:** timestamps are floored to the minute, on the exported clock (+05:30). Several readings in one minute are averaged.
13. **Chunks** cover start up to, but not including, end. A chunk's count is divided evenly across its minutes. Re-uploaded chunks keep the largest count. Overlapping chunks take the larger per-minute value.
14. **Ghost steps [TO CONFIRM]:** a chunk under 100 steps has its steps set to missing. HR and other variables in those minutes are kept. It is applied per chunk, not per day.
15. **Sleep stages** are spread as a share of each block's minutes, because the device gives no stage order.
16. **Sleep from the earlier files is not used**, because its clock cannot be repaired. Those minutes have unknown sleep status.
17. **Thresholds are inclusive** (48 and 210 for HR; 95 and 104 for temperature). Temperature is taken as °F.
18. **Holdouts** need at least 20 readings of a channel. A hidden reading is scored against the method's latest estimate at or before its time.
19. **Group comparisons** use the internal cohort only, so the external set stays unseen.

Readings available for the two holdout strategies in the training patients (the same counts apply to each strategy):

| signal | training patients with the signal | patients usable (≥20 readings) | readings | training portion (80%) | held-out portion (20%) |
|---|---|---|---|---|---|
| HR | 83 | 79 | 5,697,467 | 4,557,979 | 1,139,488 |
| HRV | 67 | 65 | 313,830 | 251,065 | 62,765 |
| Temperature | 75 | 66 | 364,977 | 291,983 | 72,994 |
