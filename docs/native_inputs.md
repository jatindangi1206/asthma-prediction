# Native full-time-series inputs (STraTS, Raindrop, GRU-D, Neural CDE)

Status: **inputs built and checked, nothing trained.** Waiting for approval.

```
WEARABLE_DATA=data/aiims taskset -c 2-39 .venv/bin/python scripts/native_inputs.py   # ~2 min, 36 processes
.venv/bin/python -m wearable.native                                                   # adapter self-check, no data
```

Code: `scripts/native_inputs.py` (build + checks + example), `wearable/native.py` (the four
adapters, numpy only, importable by training code). Output: `data/aiims/model_inputs/native/`
(patient-level, never commit).

## 1. What the raw data actually is (measured on `aiims-exports/`, 198 patients)

| signal | raw file | how it is recorded | rows | valid under the existing rules |
|---|---|---|---|---|
| hr | heartrate | point, one reading a minute while measuring (98 % of gaps ≤ 1 min), stamped hh:mm:59 | 9,277,466 | 9,268,446 (9,016 outside 48–210 bpm) |
| hrv | hrv | point, every 10 min (83 % of gaps exactly 10), stamped hh:m0:01 | 737,672 | 460,667 (277,003 in a minute without valid HR) |
| temp | temperature | point, irregular (median gap 15 min), whole °F | 1,374,393 | 554,908 (304,177 outside 95–104 °F, 515,308 not worn) |
| spo2 | spo2 | point, rare | 13,554 | 78. Kept in the canonical table; not given to models (decision of 2 Dec) |
| steps | steps | **interval**, always 10 min [start, end), count per chunk | 762,970 | 156,373 (349,734 ghost < 100, 238,926 not worn, 17,936 re-uploads) |
| sleep | sleep | **interval**, blocks up to 120 min, minutes light / deep / almost-awake per block (no REM, no stage timing) | 61,200 blocks | 39,002 |

Verified, not assumed:

- **Timezone.** Every row of every file carries `+05:30`. Times are kept as local wall clock, as
  the pipeline always has (`sources._minute`), and the offset is stored per row.
- **The +5.5 h steps/sleep problem does not exist in this export.** Test: HR inside sleep blocks
  vs the patient's median, at clock shifts of −5.5 h, −1 h, 0, +1 h, +5.5 h (137 patients).
  Shift 0 wins: HR is −12 bpm inside sleep and +9 bpm inside step chunks; at ±5.5 h both are ~0.
  The old offset belonged to pass1's files (`sources.py` says their clocks are wrong); pass1
  is no longer used.
- **No HRV copying.** The export holds one HRV row per reading; the store holds one token per
  valid HRV minute (checked: counts equal). 459 rows shared a minute with another HRV row and
  were averaged (the existing per-minute rule); 8 pairs of separate rows repeat a value 1–5 min
  apart, kept as recorded.
- **Stuck HR is real and open.** HR repeats its previous value on 17.5 % of readings (median
  patient); long runs are being studied in `scripts/stuck_hr.py`. Kept as recorded.
- **HRV is capped at 129**, as pass1's README says: one raw reading of 737,672 is above it
  (248, in a minute without a valid HR). 31 % of valid readings are ≥ 120, and 54 % of
  readings taken while walking (`scripts/hrv_measurement.py`).
- `realtimetemphr/` exists for 4 patients (HR = 0 there); the pipeline never read it; not used.
- The export's `distance` column (steps) is not used by the pipeline; not carried.

## 2. Canonical event table — `canonical/events.parquet` (12,349,655 rows)

Every raw row, as recorded. Nothing interpolated, filled or spread.

| column | meaning |
|---|---|
| `p_id` | study id |
| `signal` | hr, hrv, temp, spo2, steps, sleep_light, sleep_deep, sleep_awake (one sleep block = 3 rows, same start/end) |
| `time` | the raw timestamp (seconds), local wall clock |
| `end` | interval end (steps, sleep); empty for points |
| `utc_offset` | as exported (`+05:30` everywhere) |
| `value`, `unit` | as recorded |
| `source`, `raw_row` | file and row number: any value traces back to the export |
| `valid`, `reason` | passes the existing cleaning rules; else why not: `out_of_range`, `not_worn`, `reupload`, `ghost_steps`, `unparseable` |
| `dup_minute` | another row of the same point signal in the same minute |

Validity is the existing cleaning (`wearable/cleaning.py`) applied per row instead of per
spread minute: HR and temperature thresholded on the minute's mean; a point reading needs a
valid HR in its minute; an interval needs a valid HR in at least one of its minutes (the
existing code drops the unworn minutes of a spread chunk instead; an interval is not split
here). Per patient this reproduces the existing ingest exactly (a001: HR 61,412, HRV 3,295,
temp 3,690 minutes, same as `data/aiims/processed`).

## 3. The shared store and the window

`store/tokens.parquet` (10,716,260 rows): `p_id, t (minute), var, value`, the valid rows only.
Eight variables: `hr hrv temp steps sleep_light sleep_deep sleep_awake sleep_dur` (no `steps_dur`: a step chunk is always 10 min). STraTS and Raindrop rows also carry `day` (0 = day −6 … 6 = day 0).

- A point reading sits on its minute (the minute's mean if the device wrote two rows).
- **An interval is known only once it has ended**, so its values sit on its last covered minute
  and `*_dur` holds its length. Nothing is spread over minutes.
- **The window is the existing rule**: the classified calendar day plus the 6 before it,
  `[anchor − 6 d 00:00, anchor + 1 d 00:00)`, whole days, the full anchor day included (as
  `join`'s `_d0` features are). A token is in it iff `start ≤ t < end`. So an interval that ends
  after midnight of the anchor day is never in it: 12 % of sleep blocks cross midnight and go to
  the next day's window. The `--days` ablation is `days=` in every adapter (checked: a 3-day
  window equals the last 3 days of the 7-day one).

`shared/windows.parquet`: one row per scoreable day (15,786 = every `sample` day of
`labels_pass1.csv`):
`window_id, p_id, anchor, window_start, window_end, group`,
`detection_valid, y_detection, event_detection, onset_valid, y_onset, event_onset` (built by
`join._labels`, onset horizon 3),
`split_seed0..4` (train / test: all 198 patients, external set included, 80:20 by `splits.patient_split` on the detection strata, the pipeline's non-nested rule; decision of 22 Dec, for these models only),
`st_*` (`clinical.block(…, "core")`, each value only from the day it became known), and the
per-window observation counts `n_<var>`, `n_rows`.

`shared/static.parquet` is `clinical.table()`: every static column with its known-from date.
`shared/norm_stats.json`: per seed, mean / std / median / IQR of each variable and static
column, **from that seed's training patients only**. Never applied to the stored data; an
adapter applies it when `stats=` is passed.

Window sizes (7 days, 15,786 windows): observations median 3,593 (10 % 300, 90 % 9,202,
max 11,575); distinct observation minutes median 3,134, max 10,080. HR is observed on a median
30.8 % of window minutes; HRV on 1.2 %. 18.9 % of windows have no HRV at all, 22.6 % no
temperature, 26.6 % no steps, 16.4 % no sleep block.

### Two input variants (decision of 22 Dec)

| variant | store | windows / counts | training statistics |
|---|---|---|---|
| as-is | `store/tokens.parquet` | `shared/windows.parquet` | `shared/norm_stats.json` |
| no HRV block | `store/tokens_no_hrv_block.parquet` | `shared/windows_no_hrv_block.parquet` | `shared/norm_stats_no_hrv_block.json` |

The second removes every HRV reading of 120–129 (143,637, 31.2 % of HRV); nothing else
differs. The block behaves like a device-coded top of the scale (`scripts/hrv_block.py`).
Removing it leaves walking HRV mostly absent (56 % of walking readings are in it) and what
remains biased low; the gap is visible to a model through the mask, as at any missing reading.
Each variant has its own checks file in `quality/`. Pass the variant's store to any adapter.

## 4. The four formats

| | STraTS | Raindrop | GRU-D | Neural CDE |
|---|---|---|---|---|
| adapter | `native.strats` | `native.raindrop` | `native.grud` | `native.ncde` |
| one unit = | one observation (token) | one minute when any sensor reported | one clock minute | one minute when any sensor reported |
| shape (7 d) | `minute, times, varis, values, obs_mask`, each [n_obs] | `time_h` [T], `X`, `M` [T, 9] | `X`, `M`, `Delta` [10,080, 9] | `x` [T, 1 + 9 + 9] |
| time | minutes since window start; `times` = their [−1, 1] scaling | hours since window start (their minutes / 60) | grid index s = minute | minutes / window length, in [0, 1) |
| missing | absent token | NaN in X + M = 0 | NaN in X + M = 0; Delta = minutes since last observation | NaN in values + cumulative count channels |
| static | `demo` vector (the window's `st_*`) | static vector | conditioning vector | initial-state input |
| irregular natively? | yes | yes in the data, but **pads to a fixed max_len** | grid at 1 min (irregular s allowed by the paper) | yes; spline built per window |

Checked on 876 windows (400 random + every positive): the four formats carry exactly the same
observations, the same values and the same counts as the window table.

Sources checked (code read, not run): STraTS `sindhura97/STraTS` (PyTorch re-implementation:
torch 2.0.0, transformers 4.35.2, scikit-learn 1.2.2); Raindrop `mims-harvard/Raindrop`
(last commit 892eb57, Oct 2022; torch 1.9.0, torch_geometric unpinned); GRU-D
`PeterChe1990/GRU-D` (Keras 2.2.0, TF 1.7.0, archived); torchcde README + `irregular_data.py`
(torch ≥ 1.7). Nothing installed: `torchcde` is not in the venv and no training was started.

## 5. Where a model's own contract does not fit this data (decide before training)

1. **Length.** A 7-day window holds up to 11,575 observations (median 3,593). STraTS used
   a few hundred and keeps a *random* `max_obs` subset when longer; Raindrop runs attention
   over T and its propagation layers are sized `max_len × d_ob`, built for T = 60–600. Neither
   runs on 10,000-step windows as written. Options: (a) a per-day encoder feeding a 7-step model
   (hierarchical); (b) a linear-attention or chunked transformer; (c) their own truncation,
   which drops observations and needs your approval. Nothing is truncated now.
2. **Raindrop treats a value ≤ 0 as missing** (`getStats`). Here 0 is real (0 min deep sleep,
   50 sleep blocks of 0 min). The mask must come from `M`, never from `X > 0`.
3. **GRU-D at 1 minute** is 10,080 recurrent steps. Its paper allows irregular timestamps, so
   the Raindrop/NCDE rows (median 3,134) are a lossless shorter alternative. Built as asked.
4. **Neural CDE interpolation.** Per Morrill et al. 2021, only rectilinear is online with missing
   data; Hermite with backward differences (torchcde's recommended default) and linear need one
   observation ahead. Within a window this cannot leak: the readout is at the window end and the
   spline only sees this window. The path ends at the last observation, not at midnight; the
   final gap is visible only through the time channel.
5. **Normalisation.** Each original fits mean/std on its training split; `norm_stats.json`
   has them per seed. Because the 5 folds differ, stats are per seed, applied at load time.

## 6. Decided (22 Dec)

1. Interval values sit at the interval's end; no per-minute state flags.
2. An interval counts as worn if any of its minutes has a valid HR.
3. `steps_dur` dropped (always 10 min); `sleep_dur` kept.
4. Raw readings only; no smoothed or residual inputs (9 of 10 smoothers fit on the whole recording).
5. No reading is cut. STraTS and Raindrop encode each day (`day` field), then the 7 days in order;
   GRU-D and Neural CDE take the full window.
6. Raindrop must read its mask from `M`, never from `X > 0` (a change in Raindrop's own code).
7. GRU-D tensors are built per batch from the store, never saved.
8. Every model runs on both versions: as-is and without HRV 120–129.
9. Evaluation for these models: every patient, no locked external set; 80 % train / 20 % test by
   patient, stratified (seed 0 = 159 / 39 patients; seeds 1–4 are repeat draws). Normalisation from
   the training patients only.

## 7. What did not change

Labels, onset horizon (3), validity rule (`sample`), the nested split (39 external / 127 train /
32 val in seed 0; 5 folds = seeds 0–4), the static block and its timing, metrics, scripts and
every existing artifact. The window table's detection rows (12,465, 310 positive) and onset rows
(11,782, 132 positive) are identical, row for row, to the existing 7-day join for seed 0
(train + val), and the splits are identical to `reports/cohort/membership.csv` for all 5 seeds.
