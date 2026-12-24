# Clean 1-minute watch data

Smartwatch readings (HR, HRV, temperature, SpO2, steps, sleep), cleaned and put on one sheet per
patient with one row per minute.

## What is in the shared folder

| File | What it is |
|---|---|
| `report.html` | **Start here.** Every step with its counts and graphs. Open it in a browser |
| `final/<patient>.csv` | The clean data, one sheet per patient |
| `counts_by_patient.csv` | Minutes with a value, for every patient after every step |
| `repeats_by_patient.csv` | How often a patient had two readings in the same minute |
| `counts.json` | The numbers behind the graphs |
| `code/` | The code that made all of this |

Keep the folder together, or the links in the report will not work.

## Columns in a sheet

| Column | Meaning |
|---|---|
| `time` | The minute, in the watch's local time |
| `hr` | Heart rate, bpm |
| `hrv` | Heart rate variability, as given by the watch |
| `temp` | Temperature, °F |
| `spo2` | Blood oxygen, %. No filter is applied to its values |
| `steps` | Steps in that minute: the 10-minute count divided by 10 |
| `steps_active` | 1 = inside a step record, 0 = not, empty = unknown |
| `sleep_active` | 1 = asleep, 0 = not, empty = unknown |
| `sleep_total` | Length of the sleep record, in minutes |
| `deep_sleep`, `light_sleep`, `almost_awake` | Minutes of that stage in the whole sleep record |
| `rem_sleep` | REM minutes of the sleep record. **Calculated, not measured** (see below) |

## Before you use the data

- **An empty cell means no value**: nothing was recorded, or a rule removed it. Nothing is filled in.
- **A missing minute has no row.** Do not assume that two rows next to each other are one minute apart.
- **The five sleep-minute columns are written once per sleep record**, on its first minute in the sheet. Add
  them up to get totals; do not average them. To know who was asleep in a minute, use `sleep_active`.
  The totals describe the whole record, even if some of its minutes were removed.
- **A stage of 0** may mean the watch did not score that stage.
- **Steps are spread evenly** over 10 minutes. For analysis, add them back up to the 10-minute total.
- **Not every patient has every variable.** The report lists who is missing what.

## The rules, in order

| Step | Rule | What is removed |
|---|---|---|
| 1 | Put every variable on 1-minute rows. Two readings in one minute are averaged | Nothing |
| 2 | A patient with no HR at all, or no HRV at all | The patient |
| 3 | HR outside 48 to 210 bpm | The whole minute, with everything in it |
| 4 | HR on one exact value for 60 minutes or more | The whole stuck part from its first minute, with everything in it |
| 5 | Temperature outside 95 to 105 °F | The temperature value only |
| 6 | A 10-minute record with fewer than 100 steps (an artifact) | The steps of all 10 minutes |
| 7 | HRV with no HR reading within 10 minutes before or after | The HRV value only |

A row with nothing left in it is dropped. A patient who loses all HRV in step 7 stays.

**REM = total − (deep + light + almost awake)**, only when all three stages are above 0 and do not add
up to more than the total. Otherwise it is empty. The watch did not confirm that this time was REM.

## Run it on new data

You need Python 3.9 or newer.

```bash
cd code        # the folder that holds pipeline.py
pip install -r requirements.txt
python pipeline.py /path/to/export
```

This makes `/path/to/export_clean`, with the same files as listed above: the sheets, the counts, the report,
this README and the code. It never changes the export, and it never overwrites an earlier result.

The export must look like this, with one folder per patient. A missing variable is fine.

| File | Columns used |
|---|---|
| `<patient>/heartrate/*.csv` | `logDateTime`, `lastRate` |
| `<patient>/hrv/*.csv` | `createdTime`, `hrvValue` |
| `<patient>/temperature/*.csv` | `createdTime`, `temperature` |
| `<patient>/spo2/*.csv` | `createdTime`, `spo2Value` |
| `<patient>/steps/*.csv` | `logDateTime`, `logEndTime`, `steps` |
| `<patient>/sleep/*.csv` | `logDateTime`, `logEndTime`, `lightSleep`, `deepSleep`, `almostAwake` |

Times look like `2026-05-01T06:17:00.000+05:30`. Any other folder or file is ignored.

- `--out <folder>` chooses where to write.
- `--since <date>` leaves out records dated before that day, such as `--since 2025-01-01`. Use it when a watch clock was wrong. The report says how many.
- `--patients <file>` takes a text file with one patient id per line, so that the report also counts patients who have no folder.

The limits are at the top of `pipeline.py`. Every run first tests all the rules on made-up data and stops if one
has changed, so the rules cannot change by accident. To change one on purpose, change `check()` with it.
