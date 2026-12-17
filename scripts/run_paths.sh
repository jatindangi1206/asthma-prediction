#!/usr/bin/env bash
# Runs the protocol's paths one after another, each for detection and onset within 3
# days, over the 7 -> 1 day window ablation, 5 cross-validation folds, every value also
# against the patient's own previous 28 days (--baseline 28).
# Results accumulate in data/reports/experiments/{runs,summary}_<task>.csv; one log
# per path and task in data/logs/paths/. Everything is cached, so a rerun after a
# crash resumes where it stopped. Paths can run as parallel streams (`run_paths.sh 1 4 5 &`,
# `run_paths.sh 6 &` ...); the CSVs are rewritten at the end of each sweep, so finish
# with one sequential `run_paths.sh` — every cell is a cache hit — to record them all.
#
#   scripts/run_paths.sh            # all paths (1-10)
#   scripts/run_paths.sh 1 5        # just these
set -u
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1
PY=.venv/bin/python
LOG=${LOG:-${WEARABLE_DATA:-data}/logs/paths}
EXTRA=${RUN_ARGS:-}   # e.g. "--evaluate_on val", set by scripts/run_aiims.sh
mkdir -p "$LOG"
MODELS=always_no,xgboost,catboost,rnn,lstm

variants() {
  case $1 in
    1) echo raw ;;
    2) echo smoothed@anrewma,smoothed@ctimm,smoothed@gammadglm,smoothed@gpssm,smoothed@hrkf,smoothed@kim,smoothed@krlst,smoothed@logmhw,smoothed@ossa,smoothed@rspf ;;  # every smoother
    3) echo raw+cpd ;;
    4) echo smoothed+cpd ;;
    5) echo residual+cpd ;;
    6) echo surprise+cpd ;;          # expands to every forecaster
    7) echo embed ;;                 # expands to every encoder
  esac
}

run() {  # path task [extra args]
  local p=$1 task=$2; shift 2
  echo "$(date -Is) path $p $task start" | tee -a "$LOG/progress.log"
  $PY -m wearable "$@" $EXTRA > "$LOG/path${p}_${task}.log" 2>&1
  echo "$(date -Is) path $p $task exit $?" | tee -a "$LOG/progress.log"
}

for p in "${@:-1 2 3 4 5 6 7 8 9 10}"; do
  for p in $p; do
    if [ "$p" = 9 ]; then
      # day shape: hourly profiles, HR/HRV asleep-rest-walking, each value also as its
      # deviation from the patient's own previous 28 days (earlier days only)
      for task in detection onset; do
        h=""; [ $task = onset ] && h="--horizon 3"
        run 9 $task sweep window --task $task $h --variants raw --profile 24 --shape True \
            --baseline 28 --model_names $MODELS --boot 200 --drop_joins True
      done
      continue
    fi
    if [ "$p" = 10 ]; then
      # the recorded series itself: 5-minute slots (exact for HRV, temperature, steps and
      # sleep; HR loses only jitter under its ~9-minute correlation time), 7 days, with the
      # own-baseline deviations as extra channels. *_mask rows are the decision 8 check.
      # ~21k columns a row: parquet, not CSV (each artifact records its own format)
      export WEARABLE_FORMAT=parquet
      for task in detection onset; do
        h=""; [ $task = onset ] && h="--horizon 3"
        run 10 $task sweep inputs --task $task $h --variants raw --days 7 --profile 288 \
            --baseline 28 --channels hrv,hr,temp,steps,sleep_active --boot 200 --drop_joins True \
            --model_names minirocket,minirocket_mask,gru_series,gru_series_mask,tcn_series,gassm_series,gast_series,xgboost,always_no
      done
      unset WEARABLE_FORMAT
      continue
    fi
    if [ "$p" = 8 ]; then
      # MantisV2 as the classifier: the recorded series, 7 days at 55 slots a day
      for task in detection onset; do
        h=""; [ $task = onset ] && h="--horizon 3"
        run 8 $task sweep inputs --task $task $h --variants raw --days 7 \
            --profile 55 --baseline 28 --channels hrv,hr,temp --model_names mantis_clf,xgboost,always_no --boot 200 --drop_joins True
      done
      continue
    fi
    v=$(variants "$p")
    run "$p" detection sweep window --task detection --variants "$v" --baseline 28 --model_names $MODELS --boot 200 --drop_joins True
    run "$p" onset sweep window --task onset --horizon 3 --variants "$v" --baseline 28 --model_names $MODELS --boot 200 --drop_joins True
  done
done
