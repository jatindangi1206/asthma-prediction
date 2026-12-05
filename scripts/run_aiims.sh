#!/usr/bin/env bash
# The AIIMS study (adults + children, one combined model), in its own data tree
# (data/aiims), run stage by stage:
#
#   scripts/run_aiims.sh prepare            clean + ingest, patient split, EDA, evaluation plan, page
#   scripts/run_aiims.sh holdout            temporal, masking, lookahead on the training patients
#   scripts/run_aiims.sh paths [1 2 ...]    every path, 5 seeds, scored on internal validation
#                                           (+ path 1 without the wear columns)
#   scripts/run_aiims.sh train              holdout + every path at once, on every core but
#                                           the first 2 (left for the desktop)
#   scripts/run_aiims.sh final <task> <input> <model> <days> [sweep args]
#                                           ONE chosen model on the external set
#
# Choose the input, model and window from the validation results first. Scoring many
# candidates on the external set and keeping the best would make it a second validation set.
set -eu
cd "$(dirname "$0")/.."
export WEARABLE_DATA=data/aiims PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3
PY=.venv/bin/python
# the report page, rebuilt from the numbers
fill() { $PY scripts/build_report.py; }
stage=${1:-}; [ $# -gt 0 ] && shift
case "$stage" in
  prepare)
    # a cached result does not see a change in the cleaned data, so never mix the two
    [ ! -d "$WEARABLE_DATA/runs" ] || { echo "delete $WEARABLE_DATA/runs before re-preparing"; exit 1; }
    rm -rf "$WEARABLE_DATA/processed"
    $PY -m wearable ingest --source aiims
    $PY -m wearable cohort
    $PY scripts/aiims_eda.py
    fill ;;
  holdout)
    $PY -m wearable sweep holdout "$@"
    fill ;;
  paths)
    RUN_ARGS="--evaluate_on val" scripts/run_paths.sh "$@"
    # decision 8: path 1 again without the wear columns (n_rows, minute_diff). A large drop
    # means the models were reading wear habit rather than physiology.
    case " ${*:-1} " in *" 1 "*)
      for task in detection onset; do
        h=""; [ $task = onset ] && h="--horizon 1"
        $PY -m wearable sweep window --task $task $h --variants raw --wear False \
            --model_names always_no,xgboost,catboost,rnn,lstm --boot 200 --drop_joins True \
            --evaluate_on val
      done ;;
    esac ;;
  train)
    # Streams that share no artifact, so none computes what another is computing: paths 4
    # and 5 reuse path 2's smoother, so they follow it. Each sweep rewrites the results
    # CSVs, so parallel streams can drop each other's rows; the last pass records every
    # cell again (all cache hits) and keeps the stream logs.
    if [ -z "${PINNED:-}" ]; then
      exec env PINNED=1 taskset -c 2-$(( $(nproc --all) - 1 )) nice -n 5 "$0" train "$@"
    fi
    L=$WEARABLE_DATA/logs; mkdir -p "$L"
    "$0" holdout > "$L/holdout.log" 2>&1 &
    for s in "1 9 10" "2 4 5" "3" "6" "7 8"; do
      LOG=$L/paths "$0" paths $s > "$L/stream_${s// /_}.log" 2>&1 &
    done
    wait
    LOG=$L/paths_record "$0" paths
    fill ;;
  final)
    [ $# -ge 4 ] || { sed -n 4,13p "$0"; exit 2; }
    task=$1 input=$2 model=$3 days=$4; shift 4
    h=""; [ "$task" = onset ] && h="--horizon 1"
    $PY -m wearable sweep inputs --task "$task" $h --variants "$input" --model_names "$model" \
        --days "$days" --boot 1000 --evaluate_on external --drop_joins True "$@" ;;
  *) sed -n 2,14p "$0"; exit 2 ;;
esac
