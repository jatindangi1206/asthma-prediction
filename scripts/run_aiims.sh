#!/usr/bin/env bash
# The AIIMS-adults study, in its own data tree (data/aiims_adult), run stage by stage:
#
#   scripts/run_aiims.sh prepare            clean + ingest, patient split, EDA, evaluation plan
#   scripts/run_aiims.sh holdout            temporal + masking on the training patients
#   scripts/run_aiims.sh paths [1 2 ...]    every path, 5 seeds, scored on internal validation
#   scripts/run_aiims.sh final <task> <input> <model> <days> [sweep args]
#                                           ONE chosen model on the external set
#
# Choose the input, model and window from the validation results first. Scoring many
# candidates on the external set and keeping the best would make it a second validation set.
set -eu
cd "$(dirname "$0")/.."
export WEARABLE_DATA=data/aiims_adult PYTHONNOUSERSITE=1 OMP_NUM_THREADS=3
PY=.venv/bin/python
stage=${1:-}; [ $# -gt 0 ] && shift
case "$stage" in
  prepare)
    # a cached result does not see a change in the cleaned data, so never mix the two
    [ ! -d "$WEARABLE_DATA/runs" ] || { echo "delete $WEARABLE_DATA/runs before re-preparing"; exit 1; }
    rm -rf "$WEARABLE_DATA/processed"
    $PY -m wearable ingest --source aiims_adult
    $PY -m wearable cohort
    $PY scripts/aiims_eda.py ;;
  holdout)
    $PY -m wearable sweep holdout "$@" ;;
  paths)
    RUN_ARGS="--evaluate_on val" scripts/run_paths.sh "$@" ;;
  final)
    [ $# -ge 4 ] || { sed -n 3,10p "$0"; exit 2; }
    task=$1 input=$2 model=$3 days=$4; shift 4
    h=""; [ "$task" = onset ] && h="--horizon 1"
    $PY -m wearable sweep inputs --task "$task" $h --variants "$input" --model_names "$model" \
        --days "$days" --boot 1000 --evaluate_on external --drop_joins True "$@" ;;
  *) sed -n 2,10p "$0"; exit 2 ;;
esac
