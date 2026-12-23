#!/usr/bin/env bash
# The AIIMS study (adults + children, one combined model), in its own data tree
# (data/aiims), run stage by stage:
#
#   scripts/run_aiims.sh prepare            clean + ingest, patient split, EDA, evaluation plan, page
#   scripts/run_aiims.sh holdout            temporal, masking, lookahead on the training patients
#   scripts/run_aiims.sh paths [1 2 ...]    every path, 5 cross-validation folds of the internal patients
#                                           (+ path 1 without the wear columns)
#   scripts/run_aiims.sh inputs             E1..E10, the input experiments on path 1, all at once
#   scripts/run_aiims.sh followup           paths 2-10 again with the 13 daily variables
#   scripts/run_aiims.sh round2             train, then `rest`
#   scripts/run_aiims.sh rest               inputs and followup side by side, a recording pass, the report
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
        h=""; [ $task = onset ] && h="--horizon 3"
        $PY -m wearable sweep window --task $task $h --variants raw --wear False --baseline 28 \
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
  inputs)
    # The input experiments on path 1, ALL AT ONCE (each E's two tasks in turn); they share
    # no artifact once the daily variables exist (`rest` builds them first). Every one has
    # the static block (age, sex, lung function, children's history) unless it says
    # otherwise; E0 is path 1 of the paths run. The daily variables are not lagged, so the
    # sets without path 1's day numbers run the 1-day window only.
    if [ -z "${PINNED:-}" ]; then       # off the first 2 cores, left for the desktop
      exec env PINNED=1 taskset -c 2-$(( $(nproc --all) - 1 )) nice -n 5 "$0" inputs "$@"
    fi
    L=${INPUTS_LOG:-$WEARABLE_DATA/logs/inputs}; mkdir -p "$L"
    M=always_no,xgboost,catboost,rnn,lstm
    C="--model_names $M --boot 200 --drop_joins True --evaluate_on val"
    e() {  # name sweep-args...
      local n=$1; shift
      for task in detection onset; do
        h=""; [ $task = onset ] && h="--horizon 3"
        echo "$(date -Is) $n $task start" | tee -a "$L/progress.log"
        rc=0; $PY -m wearable "$@" --task $task $h $C > "$L/${n}_${task}.log" 2>&1 || rc=$?
        echo "$(date -Is) $n $task exit $rc" | tee -a "$L/progress.log"   # a failure does not stop the next one
      done
    }
    G="--profile 24 --channels hrv,hr,sleep_active,steps_active --blocks grid"
    e E1  sweep window --variants raw --baseline 28 --daily all &
    e E2  sweep inputs --variants raw --days 1 --blocks none --daily all &
    e E3  sweep inputs --variants raw --days 1 --blocks none --daily dev &
    e E4  sweep inputs --variants raw --days 1 --blocks none --daily sleep &
    e E5  sweep window --variants raw --baseline 28 --daily all --wear False &
    e E6  sweep inputs --variants raw --days 1 --blocks none --daily compact &
    e E7  sweep window --variants raw $G &
    e E8  sweep window --variants raw $G --daily all &
    e E9  sweep window --variants raw --baseline 28 --daily all --static agesex &
    e E10 sweep window --variants raw --baseline 28 --daily all --static full &
    wait
    fill ;;
  followup)
    # Paths 2-10 again, each with the 13 daily variables added (path 1's is E1). Streams as
    # in `train`, then one recording pass.
    if [ -z "${PINNED:-}" ]; then
      exec env PINNED=1 taskset -c 2-$(( $(nproc --all) - 1 )) nice -n 5 "$0" followup "$@"
    fi
    L=$WEARABLE_DATA/logs; mkdir -p "$L"
    for s in "9 10" "2 4 5" "3" "6" "7 8"; do
      LOG=$L/followup RUN_ARGS="--evaluate_on val --daily all" scripts/run_paths.sh $s \
          > "$L/followup_${s// /_}.log" 2>&1 &
    done
    wait
    LOG=$L/followup_record RUN_ARGS="--evaluate_on val --daily all" scripts/run_paths.sh 2 3 4 5 6 7 8 9 10
    fill ;;
  round2)
    L=$WEARABLE_DATA/logs; mkdir -p "$L"
    echo "$(date -Is) round2 train start" | tee -a "$L/round2.log"
    rc=0; "$0" train > "$L/round2_train.log" 2>&1 || rc=$?
    echo "$(date -Is) round2 train exit $rc" | tee -a "$L/round2.log"
    "$0" rest ;;
  rest)
    # E1..E10 and paths 2-10 + daily at the same time: they share only the daily
    # variables, built first so nothing builds them twice. Both rewrite
    # the results CSVs, so a recording pass (all cache hits) re-adds any dropped row.
    L=$WEARABLE_DATA/logs; mkdir -p "$L"
    $PY -c "from wearable.steps import daily
for s in ('all', 'dev', 'sleep', 'compact'): daily.run(s)" >> "$L/round2.log" 2>&1
    for st in inputs followup; do
      { echo "$(date -Is) round2 $st start" | tee -a "$L/round2.log"
        rc=0; "$0" $st > "$L/round2_$st.log" 2>&1 || rc=$?
        echo "$(date -Is) round2 $st exit $rc" | tee -a "$L/round2.log"; } &
    done
    wait
    echo "$(date -Is) round2 record start" | tee -a "$L/round2.log"
    INPUTS_LOG=$L/inputs_record "$0" inputs > "$L/round2_record.log" 2>&1 || true
    LOG=$L/followup_record RUN_ARGS="--evaluate_on val --daily all" scripts/run_paths.sh 2 3 4 5 6 7 8 9 10 \
        >> "$L/round2_record.log" 2>&1
    $PY scripts/pr_curves.py >> "$L/round2.log" 2>&1
    fill
    echo "$(date -Is) round2 all done" | tee -a "$L/round2.log" ;;
  final)
    [ $# -ge 4 ] || { sed -n 4,13p "$0"; exit 2; }
    task=$1 input=$2 model=$3 days=$4; shift 4
    h=""; [ "$task" = onset ] && h="--horizon 3"
    $PY -m wearable sweep inputs --task "$task" $h --variants "$input" --model_names "$model" \
        --days "$days" --boot 1000 --evaluate_on external --drop_joins True "$@" ;;
  *) sed -n 2,14p "$0"; exit 2 ;;
esac
