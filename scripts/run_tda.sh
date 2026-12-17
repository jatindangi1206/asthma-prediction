#!/usr/bin/env bash
# The TDA-only study (data/aiims/reports/tda_foundation_models.html, "Next").
#   scripts/run_tda.sh stage1 [betti]    A: shape numbers (or Betti vector only), 4 settings x 2 questions, 8 streams
#   scripts/run_tda.sh stage2 <variant>  B: change only, N = 3 7 14 28 x 2 questions, 8 streams
# Each stage ends with a recording pass: the same commands one after another, all cache
# hits, so any result row that parallel streams dropped from the shared CSVs is re-added.
# Validation protocol as the main report (--evaluate_on val). Cores 0-1 stay free for the GUI.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 WEARABLE_DATA=${WEARABLE_DATA:-data/aiims}
L=data/aiims/logs/tda; mkdir -p "$L"
PY="taskset -c 2-39 .venv/bin/python -u -m wearable"
M=always_no,xgboost,catboost,rnn,lstm,jepa
COMMON="--evaluate_on val --static none --model_names $M --boot 200"
TASKS=("detection" "onset --horizon 3")

stream() {  # name, then the sweep arguments
    local n=$1; shift
    echo "$(date -Is) $n start" | tee -a "$L/stages.log"
    $PY sweep window "$@" $COMMON > "$L/$n.log" 2>&1
    echo "$(date -Is) $n exit $?" | tee -a "$L/stages.log"
}

stage1() {  # A on the given variants, default the 4 tda settings; `stage1 betti` = the 4 Betti-only ones
    local vs=(embed@tda embed@tda-2d embed@tda-1m embed@tda-2d-1m)
    [ "${1:-}" = betti ] && vs=(embed@betti embed@betti-2d embed@betti-1m embed@betti-2d-1m)
    for v in "${vs[@]}"; do
        for t in "${TASKS[@]}"; do
            stream "s1_${v}_${t%% *}" --task $t --variants $v --blocks none &
        done
    done
    wait
    for v in "${vs[@]}"; do
        for t in "${TASKS[@]}"; do stream "s1_record_${v}_${t%% *}" --task $t --variants $v --blocks none; done
    done
}

stage2() {
    local v=$1
    for N in 3 7 14 28; do
        for t in "${TASKS[@]}"; do
            stream "s2_${v}_N${N}_${t%% *}" --task $t --variants $v --blocks rel --baseline $N &
        done
    done
    wait
    for N in 3 7 14 28; do
        for t in "${TASKS[@]}"; do stream "s2_record_${v}_N${N}_${t%% *}" --task $t --variants $v --blocks rel --baseline $N; done
    done
}

"$@"
echo "$(date -Is) $* done" | tee -a "$L/stages.log"
