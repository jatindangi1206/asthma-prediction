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

stage1() {  # A on the given variants, default the 4 tda settings; `stage1 betti` = the 4 Betti-only ones;
            # `stage1 tda rips` / `stage1 betti rips` = alpha AND Vietoris-Rips (8 variants)
    local e=${1:-tda} vs=()
    for s in "" -2d -1m -2d-1m; do vs+=("embed@$e$s"); [ "${2:-}" = rips ] && vs+=("embed@$e$s-rips"); done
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

redo() {  # 22 Dec 2026 choices: stuck HR runs missing, 4 h minimum, per-channel radii, alpha + Rips
    local P="taskset -c 2-39 .venv/bin/python -u"
    step() { echo "$(date -Is) redo $1 start" | tee -a "$L/stages.log"; shift; "$@" > "$L/redo_$(date +%s).log" 2>&1; echo "$(date -Is) redo exit $?" | tee -a "$L/stages.log"; }
    step ingest $P -m wearable ingest --source aiims
    step alpha $P scripts/tda_diagrams.py alpha
    step rips $P scripts/tda_diagrams.py rips
    step summary $P scripts/tda_diagrams.py summary
    step features $P scripts/tda_features.py
    stage1 tda rips
    stage1 betti rips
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

pm2() {  # Betti per point (HR 1-min + HRV) + age, sex, LFT; exacerbation = flagged day +-2; 7..1 days; one stream per model
    local COMMON="" A="--task detection_pm2 --variants embed@betti_norm-1m --blocks none --static lft --evaluate_on val --boot 200"
    stream pm2_always_no $A --model_names always_no      # alone first: builds the 35 join tables one at a time
    for m in ${M//,/ }; do [ "$m" = always_no ] || stream "pm2_$m" $A --model_names $m & done   # then read them in parallel
    wait
    for m in ${M//,/ }; do stream "pm2_record_$m" $A --model_names $m; done
}

jd() {  # time-JEPA on HR 5-min median slots + its 3 controls (C1 day_level, C2 untrained, C3 day_raw48); flagged day +-2;
        # 15 days (council: own normal = median of 14 earlier days) then 7..1
    .venv/bin/python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" 2>/dev/null || { echo "no CUDA: reboot first"; return 1; }
    export WEARABLE_FORMAT=parquet          # 2,016 columns a row at 7 days: parquet, not csv
    local COMMON="" A=(--task detection_pm2 --variants raw --channels "('hr',)" --blocks grid --profile 288 --slot_stat median --days 15,7,6,5,4,3,2,1 --static none --evaluate_on val --boot 200)
    stream jd_day_level "${A[@]}" --model_names day_level      # alone first: builds the 40 join tables one at a time
    for m in day_raw48 jepa_day jepa_day_untrained; do stream "jd_$m" "${A[@]}" --model_names $m & done
    wait
    for m in day_level day_raw48 jepa_day jepa_day_untrained; do stream "jd_record_$m" "${A[@]}" --model_names $m; done
}

"$@"
echo "$(date -Is) $* done" | tee -a "$L/stages.log"
