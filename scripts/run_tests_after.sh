#!/bin/bash
# Wait for the gap-fill run (scripts/gapfill.py) to finish, summarise it, then run the
# forecast test (scripts/forecast_test.py) on all cores and summarise that.
#   setsid nohup scripts/run_tests_after.sh > data/aiims/logs/forecast_test.log 2>&1 &
cd "$(dirname "$0")/.."
export WEARABLE_DATA=data/aiims PYTHONNOUSERSITE=1
while pgrep -f "[s]cripts/gapfill.py (classic|nn|tsfm)" >/dev/null || pgrep -f "[t]sfm_run.sh" >/dev/null; do sleep 120; done
echo "$(date -Is) gap fill finished"; .venv/bin/python scripts/gapfill.py summary
run() { OMP_NUM_THREADS=$1 WORKERS=$2 taskset -c 2-39 nice -n 5 .venv/bin/python scripts/forecast_test.py "$3"; }
run 1 20 classic > data/aiims/logs/forecast_classic.log 2>&1 &
run 2 4 nn > data/aiims/logs/forecast_nn.log 2>&1 &
TSFM_THREADS=4 run 4 1 tsfm > data/aiims/logs/forecast_tsfm.log 2>&1 &
wait
echo "$(date -Is) forecast test finished"; .venv/bin/python scripts/forecast_test.py summary
