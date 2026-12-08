#!/usr/bin/env bash
# Reproduce every Stage-4 measurement on one GPU host, sequentially (one engine at a time).
#
#   VENV=~/Data/Environments/vllm-omni-lore bash benchmarks/run_all.sh [endurance|movie|streamingbench|plots|all]
#
# Raw JSON lands in benchmarks/results/, engine logs in $LORE_BENCH_CACHE/logs/.
set -euo pipefail

VENV=${VENV:-$HOME/Data/Environments/vllm-omni-lore}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
CACHE=${LORE_BENCH_CACHE:-$HOME/Data/Cache/lore_bench}
LOGS="$CACHE/logs"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$LOGS" "$HERE/results"
cd "$HERE"

run() {  # run NAME ARGS... : one benchmark process, log kept, failure stops the suite
    local name=$1
    shift
    echo "[$(date +%T)] >>> $name: python $*"
    python "$@" >"$LOGS/$name.log" 2>&1 || { echo "FAILED: $name (see $LOGS/$name.log)"; exit 1; }
    grep -E '^\[[0-9:]+\]' "$LOGS/$name.log" | tail -n 3 || true
}

endurance() {
    for system in window_only exact_archive lore; do
        run "endurance_ego_$system" bench_endurance.py --system "$system" --source ego
    done
    run endurance_ego_stock_45 bench_endurance.py --system stock --source ego --gpu-share 0.45
    run endurance_ego_stock_90 bench_endurance.py --system stock --source ego --gpu-share 0.9
}

movie() {
    for system in window_only exact_archive lore; do
        run "endurance_movie_$system" bench_endurance.py --system "$system" --source movie
    done
}

streamingbench() {
    [[ -f results/streamingbench_selection.json ]] || run sb_select bench_streamingbench.py --select
    run sb_prepare bench_streamingbench.py --prepare
    for condition in stock_recent window_only exact_archive lore; do
        run "streamingbench_$condition" bench_streamingbench.py --condition "$condition"
    done
}

plots() {
    run plots plot_results.py
}

case "${1:-all}" in
    endurance) endurance ;;
    movie) movie ;;
    streamingbench) streamingbench ;;
    plots) plots ;;
    all) endurance; movie; streamingbench; plots ;;
    *) echo "usage: $0 [endurance|movie|streamingbench|plots|all]"; exit 2 ;;
esac
echo "[$(date +%T)] done"
