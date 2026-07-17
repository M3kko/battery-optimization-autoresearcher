#!/usr/bin/env bash
# run_all_gpus.sh — launch one queue worker per GPU on this instance.
# All extra args pass through to md_queue_runner.py:
#   ./aws/run_all_gpus.sh --limit 20                     # the pilot
#   ./aws/run_all_gpus.sh --ids-file aws/shards/shard0.txt  # cost-balanced shard
#   ./aws/run_all_gpus.sh                                # full worklist (skips done)
# (float32 default — 5.7x faster than fp64 on A10G; cueq auto-enables >=200 atoms;
#  each structure runs in a watchdogged child process, hangs get killed + .failed)
set -euo pipefail
source "$HOME/mlip-venv/bin/activate"
cd "$(dirname "$0")/.."          # -> ionic_conductivity/
mkdir -p logs

NGPU=$(nvidia-smi --list-gpus | wc -l)
echo "launching $NGPU workers ($*)"
for ((g=0; g<NGPU; g++)); do
    CUDA_VISIBLE_DEVICES=$g nohup python aws/md_queue_runner.py \
        --device cuda --gpu-tag "$g" "$@" > "logs/gpu$g.log" 2>&1 &
    echo "  worker gpu$g  pid $!  -> logs/gpu$g.log"
done
echo
echo "monitor:   tail -f logs/gpu*.log"
echo "checklist: python aws/md_queue_runner.py --status"
