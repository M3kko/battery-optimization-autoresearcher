#!/usr/bin/env bash
# probe.sh — deep health check for a queue instance. Usage: bash probe.sh [--offset N] [--limit N]
cd "$HOME/ionic_conductivity"
source "$HOME/mlip-venv/bin/activate"

echo "== UTC now: $(date -u '+%Y-%m-%d %H:%M:%S')   up: $(uptime -p)"
echo "== workers alive: $(pgrep -cf 'md_queue_[r]unner.py --device')"
echo
python aws/md_queue_runner.py --status "$@" 2>/dev/null
echo "== claims (age = how long current structure has been running) =="
now=$(date +%s)
for c in data/features/md_runs/*.claim; do
    [ -e "$c" ] || continue
    age=$(( (now - $(stat -c %Y "$c")) / 60 ))
    echo "  $(basename "$c" .claim): claimed ${age} min ago"
done
echo "== worker logs: minutes since last output + last line =="
for L in logs/gpu*.log; do
    [ -e "$L" ] || continue
    age=$(( (now - $(stat -c %Y "$L")) / 60 ))
    echo "  $L (${age} min since last write): $(tail -n 1 "$L")"
done
echo "== GPUs =="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
