#!/usr/bin/env bash
# Run ON THE POD, next to fleet_pod.sh, when the Mac is switched off:
#   tmux new -d -s solo 'bash scripts/cloud/fleet_pod_solo.sh 2>&1 | tee -a logs/fleet_pod_solo.out'
# 1. Finishes the untouched-window (O3) runs first: the Mac had them, and the main
#    pod worker would only reach them at the very end.
# 2. Once no fast run is left, adds Mamba workers on the cores that became free.
#    Takes over the fast runs too if the main worker has died.
set -uo pipefail
cd /workspace/Research_implementations
PY=.venv/bin/python
$PY scripts/fleet.py work --host pod2 --workers "${1:-2}" --only .O3.
idle=0
while [ "$idle" -lt 5 ]; do
  sleep 60
  if pgrep -af 'python.*train_stage1\.py' | grep -qv mamba_global; then idle=0; else idle=$((idle + 1)); fi
done
echo "$(date '+%F %T')  no fast runs left; adding Mamba workers"
exec $PY scripts/fleet.py work --host pod2 --workers 4 --mamba-workers "${2:-4}" --stagger 30
