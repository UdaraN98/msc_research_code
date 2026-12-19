#!/usr/bin/env bash
# Run ON THE POD: once every fast (non-Mamba) run is finished or being run, add
# Mamba workers on the freed cores.  Decides from the job list and claims, not
# from the process list.
#   tmux new -d -s later 'bash scripts/cloud/fleet_pod_mamba_later.sh 4 2>&1 | tee -a logs/fleet_pod_later.out'
set -uo pipefail
cd /workspace/Research_implementations
PY=.venv/bin/python
until $PY - <<'P'
import sys; sys.path.insert(0, 'scripts')
import fleet
b = fleet.Board(fleet.BASE, 'pod2')
left = [j for j in fleet.read_jobs() if not j.mamba and not b.taken(j)]
print(f'{len(left)} fast runs not started', flush=True)
sys.exit(1 if left else 0)
P
do sleep 300; done
echo "$(date '+%F %T')  all fast runs started; adding Mamba workers"
exec $PY scripts/fleet.py work --host pod2 --workers 0 --mamba-workers "${1:-4}" --stagger 60
