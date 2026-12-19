#!/usr/bin/env bash
# Run ON THE MAC next to `fleet.py work --host mac`: every minute, send the Mac's
# claims to the pod and bring back the pod's claims and finished runs.
#   scripts/cloud/fleet_sync.sh [ssh-host=runpod] [seconds=60] [once]
# Never deletes anything on either side.  Survives pod restarts: a failed round is
# logged and retried.
set -uo pipefail
HOST=${1:-runpod}; EVERY=${2:-60}; ONCE=${3:-}
cd "$(dirname "$0")/../.."
L=artifacts/review_runs; R="$HOST:/workspace/Research_implementations/$L"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
mkdir -p "$L/state/pod" "$L/state/mac" "$L/runs"
round() {
  $SSH "$HOST" "mkdir -p /workspace/Research_implementations/$L/state/mac \
    /workspace/Research_implementations/$L/state/pod \
    /workspace/Research_implementations/$L/runs" &&
  rsync -az -e "$SSH" "$L/jobs.tsv" "$L/CODE_SHA" "$R/" &&
  rsync -az -e "$SSH" --exclude '.*' "$L/state/mac/" "$R/state/mac/" &&
  # results before claims: a claim must not say "done" before the run is here
  rsync -az --ignore-existing -e "$SSH" "$R/runs/" "$L/runs/" &&
  # every worker on the pod (pod, pod2), but never the Mac's own claims
  rsync -az -e "$SSH" --exclude '.*' --exclude /mac "$R/state/" "$L/state/"
}
while :; do
  if round; then date '+%F %T  synced' > "$L/last_sync"
  else echo "$(date '+%F %T')  sync with $HOST failed; retrying" >&2; fi
  [ -n "$ONCE" ] && break
  sleep "$EVERY"
done
