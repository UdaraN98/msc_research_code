#!/usr/bin/env bash
# Copy the repo (code + .git + data) from this Mac to a RunPod pod.
#   scripts/cloud/sync_up.sh root@<POD_IP> <SSH_PORT>
# Use the pod's "SSH over exposed TCP" address (rsync does not work through
# the ssh.runpod.io proxy).  Destination: /workspace/Research_implementations
# (/workspace is the persistent volume, so it survives a pod stop).
set -euo pipefail
TARGET=${1:?usage: sync_up.sh root@IP PORT}; PORT=${2:?port}
cd "$(dirname "$0")/../.."
rsync -az --stats -e "ssh -p ${PORT}" \
  --exclude '.venv/' --exclude '.worktrees/' --exclude '__pycache__/' \
  --exclude 'data/processed/stores' --exclude '.pytest_cache/' --exclude 'artifacts/' --exclude '*.pt' \
  --exclude 'data/raw/m5-forecasting-accuracy.zip' \
  ./ "${TARGET}:/workspace/Research_implementations/"
echo "synced to ${TARGET}:/workspace/Research_implementations"
