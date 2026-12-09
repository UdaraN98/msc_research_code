#!/usr/bin/env bash
# Bring CUDA results back to this Mac (never deletes local files).
#   scripts/cloud/sync_down.sh root@<POD_IP> <SSH_PORT>
set -euo pipefail
TARGET=${1:?usage: sync_down.sh root@IP PORT}; PORT=${2:?port}
cd "$(dirname "$0")/../.."
rsync -az --info=progress2 -e "ssh -p ${PORT}" \
  "${TARGET}:/workspace/Research_implementations/artifacts/stride_cuda/" artifacts/stride_cuda/
rsync -az -e "ssh -p ${PORT}" "${TARGET}:/workspace/Research_implementations/logs/" artifacts/stride_cuda/_logs/
echo "results in artifacts/stride_cuda/"
