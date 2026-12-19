#!/usr/bin/env bash
# Bring CUDA results back to this Mac (never deletes local files).
#   scripts/cloud/sync_down.sh root@<POD_IP> <SSH_PORT>
set -euo pipefail
TARGET=${1:?usage: sync_down.sh root@IP PORT}; PORT=${2:?port}
cd "$(dirname "$0")/../.."
rsync -az --stats -e "ssh -p ${PORT}" \
  "${TARGET}:/workspace/Research_implementations/artifacts/stride_cuda/" artifacts/stride_cuda/
# parallel Mamba lanes write to stride_cuda_<lane>/: merge them into one tree
# (seed directories never collide; locks and lane logs are skipped)
for d in m3 m11 mv; do
  rsync -az -e "ssh -p ${PORT}" --exclude '.lock/' --exclude 'stride_study.log' \
    "${TARGET}:/workspace/Research_implementations/artifacts/stride_cuda_${d}/" artifacts/stride_cuda/ 2>/dev/null || true
done
rsync -az -e "ssh -p ${PORT}" "${TARGET}:/workspace/Research_implementations/logs/" artifacts/stride_cuda/_logs/
echo "results in artifacts/stride_cuda/"
