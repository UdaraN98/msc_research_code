#!/usr/bin/env bash
# On the pod: one-screen progress summary.
cd /workspace/Research_implementations
for f in logs/lane_*.log; do
  printf '%-22s ok=%-4s failed=%-3s last: %s\n' "$(basename "$f")" \
    "$(grep -c ': OK' "$f")" "$(grep -c FAILED "$f")" "$(grep -E ': OK|FAILED' "$f" | tail -1 | cut -c1-90)"
done
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
[ -f logs/queue_done.txt ] && cat logs/queue_done.txt
