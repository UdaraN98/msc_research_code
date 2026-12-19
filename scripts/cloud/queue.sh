#!/usr/bin/env bash
# Remaining GPU queue (PROGRESS_AND_TODO.md §2), as parallel lanes on one GPU.
# Run ON THE POD inside tmux:  tmux new -s queue 'bash scripts/cloud/queue.sh'
# Everything goes to artifacts/stride_cuda/ so CUDA results are never mixed
# with the Mac (MPS) ones: each comparison is run entirely on one device.
# Lanes write to different roots (the runner locks per root); runs within a
# lane are sequential.  RESUME=1 everywhere, so re-running skips finished runs.
set -uo pipefail
cd /workspace/Research_implementations
export M5_DEVICE=cuda ART=artifacts/stride_cuda RESUME=1
# nproc reports the HOST's cores (e.g. 96) while the pod gets ~9 vCPU: cap the
# per-process thread pools so four parallel lanes do not oversubscribe the CPU.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
mkdir -p "$ART" logs
SEEDS10="42 1 7 3 11 13 17 19 23 29"
HEADLINE="s7_nocov s7_cov s7a_nocov s7a_cov s5_nocov s5_cov"
REMEDY="s7r_nocov s7r_cov s7u_nocov s7u_cov s1_nocov s1_cov s5_nocov_cm s5_cov_cm s7_cov_cm"
run() { ./scripts/run_stride_study.sh; }

lane_elec() {   # partial aliasing on real data (the paper's open risk)
  for M in mlp_global lstm_global s4_global; do DATASET=electricity MODEL=$M run; done
  DATASET=electricity MODEL=mamba_global CELLS="s24_nocov s24_cov s25_nocov s25_cov" run
}
lane_fast() {   # fast families on M5: 10 seeds on the headline cells, then remedies
  for M in mlp_global lstm_global s4_global; do MODEL=$M SEEDS="$SEEDS10" CELLS="$HEADLINE" run; done
  for M in mlp_global lstm_global s4_global; do MODEL=$M CELLS="$REMEDY" run; done
}
lane_mamba() {  # Mamba 2x2 + aligned on M5, 5 seeds
  MODEL=mamba_global SEEDS="42 1 7 3 11" CELLS="s7_nocov s7_cov s5_nocov s5_cov s7a_nocov s7a_cov" run
}
lane_nn5() {    # NN5: 10 seeds, all families (cheap)
  for M in mlp_global lstm_global s4_global; do
    DATASET=nn5 MODEL=$M SEEDS="$SEEDS10" CELLS="s7_nocov s7_cov s5_nocov s5_cov s8_nocov s8_cov" run
  done
}
# stagger starts so the lanes do not race on creating the frozen worktree
lane_elec  > logs/lane_elec.log  2>&1 & sleep 60
lane_mamba > logs/lane_mamba.log 2>&1 & sleep 30
lane_fast  > logs/lane_fast.log  2>&1 & sleep 30
lane_nn5   > logs/lane_nn5.log   2>&1 &
wait
echo "CLOUD QUEUE DONE $(date)" | tee -a logs/queue_done.txt
