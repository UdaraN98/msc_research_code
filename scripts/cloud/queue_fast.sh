#!/usr/bin/env bash
# Fast-track queue (replaces queue.sh, 9 Dec).  CUDA reproduces the Mac (MPS)
# results exactly for the MLP (WRMSSE identical to 6 d.p.), so seeds 42/1/7
# already run on the Mac are NOT re-run here, except one verification run per
# family/model.  Mamba, the critical path (~40 min/run), is split into three
# lanes with separate output roots (the runner locks per root); merge them on
# the Mac with scripts/cloud/pull_and_aggregate.sh.
#   tmux new -s queue 'bash scripts/cloud/queue_fast.sh'
set -uo pipefail
cd /workspace/Research_implementations
export M5_DEVICE=cuda RESUME=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs
A=artifacts/stride_cuda
NEW="3 11"                                   # new seeds -> 5 in total with 42 1 7
HEAD6="s7_nocov s7_cov s7a_nocov s7a_cov s5_nocov s5_cov"
run() { ./scripts/run_stride_study.sh; }

lane_elec() {      # unchanged: partial aliasing on real data
  for M in mlp_global lstm_global s4_global; do ART=$A DATASET=electricity MODEL=$M run; done
  ART=$A DATASET=electricity MODEL=mamba_global CELLS="s24_nocov s24_cov s25_nocov s25_cov" run
}
lane_mamba_s3()  { ART=${A}_m3  MODEL=mamba_global SEEDS=3  CELLS="$HEAD6" run; }
lane_mamba_s11() { ART=${A}_m11 MODEL=mamba_global SEEDS=11 CELLS="$HEAD6" run; }
lane_mamba_old() { # verification (same seed/cell as the Mac), then the aligned cells for 42/1/7
  ART=${A}_mv MODEL=mamba_global SEEDS=42 ORIGINS=O1 CELLS=s7_nocov run
  ART=${A}_mv MODEL=mamba_global SEEDS="42 1 7" CELLS="s7a_nocov s7a_cov" run
}
lane_fast() {      # LSTM/S4D verification, then new seeds, then the remedies the Mac lacks
  for M in lstm_global s4_global; do ART=$A MODEL=$M SEEDS=42 ORIGINS=O1 CELLS=s7_nocov run; done
  for M in mlp_global lstm_global s4_global; do ART=$A MODEL=$M SEEDS="$NEW" CELLS="$HEAD6" run; done
  for M in mlp_global lstm_global s4_global; do ART=$A MODEL=$M CELLS="s7r_nocov s7r_cov s7u_nocov s7u_cov" run; done
}
lane_nn5() {       # cheap: 10 seeds (42/1/7 already done on the Mac and here)
  for M in mlp_global lstm_global s4_global; do
    ART=$A DATASET=nn5 MODEL=$M SEEDS="3 11 13 17 19 23 29" CELLS="s7_nocov s7_cov s5_nocov s5_cov s8_nocov s8_cov" run
  done
}
lane_elec       > logs/lane_elec.log       2>&1 & sleep 20
lane_mamba_s3   > logs/lane_mamba_s3.log   2>&1 & sleep 20
lane_mamba_s11  > logs/lane_mamba_s11.log  2>&1 & sleep 20
lane_mamba_old  > logs/lane_mamba_old.log  2>&1 & sleep 20
lane_fast       > logs/lane_fast.log       2>&1 & sleep 20
lane_nn5        > logs/lane_nn5.log        2>&1 &
wait
echo "CLOUD QUEUE DONE $(date)" | tee -a logs/queue_done.txt
