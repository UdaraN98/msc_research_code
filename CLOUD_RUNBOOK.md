# Running the remaining GPU queue on RunPod

No code changes are needed. The code already supports CUDA:
- `m5_baselines/device.py` picks `cuda` automatically, or you can force it with `M5_DEVICE=cuda`.
- The batch runner uses the repo's own `.venv`.

Everything below uses `scripts/cloud/`.

## Mac + pod together (reviewer experiments, from 17 Dec)

Both machines work through one list of 3,600 runs (`scripts/fleet.py`): the Mac from
the top, the pod from the bottom. Mamba runs go to the pod only. Predictions and
test: `artifacts/stride_study/PRESPEC_REVIEW_EXPERIMENTS.md`.

1. Start the pod, copy its "SSH over exposed TCP" address into `Host runpod` in
   `~/.ssh/config` (HostName and Port).
2. Mac: `scripts/cloud/sync_up.sh runpod <PORT>` (the `runpod` name picks up the key)
3. Mac: `scripts/cloud/fleet_sync.sh runpod 60 once` (sends the job list)
4. Pod: `cd /workspace/Research_implementations && bash scripts/cloud/bootstrap.sh`,
   then `tmux new -s fleet 'bash scripts/cloud/fleet_pod.sh 6 2'`
5. Mac, left running: `nohup scripts/cloud/fleet_sync.sh > artifacts/review_runs/sync.out 2>&1 &`

| Task | Command |
|---|---|
| Progress | `uv run python scripts/fleet.py status` |
| Start the Mac worker | `nohup caffeinate -i .venv/bin/python scripts/fleet.py work --host mac --workers 4 > artifacts/review_runs/mac.out 2>&1 &` |
| Pause a machine after its current runs | `touch artifacts/review_runs/STOP_mac` (or `STOP_pod`, on the pod); start the worker again to resume |
| Results so far | `uv run python scripts/confirmatory_check.py --root artifacts/review_runs/runs --root artifacts/stride --root artifacts/stride_cuda` |

Before stopping the pod, run step 3 once more and check `status`.

**Mac switched off (since 17 Dec):** stop the Mac worker (`STOP_mac`), run step 3, then on
the pod `tmux new -d -s solo 'bash scripts/cloud/fleet_pod_solo.sh 2>&1 | tee -a logs/fleet_pod_solo.out'`.
It finishes the untouched-window runs first and adds Mamba workers once the fast runs are
done. Results then exist **only on the pod**, whose disk is erased when it stops: run
step 3 as soon as the Mac is back on.

The sections below describe the earlier, pod-only queue.

## 1. Create the pod (once, in the RunPod web console)
- **GPU:** 1 × RTX 4090 (24 GB), Community Cloud. It costs about $0.35–0.70/hr.
- **Template:** any "RunPod PyTorch" template. We install our own Python 3.13 and torch with `uv`, so the template's versions don't matter.
- **Disk:** container disk 30 GB; **volume disk 30 GB**, mounted at `/workspace`. The volume persists when the pod is stopped.
- **CPU:** prefer ≥ 8 vCPU, because data preparation is CPU-bound and four lanes run in parallel.
- **SSH:** add your SSH public key under *Settings → SSH Public Keys* before you start the pod. Then use the pod's **"SSH over exposed TCP"** address (`root@<IP> -p <PORT>`). The `ssh.runpod.io` proxy does not support rsync.

## 2. Upload (from the Mac)
```bash
git status            # must be clean: results are stamped with the commit
scripts/cloud/sync_up.sh root@<IP> <PORT>
```
This copies the code, `.git` and `data/` (about 0.8 GB). It does not copy `.venv`, `artifacts/` or weights.

## 3. Set up (on the pod, once)
```bash
ssh root@<IP> -p <PORT>
cd /workspace/Research_implementations
bash scripts/cloud/bootstrap.sh
```
The script:
1. installs `uv` and Python 3.13;
2. runs `uv sync --frozen` from `uv.lock`;
3. checks that CUDA works;
4. runs the test suite;
5. does a short MLP smoke run.

It must end with `BOOTSTRAP OK`.

## 4. Schedule the training (on the pod)
```bash
tmux new -s queue 'bash scripts/cloud/queue.sh'
# detach: Ctrl-b then d   (the queue keeps running after you disconnect)
# re-attach later: tmux attach -t queue
```
`queue.sh` runs four lanes in parallel on the one GPU. Within a lane, runs are sequential.

| Lane | What | Why |
|---|---|---|
| `elec` | Electricity: MLP / LSTM / S4D on all 10 cells; Mamba on s24 vs s25 | The real-data test of partial aliasing |
| `mamba` | M5 Mamba: 2×2 + aligned cells, 5 seeds | Headline model, n = 5 |
| `fast` | M5 MLP / LSTM / S4D: headline + aligned cells at 10 seeds, then the remedy, stride-1 and count-matched cells | n = 10; remedies |
| `nn5` | NN5, all families, 10 seeds | Dispersion with more seeds |

- All outputs go to `artifacts/stride_cuda/`, so CUDA and Mac (MPS) results are never mixed in one comparison.
- `RESUME=1` is set, so re-running `queue.sh` after an interruption skips finished runs.
- If a lane is killed and a `.lock` directory is left behind, check that nothing is running, then remove the lock by hand.

## 5. Monitor
```bash
bash scripts/cloud/status.sh    # per-lane ok/failed counts, last run, GPU use
tail -f logs/lane_fast.log
```

## 6. Download the results (from the Mac) and stop the pod
```bash
scripts/cloud/sync_down.sh root@<IP> <PORT>     # → artifacts/stride_cuda/
```
Analyse on the Mac with `--root` / `--stride-root artifacts/stride_cuda`. When the queue is done, **stop** the pod; **terminate** it once the results are safely downloaded. A stopped pod still bills its volume, though that is cheap.

## Notes
- **Device consistency.** The paper states the device behind every table. The M5 MLP/LSTM/S4D seeds 42/1/7 exist on both MPS and CUDA; compare within one device only.
- **Held-back window (O3).** It is not in the queue. It is opened once, after the freeze (`UNSEAL_O3=1`).
- **Cost estimate.** Roughly 1 day of pod time, about $10–25.
