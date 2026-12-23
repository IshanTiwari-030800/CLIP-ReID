#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
# One CLIP-ReID training run (stage 1 + stage 2) on the job's GPUs (nn.DataParallel when > 1).
#   sbatch --job-name=<n> [--gres=gpu:<N>] --output=<OUTPUT_DIR>/slurm_%j.log run_clipreid.sh configs/person/<cfg>.yml [KEY VALUE ...]
# If any assigned card has < MIN_FREE_GB free (processes outside Slurm), resubmits itself 15 min later instead of running.
set -euo pipefail
CONFIG="$1"; shift
module purge
module load python/3.11
module load rocm/6.2.4
source "/apps/software/anaconda3/etc/profile.d/conda.sh"
conda activate TransReID
cd /mnt/data/ishant/CLIP-ReID-master   # git worktree of master + stash@{0}; the main checkout is on the nbdev branch custom-clip

# gres.conf doesn't restrict visible cards: expose the physical GPUs whose indices equal the Slurm slots (as in TransReID/ishan_kd).
GPU_UUIDS=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
           GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
IFS=',' read -ra SLOTS <<< "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-0}}"
VIS=""; for s in "${SLOTS[@]}"; do VIS+="${GPU_UUIDS[$s]},"; done
export ROCR_VISIBLE_DEVICES="${VIS%,}"
export HIP_VISIBLE_DEVICES=$(seq -s, 0 $((${#SLOTS[@]}-1))) CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((${#SLOTS[@]}-1)))
export OMP_NUM_THREADS=8
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date), slots ${SLOTS[*]}, ${#SLOTS[@]} GPU(s) (${ROCR_VISIBLE_DEVICES})"
# resubmissions / continuations request the same resources as this job
RES=(--gres=gpu:${#SLOTS[@]} --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" --mem="${SLURM_MEM_PER_NODE:-98304}M")

# Slot 7 (PCI dd:00.0) breaks RCCL in multi-GPU jobs (nn.DataParallel broadcast: "NCCL Error 3: internal error"): retry in 15 min.
if (( ${#SLOTS[@]} > 1 )) && [[ " ${SLOTS[*]} " == *" 7 "* ]]; then
  echo "Slots ${SLOTS[*]} include slot 7, which breaks RCCL in multi-GPU jobs: resubmitting to start in 15 min, not running."
  OUTDIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'StdOut=\K\S+')")
  sbatch --begin=now+15minutes --job-name="$SLURM_JOB_NAME" "${RES[@]}" --output="$OUTDIR/slurm_%j.log" run_clipreid.sh "$CONFIG" "$@"
  exit 0
fi

MIN_FREE_GB=${MIN_FREE_GB:-40}
for s in "${SLOTS[@]}"; do
  uid="${GPU_UUIDS[$s]#GPU-}"; total=""; used=""
  for d in /sys/class/drm/card*/device; do
    if [[ "$(cat "$d/unique_id" 2>/dev/null)" == "$uid" ]]; then
      total=$(cat "$d/mem_info_vram_total" 2>/dev/null || true); used=$(cat "$d/mem_info_vram_used" 2>/dev/null || true); break
    fi
  done
  if [[ -z "$total" || -z "$used" ]]; then free_gb=-1; else free_gb=$(( (total - used) / 1024**3 )); fi
  if (( free_gb < MIN_FREE_GB )); then
    echo "GPU slot $s has ${free_gb} GB free (< ${MIN_FREE_GB} GB, -1 = unreadable): resubmitting to start in 15 min, not running."
    OUTDIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'StdOut=\K\S+')")
    sbatch --begin=now+15minutes --job-name="$SLURM_JOB_NAME" "${RES[@]}" --output="$OUTDIR/slurm_%j.log" run_clipreid.sh "$CONFIG" "$@"
    exit 0
  fi
  echo "GPU slot $s: ${free_gb} GB free"
done

# CHAIN=1: the run continues across the 24 h limit. Before training, queue a continuation (afterany:<this job>) and train
# with SOLVER.RESUME True (stage1_latest.pth / stage2_latest.pth in OUTPUT_DIR). A job that finds "Total running time"
# (end of stage 2) in OUTPUT_DIR/train_log.txt exits at once; 3 jobs in a row that crash without finishing an epoch stop it.
if [[ "${CHAIN:-0}" == 1 ]]; then
  OUTDIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'StdOut=\K\S+')")
  TRAIN_LOG="$OUTDIR/train_log.txt"; FAILS_F="$OUTDIR/chain_fails"
  if grep -q "Total running time" "$TRAIN_LOG" 2>/dev/null; then echo "Run finished (train_log.txt): exiting."; exit 0; fi
  if [[ "$(cat "$FAILS_F" 2>/dev/null || echo 0)" -ge 3 ]]; then echo "Chain stopped: 3 crashes in a row ($FAILS_F)."; exit 0; fi
  NEXT=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" --job-name="$SLURM_JOB_NAME" "${RES[@]}" --output="$OUTDIR/slurm_%j.log" \
    run_clipreid.sh "$CONFIG" "$@")
  echo "Continuation job $NEXT queued (afterany:$SLURM_JOB_ID)"
  done_before=$(grep -cE "Epoch [0-9]+ done|Iteration\[" "$TRAIN_LOG" 2>/dev/null || true)
  set +e
  python train_clipreid.py --config_file "$CONFIG" SOLVER.RESUME True "$@"
  rc=$?
  set -e
  if (( rc != 0 )) && [[ "$(grep -cE "Epoch [0-9]+ done|Iteration\[" "$TRAIN_LOG" 2>/dev/null || true)" == "${done_before:-0}" ]]; then
    echo $(( $(cat "$FAILS_F" 2>/dev/null || echo 0) + 1 )) > "$FAILS_F"
  else
    echo 0 > "$FAILS_F"
  fi
  echo "Done at $(date) (exit $rc)"; exit $rc
fi
python train_clipreid.py --config_file "$CONFIG" "$@"
echo "Done at $(date)"
