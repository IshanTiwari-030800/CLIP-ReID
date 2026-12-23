#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
# One CLIP image-encoder distillation run, DDP over the job's GPUs (resumes from <out>/checkpoint_latest.pth if present).
#   sbatch --job-name=<n> --gres=gpu:<N> --output=<out>/slurm_%j.log slurm/distill_encoder.sh <CLIP-ReID config> --out <out> [args ...]
# If any assigned card has < MIN_FREE_GB free (processes outside Slurm), resubmits itself 15 min later instead of running.
set -euo pipefail
CONFIG="$1"; shift
module purge
module load python/3.11
module load rocm/6.2.4
source "/apps/software/anaconda3/etc/profile.d/conda.sh"
conda activate TransReID
cd /mnt/data/ishant/CLIP-ReID

# gres.conf doesn't restrict visible cards: expose the physical GPU whose index equals the Slurm slot.
GPU_UUIDS=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
           GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
IFS=',' read -ra SLOTS <<< "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-0}}"
VIS=""; for s in "${SLOTS[@]}"; do VIS+="${GPU_UUIDS[$s]},"; done
export ROCR_VISIBLE_DEVICES="${VIS%,}"
export HIP_VISIBLE_DEVICES=$(seq -s, 0 $((${#SLOTS[@]}-1))) CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((${#SLOTS[@]}-1)))
export OMP_NUM_THREADS=8
echo "Job ${SLURM_JOB_ID:-none} on $(hostname), $(date), slots ${SLOTS[*]}, ${#SLOTS[@]} GPU(s)"

MIN_FREE_GB=${MIN_FREE_GB:-90}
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
    sbatch --begin=now+15minutes --job-name="$SLURM_JOB_NAME" --gres=gpu:${#SLOTS[@]} --cpus-per-task="$SLURM_CPUS_PER_TASK" \
      --mem="${SLURM_MEM_PER_NODE}M" --output="$OUTDIR/slurm_%j.log" slurm/distill_encoder.sh "$CONFIG" "$@"
    exit 0
  fi
  echo "GPU slot $s: ${free_gb} GB free"
done

# CHAIN=1: continue across the 24 h limit. Queue a continuation (afterany:<this job>) before training; a job that finds
# "done." or the stop watcher's "stopped after epoch" in <out>/train_log.txt exits at once (the script resumes from
# <out>/checkpoint_latest.pth by itself); 3 jobs in a row that crash without finishing an epoch stop the chain.
OUT=""; prev=""; for a in "$@"; do [[ "$prev" == "--out" ]] && OUT="$a"; prev="$a"; done
if [[ "${CHAIN:-0}" == 1 ]]; then
  TRAIN_LOG="$OUT/train_log.txt"; FAILS_F="$OUT/chain_fails"
  if grep -qE " done\.$|stopped after epoch" "$TRAIN_LOG" 2>/dev/null; then echo "Run finished (train_log.txt): exiting."; exit 0; fi
  if [[ "$(cat "$FAILS_F" 2>/dev/null || echo 0)" -ge 3 ]]; then echo "Chain stopped: 3 crashes in a row ($FAILS_F)."; exit 0; fi
  OUTDIR=$(dirname "$(scontrol show job "$SLURM_JOB_ID" | grep -oP 'StdOut=\K\S+')")
  NEXT=$(sbatch --parsable --dependency=afterany:"$SLURM_JOB_ID" --job-name="$SLURM_JOB_NAME" --gres=gpu:${#SLOTS[@]} \
    --cpus-per-task="$SLURM_CPUS_PER_TASK" --mem="${SLURM_MEM_PER_NODE}M" --output="$OUTDIR/slurm_%j.log" slurm/distill_encoder.sh "$CONFIG" "$@")
  echo "Continuation job $NEXT queued (afterany:$SLURM_JOB_ID)"
fi
done_before=$(grep -c "done in" "$OUT/train_log.txt" 2>/dev/null || true)
set +e
torchrun --nproc_per_node=${#SLOTS[@]} --master_port $((20000 + ${SLURM_JOB_ID:-0} % 20000)) \
  distill_encoder.py --config_file "$CONFIG" "$@"
rc=$?
set -e
if [[ "${CHAIN:-0}" == 1 ]]; then
  if (( rc != 0 )) && [[ "$(grep -c "done in" "$OUT/train_log.txt" 2>/dev/null || true)" == "${done_before:-0}" ]]; then
    echo $(( $(cat "$OUT/chain_fails" 2>/dev/null || echo 0) + 1 )) > "$OUT/chain_fails"
  else
    echo 0 > "$OUT/chain_fails"
  fi
fi
echo "Done at $(date) (exit $rc)"; exit $rc
