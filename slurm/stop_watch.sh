#!/bin/bash
# Watches a distillation run and stops it at epoch STOP_EPOCH or at a plateau: test_cos_proj gaining < MIN_GAIN at
# two consecutive evals. Waits until the next epoch has started (so the eval epoch's clip_ViT-B-8_distilled.pt and
# checkpoint are fully written), cancels the job, notes it in train_log.txt, then submits the CLIP-ReID retrain.
#   stop_watch.sh <job id or job name> <run dir> [STOP_EPOCH=100] [MIN_GAIN=0.001] [CLIP-ReID config] [CLIP-ReID output dir] [job name]
# The last three default to the VeRi-776 run. The run is followed by job NAME, so a chained distillation
# (slurm/distill_encoder.sh CHAIN=1, new job id every 24 h) is tracked across links; on stop every job of that name is cancelled
# (after the "stopped after epoch" line is written, which also makes any continuation exit without training).
NAME=$(squeue -h -j "$1" -o %j 2>/dev/null || true); [[ -z "$NAME" ]] && NAME=$1
alive() { squeue -h -u "$USER" -n "$NAME" | grep -q .; }
O=$2; STOP_EPOCH=${3:-100}; MIN_GAIN=${4:-0.001}; LOG=$O/train_log.txt
FOLLOW_CFG=${5:-configs/veri/vit_clipreid_p8_distill.yml}
R=${6:-/mnt/data/ishant/CLIP-ReID/runs/veri_clipreid_vit_b8_distill}
FOLLOW_NAME=${7:-veri-clipreid-b8-distill}
while :; do
  read -r E REASON < <(grep -E "^.{20}epoch [0-9]+: " "$LOG" | sed -E 's/^.{20}epoch ([0-9]+):.*test_cos_proj=([0-9.]+).*/\1 \2/' |
    awk -v se="$STOP_EPOCH" -v mg="$MIN_GAIN" '{e[NR]=$1; c[NR]=$2}
      END{n=NR; if(!n) exit;
          if(e[n]>=se){print e[n], "reached epoch " se; exit}
          if(n>=3 && c[n]-c[n-1]<mg && c[n-1]-c[n-2]<mg){printf "%d plateau: test_cos_proj %s -> %s -> %s (gains < %s)\n", e[n], c[n-2], c[n-1], c[n], mg}}')
  if [[ -n "$E" ]]; then
    until grep -qE "Epoch\[$((E+1))\] It\[" "$LOG" || ! alive; do sleep 10; done
    echo "$(date '+%Y-%m-%d %H:%M:%S') stopped after epoch $E ($REASON); clip_ViT-B-8_distilled.pt = epoch $E" >> "$LOG"
    scancel -u "$USER" -n "$NAME"
    echo "stopped jobs named $NAME after epoch $E: $REASON"
    break
  fi
  alive || { echo "jobs named $NAME ended on their own"; tail -3 "$LOG"; exit 1; }
  sleep 60
done
mkdir -p "$R"; cd /mnt/data/ishant/CLIP-ReID
ls -la "$O/clip_ViT-B-8_distilled.pt"
G=${FOLLOW_GPUS:-1}   # GPUs of the CLIP-ReID retrain (nn.DataParallel when > 1)
CHAIN=1 MIN_FREE_GB=50 sbatch --job-name="$FOLLOW_NAME" --gres=gpu:$G --cpus-per-task=$((G > 1 ? 8 * G : 16)) \
  --mem=$((G > 1 ? 32 * G : 96))G --output="$R/slurm_%j.log" slurm/train.sh "$FOLLOW_CFG"
