#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
# MSMT17 CLIP-ReID at 128x64 (Ishant 2026-11-05): B/16 and B/8 distilled baselines (no SIE), both on ONE GPU, side by side.
# Recipe = the 256x128 siblings CLIP-ReID/runs/msmt17_clipreid_vit_b16 (71.2) / msmt17_clipreid_vit_b8_distill (73.1):
# configs/person/vit_clipreid_p8_distill.yml (stage 1 120 ep, stage 2 60 ep, batch 64). Only differences: INPUT.SIZE_TRAIN /
# SIZE_TEST [128, 64] (CLIP positional embeddings are resized automatically), wandb project msmt17-clipreid-lowres.
#   sbatch --job-name=msmt-clip-lowres --gres=gpu:1 --cpus-per-task=16 --mem=96G --output=runs/pair_%j.log slurm/submitted/run_msmt17_lowres_pair.sh
# Each run resumes from its own stage1_latest.pth / stage2_latest.pth.
module purge; module load python/3.11; module load rocm/6.2.4
source /apps/software/anaconda3/etc/profile.d/conda.sh; conda activate TransReID
UU=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
    GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
S=${SLURM_JOB_GPUS:-0}; export ROCR_VISIBLE_DEVICES=${UU[$S]} HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
echo "Job $SLURM_JOB_ID slot $S $(date)"
P=/mnt/data/ishant/CLIP-ReID; cd $P
C=(DATASETS.NAMES msmt17 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ INPUT.SIZE_TRAIN "[128, 64]" INPUT.SIZE_TEST "[128, 64]"
   WANDB.PROJECT msmt17-clipreid-lowres SOLVER.RESUME True)
run() { local name=$1; shift; local O=$P/runs/$name; mkdir -p $O
  python train_clipreid.py --config_file configs/person/vit_clipreid_p8_distill.yml "${C[@]}" "$@" \
    OUTPUT_DIR $O WANDB.NAME $name >> $O/stdout.log 2>&1; echo "$name exit $? $(date)"; }
# Optional argument b16 / b8: run only that one (e.g. a rerun of a single crashed run).
ONLY=${1:-}
[[ -z "$ONLY" || "$ONLY" == b16 ]] && run msmt17_clipreid_vit_b16_128x64 MODEL.CLIP_WEIGHT "''" MODEL.PATCH_SIZE 16 MODEL.STRIDE_SIZE "[16, 16]" &
[[ -z "$ONLY" || "$ONLY" == b8 ]] && run msmt17_clipreid_vit_b8_distill_128x64 \
  MODEL.CLIP_WEIGHT /mnt/data/ishant/CLIP-ReID/runs/encoder_distill/msmt17_clip_b16_to_b8_e120/clip_ViT-B-8_distilled.pt &
wait; echo "Done at $(date)"
