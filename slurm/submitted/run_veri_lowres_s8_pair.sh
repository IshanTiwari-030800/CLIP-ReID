#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
# VeRi-776 CLIP-ReID at 128x128, B/16 STRIDE CONTROL (Ishant 2026-11-06): B/16 stride 8 + 4 px zero border (MODEL.PAD_BORDER 4,
# 136x136 -> 16x16 = 256 tokens, = B/8 at 128x128; as TransReID veri_vit_base_p16_s8_pad4_128x128), baseline and + SIE, ONE GPU.
# Recipe = configs/veri/vit_clipreid_b16.yml (authors' B/16 recipe) as veri_clipreid_vit_b16_128x128; SIE run adds
# MODEL.SIE_CAMERA/SIE_VIEW True, SIE_COE 1.0 (as veri_clipreid_vit_b16_sie). Differences: STRIDE_SIZE [8, 8], PAD_BORDER 4, INPUT.SIZE_TRAIN /
# SIZE_TEST [128, 128] (CLIP positional embeddings are resized automatically) and new OUTPUT_DIRs.
#   sbatch --job-name=veri-clip-lowres --gres=gpu:1 --cpus-per-task=16 --mem=96G \
#          --output=/mnt/data/ishant/CLIP-ReID/runs/veri_clip_lowres_s8_pair_%j.log slurm/submitted/run_veri_lowres_s8_pair.sh
# Each run resumes from its own stage1_latest.pth / stage2_latest.pth.
module purge; module load python/3.11; module load rocm/6.2.4
source /apps/software/anaconda3/etc/profile.d/conda.sh; conda activate TransReID
UU=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
    GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
S=${SLURM_JOB_GPUS:-0}; export ROCR_VISIBLE_DEVICES=${UU[$S]} HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
echo "Job $SLURM_JOB_ID slot $S $(date)"
cd /mnt/data/ishant/CLIP-ReID
C=(INPUT.SIZE_TRAIN "[128, 128]" INPUT.SIZE_TEST "[128, 128]" WANDB.PROJECT CLIP-ReID SOLVER.RESUME True)
run() { local name=$1 cfg=$2; shift 2; local O=/mnt/data/ishant/CLIP-ReID/runs/$name; mkdir -p $O
  python train_clipreid.py --config_file $cfg "${C[@]}" "$@" OUTPUT_DIR $O WANDB.NAME $name >> $O/stdout.log 2>&1
  echo "$name exit $? $(date)"; }
S8=(MODEL.STRIDE_SIZE "[8, 8]" MODEL.PAD_BORDER 4)
run veri_clipreid_vit_b16_s8_pad4_128x128 configs/veri/vit_clipreid_b16.yml TEST.WEIGHT "''" "${S8[@]}" &
run veri_clipreid_vit_b16_s8_pad4_sie_128x128 configs/veri/vit_clipreid_b16.yml TEST.WEIGHT "''" "${S8[@]}" MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 1.0 &
wait; echo "Done at $(date)"
