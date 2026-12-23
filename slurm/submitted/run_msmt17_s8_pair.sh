#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
# MSMT17 CLIP-ReID at 256x128, B/16 STRIDE CONTROL (Ishant 2026-11-10): B/16 at stride 8, no padding (31x15 = 465 tokens, as
# TransReID msmt17_vit_base_p16_s8_control; B/8 realigned: 32x16 = 512), baseline and + SIE, both on ONE GPU, side by side.
# Recipe = msmt17_clipreid_vit_b16 / msmt17_clipreid_vit_b16_sie (configs/person/vit_clipreid_p8_distill.yml with
# MODEL.CLIP_WEIGHT '' and MODEL.PATCH_SIZE 16; SIE: SIE_CAMERA True, SIE_COE 1.0) with only MODEL.STRIDE_SIZE [8, 8].
# Same as slurm/submitted/run_msmt17_lowres_sc_pair.sh (the 128x64 pair) at the config's own 256x128 input.
#   sbatch --job-name=msmt-clip-s8-256 --gres=gpu:1 --cpus-per-task=16 --mem=96G \
#          --output=/mnt/data/ishant/CLIP-ReID/runs/msmt17_clip_s8_pair_%j.log slurm/submitted/run_msmt17_s8_pair.sh
# Each run resumes from its own stage1_latest.pth / stage2_latest.pth.
module purge; module load python/3.11; module load rocm/6.2.4
source /apps/software/anaconda3/etc/profile.d/conda.sh; conda activate TransReID
UU=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
    GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
S=${SLURM_JOB_GPUS:-0}; export ROCR_VISIBLE_DEVICES=${UU[$S]} HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
echo "Job $SLURM_JOB_ID slot $S $(date)"
cd /mnt/data/ishant/CLIP-ReID
C=(DATASETS.NAMES msmt17 DATASETS.ROOT_DIR /mnt/data/ishant/datasets/ WANDB.PROJECT MSMT17
   MODEL.CLIP_WEIGHT "''" MODEL.PATCH_SIZE 16 MODEL.STRIDE_SIZE "[8, 8]" SOLVER.RESUME True)
run() { local name=$1; shift; local O=/mnt/data/ishant/CLIP-ReID/runs/$name; mkdir -p $O
  python train_clipreid.py --config_file configs/person/vit_clipreid_p8_distill.yml "${C[@]}" "$@" \
    OUTPUT_DIR $O WANDB.NAME $name >> $O/stdout.log 2>&1; echo "$name exit $? $(date)"; }
run msmt17_clipreid_vit_b16_s8 &
run msmt17_clipreid_vit_b16_s8_sie MODEL.SIE_CAMERA True MODEL.SIE_COE 1.0 &
wait; echo "Done at $(date)"
