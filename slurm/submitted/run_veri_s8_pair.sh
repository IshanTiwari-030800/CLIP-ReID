#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=debug
# VeRi-776 CLIP-ReID at 256x256, B/16 STRIDE CONTROL (Ishant 2026-11-10): B/16 stride 8, no border (31x31 = 961 tokens,
# as the 256x256 stride controls veri_vit_base_p16_s8 (TransReID) and veriwild_clipreid_vit_b16_s8_e120_lr2e-5), baseline and
# + SIE, ONE GPU, side by side. Copy of slurm/submitted/run_veri_lowres_s8_pair.sh (the 128x128 pair) without INPUT.SIZE_* (config default 256x256)
# and without MODEL.PAD_BORDER. Recipe = configs/veri/vit_clipreid_b16.yml (authors' B/16 recipe); SIE run adds
# MODEL.SIE_CAMERA/SIE_VIEW True, SIE_COE 1.0 (as veri_clipreid_vit_b16_sie and the 128x128 SIE pair).
#   sbatch --job-name=veri-clip-s8-256 --dependency=afterany:5344 --gres=gpu:1 --cpus-per-task=16 --mem=96G \
#          --output=/mnt/data/ishant/CLIP-ReID/runs/veri_clip_s8_pair_%j.log slurm/submitted/run_veri_s8_pair.sh
# Each run resumes from its own stage1_latest.pth / stage2_latest.pth.
module purge; module load python/3.11; module load rocm/6.2.4
source /apps/software/anaconda3/etc/profile.d/conda.sh; conda activate TransReID
UU=(GPU-eb46644a8c5d4e1f GPU-d15214a684825ef4 GPU-671a6b2f23cd8ce6 GPU-6796b15664f9f25f
    GPU-17b7be1aa9004ca8 GPU-a5ff767c22fb3096 GPU-428ca7e1eef4565b GPU-9a4d4be11adce22a)
S=${SLURM_JOB_GPUS:-0}; export ROCR_VISIBLE_DEVICES=${UU[$S]} HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8
echo "Job $SLURM_JOB_ID slot $S $(date)"
cd /mnt/data/ishant/CLIP-ReID
C=(WANDB.PROJECT CLIP-ReID SOLVER.RESUME True)
run() { local name=$1 cfg=$2; shift 2; local O=/mnt/data/ishant/CLIP-ReID/runs/$name; mkdir -p $O
  python train_clipreid.py --config_file $cfg "${C[@]}" "$@" OUTPUT_DIR $O WANDB.NAME $name >> $O/stdout.log 2>&1
  echo "$name exit $? $(date)"; }
S8=(MODEL.STRIDE_SIZE "[8, 8]")
run veri_clipreid_vit_b16_s8 configs/veri/vit_clipreid_b16.yml TEST.WEIGHT "''" "${S8[@]}" &
run veri_clipreid_vit_b16_s8_sie configs/veri/vit_clipreid_b16.yml TEST.WEIGHT "''" "${S8[@]}" MODEL.SIE_CAMERA True MODEL.SIE_VIEW True MODEL.SIE_COE 1.0 &
wait; echo "Done at $(date)"
