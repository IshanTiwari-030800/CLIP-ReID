# CLIP-ReID

## Setup

```bash
conda create -n TransReID python=3.10
conda activate TransReID
pip install -r requirements.txt
```

Python 3.10, PyTorch 2.5.1, ROCm 6.2 (AMD GPUs). The launchers activate the `TransReID` environment, which also runs the TransReID repo.

**Datasets.** Set `DATASETS.ROOT_DIR` to the folder that contains the dataset folder:

| Dataset | `DATASETS.NAMES` | Folder inside `ROOT_DIR` |
|---|---|---|
| Market-1501 | `market1501` | `Market-1501-v15.09.15/` |
| MSMT17 | `msmt17` | `MSMT17/` |
| VeRi-776 | `veri` | `VeRi/`, or point `ROOT_DIR` at the VeRi-776 folder itself |
| VeRi-Wild | `veriwild` | `Veri-Wild-1/` |

**CLIP weights.**

- ViT-B/16: `ViT-B-16.pt` is downloaded to `~/.cache/clip/` on first use. Leave `MODEL.CLIP_WEIGHT` empty.
- ViT-B/8 and B/12: convert B/16, then set `MODEL.CLIP_WEIGHT` to the result:

```bash
python tools/resize_clip_patch.py --patch 8 --out <weights>/clip_ViT-B-8.pt
```

## Training

Run from the repo root. Settings after the config override it, as `KEY VALUE` pairs. Create the run folder first, because Slurm writes its log there.

### CLIP-ReID

One job runs both stages: prompt learning, then image encoder training.

```bash
OUT=$PWD/runs/veri_clipreid_b8
mkdir -p $OUT
sbatch --job-name=clip-b8 --output=$OUT/slurm_%j.log \
  slurm/train.sh configs/veri/vit_clipreid_p8.yml OUTPUT_DIR $OUT WANDB.NAME veri_clipreid_b8 \
  DATASETS.ROOT_DIR <root> MODEL.CLIP_WEIGHT <weights>/clip_ViT-B-8.pt
```

| Dataset | Configs |
|---|---|
| VeRi-776 | `configs/veri/vit_clipreid_{b16,p12,p8}.yml` |
| VeRi-Wild | `configs/veriwild/vit_clipreid_b16.yml` |
| Market-1501 | `configs/person/vit_clipreid_{p12,p8}.yml` |
| MSMT17 | a `configs/person/` config with `DATASETS.NAMES msmt17` |

To train B/16 from a B/8 or B/12 config, pass `MODEL.CLIP_WEIGHT "''" MODEL.PATCH_SIZE 16 MODEL.STRIDE_SIZE "[16, 16]"`.

### SIE

Add `MODEL.SIE_CAMERA True MODEL.SIE_COE 1.0`. For VeRi-776 also add `MODEL.SIE_VIEW True`.

### Encoder distillation

Trains a CLIP ViT-B/8 or B/12 image encoder to match the features of the frozen CLIP ViT-B/16, without labels. The config sets the student's patch size and starting weights.

```bash
OUT=$PWD/runs/encoder_distill/veri_clip_b16_to_b8
mkdir -p $OUT
sbatch --job-name=distill --output=$OUT/slurm_%j.log \
  slurm/distill_encoder.sh configs/veri/vit_clipreid_p8.yml --out $OUT --epochs 120 --batch 128 \
  DATASETS.ROOT_DIR <root> MODEL.CLIP_WEIGHT <weights>/clip_ViT-B-8.pt
```

Output: `clip_ViT-B-8_distilled.pt`. The file has this name for B/12 too. `--out` must be an absolute path.

### CLIP-ReID from distilled weights

Use the CLIP-ReID command above with
`MODEL.CLIP_WEIGHT $PWD/runs/encoder_distill/<run>/clip_ViT-B-8_distilled.pt`.

### Options

- **Several GPUs:** add `--gres=gpu:2` to `sbatch`. The batch size in the config is the total.
- **Runs over 24 hours:** put `CHAIN=1` before `sbatch`. The job queues its own continuation until training is finished.
- **Resuming:** pass `SOLVER.RESUME True`, or use `CHAIN=1`.

The exact commands of past runs are in `slurm/submitted/`.

## Evaluation

Use the same config and model settings as in training:

```bash
python test_clipreid.py --config_file configs/veri/vit_clipreid_p8.yml \
  DATASETS.ROOT_DIR <root> MODEL.CLIP_WEIGHT <weights>/clip_ViT-B-8.pt \
  TEST.WEIGHT runs/veri_clipreid_b8/ViT-B-16_60.pth
```
