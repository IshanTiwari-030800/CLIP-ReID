"""Feature distillation of the CLIP image encoder: frozen OpenAI CLIP ViT-B/16 (teacher) -> patch-interpolated ViT-B/8
(student, init from tools/resize_clip_patch.py --patch 8) on the training images of a ReID dataset (no labels used).
The student matches the teacher's two CLS features that CLIP-ReID uses: the last-layer CLS after ln_post (768-d) and its
projection into the text space (512-d). Loss per feature: (1 - cosine) + MSE.
Data/input settings come from a CLIP-ReID config (same train augmentation as CLIP-ReID stage 2).
Output: <out>/clip_ViT-B-8_distilled.pt, a full CLIP state dict (text side unchanged, visual = student) for MODEL.CLIP_WEIGHT.
Uses the CLIP-ReID code (model, datasets, config, metrics) from --clip_reid_root without modifying it; config paths are
relative to that root.
    python distill_encoder.py --config_file configs/veri/vit_clipreid_p8.yml --out <dir> [--epochs 120 ...]
    torchrun --nproc_per_node=N distill_encoder.py ...   (DDP; --batch is the global batch)
    --probe K: run K training iterations, print peak memory and throughput per GPU, exit (no wandb/eval/checkpoints).
"""
import argparse
import math
import os
import sys
import time

CLIP_REID_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CLIP_REID_ROOT)
os.chdir(CLIP_REID_ROOT)   # its datasets/veri.py reads datasets/keypoint_*.txt relative to the cwd

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from timm.data.random_erasing import RandomErasing
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import cfg
from datasets import make_dataloader_clipreid as mdl
from datasets.bases import ImageDataset
from model.make_model_clipreid import load_clip_to_cpu
from utils.metrics import R1_mAP_eval

ap = argparse.ArgumentParser()
ap.add_argument('--config_file', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--teacher_weight', default='')   # '' = OpenAI ViT-B/16
ap.add_argument('--epochs', type=int, default=120)
ap.add_argument('--batch', type=int, default=128)   # global (split over the DDP ranks)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--lr_min', type=float, default=1e-6)
ap.add_argument('--warmup_epochs', type=int, default=5)
ap.add_argument('--weight_decay', type=float, default=0.05)
ap.add_argument('--eval_period', type=int, default=10)
ap.add_argument('--log_period', type=int, default=10)   # iterations
ap.add_argument('--workers', type=int, default=12)
ap.add_argument('--wandb_project', default='CLIP-encoder-distill')
ap.add_argument('--wandb_name', default='')
ap.add_argument('--wandb_id', default='')   # default: basename of --out
ap.add_argument('--probe', type=int, default=0)
ap.add_argument('opts', nargs=argparse.REMAINDER)
args = ap.parse_args()

cfg.merge_from_file(args.config_file)
cfg.merge_from_list(args.opts)
cfg.freeze()
world = int(os.environ.get('WORLD_SIZE', 1))
local_rank = int(os.environ.get('LOCAL_RANK', 0))
if world > 1:
    dist.init_process_group('nccl')
main_proc = local_rank == 0
torch.cuda.set_device(local_rank)
device = 'cuda:{}'.format(local_rank)
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(cfg.SOLVER.SEED)
assert args.batch % world == 0


def log(msg):
    if not main_proc:
        return
    line = '{} {}'.format(time.strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    if not args.probe:
        with open(os.path.join(args.out, 'train_log.txt'), 'a') as f:
            f.write(line + '\n')


def barrier():
    if world > 1:
        dist.barrier()


# --- data: same transforms as datasets/make_dataloader_clipreid.py ---
train_tf = T.Compose([
    T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
    T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
    T.Pad(cfg.INPUT.PADDING),
    T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
    T.ToTensor(),
    T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
    RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
])
val_tf = T.Compose([
    T.Resize(cfg.INPUT.SIZE_TEST),
    T.ToTensor(),
    T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
])
dataset = getattr(mdl, '__factory')[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR)
train_set = ImageDataset(dataset.train, train_tf)
sampler = DistributedSampler(train_set, shuffle=True, drop_last=True) if world > 1 else None
train_loader = DataLoader(train_set, batch_size=args.batch // world, shuffle=sampler is None, sampler=sampler, drop_last=True,
                          num_workers=args.workers, collate_fn=mdl.train_collate_fn, pin_memory=True, persistent_workers=True)
val_loader = DataLoader(ImageDataset(dataset.query + dataset.gallery, val_tf), batch_size=256, shuffle=False,
                        num_workers=args.workers, collate_fn=mdl.val_collate_fn)
num_query = len(dataset.query)


# --- models: same construction as model/make_model_clipreid.py (pos-embed resized to the ReID grid) ---
def grid(patch, stride):
    return [int((s - patch) // stride + 1) for s in cfg.INPUT.SIZE_TRAIN]


th, tw = grid(16, 16)
teacher = load_clip_to_cpu('ViT-B-16', th, tw, 16, args.teacher_weight).visual.to(device).eval()
for p in teacher.parameters():
    p.requires_grad_(False)
sh, sw = grid(cfg.MODEL.PATCH_SIZE, cfg.MODEL.STRIDE_SIZE[0])
student_clip = load_clip_to_cpu(cfg.MODEL.NAME, sh, sw, cfg.MODEL.STRIDE_SIZE[0], cfg.MODEL.CLIP_WEIGHT)
student = student_clip.visual.float().to(device)   # fp32 master weights (build_model casts to fp16), bf16 autocast below
log('teacher grid {}x{} ({}), student grid {}x{} (patch {}, {}); {} GPU(s), global batch {} ({} per GPU)'.format(
    th, tw, args.teacher_weight or 'OpenAI ViT-B-16', sh, sw, cfg.MODEL.PATCH_SIZE, cfg.MODEL.CLIP_WEIGHT,
    world, args.batch, args.batch // world))
student_ddp = DDP(student, device_ids=[local_rank]) if world > 1 else student

decay = [p for n, p in student.named_parameters() if p.ndim > 1 and n not in ('positional_embedding', 'proj')]
no_decay = [p for n, p in student.named_parameters() if not (p.ndim > 1 and n not in ('positional_embedding', 'proj'))]
optimizer = torch.optim.AdamW([{'params': decay, 'weight_decay': args.weight_decay},
                               {'params': no_decay, 'weight_decay': 0.0}], lr=args.lr)
iters = len(train_loader)
total, warm = args.epochs * iters, args.warmup_epochs * iters


def lr_at(step):   # per-iteration linear warmup, then cosine to lr_min
    if step < warm:
        return args.lr * (step + 1) / warm
    return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def feats(model, img):
    _, x12, xproj = model(img)
    return x12[:, 0].float(), xproj[:, 0].float()


def distill_loss(s, t):
    terms = {}
    for name, sf, tf in zip(('cls', 'proj'), s, t):
        terms[name + '_cos'] = F.cosine_similarity(sf, tf, dim=-1).mean()
        terms[name + '_mse'] = F.mse_loss(sf, tf)
    loss = sum(1 - terms[k] for k in ('cls_cos', 'proj_cos')) + terms['cls_mse'] + terms['proj_mse']
    return loss, terms


@torch.no_grad()
def evaluate(models):
    """Zero-shot ReID on query/gallery with the CLS (768-d) and projected (512-d) features, and student-teacher cosine."""
    evs = {(m, k): R1_mAP_eval(num_query, max_rank=50, feat_norm=True) for m in models for k in ('cls', 'proj')}
    for ev in evs.values():
        ev.reset()
    cos = {'cls': 0.0, 'proj': 0.0}
    n = 0
    for img, pid, camid, _, _, _ in val_loader:
        img = img.to(device)
        out = {}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for m, model in models.items():
                out[m] = feats(model, img)
        for m in models:
            for i, k in enumerate(('cls', 'proj')):
                evs[(m, k)].update((out[m][i], pid, camid))
        if 'student' in out and 'teacher' in out:
            for i, k in enumerate(('cls', 'proj')):
                cos[k] += F.cosine_similarity(out['student'][i], out['teacher'][i], dim=-1).sum().item()
        n += img.shape[0]
    res = {}
    for (m, k), ev in evs.items():
        cmc, mAP = ev.compute()[:2]
        res['{}_{}_mAP'.format(m, k)], res['{}_{}_R1'.format(m, k)] = mAP, cmc[0]
    if n and 'student' in models and 'teacher' in models:
        res.update({'test_cos_' + k: v / n for k, v in cos.items()})
    return res


if args.probe:
    student_ddp.train()
    it_loader = iter(train_loader)
    for i in range(args.probe):
        if i == 5:   # skip warm-up iterations
            torch.cuda.synchronize(); barrier(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
        img = next(it_loader)[0].to(device, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                t = feats(teacher, img)
            s = feats(student_ddp, img)
        loss, _ = distill_loss(s, t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    print('PROBE rank {} per-GPU batch {}: peak reserved {:.1f} GB, allocated {:.1f} GB, {:.1f} img/s per GPU'.format(
        local_rank, args.batch // world, torch.cuda.max_memory_reserved() / 1024**3, torch.cuda.max_memory_allocated() / 1024**3,
        (args.probe - 5) * (args.batch // world) / dt), flush=True)
    barrier()
    sys.exit(0)

import wandb
ckpt_path = os.path.join(args.out, 'checkpoint_latest.pth')
start_epoch, step = 1, 0
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location='cpu')
    student.load_state_dict(ck['student'])
    optimizer.load_state_dict(ck['optimizer'])
    start_epoch, step = ck['epoch'] + 1, ck['step']
    log('resumed from epoch {}'.format(ck['epoch']))
run_id = os.path.basename(os.path.normpath(args.out))
if main_proc:
  wandb.init(project=args.wandb_project, name=args.wandb_name or run_id, id=args.wandb_id or run_id, resume='allow', dir=args.out,
           config=vars(args) | {'clip_reid_config': args.config_file, 'clip_reid_root': CLIP_REID_ROOT, 'student_weight': cfg.MODEL.CLIP_WEIGHT,
                                'patch': cfg.MODEL.PATCH_SIZE, 'size': list(cfg.INPUT.SIZE_TRAIN)})

if start_epoch == 1 and main_proc:
    student.eval()
    res = evaluate({'teacher': teacher, 'student': student})
    log('epoch 0 (before distillation): ' + ' '.join('{}={:.4f}'.format(k, v) for k, v in res.items()))
    wandb.log({'eval/' + k: v for k, v in res.items()} | {'epoch': 0}, step=0)
barrier()


def save_clip(path):
    """Full CLIP state dict in the OpenAI layout: text side from CLIP_WEIGHT, visual = student in fp32 (build_model casts
    the conv/linear weights to fp16 itself and keeps the rest, e.g. positional_embedding, proj, LayerNorms, in fp32)."""
    sd = {k: v for k, v in student_clip.state_dict().items() if not k.startswith('visual.')}
    sd.update({'visual.' + k: v.detach().cpu() for k, v in student.state_dict().items()})
    torch.save(sd, path)


for epoch in range(start_epoch, args.epochs + 1):
    if sampler is not None:
        sampler.set_epoch(epoch)
    student_ddp.train()
    t0, sums, cnt = time.time(), {}, 0
    for it, (img, _, _, _) in enumerate(train_loader):
        img = img.to(device, non_blocking=True)
        for g in optimizer.param_groups:
            g['lr'] = lr_at(step)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            with torch.no_grad():
                t = feats(teacher, img)
            s = feats(student_ddp, img)
        loss, terms = distill_loss(s, t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        for k, v in dict(terms, loss=loss).items():
            sums[k] = sums.get(k, 0.0) + v.item()
        cnt += 1
        if (it + 1) % args.log_period == 0 or it + 1 == iters:
            avg = {k: v / cnt for k, v in sums.items()}
            log('Epoch[{}] It[{}/{}] '.format(epoch, it + 1, iters) +
                ' '.join('{}={:.4f}'.format(k, v) for k, v in avg.items()) + ' lr={:.2e}'.format(lr_at(step)))
            if main_proc:
                wandb.log({'train/' + k: v for k, v in avg.items()} | {'train/lr': lr_at(step), 'epoch': epoch}, step=step)
    dt = time.time() - t0
    log('Epoch {} done in {:.0f}s'.format(epoch, dt))
    if main_proc:
        wandb.log({'train/epoch_time_s': dt}, step=step)
        if epoch % args.eval_period == 0 or epoch == args.epochs:   # other ranks wait at the barrier
            student.eval()
            res = evaluate({'teacher': teacher, 'student': student})
            log('epoch {}: '.format(epoch) + ' '.join('{}={:.4f}'.format(k, v) for k, v in res.items()))
            wandb.log({'eval/' + k: v for k, v in res.items()} | {'epoch': epoch}, step=step)
            save_clip(os.path.join(args.out, 'clip_ViT-B-8_distilled.pt'))
        torch.save({'student': student.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch, 'step': step},
                   ckpt_path)
    torch.cuda.empty_cache()
    barrier()

log('done.')
if main_proc:
    wandb.finish()
if world > 1:
    dist.destroy_process_group()
