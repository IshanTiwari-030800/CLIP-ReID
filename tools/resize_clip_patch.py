"""Make a CLIP ViT-B/<P> checkpoint from OpenAI's CLIP ViT-B/16 by patch interpolation (same recipe as the TransReID
imagenet_vit12/8 weights in TransReID/rough.ipynb, resize_patch_ViT):
  * visual.conv1 (the patch embedding, [768, 3, 16, 16], no bias) is bicubic-resized to [768, 3, P, P] and each output
    channel is rescaled to keep its L2 norm, so the activations the pretrained transformer expects keep their magnitude;
  * everything else is copied unchanged. visual.positional_embedding stays on CLIP's 14x14 grid: CLIP-ReID's build_model
    resizes it to the ReID patch grid at load time, exactly as it does for ViT-B/16.
    python tools/resize_clip_patch.py --patch 12 --out /mnt/data/ishant/pretrained_weights/clip_ViT-B-12.pt
Use the result with MODEL.CLIP_WEIGHT <out> and MODEL.STRIDE_SIZE [P, P].
"""
import argparse
import os

import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--src', default=os.path.expanduser('~/.cache/clip/ViT-B-16.pt'))
ap.add_argument('--patch', type=int, required=True)
ap.add_argument('--out', required=True)
args = ap.parse_args()

try:
    sd = torch.jit.load(args.src, map_location='cpu').eval().state_dict()
except RuntimeError:
    sd = torch.load(args.src, map_location='cpu')
sd = dict(sd)
old = sd['visual.conv1.weight']
new = F.interpolate(old.float(), size=(args.patch, args.patch), mode='bicubic', align_corners=False)
scale = old.float().flatten(1).norm(dim=1) / new.flatten(1).norm(dim=1).clamp_min(1e-8)
new = new * scale.view(-1, 1, 1, 1)
sd['visual.conv1.weight'] = new.to(old.dtype)
print('visual.conv1.weight %s -> %s (per-channel L2 norm kept)' % (tuple(old.shape), tuple(new.shape)))
torch.save(sd, args.out)
print('saved', args.out)
