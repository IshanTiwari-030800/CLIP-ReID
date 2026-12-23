"""Image-text alignment vs ReID analysis of CLIP-ReID checkpoints (patch sizes 16 / 12 / 8).

For each checkpoint entry of a spec (JSON list), on the dataset of its config:
  * text prototypes T (one per training identity: the learned stage-1 prompt through the frozen CLIP text encoder)
  * projected image features I of all training images (test transforms, no augmentation), exactly the features
    stage 1 fits the prompts to (get_image=True)
  * alignment of I to T:
      i2t_top1_dot / i2t_ce   argmax / cross-entropy of I @ T^T (the raw-dot logits of the stage-2 i2t loss)
      i2t_top1_cos            argmax of cosine similarity
      true_rank               mean rank of the correct prototype among all (1 = best), cosine
      cos_true / cos_hardneg  mean cosine to the correct prototype / to the most similar wrong prototype
      t2i_mAP                 each prototype ranks all training images; mAP of its identity's images
      supcon_stage1           the stage-1 loss (i2t + t2i SupCon, temperature 1) averaged over random batches of 64
      norm_img / norm_txt     mean L2 norm of I / T (the stage-1/2 losses use unnormalised dot products)
  * id_acc / id_acc_proj      train accuracy of the ID classifiers (only for "id_acc": true, i.e. trained ones)
  * ReID on query/gallery: mAP / R1 / R5 / R10 with the test feature (cat[cls, proj], as test_clipreid.py), and
    mAP_proj / R1_proj with the 512-d projected (CLIP joint-space) feature alone
  * optional cross terms: "text_ref": [entry, ...] -> i2t metrics of this entry's I against that entry's T;
    "feat_ref": entry -> mean per-image cosine between this entry's I and that entry's I (same images, same order)

Entry: {"name", "config", "opts": [...], "ckpt", "load": "full" | "prompts" ("prompts": only prompt_learner from
ckpt, image encoder stays the CLIP init of the config), "id_acc": bool, "text_ref": [...], "feat_ref": str}
    python tools/analyze_alignment.py spec.json out.jsonl
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root

import torch
import torch.nn.functional as F
from torch.cuda import amp
from torch.utils.data import DataLoader

from config import cfg as base_cfg
from datasets.make_dataloader_clipreid import make_dataloader, train_collate_fn
from loss.supcontrast import SupConLoss
from model.make_model_clipreid import make_model
from utils.metrics import R1_mAP_eval

spec = json.load(open(sys.argv[1]))
out_path = sys.argv[2]
cache = {}   # name -> dict(T=..., I=..., y=...)


def build(e):
    cfg = base_cfg.clone()
    cfg.merge_from_file(e['config'])
    cfg.merge_from_list(e.get('opts', []))
    cfg.DATALOADER.NUM_WORKERS = 8
    train_loader_stage2, train_loader_stage1, val_loader, num_query, num_classes, cam_num, view_num = make_dataloader(cfg)
    model = make_model(cfg, num_class=num_classes, camera_num=cam_num, view_num=view_num)
    sd = torch.load(e['ckpt'], map_location='cpu')
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    if e.get('load', 'full') == 'prompts':
        sd = {k: v for k, v in sd.items() if k.startswith('prompt_learner.')}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if e.get('load', 'full') == 'full':
        assert not missing and not unexpected, (missing, unexpected)
    print('[%s] loaded %d tensors from %s (%s)' % (e['name'], len(sd), e['ckpt'], e.get('load', 'full')), flush=True)
    model.cuda().eval()
    train_loader = DataLoader(train_loader_stage1.dataset, batch_size=128, shuffle=False, num_workers=8,
                              collate_fn=train_collate_fn)
    return cfg, model, train_loader, val_loader, num_query, num_classes


@torch.no_grad()
def text_protos(model, num_classes):
    T = []
    for i in range(0, num_classes, 128):
        with amp.autocast(enabled=True):
            T.append(model(label=torch.arange(i, min(i + 128, num_classes), device='cuda'), get_text=True).float())
    return torch.cat(T)


@torch.no_grad()
def train_feats(model, loader, with_cls):
    I, Y, S, Sp = [], [], [], []
    for img, pid, camid, viewid in loader:
        img = img.cuda()
        with amp.autocast(enabled=True):
            last, feat, proj = model.image_encoder(img)
        proj = proj[:, 0].float()
        I.append(proj); Y.append(pid.cuda())
        if with_cls:
            S.append(model.classifier(model.bottleneck(feat[:, 0].float())).argmax(1))
            Sp.append(model.classifier_proj(model.bottleneck_proj(proj)).argmax(1))
    return torch.cat(I), torch.cat(Y), (torch.cat(S) if with_cls else None), (torch.cat(Sp) if with_cls else None)


@torch.no_grad()
def align(I, T, y):
    r = {}
    dot = I @ T.t()
    r['i2t_top1_dot'] = (dot.argmax(1) == y).float().mean().item()
    r['i2t_ce'] = F.cross_entropy(dot, y).item()
    In, Tn = F.normalize(I, dim=1), F.normalize(T, dim=1)
    cos = In @ Tn.t()
    r['i2t_top1_cos'] = (cos.argmax(1) == y).float().mean().item()
    ct = cos.gather(1, y[:, None])[:, 0]
    r['true_rank'] = ((cos > ct[:, None]).sum(1).float() + 1).mean().item()
    r['cos_true'] = ct.mean().item()
    r['cos_hardneg'] = cos.scatter(1, y[:, None], -2.0).max(1)[0].mean().item()
    # t2i: each prototype ranks all training images
    aps = []
    for c in range(T.shape[0]):
        rel = (y == c)
        if rel.sum() == 0:
            continue
        order = cos[:, c].argsort(descending=True)
        hits = rel[order].float()
        prec = hits.cumsum(0) / torch.arange(1, len(hits) + 1, device=hits.device)
        aps.append((prec * hits).sum() / hits.sum())
    r['t2i_mAP'] = torch.stack(aps).mean().item()
    # stage-1 loss on random batches of 64 (as processor_clipreid_stage1: SupCon(I, T_y) + SupCon(T_y, I))
    xent = SupConLoss('cuda')
    g = torch.Generator(device='cpu').manual_seed(0)
    perm = torch.randperm(len(y), generator=g).cuda()
    ls = []
    for i in range(0, len(y) - 63, 64):
        b = perm[i:i + 64]
        tf = T[y[b]]
        ls.append((xent(I[b], tf, y[b], y[b]) + xent(tf, I[b], y[b], y[b])).item())
    r['supcon_stage1'] = sum(ls) / len(ls)
    r['norm_img'] = I.norm(dim=1).mean().item()
    r['norm_txt'] = T.norm(dim=1).mean().item()
    return r


@torch.no_grad()
def reid(model, val_loader, num_query):
    ev, evp = R1_mAP_eval(num_query, max_rank=50, feat_norm='yes'), R1_mAP_eval(num_query, max_rank=50, feat_norm='yes')
    ev.reset(); evp.reset()
    for img, pid, camid, camids, viewid, _ in val_loader:
        with amp.autocast(enabled=True):
            f = model(img.cuda()).float()
        ev.update((f, pid, camid))
        evp.update((f[:, -512:], pid, camid))
    cmc, mAP = ev.compute()[:2]
    cmcp, mAPp = evp.compute()[:2]
    return {'mAP': mAP, 'R1': cmc[0], 'R5': cmc[4], 'R10': cmc[9], 'mAP_proj': mAPp, 'R1_proj': cmcp[0]}


for e in spec:
    cfg, model, train_loader, val_loader, num_query, num_classes = build(e)
    T = text_protos(model, num_classes)
    I, y, s, sp = train_feats(model, train_loader, e.get('id_acc', False))
    cache[e['name']] = {'T': T, 'I': I, 'y': y}
    row = {'name': e['name'], 'ckpt': e['ckpt'], 'load': e.get('load', 'full'), 'patch': cfg.MODEL.PATCH_SIZE,
           'stride': cfg.MODEL.STRIDE_SIZE[0], 'tokens': model.h_resolution * model.w_resolution}
    row.update(align(I, T, y))
    if s is not None:
        row['id_acc'] = (s == y).float().mean().item()
        row['id_acc_proj'] = (sp == y).float().mean().item()
    row.update(reid(model, val_loader, num_query))
    for ref in e.get('text_ref', []):
        assert torch.equal(cache[ref]['y'], y)
        row.update({'vs_%s_text.%s' % (ref, k): v for k, v in align(I, cache[ref]['T'], y).items()})
    if e.get('feat_ref'):
        Ir = cache[e['feat_ref']]['I']
        row['vs_%s_img_cos' % e['feat_ref']] = F.cosine_similarity(I, Ir, dim=1).mean().item()
    print(json.dumps(row, default=float), flush=True)
    with open(out_path, 'a') as f:
        f.write(json.dumps(row, default=float) + '\n')
    del model
    torch.cuda.empty_cache()
