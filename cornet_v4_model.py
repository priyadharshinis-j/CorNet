#!/usr/bin/env python
r"""
CorNet - model, data pipeline and losses (used by all cornet_v4_*.py scripts).

Contains: ResNet-50 + SRM feature extraction, multi-level self-correlation profiles, correspondence graph
construction, compatibility-weighted graph attention, pair/direction heads with role-aware scoring, the fusion
decoder, all losses (mask, matching-ranking, pair, direction, consistency), the BESTI / COCO / CoMoFoD data
loaders and the on-the-fly copy-move generator (strong geometric / Poisson-blended / short-distance copies).
The final model is trained by cornet_v4_single.py, which sets cfg.match64 = 1 (matching loss on both grids).
Dataset folders: edit DATA below.
"""
import os, re, json, math, time, random, csv, glob, shutil, collections
from collections import defaultdict, Counter
from types import SimpleNamespace

import numpy as np
import cv2
cv2.setNumThreads(0)          # OpenCV's own threads inside data-loader workers can deadlock (seen on Windows)
cv2.ocl.setUseOpenCL(False)
import pandas as pd
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)



# =============================================================================
# Dataset indexing
# =============================================================================
NAME_RE = re.compile(r"^(\d{3})_([FOBM])(?:_([A-Z]{2})(\d))?\.(png|jpe?g)$", re.I)
CATS = ["Translation", "Rotation", "Scaling", "Distortion", "Combination"]


def category(i):
    return CATS[min((i - 1) // 40, 4)]


def stratum(n):
    return "1 comp (merged)" if n <= 1 else ("2 comp (single pair)" if n == 2 else ">=3 comp (multi-region)")


def index_dataset(root, max_ids=0):
    """id -> {key: path}; keys: F, O, B, M, F_JC1, O_JC1, ..."""
    files = defaultdict(dict)
    for dp, _, fns in os.walk(root):
        for fn in fns:
            m = NAME_RE.match(fn)
            if not m:
                continue
            iid, t, atk, lvl, _ = m.groups()
            key = t.upper() if atk is None else f"{t.upper()}_{atk.upper()}{lvl}"
            files[int(iid)][key] = os.path.join(dp, fn)
    ids = sorted(i for i, d in files.items() if all(k in d for k in ("F", "O", "B")))
    if max_ids:
        ids = ids[:max_ids]
    return {i: files[i] for i in ids}


def read_rgb(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"cannot read {p}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def read_bin(p):
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"cannot read {p}")
    return m > 127


# =============================================================================
# Source / target ground truth
# -----------------------------------------------------------------------------
# CoMoFoD's binary mask B marks source AND target together. The target is where
# F differs from the original O. In most IDs, O is pixel-identical to F outside
# B; in some rotation/scaling IDs O is slightly misaligned / re-sampled, so:
#   1. O is registered to F (ECC affine, estimated away from B) and a per-channel
#      gain/offset is fitted, only when the background differs;
#   2. each B-component gets a score = mean |F - O_aligned| inside it;
#   3. with >=2 components, the lowest-scoring one is always source; a component
#      is target if clearly above it (ratio and absolute margin); the rest source;
#   4. a single (merged) component is split pixel-wise, relative to background;
#   5. low-margin decisions are flagged "uncertain" for manual review, and can be
#      fixed with --gt_overrides '{"41": {"target": [2]}}' (1-based component ids).
# =============================================================================
def _label(b):
    return ndimage.label(b, structure=np.ones((3, 3)))


def align_original(f, o, b):
    far = ~ndimage.binary_dilation(b, iterations=15)
    d0 = np.abs(f.astype(np.int16) - o.astype(np.int16)).max(-1)
    bg0 = float(d0[far].mean())
    if bg0 < 0.5:
        return o, bg0, "identity"
    H, W = b.shape
    best, method = o, "none"
    fg = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
    og = cv2.cvtColor(o, cv2.COLOR_RGB2GRAY).astype(np.float32)
    try:
        warp = np.eye(2, 3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        _, warp = cv2.findTransformECC(fg, og, warp, cv2.MOTION_AFFINE, crit, far.astype(np.uint8) * 255, 5)
        oa = cv2.warpAffine(o, warp, (W, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REFLECT)
        best, method = oa, "affine"
    except cv2.error:
        pass
    # photometric correction: per-channel gain/offset fitted on the far background
    ob = best.astype(np.float32).copy()
    for c in range(3):
        A = np.stack([ob[..., c][far], np.ones(far.sum(), np.float32)], 1)
        g, off = np.linalg.lstsq(A, f[..., c][far].astype(np.float32), rcond=None)[0]
        ob[..., c] = ob[..., c] * g + off
    ob = np.clip(ob, 0, 255).astype(np.uint8)
    d1 = np.abs(f.astype(np.int16) - ob.astype(np.int16)).max(-1)
    if d1[far].mean() < bg0:
        return ob, float(d1[far].mean()), method + "+photo"
    return o, bg0, "failed"


def derive_source_target(f, o, b, thr, override=None):
    o_al, bg, method = align_original(f, o, b)
    d = np.abs(f.astype(np.int16) - o_al.astype(np.int16)).max(-1).clip(0, 255).astype(np.uint8)
    d = cv2.medianBlur(d, 3).astype(np.float32)            # suppress resampling noise
    lab, n = _label(b)
    src = np.zeros_like(b); tgt = np.zeros_like(b)
    scores = [float(d[lab == c].mean()) for c in range(1, n + 1)]
    info = dict(n_comp=int(n), align=method, bg=round(bg, 2), scores=[round(s, 1) for s in scores],
                uncertain=False, override=False, margin=None)
    if n == 1:
        cut = max(thr, 3 * bg)
        t = ndimage.binary_closing((d > cut) & b, structure=np.ones((3, 3)), iterations=2)
        t = ndimage.binary_fill_holes(t) & b
        tgt, src = t, b & ~t
        info["uncertain"] = bool(bg > 0.5 or t.sum() == 0 or t.sum() == b.sum())
        tgt_ids = [1] if t.any() else []
    else:
        smin = min(scores)
        floor = max(smin, bg, 1.0)
        tgt_ids = [c + 1 for c, s in enumerate(scores) if s >= 1.5 * floor and s >= smin + 10]
        src_scores = [s for c, s in enumerate(scores) if c + 1 not in tgt_ids]
        if tgt_ids:
            margin = min(scores[c - 1] for c in tgt_ids) / max(max(src_scores), 1.0)
            info["margin"] = round(margin, 2)
            info["uncertain"] = bool(margin < 2.0 and bg > 0.5)
        else:
            # no clear target: best guess = highest-scoring component, flagged
            tgt_ids = [int(np.argmax(scores)) + 1]
            info["uncertain"] = True
    if override and "target" in override:
        tgt_ids = [int(c) for c in override["target"]]
        info["override"], info["uncertain"] = True, False
    if n >= 2 or info["override"]:
        tgt = np.isin(lab, tgt_ids) & b
        src = b & ~tgt
    info["target_comps"] = tgt_ids
    info["src_px"], info["tgt_px"] = int(src.sum()), int(tgt.sum())
    return src, tgt, info


def build_gt(files, cfg, verbose=True):
    overrides = {}
    if cfg.gt_overrides:
        src_txt = cfg.gt_overrides
        overrides = json.load(open(src_txt)) if os.path.isfile(src_txt) else json.loads(src_txt)
        overrides = {int(k): v for k, v in overrides.items()}
    gt, infos = {}, {}
    for i, d in files.items():
        f, o, b = read_rgb(d["F"]), read_rgb(d["O"]), read_bin(d["B"])
        if f.shape[:2] != b.shape:
            b = cv2.resize(b.astype(np.uint8), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        src, tgt, info = derive_source_target(f, o, b, cfg.diff_thr, overrides.get(i))
        gt[i] = dict(src=src, tgt=tgt, b=b)
        info["category"] = category(i)
        infos[i] = info
    if verbose:
        unc = [i for i, v in infos.items() if v["uncertain"]]
        al = [i for i, v in infos.items() if v["align"] != "identity"]
        print(f"[GT] {len(gt)} ids | re-aligned originals: {len(al)} | uncertain: {unc} | "
              f"overrides applied: {sorted(overrides)}")
    return gt, infos



def build_items(files, ids, forged=True, orig_frac=0.0, seed=0):
    rng = random.Random(seed)
    items = []
    for i in ids:
        for key, p in sorted(files[i].items()):
            t = key.split("_")[0]
            atk = key.split("_")[1] if "_" in key else "NONE"
            if t == "F" and forged:
                items.append(dict(path=p, id=i, forged=True, attack=atk))
            elif t == "O" and orig_frac > 0 and rng.random() < orig_frac:
                items.append(dict(path=p, id=i, forged=False, attack=atk))
    return items


class CoMoFoDSet(Dataset):
    def __init__(self, items, gt, size, aug=False):
        self.items, self.gt, self.S, self.aug = items, gt, size, aug

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        it = self.items[k]
        img = cv2.resize(read_rgb(it["path"]), (self.S, self.S), interpolation=cv2.INTER_AREA)
        if it["forged"]:
            g = self.gt[it["id"]]
            m = [cv2.resize(g[c].astype(np.uint8), (self.S, self.S), interpolation=cv2.INTER_NEAREST)
                 for c in ("src", "tgt")]
            m = np.stack(m, 0).astype(np.float32)
        else:
            m = np.zeros((2, self.S, self.S), np.float32)
        if self.aug:
            if random.random() < 0.5:
                img = img[:, ::-1]; m = m[:, :, ::-1]
            if random.random() < 0.5:
                img = img[::-1]; m = m[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(np.ascontiguousarray(m)), k



def srm_kernels():
    k1 = np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0],
                   [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], np.float32) / 4.0
    k2 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                   [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12.0
    k3 = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0],
                   [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2.0
    return np.stack([k1, k2, k3])[:, None]  # 3,1,5,5


def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))



def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))



def mask_loss(logit, gt, pos_weight, dice_w):
    bce = F.binary_cross_entropy_with_logits(logit, gt, pos_weight=torch.tensor(pos_weight, device=logit.device))
    p = torch.sigmoid(logit)
    inter = (p * gt).sum((1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2)) + gt.sum((1, 2)) + 1)
    return bce + dice_w * dice.mean()


# =============================================================================
# Metrics
# =============================================================================
def f1_bin(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, ~gt).sum()
    fn = np.logical_and(~pred, gt).sum()
    if tp + fp + fn == 0:
        return 1.0
    return float(2 * tp / (2 * tp + fp + fn))


def auc_score(y, s):
    from scipy.stats import rankdata
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


NBINS = 1000
THR_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def image_score(pu):
    """Image-level score = mean of the 64 highest union-probability pixels (robust max)."""
    flat = pu.flatten(1)
    return flat.topk(min(64, flat.shape[1]), dim=1).values.mean(1)


@torch.no_grad()
def full_metrics(model, loader, items, cfg, device, thr=None):
    """HyperGIN-style metrics at network resolution (union mask = source | target).
    Pixel metrics: pooled over all pixels of FORGED images (global). Image metrics: forged vs authentic.
    If thr is None, the pixel threshold maximising PixF1 is selected from THR_GRID."""
    model.eval()
    hp = torch.zeros(NBINS, dtype=torch.float64, device=device)
    hn = torch.zeros(NBINS, dtype=torch.float64, device=device)
    # separate histograms for the source channel (vs source GT) and target channel (vs target GT)
    hsp, hsn, htp, htn = (torch.zeros(NBINS, dtype=torch.float64, device=device) for _ in range(4))
    losses, ys, scores = [], [], []
    use_amp = bool(cfg.amp) and device.type == "cuda"
    for x, m, ks in loader:
        x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        loss, _ = compute_loss(out, m, cfg)
        losses.append(loss.item())
        p = torch.sigmoid(out["logits"].float())
        pu = p.max(1).values                                   # union probability
        gu = (m.max(1).values > 0.5)
        forged = torch.tensor([items[k]["forged"] for k in ks.tolist()], device=device)
        if forged.any():
            pf, gf = pu[forged], gu[forged]
            hp += torch.histc(pf[gf].double(), bins=NBINS, min=0, max=1)
            hn += torch.histc(pf[~gf].double(), bins=NBINS, min=0, max=1)
            ps_, gs_ = p[forged, 0], m[forged, 0] > 0.5
            pt_, gt_ = p[forged, 1], m[forged, 1] > 0.5
            hsp += torch.histc(ps_[gs_].double(), bins=NBINS, min=0, max=1)
            hsn += torch.histc(ps_[~gs_].double(), bins=NBINS, min=0, max=1)
            htp += torch.histc(pt_[gt_].double(), bins=NBINS, min=0, max=1)
            htn += torch.histc(pt_[~gt_].double(), bins=NBINS, min=0, max=1)
        ys += forged.long().tolist()
        scores += image_score(pu).tolist()
    hp, hn = hp.cpu().numpy(), hn.cpu().numpy()
    P, N = hp.sum(), hn.sum()
    tp_c = hp[::-1].cumsum()[::-1]                            # pixels with prob >= bin
    fp_c = hn[::-1].cumsum()[::-1]

    def at(t):
        k = min(int(round(t * NBINS)), NBINS - 1)
        tp, fp = tp_c[k], fp_c[k]
        fn = P - tp
        return dict(PixF1=2 * tp / max(2 * tp + fp + fn, 1), IoU=tp / max(tp + fp + fn, 1),
                    PixPrec=tp / max(tp + fp, 1), PixRec=tp / max(P, 1))
    if thr is None:
        thr = max(THR_GRID, key=lambda t: at(t)["PixF1"])
    res = at(thr)

    def f1_hist(a, b, t):
        a, b = a.cpu().numpy(), b.cpu().numpy()
        k = min(int(round(t * NBINS)), NBINS - 1)
        tp, fp = a[k:].sum(), b[k:].sum()
        fn = a.sum() - tp
        return 2 * tp / max(2 * tp + fp + fn, 1)
    res["SrcF1"] = f1_hist(hsp, hsn, thr)
    res["TgtF1"] = f1_hist(htp, htn, thr)
    below = np.concatenate([[0.0], hn.cumsum()[:-1]])
    res["PixAUC"] = float((hp * (below + 0.5 * hn)).sum() / max(P * N, 1))
    ys, sc = np.array(ys), np.array(scores)
    pred = sc >= thr
    tp = int((pred & (ys == 1)).sum()); fp = int((pred & (ys == 0)).sum()); fn = int((~pred & (ys == 1)).sum())
    res.update(ValLoss=float(np.mean(losses)), AUC=auc_score(ys, sc) if len(set(ys.tolist())) > 1 else float("nan"),
               F1=2 * tp / max(2 * tp + fp + fn, 1), Acc=float((pred == (ys == 1)).mean()),
               Prec=tp / max(tp + fp, 1), Rec=tp / max(tp + fn, 1), Thr=float(thr))
    return {k: float(v) for k, v in res.items()}


TABLE_COLS = ["ValLoss", "AUC", "F1", "Acc", "Prec", "Rec", "PixF1", "SrcF1", "TgtF1", "IoU", "PixAUC", "Thr"]


def table_header():
    line = "=" * 135
    return (f"{line}\n{'Ep':>7} | " + " | ".join(f"{c:>7}" for c in TABLE_COLS)
            + f" | {'Time':>6} | {'LR':>8}\n{line}")


def table_row(ep, mt, secs, lr, flag=""):
    vals = " | ".join(f"{mt[c]:7.4f}" if c != "Thr" else f"{mt[c]:7.2f}" for c in TABLE_COLS)
    return f"{str(ep):>7} | {vals} | {secs:5.0f}s | {lr:8.2e}{flag}"


@torch.no_grad()
def evaluate(model, loader, items, gt, infos, cfg, device):
    """Pixel F1 at the ORIGINAL GT resolution (prediction upsampled)."""
    model.eval()
    recs = []
    for x, _, ks in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(cfg.amp) and device.type == "cuda"):
            out = model(x)
        prob = torch.sigmoid(out["logits"].float()).cpu().numpy()
        for p, k in zip(prob, ks.tolist()):
            it = items[k]
            rec = dict(id=it["id"], forged=int(it["forged"]), attack=it["attack"],
                       category=category(it["id"]), n_comp=infos[it["id"]]["n_comp"],
                       img_score=float(p.max()))
            if it["forged"]:
                g = gt[it["id"]]
                H0, W0 = g["src"].shape
                ps = cv2.resize(p[0], (W0, H0), interpolation=cv2.INTER_LINEAR) >= cfg.thr
                pt = cv2.resize(p[1], (W0, H0), interpolation=cv2.INTER_LINEAR) >= cfg.thr
                rec.update(f1_src=f1_bin(ps, g["src"]), f1_tgt=f1_bin(pt, g["tgt"]),
                           f1_union=f1_bin(ps | pt, g["src"] | g["tgt"]),
                           f1_swapped=0.5 * (f1_bin(ps, g["tgt"]) + f1_bin(pt, g["src"])))
                rec["f1_st"] = 0.5 * (rec["f1_src"] + rec["f1_tgt"])
                # pixel counts at network resolution (256x256), union mask - for global (pooled) F1
                S = p.shape[-1]
                gu = cv2.resize((g["src"] | g["tgt"]).astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
                pu = (p[0] >= cfg.thr) | (p[1] >= cfg.thr)
                rec.update(tp=int((pu & gu).sum()), fp=int((pu & ~gu).sum()), fn=int((~pu & gu).sum()),
                           f1_union_256=f1_bin(pu, gu))
            recs.append(rec)
    return recs


def summarise(recs, keys=("f1_src", "f1_tgt", "f1_st", "f1_union", "f1_swapped")):
    fr = [r for r in recs if r["forged"]]
    out = {k: float(np.mean([r[k] for r in fr])) if fr else float("nan") for k in keys}
    out["n"] = len(fr)
    if fr and "tp" in fr[0]:
        tp, fp, fn = (sum(r[k] for r in fr) for k in ("tp", "fp", "fn"))
        out["f1_union_256_perimage"] = float(np.mean([r["f1_union_256"] for r in fr]))
        out["f1_union_256_global"] = float(2 * tp / max(2 * tp + fp + fn, 1))
        out["precision_256_global"] = float(tp / max(tp + fp, 1))
        out["recall_256_global"] = float(tp / max(tp + fn, 1))
        out["iou_256_global"] = float(tp / max(tp + fp + fn, 1))
    return out


def group_table(recs, field, title):
    groups = defaultdict(list)
    for r in recs:
        if r["forged"]:
            groups[field(r)].append(r)
    print(f"\n{title}")
    print(f"  {'group':<26}{'n':>6}{'F1_src':>9}{'F1_tgt':>9}{'F1_st':>9}{'F1_union':>10}")
    table = {}
    for gname in sorted(groups):
        s = summarise(groups[gname])
        table[gname] = s
        print(f"  {str(gname):<26}{s['n']:>6}{s['f1_src']:>9.4f}{s['f1_tgt']:>9.4f}{s['f1_st']:>9.4f}{s['f1_union']:>10.4f}")
    return table



def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loader(ds, cfg, shuffle):
    return DataLoader(ds, batch_size=cfg.batch, shuffle=shuffle, num_workers=cfg.workers,
                      pin_memory=torch.cuda.is_available(), drop_last=False,
                      persistent_workers=cfg.workers > 0,
                      timeout=600 if cfg.workers > 0 else 0)   # a stuck worker raises an error after 10 min instead of hanging


COCO_ID_RE = re.compile(r"COCO_(?:train|val)2014_(\d+)")


def coco_id(name):
    m = COCO_ID_RE.search(os.path.basename(name))
    return int(m.group(1)) if m else -1


def read_besti_mask(p, H=None, W=None):
    """BESTI masks: 0 = background, 128 = SOURCE, 255 = TARGET."""
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(p)
    if H is not None and m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    return (m > 64) & (m < 192), m >= 192


def augment(img, rng):
    """Post-processing augmentation at 512x512, mirroring CoMoFoD-style attacks."""
    img = img.astype(np.float32)
    if rng.random() < 0.3:                                          # brightness / contrast
        img = img * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:                                          # blur
        k = int(rng.choice([3, 5]))
        img = cv2.blur(img, (k, k))
    if rng.random() < 0.3:                                          # gaussian noise
        img = np.clip(img.astype(np.float32) + rng.normal(0, rng.uniform(1, 8), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:                                          # JPEG
        q = int(rng.integers(30, 96))
        ok, enc = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1]
    return np.ascontiguousarray(img)


def besti_lists(B):
    def read(csvp, root):
        df = pd.read_csv(csvp)
        out = []
        for a, b in zip(df["image"], df["gt"]):
            pi, pm = os.path.join(root, a), os.path.join(root, b)
            if not os.path.isfile(pi):          # tolerate the doubled folder names (synthetic/synthetic)
                pi = os.path.join(root, a.split("/")[0], a)
                pm = os.path.join(root, b.split("/")[0], b)
            out.append(dict(path=pi, mask=pm, forged=True, id=coco_id(a), attack="NONE"))
        return out
    tr = read(B["train_csv"], B["train_root"])
    te = read(B["test_csv"], B["test_root"])
    miss = [x for x in tr[:200] + te[:200] if not (os.path.isfile(x["path"]) and os.path.isfile(x["mask"]))]
    assert not miss, f"BESTI files not found, e.g. {miss[0]}"
    return tr, te


def coco_authentic(coco_dir, exclude_ids):
    if not coco_dir or not os.path.isdir(coco_dir):
        print(f"[coco] authentic folder not found ({coco_dir}) - training WITHOUT authentic negatives")
        return []
    fs = []
    for dp, _, fn in os.walk(coco_dir):
        fs += [os.path.join(dp, f) for f in fn if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    out = [dict(path=p, mask=None, forged=False, id=coco_id(p), attack="NONE", reencode=True)
           for p in sorted(fs) if coco_id(p) not in exclude_ids]
    print(f"[coco] {len(fs)} COCO photos found, {len(out)} usable as authentic negatives")
    return out


@torch.no_grad()
def per_image_besti(model, loader, items, cfg, device, thr):
    model.eval()
    recs = []
    for x, _, ks in loader:
        x = x.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=bool(cfg.amp) and device.type == "cuda"):
            p = torch.sigmoid(model(x)["logits"].float()).cpu().numpy()
        for pr, k in zip(p, ks.tolist()):
            it = items[k]
            gs, gt_ = read_besti_mask(it["mask"])
            H, W = gs.shape
            ps = cv2.resize(pr[0], (W, H)) >= thr
            pt = cv2.resize(pr[1], (W, H)) >= thr
            recs.append(dict(f1_src=f1_bin(ps, gs), f1_tgt=f1_bin(pt, gt_), f1_union=f1_bin(ps | pt, gs | gt_),
                             f1_swapped=0.5 * (f1_bin(ps, gt_) + f1_bin(pt, gs)),
                             ok=int((ps & gs).sum() > 50 and (pt & gt_).sum() > 50),
                             ok_strict=int(f1_bin(ps, gs) > 0.5 and f1_bin(pt, gt_) > 0.5)))
    return recs


def grid_neighbours(g):
    """(N, 9) indices of the 3x3 neighbourhood of every grid cell (-1 outside)."""
    ys, xs = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    out = np.full((g * g, 9), -1, np.int64)
    n = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = ys + dy, xs + dx
            ok = (yy >= 0) & (yy < g) & (xx >= 0) & (xx < g)
            idx = np.where(ok, yy * g + xx, -1)
            out[:, n] = idx.reshape(-1)
            n += 1
    return torch.from_numpy(out)


class SparseCompatGAT(nn.Module):
    """GAT over fixed-size neighbour lists; messages weighted by compatibility w (Eq. gat)."""
    def __init__(self, C, heads):
        super().__init__()
        assert C % heads == 0
        self.H, self.dh = heads, C // heads
        self.W = nn.Linear(C, C, bias=False)
        self.a_i = nn.Parameter(torch.empty(heads, self.dh))
        self.a_k = nn.Parameter(torch.empty(heads, self.dh))
        nn.init.xavier_uniform_(self.a_i); nn.init.xavier_uniform_(self.a_k)

    def forward(self, h, nb, w, valid):
        # h (B,Nc,C); nb (B,Nc,M') neighbour ids incl. self at slot 0; w,valid (B,Nc,M')
        B, Nc, C = h.shape
        z = self.W(h).view(B, Nc, self.H, self.dh)
        bidx = torch.arange(B, device=h.device).view(B, 1, 1)
        zb = z[bidx, nb]                                               # (B,Nc,M',H,dh)
        e = (z * self.a_i).sum(-1).unsqueeze(2) + (zb * self.a_k).sum(-1)   # (B,Nc,M',H)
        e = F.leaky_relu(e, 0.2).float().masked_fill(~valid.unsqueeze(-1), float("-inf"))
        alpha = torch.softmax(e, dim=2) * w.unsqueeze(-1)              # not renormalised
        out = (alpha.to(zb.dtype).unsqueeze(-1) * zb).sum(2)           # (B,Nc,H,dh)
        return F.elu(out.reshape(B, Nc, C))


# ----------------------------------------------------------------------------
#  On-the-fly background copy-move generation (random polygons from COCO photos)
# ----------------------------------------------------------------------------
def random_polygon(rng, cx, cy, r, nv):
    ang = np.sort(rng.uniform(0, 2 * np.pi, nv))
    rad = r * rng.uniform(0.5, 1.0, nv)
    return np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)


GEN_MODES, GEN_P = ("big", "seamless", "mild_short"), (1 / 3, 1 / 3, 1 / 3)


def _ring_stats(lab, mask):
    ring = (cv2.dilate(mask, np.ones((25, 25), np.uint8)) > 0) & ~(mask > 0)
    px = lab[ring]
    return np.concatenate([px.mean(0), px.std(0)]) if len(px) else np.zeros(6, np.float32)


def _seamless(img, warped, tmask):
    ys, xs = np.nonzero(tmask)
    if xs.min() < 2 or ys.min() < 2 or xs.max() > img.shape[1] - 3 or ys.max() > img.shape[0] - 3:
        return None
    ctr = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
    try:
        out = cv2.seamlessClone(np.ascontiguousarray(warped[..., ::-1]), np.ascontiguousarray(img[..., ::-1]),
                                tmask.astype(np.uint8) * 255, ctr, cv2.NORMAL_CLONE)
        return out[..., ::-1].copy()
    except cv2.error:
        return None


def make_copy_move(img, rng, tries=20, mode="big"):
    """Returns forged image, source mask, target mask (bool, HxW) - or None if no valid placement."""
    H, W = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32) if mode == "seamless" else None
    for _ in range(tries):
        area = np.exp(rng.uniform(np.log(0.003 if mode != "big" else 0.005), np.log(0.10))) * H * W
        r = np.sqrt(area / np.pi) * 1.25
        cx, cy = rng.uniform(r, W - r), rng.uniform(r, H - r)
        poly = random_polygon(rng, cx, cy, r, int(rng.integers(5, 12)))
        smask = np.zeros((H, W), np.uint8)
        cv2.fillPoly(smask, [poly], 1)
        if smask.sum() < 0.003 * H * W:
            continue
        if mode == "big":
            ang, sc = rng.uniform(-180, 180), np.exp(rng.uniform(np.log(0.5), np.log(2.0)))
        elif rng.random() < 0.5:
            ang, sc = 0.0, 1.0                                               # pure translation
        else:
            ang, sc = rng.uniform(-15, 15), rng.uniform(0.85, 1.2)
        tx, ty = rng.uniform(0, W), rng.uniform(0, H)
        if mode == "mild_short":
            dd, th = rng.uniform(40, 150), rng.uniform(0, 2 * np.pi)
            tx, ty = cx + dd * np.cos(th), cy + dd * np.sin(th)
        elif mode == "seamless" and rng.random() < 0.5:                      # place where it blends in
            ref, best = _ring_stats(lab, smask), None
            for _k in range(20):
                qx, qy = rng.uniform(r, W - r), rng.uniform(r, H - r)
                tm = cv2.warpAffine(smask, np.float32([[1, 0, round(qx - cx)], [0, 1, round(qy - cy)]]), (W, H),
                                    flags=cv2.INTER_NEAREST)
                if tm.sum() < 0.9 * smask.sum() or (tm.astype(bool) & (cv2.dilate(smask, np.ones((9, 9), np.uint8)) > 0)).any():
                    continue
                dist = float(np.abs(_ring_stats(lab, tm) - ref).sum())
                if best is None or dist < best[0]:
                    best = (dist, qx, qy)
            if best is not None:
                tx, ty = best[1], best[2]
        A = cv2.getRotationMatrix2D((float(cx), float(cy)), float(ang), float(sc))
        A[0, 2] += round(tx - cx)
        A[1, 2] += round(ty - cy)
        tmask = cv2.warpAffine(smask, A, (W, H), flags=cv2.INTER_NEAREST) > 0
        if tmask.sum() < 0.6 * smask.sum() * sc * sc or tmask.sum() < 0.003 * H * W:
            continue                                                     # clipped by the border
        near = cv2.dilate(smask, np.ones((9, 9), np.uint8)) > 0
        if (tmask & near).any():
            continue                                                     # overlapping / touching
        interp = cv2.INTER_LINEAR if mode == "big" else int(rng.choice([cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
        warped = cv2.warpAffine(img, A, (W, H), flags=interp, borderMode=cv2.BORDER_REFLECT)
        out = img.copy()
        if mode == "seamless":
            sc_out = _seamless(img, warped, tmask)
            if sc_out is None:
                continue
            return sc_out, smask.astype(bool), tmask
        if rng.random() < 0.5:                                           # soft (feathered) or hard paste
            alpha = cv2.GaussianBlur(tmask.astype(np.float32), (5, 5), 0)[..., None]
            out = (alpha * warped + (1 - alpha) * out).astype(np.uint8)
        else:
            out[tmask] = warped[tmask]
        return out, smask.astype(bool), tmask
    return None


class BestiSet(Dataset):
    """BESTI items, authentic COCO items, and generated items (gen=True: copy-move made on the fly)."""
    def __init__(self, items, size, train=False, seed=0):
        self.items, self.S, self.train, self.seed = items, size, train, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        it = self.items[k]
        salt = random.randint(0, 10 ** 6) if self.train else 0              # val/test deterministic
        rng = np.random.default_rng((self.seed * 1_000_003 + k * 7919 + salt) % (2 ** 32))
        img = read_rgb(it["path"])
        if img.shape[:2] != (512, 512):
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        gen = it.get("gen", False)
        mode = str(rng.choice(GEN_MODES, p=GEN_P)) if gen else "big"
        lossless = gen and mode != "big" and rng.random() < 0.5
        if ((not it["forged"] and it.get("reencode", False)) or gen) and not lossless:
            q = int(rng.integers(75, 96))                                   # same JPEG regime as BESTI
            ok, enc = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()
        m = np.zeros((2, 512, 512), np.uint8)
        if gen:
            r = make_copy_move(img, rng, mode=mode)
            if r is not None:
                img, s, t = r
                m = np.stack([s, t]).astype(np.uint8)
            if not lossless:
                q = int(rng.integers(75, 96))                               # re-save after pasting
                ok, enc = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
                img = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()
        elif it["forged"]:
            s, t = read_besti_mask(it["mask"], 512, 512)
            m = np.stack([s, t]).astype(np.uint8)
        if self.train:
            img = augment(img, rng)
        if self.S != 512:
            img = cv2.resize(img, (self.S, self.S), interpolation=cv2.INTER_AREA)
            m = np.stack([cv2.resize(c, (self.S, self.S), interpolation=cv2.INTER_NEAREST) for c in m])
        m = m.astype(np.float32)
        if self.train:
            if rng.random() < 0.5:
                img, m = img[:, ::-1], m[:, :, ::-1]
            if rng.random() < 0.5:
                img, m = img[::-1], m[:, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return x, torch.from_numpy(np.ascontiguousarray(m)), k


# =============================================================================
# =============================  CorNet v3 model  =============================
# =============================================================================
def neighbour_lists(src, dst, K, pos, nb9, rho):
    """Fixed-size candidate neighbours of every correspondence node (as in v2).
    P-slice: nodes whose query lies in N(i)  -> shared query or parallel neighbour (l near j).
    R-slice: nodes whose query lies in N(j)  -> shared endpoint or reversed neighbour (l near i).
    Returns ids (B,Nc,18K), validity and kernel sign (+1 same direction, -1 reversed)."""
    B, Nc = src.shape
    ar = torch.arange(K, device=src.device)
    bidx = torch.arange(B, device=src.device).view(B, 1, 1)

    def ids(nbq):
        okq = nbq >= 0
        nid = (nbq.clamp(min=0).unsqueeze(-1) * K + ar).reshape(B, Nc, 9 * K)
        return nid, okq.unsqueeze(-1).expand(B, Nc, 9, K).reshape(B, Nc, 9 * K)
    idP, okP = ids(nb9[src])
    idR, okR = ids(nb9[dst])
    pi, pj = pos[src].unsqueeze(2), pos[dst].unsqueeze(2)
    kP, lP = src[bidx, idP], dst[bidx, idP]
    vP = okP & ((kP == src.unsqueeze(-1)) | ((pos[lP] - pj).norm(dim=-1) <= rho))
    kR, lR = src[bidx, idR], dst[bidx, idR]
    revR = (pos[lR] - pi).norm(dim=-1) <= rho
    vR = okR & ((kR == dst.unsqueeze(-1)) | revR)
    sgnP = torch.ones(vP.shape, device=src.device)
    sgnR = torch.where(revR, -torch.ones_like(sgnP), torch.ones_like(sgnP))
    nid = torch.cat([idP, idR], -1)
    valid = torch.cat([vP, vR], -1) & (nid != torch.arange(Nc, device=src.device).view(1, Nc, 1))
    return nid, valid, torch.cat([sgnP, sgnR], -1)


def topk_profile(Fa, Fb, invalid, T):
    """Fa (B,Na,C), Fb (B,Nb,C) L2-normalised; invalid (Na,Nb) bool. Returns sim (B,Na,Nb), top values (B,Na,T)."""
    sim = Fa @ Fb.transpose(1, 2)
    v = sim.masked_fill(invalid, -2.0).topk(T, dim=-1).values.clamp(min=-1.0)
    return sim, v


class CorNetV3(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        S = cfg.img_size
        assert S % 32 == 0
        g, g2 = S // 16, S // 8                                     # 32 (graph grid), 64 (fine grid)
        self.g, self.g2, self.N, self.K, C = g, g2, g * g, cfg.K, cfg.C
        self.T, self.M = cfg.T_prof, cfg.M_nb

        def grid_pos(n, cell):
            ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            return (torch.stack([xs, ys], -1).reshape(-1, 2).float() + 0.5) * cell   # pixel units
        p32, p64 = grid_pos(g, 16), grid_pos(g2, 8)
        dmin = cfg.delta_min_px
        self.register_buffer("pos", p32 / 16.0, persistent=False)                    # grid units (graph)
        self.register_buffer("inv32", torch.cdist(p32, p32) < dmin, persistent=False)
        self.register_buffer("inv64", torch.cdist(p64, p64) < dmin, persistent=False)
        self.register_buffer("inv6432", torch.cdist(p64, p32) < dmin, persistent=False)
        self.register_buffer("nb9", grid_neighbours(g), persistent=False)

        # ---- 1. backbone
        r = None
        if cfg.pretrained:
            try:
                r = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
            except Exception as ex:
                print(f"[warn] ImageNet weights unavailable ({ex}); random init. Turn Internet ON.")
        if r is None:
            r = torchvision.models.resnet50(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

        # ---- 2. matching features (content only) at the 64x64 grid
        self.m2 = nn.Sequential(nn.Conv2d(512, 192, 1, bias=False), nn.BatchNorm2d(192), nn.ReLU(inplace=True))
        self.m3 = nn.Sequential(nn.Conv2d(1024, 192, 1, bias=False), nn.BatchNorm2d(192), nn.ReLU(inplace=True))
        self.mfuse = nn.Sequential(cbr(384, C), nn.Conv2d(C, C, 1))
        # noise residual stream (SRM) at the 64x64 grid - used for direction / artefacts, not for matching
        self.register_buffer("srm", torch.from_numpy(srm_kernels()), persistent=False)
        self.noise = nn.Sequential(cbr(3, 32, 2), cbr(32, 64, 2), cbr(64, 64, 2))
        # correlation profiles -> features (4 profiles x 16 channels)
        self.pf = nn.ModuleList([nn.Sequential(nn.Linear(self.T, 64), nn.GELU(), nn.Linear(64, 16)) for _ in range(4)])
        # base (correlation-only) union head, deep supervision
        self.base = nn.Sequential(cbr(64 + 64, 64), cbr(64, 64), nn.Conv2d(64, 1, 1))

        # ---- 3. correspondence graph (32x32)
        self.node_in = nn.Sequential(nn.Linear(C + 64, C), nn.LayerNorm(C))
        self.node_mlp = mlp(2 * C + 3, C, C)
        self.sigma_raw = nn.Parameter(torch.tensor(float(cfg.sigma_init)))
        self.gats = nn.ModuleList([SparseCompatGAT(C, cfg.heads) for _ in range(cfg.gat_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(C) for _ in range(cfg.gat_layers)])
        self.pair_head = mlp(C, C // 2, 1)                           # pair (or directed conf if not pairdir)
        self.dir_head = mlp(C, C // 2, 1)                            # direction
        self.role_proj = nn.Linear(C, 32)
        self.n_graph = 3 + 64

        # ---- 5. fusion decoder: 64 -> 128 (+layer1) -> 256 -> 512
        self.s2 = nn.Conv2d(512, 64, 1)
        self.d0 = nn.Sequential(cbr(self.n_graph + 64 + 64 + 64, 128), cbr(128, 128))
        self.s1 = nn.Conv2d(256, 32, 1)
        self.d1 = nn.Sequential(cbr(128 + 32, 64), cbr(64, 64))
        self.d2 = cbr(64, 32)
        self.out = nn.Conv2d(32, 3, 1)                               # source, target, union

    def sigma(self):
        return self.sigma_raw.clamp(min=self.cfg.sigma_min)

    def backbone_params(self):
        return [p for m in (self.stem, self.layer1, self.layer2, self.layer3) for p in m.parameters()]

    # -------------------------------------------------------------------------
    def forward(self, x):
        cfg = self.cfg
        B, _, Hh, Ww = x.shape
        g, g2, N, K = self.g, self.g2, self.N, self.K
        f1 = self.layer1(self.stem((x - self.mean) / self.std))     # (B,256,128,128)
        f2 = self.layer2(f1)                                         # (B,512,64,64)
        f3 = self.layer3(f2)                                         # (B,1024,32,32)
        m = torch.cat([self.m2(f2), F.interpolate(self.m3(f3), size=f2.shape[-2:], mode="bilinear",
                                                  align_corners=False)], 1)
        F64 = self.mfuse(m)                                          # (B,C,64,64)
        F32 = F.avg_pool2d(F64, 2)                                   # (B,C,32,32)
        y = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1) * 255.0
        nz64 = self.noise(F.conv2d(y, self.srm, padding=2).clamp(-3, 3))   # (B,64,64,64)
        nz32 = F.avg_pool2d(nz64, 2)

        # ---- 2. dense multi-level self-correlation
        with torch.autocast(device_type=x.device.type, enabled=False):
            A64 = F.normalize(F64.float().flatten(2).transpose(1, 2), dim=-1)     # (B,4096,C)
            A32 = F.normalize(F32.float().flatten(2).transpose(1, 2), dim=-1)     # (B,1024,C)
            sim64, v64 = topk_profile(A64, A64, self.inv64, self.T)
            sim32, v32 = topk_profile(A32, A32, self.inv32, self.T)
            _, vc64 = topk_profile(A64, A32, self.inv6432, self.T)                # fine cell vs coarse cells
            _, vc32 = topk_profile(A32, A64, self.inv6432.t(), self.T)            # coarse cell vs fine cells

        def pmap(v, mlp_, n):
            return mlp_(v).transpose(1, 2).reshape(B, 16, n, n)
        up = lambda t: F.interpolate(t, size=(g2, g2), mode="bilinear", align_corners=False)
        prof = torch.cat([pmap(v64, self.pf[0], g2), up(pmap(v32, self.pf[1], g)),
                          pmap(vc64, self.pf[2], g2), up(pmap(vc32, self.pf[3], g))], 1)   # (B,64,64,64)
        base_logit = self.base(torch.cat([prof, nz64], 1).float())
        out = dict(sim32=sim32, inv32=self.inv32)
        if getattr(cfg, "match64", 0):                      # v4: matching loss also on the fine 64x64 grid
            out.update(sim64=sim64, inv64=self.inv64)

        # ---- 3-4. correspondence graph + pair / direction heads
        if cfg.use_graph:
            Nc = N * K
            idx = sim32.detach().masked_fill(self.inv32, -2.0).topk(K, dim=-1).indices    # (B,N,K)
            s = sim32.gather(2, idx)
            bidx = torch.arange(B, device=x.device).view(B, 1)
            src = torch.arange(N, device=x.device).view(1, N, 1).expand(B, N, K).reshape(B, Nc)
            dst = idx.reshape(B, Nc)
            d = self.pos[dst] - self.pos[src]                                         # (B,Nc,2) grid units
            E = self.node_in(torch.cat([F32.flatten(2).transpose(1, 2), nz32.flatten(2).transpose(1, 2)], -1))
            dfeat = d / g if getattr(cfg, "use_disp", 1) else torch.zeros_like(d)       # ablation V3: no d_ij
            h = self.node_mlp(torch.cat([E[bidx, src], E[bidx, dst], dfeat, s.reshape(B, Nc, 1).to(E.dtype)], -1))
            with torch.no_grad():
                nid, valid, sgn = neighbour_lists(src, dst, K, self.pos, self.nb9, cfg.neigh_r)
            b3 = torch.arange(B, device=x.device).view(B, 1, 1)
            if getattr(cfg, "use_compat", 1):
                wall = torch.exp(-(d.unsqueeze(2) - sgn.unsqueeze(-1) * d[b3, nid]).pow(2).sum(-1) / (2 * self.sigma() ** 2))
            else:                                                     # ablation V2: w = 1 for every structural neighbour
                wall = torch.ones(valid.shape, device=x.device)
            top = wall.detach().masked_fill(~valid, -1.0).topk(min(self.M, nid.shape[-1]), dim=-1).indices
            nb, w, nvalid = nid.gather(2, top), wall.gather(2, top), valid.gather(2, top)
            selfid = torch.arange(Nc, device=x.device).view(1, Nc, 1).expand(B, Nc, 1)
            nb_all = torch.cat([selfid, nb], -1)
            w_all = torch.cat([torch.ones_like(w[..., :1]), w * nvalid], -1)
            v_all = torch.cat([torch.ones_like(nvalid[..., :1]), nvalid], -1)
            for gat, ln in zip(self.gats, self.norms):
                h = ln(h + gat(h, nb_all, w_all, v_all))
            pair_logit = self.pair_head(h).squeeze(-1).float()
            pq = torch.sigmoid(pair_logit)
            z = torch.zeros(B, N, device=x.device)
            amax = lambda vals: z.scatter_reduce(1, dst, vals, reduce="amax", include_self=True)
            if cfg.use_pairdir:
                dir_logit = self.dir_head(h).squeeze(-1).float()
                dq = torch.sigmoid(dir_logit)
                sq, tq = pq * dq, pq * (1 - dq)              # query i is source / target
                src_sc = torch.maximum(sq.view(B, N, K).max(-1).values, amax(tq))
                tgt_sc = torch.maximum(tq.view(B, N, K).max(-1).values, amax(sq))
                out["dir_logit"] = dir_logit
            else:                                            # v2-style directed confidence
                src_sc, tgt_sc = pq.view(B, N, K).max(-1).values, amax(pq)
            pair_sc = torch.maximum(pq.view(B, N, K).max(-1).values, amax(pq))
            hr = self.role_proj(h).float()
            hq = hr.view(B, N, K, -1).max(2).values
            hm = torch.zeros(B, N, 32, device=x.device).scatter_reduce(
                1, dst.unsqueeze(-1).expand(B, Nc, 32), hr, reduce="amax", include_self=True)
            gmap = torch.cat([src_sc.unsqueeze(-1), tgt_sc.unsqueeze(-1), pair_sc.unsqueeze(-1), hq, hm], -1)
            gmap = up(gmap.transpose(1, 2).reshape(B, self.n_graph, g, g))
            out.update(pair_logit=pair_logit, pq=pq, src=src, dst=dst, idx=idx, nb=nb, nw=w, nvalid=nvalid,
                       maps=torch.stack([src_sc, tgt_sc], 1).view(B, 2, g, g))
        else:
            gmap = torch.zeros(B, self.n_graph, g2, g2, device=x.device)

        # ---- 5. fusion decoder
        u = self.d0(torch.cat([gmap.to(f2.dtype), prof.to(f2.dtype), nz64, self.s2(f2)], 1))
        u = F.interpolate(u, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        u = self.d1(torch.cat([u, self.s1(f1)], 1))
        u = self.d2(F.interpolate(u, scale_factor=2, mode="bilinear", align_corners=False))
        o = F.interpolate(self.out(u), size=(Hh, Ww), mode="bilinear", align_corners=False)
        lg = o[:, 2:3].repeat(1, 2, 1, 1) if getattr(cfg, "union_only", 0) else o[:, :2]   # ablation V7
        out.update(logits=lg, union_logit=o[:, 2],
                   base_logit=F.interpolate(base_logit, size=(Hh, Ww), mode="bilinear", align_corners=False)[:, 0])
        return out


CorNet = CorNetV3


# =============================================================================
# Losses
# =============================================================================
def cell_labels(gt, cell):
    ps = F.avg_pool2d(gt[:, 0:1], cell).flatten(1) >= 0.5
    pt = F.avg_pool2d(gt[:, 1:2], cell).flatten(1) >= 0.5
    return ps, pt


def match_loss(sim, ps, pt, invalid):
    """Matching loss on the 32x32 similarity matrix.
    (a) a forged cell must be similar to some cell of the OTHER forged region (its copy);
    (b) ranking: that best true match must beat the best background distractor by a margin
        (this is what keeps the true copy inside the top-K candidates);
    (c) weakly, background cells should not have strong matches."""
    other = ((ps.unsqueeze(2) & pt.unsqueeze(1)) | (pt.unsqueeze(2) & ps.unsqueeze(1))) & ~invalid
    u = ps | pt
    bgj = (~u).unsqueeze(1) & ~invalid                                    # background candidates
    neg_inf = torch.tensor(-2.0, device=sim.device)
    m_pos = torch.where(other, sim, neg_inf).max(-1).values
    m_bg = torch.where(bgj, sim, neg_inf).max(-1).values
    m_all = sim.masked_fill(invalid, -2.0).max(-1).values
    has = other.any(-1)
    zero = sim.sum() * 0
    if has.any():
        lp = F.binary_cross_entropy_with_logits((m_pos[has] - 0.5) * 10, torch.ones_like(m_pos[has]))
        lr = F.relu(m_bg[has] - m_pos[has] + 0.1).mean()
    else:
        lp, lr = zero, zero
    bg = ~u
    ln = F.binary_cross_entropy_with_logits((m_all[bg] - 0.5) * 10, torch.zeros_like(m_all[bg])) if bg.any() else zero
    return lp + lr + 0.1 * ln, has


def consistency_loss(conf, nb, w, valid):
    B = conf.shape[0]
    cb = conf[torch.arange(B, device=conf.device).view(B, 1, 1), nb]
    v = valid.float()
    return ((w.detach() * v * (conf.unsqueeze(-1) - cb).pow(2)).sum((1, 2)) / v.sum((1, 2)).clamp(min=1)).mean()


def compute_loss(out, gt, cfg):
    lg = out["logits"].float()
    gu = gt.max(1).values
    ls = mask_loss(lg[:, 0], gt[:, 0], cfg.pos_weight, cfg.dice_w)
    lt = mask_loss(lg[:, 1], gt[:, 1], cfg.pos_weight, cfg.dice_w)
    lu = mask_loss(out["union_logit"].float(), gu, cfg.pos_weight, cfg.dice_w)
    lb = mask_loss(out["base_logit"].float(), gu, cfg.pos_weight, cfg.dice_w)
    ps, pt = cell_labels(gt, 16)
    lm, has = match_loss(out["sim32"], ps, pt, out["inv32"])
    lm64 = None
    if getattr(cfg, "match64", 0) and "sim64" in out:     # v4: same loss on the 8-px grid; total match weight unchanged
        ps8, pt8 = cell_labels(gt, 8)
        lm64, _ = match_loss(out["sim64"], ps8, pt8, out["inv64"])
        lm = 0.5 * (lm + lm64)
    if getattr(cfg, "union_only", 0):        # ablation V7: one union mask, same total mask-loss weight
        loss = (cfg.w_src + 1.0 + cfg.w_union) * lu + cfg.w_base * lb + cfg.w_match * lm
    else:
        loss = cfg.w_src * ls + lt + cfg.w_union * lu + cfg.w_base * lb + cfg.w_match * lm
    parts = dict(src=ls.item(), tgt=lt.item(), union=lu.item(), base=lb.item(), match=lm.item())
    if lm64 is not None:
        parts["match64"] = lm64.item()
    if cfg.use_graph:
        src, dst = out["src"], out["dst"]
        pw = torch.tensor(cfg.pos_weight, device=gt.device)
        fwd = ps.gather(1, src) & pt.gather(1, dst)                          # i source, j target
        rev = pt.gather(1, src) & ps.gather(1, dst)                          # i target, j source
        if cfg.use_pairdir:
            yp = (fwd | rev).float()
            lp = F.binary_cross_entropy_with_logits(out["pair_logit"], yp, pos_weight=pw)
            sel = fwd | rev
            ld = (F.binary_cross_entropy_with_logits(out["dir_logit"][sel], fwd[sel].float())
                  if sel.any() else out["dir_logit"].sum() * 0)
            loss = loss + cfg.w_pair * lp + cfg.w_dir * ld
            parts.update(pair=lp.item(), dir=ld.item())
        else:
            yl = (fwd | rev) if getattr(cfg, "union_only", 0) else fwd       # V7 has no source/target labels
            lp = F.binary_cross_entropy_with_logits(out["pair_logit"], yl.float(), pos_weight=pw)
            loss = loss + cfg.w_pair * lp
            parts.update(conf=lp.item())
        lc = consistency_loss(out["pq"], out["nb"], out["nw"], out["nvalid"])
        loss = loss + cfg.w_cons * lc
        parts["cons"] = lc.item()
        # candidate recall: forged cells whose top-K contains a cell of the other forged region
        with torch.no_grad():
            other_k = (ps.unsqueeze(-1) & pt.gather(1, out["idx"].flatten(1)).view_as(out["idx"])) | \
                      (pt.unsqueeze(-1) & ps.gather(1, out["idx"].flatten(1)).view_as(out["idx"]))
            hit = other_k.any(-1)[has]
            parts["cand_recall"] = hit.float().mean().item() if has.any() else float("nan")
    return loss, parts



# =============================================================================
# Training
# =============================================================================
def build_optim(model, cfg):
    bb = set(id(p) for p in model.backbone_params())
    rest = [p for p in model.parameters() if id(p) not in bb]
    opt = torch.optim.AdamW([{"params": model.backbone_params(), "lr": cfg.lr_backbone},
                             {"params": rest, "lr": cfg.lr}], weight_decay=cfg.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.min_lr)
    return opt, sched


def select_score(mt, cfg=None):
    """Best checkpoint = highest mean of source F1 and target F1 on validation (both roles matter).
    Ablation V7 (union mask only) has no source/target output: union pixel F1 is used instead."""
    v = mt["PixF1"] if (cfg is not None and getattr(cfg, "union_only", 0)) else 0.5 * (mt["SrcF1"] + mt["TgtF1"])
    return v if np.isfinite(v) else -0.5


def run_train(cfg, B):
    device = get_device()
    tr_all, te_all = besti_lists(B)
    test_ids = {x["id"] for x in te_all}     # COCO photos used by the BESTI test set
    rng = random.Random(cfg.seed)
    ids = sorted({x["id"] for x in tr_all}); rng.shuffle(ids)
    per_id = collections.Counter(x["id"] for x in tr_all)
    val_ids, n = set(), 0
    for i in ids:
        if n >= cfg.val_size:
            break
        val_ids.add(i); n += per_id[i]
    tr = [x for x in tr_all if x["id"] not in val_ids]
    va = [x for x in tr_all if x["id"] in val_ids]
    all_auth = coco_authentic(cfg.coco_dir, exclude_ids=test_ids)   # never train on BESTI-test photos
    print(f"[leakage check] {len(test_ids)} COCO photos of the BESTI test set excluded from the COCO pool")
    auth = [a for a in all_auth if a["id"] not in val_ids]
    cand = [a for a in all_auth if a["id"] in val_ids] or auth
    va_auth = random.Random(cfg.seed + 1).sample(cand, min(cfg.val_auth, len(cand))) if cand else []
    va_gen = [dict(a, gen=True, forged=True) for a in
              random.Random(cfg.seed + 2).sample(cand, min(cfg.val_gen, len(cand)))] if cand else []
    va = va[:max(cfg.val_size - len(va_gen), 0)]
    va_items = va + va_gen + va_auth
    nb_ep = min(cfg.n_besti, len(tr)) if cfg.n_besti else len(tr)
    ng_ep, na_ep = (min(cfg.n_gen, len(auth)), min(cfg.n_auth, len(auth))) if auth else (0, 0)
    print(f"[data] train {len(tr)} BESTI ({len({x['id'] for x in tr})} photos) | val {len(va)} BESTI + {len(va_gen)} generated"
          f" + {len(va_auth)} authentic | per epoch: {nb_ep} BESTI + {ng_ep} generated + {na_ep} authentic"
          f" = {nb_ep + ng_ep + na_ep} images ({math.ceil((nb_ep + ng_ep + na_ep) / cfg.batch)} steps)")
    va_loader = make_loader(BestiSet(va_items, cfg.img_size, train=False), cfg, False)

    model = CorNet(cfg).to(device)
    print(f"[model] CorNet v3 | params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | graph "
          f"{'ON' if cfg.use_graph else 'OFF'} | pair/direction heads {'ON' if cfg.use_pairdir else 'OFF'} | "
          f"grid {model.g}x{model.g}, K={cfg.K} -> {model.N * cfg.K} correspondence nodes")
    opt, sched = build_optim(model, cfg)
    use_amp = bool(cfg.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, bad_epochs, hist, start_ep = -1.0, 0, [], 1
    ckpt, last = os.path.join(cfg.out_dir, "cornet_best.pt"), os.path.join(cfg.out_dir, "cornet_last.pt")
    resume_step = 0
    resumed = False
    if cfg.resume:
        rpath = last if cfg.resume == "auto" else cfg.resume
        if os.path.isfile(rpath):
            st = torch.load(rpath, map_location=device, weights_only=False)
            resumed = True
            model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
            best, bad_epochs, hist, start_ep = st["best"], st["bad_epochs"], st["history"], st["epoch"] + 1
            if st.get("mid_epoch"):                       # saved in the middle of an epoch
                start_ep, resume_step = st["mid_epoch"], st["step"]
                print(f"[resume] mid-epoch checkpoint: epoch {start_ep}, continuing after step {resume_step}")
            if not os.path.isfile(ckpt):
                cands = [cfg.best_ckpt] if cfg.best_ckpt else []
                cands += sorted(glob.glob(os.path.join(os.path.dirname(rpath), "*best*.pt")))
                cands = [c for c in cands if c and os.path.isfile(c)]
                if cands:
                    shutil.copy(cands[0], ckpt); print(f"[resume] best checkpoint copied from {cands[0]}")
                else:
                    print("[resume][WARN] no best checkpoint found - a new one is saved at the next improvement")
            if os.path.abspath(rpath) != os.path.abspath(last):
                shutil.copy(rpath, last)
            print(f"[resume] from {rpath}: continuing at epoch {start_ep} | best val score {best:.4f} | "
                  f"epochs without improvement {bad_epochs}")
        else:
            print(f"[resume] no checkpoint at {rpath} - starting from scratch")
    if not resumed and cfg.init_from:
        st0 = torch.load(cfg.init_from, map_location=device, weights_only=False)
        model.load_state_dict(st0["model"])
        print(f"[init] weights from {cfg.init_from} (epoch {st0.get('epoch')}); fresh optimizer and schedule")
    if start_ep > cfg.epochs:
        print(f"[train] already finished ({start_ep - 1}/{cfg.epochs} epochs)")
        return True
    print("Best checkpoint = highest val (SrcF1+TgtF1)/2 | pixel metrics global over forged val images | Thr chosen on val")
    print(table_header())
    for ep in range(start_ep, cfg.epochs + 1):
        erng = random.Random(cfg.seed * 1000 + ep)
        items = erng.sample(tr, nb_ep)                                    # BESTI (all of it when N_BESTI = 0)
        if auth:
            items += [dict(a, gen=True, forged=True) for a in erng.sample(auth, ng_ep)]   # generated copy-moves
            items += erng.sample(auth, na_ep)                                            # authentic negatives
        erng.shuffle(items)                                   # fixed order per epoch -> mid-epoch resume possible
        total_steps = math.ceil(len(items) / cfg.batch)
        step0 = resume_step if ep == start_ep else 0
        loader = make_loader(BestiSet(items[step0 * cfg.batch:], cfg.img_size, train=True, seed=cfg.seed + ep + step0),
                             cfg, False)
        model.train()
        t0, agg, cnt, nb = time.time(), defaultdict(float), defaultdict(int), 0
        for x, m, _ in loader:
            x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            loss, parts = compute_loss(out, m, cfg)
            if not torch.isfinite(loss):
                print("[train][WARN] non-finite loss, batch skipped"); opt.zero_grad(set_to_none=True); continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            agg["loss"] += loss.item(); nb += 1
            for k_, v_ in parts.items():
                if np.isfinite(v_):
                    agg[k_] += v_; cnt[k_] += 1
            step_now = step0 + nb
            if cfg.ckpt_every and step_now % cfg.ckpt_every == 0 and step_now < total_steps:
                torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                scaler=scaler.state_dict(), epoch=ep - 1, mid_epoch=ep, step=step_now, best=best,
                                bad_epochs=bad_epochs, history=hist, cfg=vars(cfg)), last + ".tmp")
                os.replace(last + ".tmp", last)
                el = time.time() - t0
                eta = el / max(nb, 1) * (total_steps - step_now) / 3600
                print(f"   {time.strftime('%d-%b %H:%M')} epoch {ep}: step {step_now}/{total_steps} | loss {agg['loss'] / max(nb, 1):.4f} | "
                      f"{el / max(nb, 1):.3f} s/step | about {eta:.1f} h left in this epoch | checkpoint saved", flush=True)
            if cfg.max_iters and nb >= cfg.max_iters:
                break
        train_secs = time.time() - t0
        sched.step()
        mt = full_metrics(model, va_loader, va_items, cfg, device)
        lr_now = opt.param_groups[1]["lr"]
        row = dict(epoch=ep, train_loss=agg["loss"] / max(nb, 1), lr=lr_now, time=time.time() - t0,
                   **{f"tr_{k_}": agg[k_] / max(cnt[k_], 1) for k_ in cnt}, **mt)
        hist.append(row)
        flag, score = "", select_score(mt, cfg)
        if score > best:
            best, bad_epochs = score, 0
            flag = f"  * saved best ((Src+Tgt)/2 = {score:.4f})"
            torch.save(dict(model=model.state_dict(), cfg=vars(cfg), epoch=ep, val=mt, thr=mt["Thr"]), ckpt)
        else:
            bad_epochs += 1
        print(table_row(f"{ep}/{cfg.epochs}", mt, row["time"], lr_now, flag), flush=True)
        print("         train: loss {:.4f} | ".format(row["train_loss"]) +
              " | ".join(f"{k_} {agg[k_] / max(cnt[k_], 1):.4f}" for k_ in cnt) +
              (f" | sigma {model.sigma().item():.3f}" if cfg.use_graph else "") +
              (f" | peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if torch.cuda.is_available() else "") +
              f" | {train_secs / max(nb, 1):.3f} s/step ({nb} steps)", flush=True)
        with open(os.path.join(cfg.out_dir, "history.json"), "w") as fh:
            json.dump(hist, fh, indent=1)
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, best=best, bad_epochs=bad_epochs, history=hist,
                        cfg=vars(cfg), thr=mt["Thr"]), last + ".tmp")
        os.replace(last + ".tmp", last)
        if bad_epochs >= cfg.patience:
            print(f"Early stopping at epoch {ep} (best val score {best:.4f})")
            break
    print(f"Best checkpoint: {ckpt} (val score {best:.4f})\nLast checkpoint: {last}")
    return True


# =============================================================================
# Testing: BESTI-test + CoMoFoD zero-shot
# =============================================================================
def run_test(cfg, B):
    device = get_device()
    bpath = os.path.join(cfg.out_dir, "cornet_best.pt")
    if not os.path.isfile(bpath):
        alts = [cfg.best_ckpt, os.path.join(cfg.out_dir, "cornet_last.pt"),
                cfg.resume if cfg.resume not in ("", "auto") else ""]
        alts = [a for a in alts if a and os.path.isfile(a)]
        assert alts, "no checkpoint found for testing"
        bpath = alts[0]
        print(f"[test][WARN] cornet_best.pt not found - testing {bpath}")
    st = torch.load(bpath, map_location=device, weights_only=False)
    model = CorNet(cfg).to(device)
    model.load_state_dict(st["model"])
    model.eval()
    thr_val = float(st.get("thr", 0.5))
    print(f"\n[test] loaded {bpath} (epoch {st['epoch']}) | val threshold {thr_val:.2f}")
    res = dict(checkpoint=bpath, epoch=st["epoch"])

    if not cfg.skip_besti_test:
        _, te = besti_lists(B)
        ld = make_loader(BestiSet(te, cfg.img_size), cfg, False)
        print("\n" + "=" * 70 + "\n1) BESTI TEST (1000 images, unseen COCO photos)\n" + "=" * 70)
        for thr in (thr_val, 0.5):
            mt = full_metrics(model, ld, te, cfg, device, thr=thr)
            r = per_image_besti(model, ld, te, cfg, device, thr)
            agg = {k: float(np.mean([x[k] for x in r])) for k in ("f1_src", "f1_tgt", "f1_union", "f1_swapped")}
            agg["distinguished"] = int(sum(x["ok"] for x in r))
            agg["distinguished_strict"] = int(sum(x["ok_strict"] for x in r))
            res[f"besti_thr{thr:.2f}"] = dict(table=mt, per_image=agg)
            print(f"thr {thr:.2f} | per-image F1: union {agg['f1_union']:.4f} | src {agg['f1_src']:.4f} | "
                  f"tgt {agg['f1_tgt']:.4f} | swapped {agg['f1_swapped']:.4f} | distinguished >50px "
                  f"{agg['distinguished']}/{len(te)}, F1>0.5 both {agg['distinguished_strict']}/{len(te)} | "
                  f"GLOBAL PixF1 {mt['PixF1']:.4f} SrcF1 {mt['SrcF1']:.4f} TgtF1 {mt['TgtF1']:.4f} IoU {mt['IoU']:.4f}")

    files = index_dataset(cfg.root)
    if not files:
        print(f"\n[CoMoFoD][ERROR] no CoMoFoD images under {cfg.root} - put CoMoFoD_small_v2 in the data folder.")
    else:
        gt, infos = build_gt(files, cfg)
        ids = sorted(files)
        items = build_items(files, ids, forged=True, orig_frac=1.0)
        clean = [it for it in items if it["attack"] == "NONE"]
        ld_all = make_loader(CoMoFoDSet(items, gt, cfg.img_size), cfg, False)
        ld_cl = make_loader(CoMoFoDSet(clean, gt, cfg.img_size), cfg, False)
        print("\n" + "=" * 70 + f"\n2) CoMoFoD ZERO-SHOT ({len(ids)} base images, never seen in training)\n" + "=" * 70)
        print(table_header())
        for thr in (thr_val, 0.5):
            for name, l, its in (("clean", ld_cl, clean), ("all", ld_all, items)):
                mt = full_metrics(model, l, its, cfg, device, thr=thr)
                res[f"comofod_{name}_thr{thr:.2f}_table"] = mt
                print(table_row(f"{name}@{thr:.2f}", mt, 0, 0))
        for thr in (thr_val, 0.5):
            cfg.thr = thr
            recs = evaluate(model, ld_all, items, gt, infos, cfg, device)
            cl = [r for r in recs if r["attack"] == "NONE"]
            s = summarise(cl)
            det = sum(r["f1_union"] > 0.5 for r in cl if r["forged"])
            print(f"\n--- threshold {thr:.2f} ---")
            print(f"COMPARABLE WITH PUBLISHED TABLES (per-image F1, averaged over {s['n']} clean CoMoFoD images):")
            print(f"   F1 (union) {s['f1_union']:.4f} | F1_src {s['f1_src']:.4f} | F1_tgt {s['f1_tgt']:.4f} | "
                  f"swapped {s['f1_swapped']:.4f} | images with F1>0.5: {det}/{s['n']}")
            res[f"comofod_perimage_thr{thr:.2f}"] = dict(clean=s, all=summarise(recs), detected=int(det))
            res[f"comofod_by_category_thr{thr:.2f}"] = group_table(cl, lambda r: r["category"], "By category (clean)")
            res[f"comofod_by_attack_thr{thr:.2f}"] = group_table(recs, lambda r: re.sub(r"\d", "", r["attack"]),
                                                                 "By attack family")
            with open(os.path.join(cfg.out_dir, f"comofod_per_image_thr{thr:.2f}.csv"), "w", newline="") as fh:
                keys = sorted({k for r in recs for k in r})
                wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(recs)
    with open(os.path.join(cfg.out_dir, "test_results.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\nSaved results to {cfg.out_dir}")


# =============================================================================
# RUN SETTINGS - edit only this part
# =============================================================================
DATA = r"C:\cornet\data"                     # folder that holds BESTI, COCO and CoMoFoD
BESTI = dict(
    train_root=os.path.join(DATA, "BESTI", "train"),
    train_csv=os.path.join(DATA, "BESTI", "train", "COCO_CMF_systhetic_train_dataset.csv"),
    test_root=os.path.join(DATA, "BESTI", "test"),
    test_csv=os.path.join(DATA, "BESTI", "test", "test.csv"),
)
COCO_DIR = os.path.join(DATA, "train2014")              # COCO 2014 training images (*.jpg)
COMOFOD_ROOT = os.path.join(DATA, "CoMoFoD_small_v2")   # CoMoFoD small (*_F.png, *_O.png, *_B.png ...)


def _auto_locate():
    """If a folder is not exactly where expected (e.g. an extra level created by unzipping),
    search inside DATA and use the folder that is actually there."""
    global COCO_DIR, COMOFOD_ROOT
    if not os.path.isfile(BESTI["train_csv"]):
        for dp, _, fn in os.walk(DATA):
            if "COCO_CMF_systhetic_train_dataset.csv" in fn:
                besti_root = os.path.dirname(dp)                      # ...\BESTI
                BESTI.update(train_root=dp, train_csv=os.path.join(dp, "COCO_CMF_systhetic_train_dataset.csv"),
                             test_root=os.path.join(besti_root, "test"),
                             test_csv=os.path.join(besti_root, "test", "test.csv"))
                print(f"[paths] BESTI found at {besti_root}")
                break
    if not os.path.isdir(COMOFOD_ROOT):
        for dp, _, fn in os.walk(DATA):
            if any(re.match(r"^\d{3}_F\.png$", f) for f in fn):
                COMOFOD_ROOT = dp
                print(f"[paths] CoMoFoD found at {dp}")
                break
    if not os.path.isdir(COCO_DIR):
        for dp, dn, _ in os.walk(DATA):
            if "train2014" in dn and "BESTI" not in dp:
                COCO_DIR = os.path.join(dp, "train2014")
                print(f"[paths] COCO found at {COCO_DIR}")
                break


_auto_locate()
OUT_DIR = r"C:\cornet\runs\cornet_v4"
INIT_FROM = r"C:\cornet\runs\cornet_v3_e50\cornet_best.pt"   # the 50-epoch model (epoch 32 best)

RESUME = "auto"        # "auto" = continue from OUT_DIR\cornet_last.pt if it exists (after a restart or crash)
BEST_CKPT = ""
DO_TRAIN = True
DO_TEST = True         # testing runs automatically after the last epoch
SKIP_BESTI_TEST = False

EPOCHS = 10            # fine-tuning epochs
N_BESTI = 40000        # BESTI images per epoch (random sample of ~118,900)
N_GEN = 60000          # copy-moves generated on the fly from COCO photos, per epoch (3 kinds, see top)
N_AUTH = 20000         # authentic COCO images, per epoch
CKPT_EVERY = 2000      # also save cornet_last.pt every 2000 steps, so a restart continues mid-epoch
BATCH = 4              # if "CUDA out of memory": 2
WORKERS = 6            # data-loading processes; lower to 4 if RAM use goes above ~28 GB
USE_GRAPH = True       # ablation: False = correlation base only
USE_PAIRDIR = True     # ablation: False = single directed confidence (v2-style)

cfg = SimpleNamespace(
    root=COMOFOD_ROOT, out_dir=OUT_DIR, img_size=512, C=256, K=16, M_nb=16, T_prof=32,
    delta_min_px=32.0, neigh_r=1.5, sigma_init=1.0, sigma_min=0.1, heads=4, gat_layers=2,
    use_graph=USE_GRAPH, use_pairdir=USE_PAIRDIR,
    w_src=1.5, w_union=0.5, w_base=0.3, w_match=0.5, w_pair=0.5, w_dir=0.5, w_cons=0.1,
    pos_weight=5.0, dice_w=0.5,
    lr=3e-5, lr_backbone=1e-5, wd=1e-4, min_lr=1e-7, epochs=EPOCHS, patience=EPOCHS, init_from=INIT_FROM,
    batch=BATCH, workers=WORKERS, amp=1, pretrained=1, seed=42, max_iters=0,
    n_besti=N_BESTI, n_gen=N_GEN, n_auth=N_AUTH, val_size=1000, val_gen=500, val_auth=250,
    coco_dir=COCO_DIR, resume=RESUME, best_ckpt=BEST_CKPT, skip_besti_test=SKIP_BESTI_TEST,
    ckpt_every=CKPT_EVERY,
    thr=0.5, diff_thr=10, gt_overrides="",
    use_compat=1, use_disp=1, union_only=0,      # ablation switches (1, 1, 0 = full CorNet)
    match64=0,                                   # v4: matching loss also at the 8-px level (0 = as before)
)


def check_setup():
    print("PyTorch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: install the NVIDIA driver and PyTorch built for CUDA 12.8 (see guide).")
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability:", torch.cuda.get_device_capability(0),
          f"| memory {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    for name, p in [("BESTI train csv", BESTI["train_csv"]), ("BESTI test csv", BESTI["test_csv"]),
                    ("COCO folder", COCO_DIR), ("CoMoFoD folder", COMOFOD_ROOT)]:
        print(f"  {'OK     ' if os.path.exists(p) else 'MISSING'} {name}: {p}")


if __name__ == "__main__":   # required on Windows: data-loader workers re-import this file
    torch.backends.cudnn.benchmark = True
    if os.name == "nt":      # ask Windows not to sleep while training runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        print("[power] Windows asked to stay awake while this script runs")
    check_setup()
    os.makedirs(cfg.out_dir, exist_ok=True)
    seed_all(cfg.seed)
    print("Config:", json.dumps(vars(cfg)))
    finished = run_train(cfg, BESTI) if DO_TRAIN else True
    if DO_TEST and finished:
        run_test(cfg, BESTI)
    elif DO_TEST:
        print("\n[test] skipped (training not finished). Run the same command again to continue.")
