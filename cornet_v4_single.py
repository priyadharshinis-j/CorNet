#!/usr/bin/env python
r"""
CorNet v4 - single-run training (corrected protocol), 50 epochs, checkpoint chosen on GRIP (real images).

What changes compared with the two-stage v3 training (the architecture is unchanged):
  1. ONE training run of 50 epochs, from ImageNet weights, with ONE cosine learning-rate schedule
     (1e-4, backbone 3e-5 -> 1e-7). The full data mixture is used from epoch 1 (no separate fine-tuning stage).
  2. Every epoch: ~39,666 BESTI images (systematic split: all 118,999 shuffled and cut into 3 parts, one part
     per epoch, reshuffled every 3 epochs -> every image used once every 3 epochs, ~17 times in total)
     + 60,000 newly generated copy-moves (1/3 strong rotation/scale, 1/3 Poisson blending, 1/3 short distance;
     30 % of them small, 0.3-2 % of the image) + 20,000 authentic COCO photos.
  3. Validation every epoch on the synthetic validation set AND on GRIP (80 forged + 80 original real photos).
  4. Checkpoint selection rule (detect, then localise; two separate thresholds):
       image threshold t_img = set on GRIP's 80 originals so that at most 10 % of them are flagged
         (image score = mean of the 64 highest pixel probabilities);
       GRIP F1 = per-image F1 on the 80 forged GRIP photos at the best pixel threshold t_pix, where a forged photo
         whose image score is below t_img counts as missed (F1 = 0);
       the epoch is eligible only if, at t_pix, synthetic-validation (SrcF1 + TgtF1)/2 >= 0.90;
       cornet_best.pt = the eligible epoch with the highest GRIP F1 (t_pix and t_img stored with it).
     cornet_best_synth.pt (best synthetic (Src+Tgt)/2, the old rule) is also kept, for reference only.
  5. The matching-ranking loss is applied on both correlation grids (16-px and 8-px cells), averaged, so its
     total weight is unchanged (before: 16-px grid only).
  CASIA-CMFD, CoMoFoD, COVERAGE and MICC-F220 are never used for any choice.

Run (about 4-4.5 days; resumes automatically after a crash or restart):
    conda activate cornet
    cd C:\cornet
    run_v4_autorestart.bat          (or: python -u cornet_v4_single.py)
Needs cornet_v4_model.py in the same folder and GRIP in C:\cornet\data\Grip.
After training it tests BESTI-test and CoMoFoD automatically; CASIA-CMFD / COVERAGE / MICC-F220 come afterwards
with the evaluation scripts, once.
"""
import os, re, sys, json, math, time, glob, shutil, random
from collections import defaultdict
import collections
import numpy as np
import cv2
import torch

import cornet_v4_model as cv

# ----------------------------------------------------------------------------- settings
OUT_DIR = r"C:\cornet\runs\cornet_v4"
GRIP_ROOT = r"C:\cornet\data\Grip"
EPOCHS = 50
N_PARTS = 3              # BESTI split into 3 parts -> one part per epoch
N_GEN = 60000
N_AUTH = 20000
SMALL_P = 0.30           # share of generated copies drawn small (0.3-2 % of the image)
FA_MAX = 0.10            # GRIP false-alarm limit for checkpoint/threshold choice
SYNTH_MIN = 0.90         # minimum synthetic (SrcF1+TgtF1)/2 for an eligible epoch
THR_GRID = [round(x, 2) for x in np.arange(0.30, 0.951, 0.05)]
# Friday decisions (V5 / V7): keep True / 0 unless the ablation says otherwise
USE_PAIRDIR = True
UNION_ONLY = 0

cfg = cv.cfg
cfg.out_dir = OUT_DIR
cfg.epochs = EPOCHS
cfg.patience = EPOCHS            # no early stopping: all 50 epochs run
cfg.lr, cfg.lr_backbone, cfg.min_lr = 1e-4, 3e-5, 1e-7
cfg.init_from = ""               # ImageNet initialisation
cfg.n_gen, cfg.n_auth = N_GEN, N_AUTH
cfg.n_besti = 0                  # not used: the systematic split below decides the BESTI part
cfg.use_pairdir, cfg.union_only = USE_PAIRDIR, UNION_ONLY
cfg.use_compat, cfg.use_disp = 1, 1      # architecture unchanged (option A)
cfg.match64 = 1                          # matching-ranking loss on both the 16-px and the 8-px grid
cfg.resume, cfg.best_ckpt = "auto", ""
cfg.ckpt_every = 2000
cfg.seed = 42


def make_copy_move_v4(img, rng, tries=20, mode="big"):
    """Returns forged image, source mask, target mask (bool, HxW) - or None if no valid placement."""
    H, W = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32) if mode == "seamless" else None
    for _ in range(tries):
        if rng.random() < SMALL_P:                                           # v4: extra small copies (0.3-2 %)
            area = np.exp(rng.uniform(np.log(0.003), np.log(0.02))) * H * W
        else:
            area = np.exp(rng.uniform(np.log(0.003 if mode != "big" else 0.005), np.log(0.10))) * H * W
        r = np.sqrt(area / np.pi) * 1.25
        cx, cy = rng.uniform(r, W - r), rng.uniform(r, H - r)
        poly = cv.random_polygon(rng, cx, cy, r, int(rng.integers(5, 12)))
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
            ref, best = cv._ring_stats(lab, smask), None
            for _k in range(20):
                qx, qy = rng.uniform(r, W - r), rng.uniform(r, H - r)
                tm = cv2.warpAffine(smask, np.float32([[1, 0, round(qx - cx)], [0, 1, round(qy - cy)]]), (W, H),
                                    flags=cv2.INTER_NEAREST)
                if tm.sum() < 0.9 * smask.sum() or (tm.astype(bool) & (cv2.dilate(smask, np.ones((9, 9), np.uint8)) > 0)).any():
                    continue
                dist = float(np.abs(cv._ring_stats(lab, tm) - ref).sum())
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
            sc_out = cv._seamless(img, warped, tmask)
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


cv.make_copy_move = make_copy_move_v4     # applied at import, so the data-loader workers use it too


# ----------------------------------------------------------------------------- GRIP
IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def grip_items(root):
    """GRIP (Cozzolino et al. 2014): forged_images/<id>_copy.png + <id>_gt.png, originals in images/ (TP_ -> IMG_).
    Same loader as cornet_hybrid_check.py."""
    fdir, idir = os.path.join(root, "forged_images"), os.path.join(root, "images")
    forged = []
    for f in sorted(os.listdir(fdir)):
        st, ext = os.path.splitext(f)
        if st.lower().endswith("_copy") and ext.lower() in IMG_EXT:
            pid = st[:-5]
            gts = [g for g in os.listdir(fdir) if os.path.splitext(g)[0].lower() == (pid + "_gt").lower()]
            if gts:
                forged.append((os.path.join(fdir, f), os.path.join(fdir, gts[0]), pid))
    names = os.listdir(idir) if os.path.isdir(idir) else []
    auth = []
    for _, _, pid in forged:
        hit = [n for n in names if os.path.splitext(n)[0].lower() in
               (pid.lower(), re.sub(r"^tp_", "img_", pid.lower())) and os.path.splitext(n)[1].lower() in IMG_EXT]
        if hit:
            auth.append(os.path.join(idir, hit[0]))
    if not forged or len(auth) < len(forged):
        raise SystemExit(f"[GRIP] {len(forged)} forged with masks, {len(auth)} originals matched in {root} - check the folder")
    return [(f, m) for f, m, _ in forged], auth


def read_alpha_mask(path, shape):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)              # GRIP masks may be alpha masks
    if m is None:
        raise IOError(path)
    if m.ndim == 3 and m.shape[2] == 4:
        rgb = cv2.cvtColor(m[:, :, :3], cv2.COLOR_BGR2GRAY)
        m = m[:, :, 3] if m[:, :, 3].std() > rgb.std() else rgb
    elif m.ndim == 3:
        m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    if m.dtype != np.uint8:
        m = (m.astype(np.float32) / max(float(m.max()), 1.0) * 255).astype(np.uint8)
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    g = m > 127
    return ~g if g.mean() > 0.5 else g


class GripSet:
    def __init__(self, root):
        forged, auth = grip_items(root)
        self.forged = []
        for f, gtp in forged:
            img = cv.read_rgb(f)
            self.forged.append((self._prep(img), img.shape[:2], read_alpha_mask(gtp, img.shape[:2])))
        self.auth = [self._prep(cv.read_rgb(a)) for a in auth]
        print(f"[GRIP] {len(self.forged)} forged + {len(self.auth)} originals loaded for validation")

    @staticmethod
    def _prep(img):
        H, W = img.shape[:2]                 # same resizing as cornet_eval.py
        x = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA if max(H, W) > 512 else cv2.INTER_LINEAR)
        return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().div(255)


def f1(p, g):
    tp = np.logical_and(p, g).sum(); fp = np.logical_and(p, ~g).sum(); fn = np.logical_and(~p, g).sum()
    return 1.0 if tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn))


@torch.no_grad()
def grip_eval(model, grip, device):
    """GRIP validation with two separate thresholds (detect, then localise):
       image threshold t_img: set on the 80 ORIGINAL photos so that at most FA_MAX of them are flagged
                              (image score = mean of the 64 highest pixel probabilities);
       pixel threshold t_pix: chosen from THR_GRID to maximise the per-image F1 on the 80 FORGED photos, where a
                              forged photo whose image score is below t_img counts as missed (empty mask, F1 = 0).
    Returns dict(t_img, t_pix, f1, fa, tpr, curve={t: F1})."""
    model.eval()
    amp = device.type == "cuda"

    def run(x):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(x.unsqueeze(0).to(device))
        p = torch.sigmoid(out["logits"].float())[0]
        return p, float(p.max(0).values.flatten().topk(64).values.mean())

    s_auth = np.array([run(x)[1] for x in grip.auth])
    n_fa = int(math.floor(FA_MAX * len(s_auth)))                 # allowed false alarms (8 of 80)
    srt = np.sort(s_auth)[::-1]
    t_img = float(np.nextafter(srt[n_fa], 1.0))                  # strictly above the (n_fa+1)-th highest score
    fa = float((s_auth >= t_img).mean())
    f1s = {t: [] for t in THR_GRID}
    det = []
    for x, shape, g in grip.forged:
        p, sc = run(x)
        p = p.cpu().numpy()
        u = cv2.resize(np.maximum(p[0], p[1]), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        hit = sc >= t_img
        det.append(hit)
        for t in THR_GRID:
            f1s[t].append(f1(u >= t, g) if hit else 0.0)
    curve = {t: float(np.mean(v)) for t, v in f1s.items()}
    t_pix = max(THR_GRID, key=lambda t: curve[t])
    return dict(t_img=t_img, t_pix=t_pix, f1=curve[t_pix], fa=fa, tpr=float(np.mean(det)), curve=curve)


# ----------------------------------------------------------------------------- training
def besti_part(tr, ep):
    """systematic split: shuffle all BESTI once per cycle of N_PARTS epochs and take one part per epoch."""
    cycle, part = (ep - 1) // N_PARTS, (ep - 1) % N_PARTS
    order = list(range(len(tr)))
    random.Random(cfg.seed * 7919 + cycle).shuffle(order)
    size = math.ceil(len(tr) / N_PARTS)
    return [tr[i] for i in order[part * size:(part + 1) * size]]


def run_train_v4():
    device = cv.get_device()
    tr_all, te_all = cv.besti_lists(cv.BESTI)
    test_ids = {x["id"] for x in te_all}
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
    all_auth = cv.coco_authentic(cfg.coco_dir, exclude_ids=test_ids)
    print(f"[leakage check] {len(test_ids)} COCO photos of the BESTI test set excluded from the COCO pool")
    auth = [a for a in all_auth if a["id"] not in val_ids]
    cand = [a for a in all_auth if a["id"] in val_ids] or auth
    va_auth = random.Random(cfg.seed + 1).sample(cand, min(cfg.val_auth, len(cand)))
    va_gen = [dict(a, gen=True, forged=True) for a in random.Random(cfg.seed + 2).sample(cand, min(cfg.val_gen, len(cand)))]
    va = va[:max(cfg.val_size - len(va_gen), 0)]
    va_items = va + va_gen + va_auth
    nb_ep = math.ceil(len(tr) / N_PARTS)
    print(f"[data] train {len(tr)} BESTI ({len({x['id'] for x in tr})} photos) | per epoch: ~{nb_ep} BESTI (part of a "
          f"{N_PARTS}-way systematic split) + {N_GEN} generated (small share {SMALL_P:.0%}) + {N_AUTH} authentic | "
          f"val {len(va)} BESTI + {len(va_gen)} generated + {len(va_auth)} authentic")
    va_loader = cv.make_loader(cv.BestiSet(va_items, cfg.img_size, train=False), cfg, False)
    grip = GripSet(GRIP_ROOT)

    model = cv.CorNet(cfg).to(device)
    print(f"[model] CorNet | params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | graph ON | "
          f"pair/direction {'ON' if cfg.use_pairdir else 'OFF'} | union only {cfg.union_only} | "
          f"min match distance {cfg.delta_min_px:.0f} px")
    opt, sched = cv.build_optim(model, cfg)
    use_amp = bool(cfg.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_synth, hist, start_ep, resume_step = -1.0, -1.0, [], 1, 0
    ckpt = os.path.join(OUT_DIR, "cornet_best.pt")
    ckpt_s = os.path.join(OUT_DIR, "cornet_best_synth.pt")
    ckpt_f = os.path.join(OUT_DIR, "cornet_best_fallback.pt")
    last = os.path.join(OUT_DIR, "cornet_last.pt")
    if os.path.isfile(last):
        st = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"]); scaler.load_state_dict(st["scaler"])
        best, best_synth, hist, start_ep = st["best"], st.get("best_synth", -1.0), st["history"], st["epoch"] + 1
        if st.get("mid_epoch"):
            start_ep, resume_step = st["mid_epoch"], st["step"]
        print(f"[resume] epoch {start_ep}, step {resume_step} | best GRIP F1 {best:.4f}")
    else:
        print("[resume] no checkpoint - starting from ImageNet weights")
    best_fb = max([h["grip_f1"] for h in hist if "grip_img_thr" in h] or [-1.0])
    if start_ep > EPOCHS:
        print("[train] already finished"); return True

    for ep in range(start_ep, EPOCHS + 1):
        erng = random.Random(cfg.seed * 1000 + ep)
        items = besti_part(tr, ep)
        items += [dict(a, gen=True, forged=True) for a in erng.sample(auth, N_GEN)]
        items += erng.sample(auth, N_AUTH)
        erng.shuffle(items)
        total_steps = math.ceil(len(items) / cfg.batch)
        step0 = resume_step if ep == start_ep else 0
        loader = cv.make_loader(cv.BestiSet(items[step0 * cfg.batch:], cfg.img_size, train=True, seed=cfg.seed + ep + step0),
                                cfg, False)
        model.train()
        t0, agg, cnt, nb = time.time(), defaultdict(float), defaultdict(int), 0
        for x, m, _ in loader:
            x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x)
            loss, parts = cv.compute_loss(out, m, cfg)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True); continue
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
            if step_now % cfg.ckpt_every == 0 and step_now < total_steps:
                torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                scaler=scaler.state_dict(), epoch=ep - 1, mid_epoch=ep, step=step_now, best=best,
                                best_synth=best_synth, history=hist, cfg=vars(cfg)), last + ".tmp")
                os.replace(last + ".tmp", last)
                el = time.time() - t0
                print(f"   {time.strftime('%d-%b %H:%M')} epoch {ep}: step {step_now}/{total_steps} | loss "
                      f"{agg['loss'] / max(nb, 1):.4f} | {el / max(nb, 1):.3f} s/step | about "
                      f"{el / max(nb, 1) * (total_steps - step_now) / 3600:.1f} h left | checkpoint saved", flush=True)
        sched.step()
        # ---- validation: GRIP first (image + pixel thresholds), then synthetic at the pixel threshold
        ge = grip_eval(model, grip, device)
        t_pix = ge["t_pix"]
        mt = cv.full_metrics(model, va_loader, va_items, cfg, device, thr=t_pix)
        synth = 0.5 * (mt["SrcF1"] + mt["TgtF1"]) if not cfg.union_only else mt["PixF1"]
        gf1, gfa = ge["f1"], ge["fa"]
        eligible = synth >= SYNTH_MIN
        row = dict(epoch=ep, train_loss=agg["loss"] / max(nb, 1), lr=opt.param_groups[1]["lr"],
                   time=time.time() - t0, grip_thr=t_pix, grip_img_thr=ge["t_img"], grip_f1=gf1, grip_fa=gfa,
                   grip_tpr=ge["tpr"], synth_score=synth, eligible=eligible,
                   grip_curve={str(t): v for t, v in ge["curve"].items()},
                   **{f"tr_{k_}": agg[k_] / max(cnt[k_], 1) for k_ in cnt}, **mt)
        hist.append(row)
        flag = ""
        sel = dict(epoch=ep, val=mt, thr=t_pix, img_thr=ge["t_img"], grip_f1=gf1, grip_fa=gfa, grip_tpr=ge["tpr"],
                   synth_score=synth)
        if eligible and gf1 > best:
            best = gf1
            torch.save(dict(model=model.state_dict(), cfg=vars(cfg), **sel), ckpt)
            flag += f"  * best (GRIP F1 {gf1:.4f})"
        if gf1 > best_fb:                              # used only if no epoch meets the synthetic floor
            best_fb = gf1
            torch.save(dict(model=model.state_dict(), cfg=vars(cfg), fallback=True, **sel), ckpt_f)
        if synth > best_synth:
            best_synth = synth
            torch.save(dict(model=model.state_dict(), cfg=vars(cfg), epoch=ep, val=mt, thr=mt["Thr"]), ckpt_s)
            flag += "  (best synthetic)"
        gtxt = (f"GRIP: F1 {gf1:.4f} (pixel thr {t_pix}) | detected {100 * ge['tpr']:.0f}% of forged, "
                f"false alarms {100 * gfa:.1f}% (image thr {ge['t_img']:.3f})")
        print(f"  {ep:>3}/{EPOCHS} | {time.strftime('%d-%b %H:%M')} | train loss {row['train_loss']:.4f} | {gtxt} | "
              f"synthetic: SrcF1 {mt['SrcF1']:.4f} TgtF1 {mt['TgtF1']:.4f} PixF1 {mt['PixF1']:.4f} | "
              f"{'eligible' if eligible else 'not eligible'} | {row['time'] / 60:.0f} min{flag}", flush=True)
        with open(os.path.join(OUT_DIR, "history.json"), "w") as fh:
            json.dump(hist, fh, indent=1, default=float)
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                        scaler=scaler.state_dict(), epoch=ep, best=best, best_synth=best_synth, history=hist,
                        cfg=vars(cfg)), last + ".tmp")
        os.replace(last + ".tmp", last)
    if not os.path.isfile(ckpt):
        if os.path.isfile(ckpt_f):
            shutil.copy(ckpt_f, ckpt)
            print(f"[WARN] no epoch reached synthetic (Src+Tgt)/2 >= {SYNTH_MIN}: the epoch with the best GRIP F1 is "
                  f"used instead (marked fallback=True in cornet_best.pt)")
        else:
            print("[WARN] no checkpoint selected; see history.json")
            return False
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    print(f"\nSelected checkpoint: epoch {st['epoch']} | pixel threshold {st['thr']} | image threshold "
          f"{st['img_thr']:.3f} | GRIP F1 {st['grip_f1']:.4f} | GRIP detected {100 * st['grip_tpr']:.0f}% | "
          f"GRIP false alarms {100 * st['grip_fa']:.1f}% | synthetic (Src+Tgt)/2 {st['synth_score']:.4f}")
    return True


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        print("[power] Windows asked to stay awake while this script runs")
    os.makedirs(OUT_DIR, exist_ok=True)
    cv.seed_all(cfg.seed)
    with open(os.path.join(OUT_DIR, "config.json"), "w") as fh:
        json.dump(dict(cfg=vars(cfg), N_PARTS=N_PARTS, SMALL_P=SMALL_P, FA_MAX=FA_MAX, SYNTH_MIN=SYNTH_MIN,
                       THR_GRID=THR_GRID, GRIP_ROOT=GRIP_ROOT), fh, indent=1, default=str)
    if run_train_v4():
        cv.run_test(cfg, cv.BESTI)          # BESTI-test + CoMoFoD, once, with the selected checkpoint
