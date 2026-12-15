#!/usr/bin/env python
r"""
CorNet - shared evaluation helpers (datasets, metrics, figures) used by cornet_v4_eval.py,
cornet_v4_robust.py, cornet_v4_qualitative.py and the ablation scripts. It is not run on its own.

Protocol (fixed beforehand, never tuned on a test set)
  * input       : image resized to 512x512 (as in training); masks resized back to the original size
  * pixel level : per-image precision, recall, F1 and IoU on forged images, averaged
                  (BusterNet Protocol B, DMPS Protocol-All, D2PRL), plus pooled ("global") scores
  * image level : score = mean of the 64 highest copy-move probabilities; forged if score >= image threshold
  * source/target: SrcF1, TgtF1, swapped F1, "distinguished" (>50 px correct in both masks) and "both F1 > 0.5"
Dataset folders are set below (CASIA_ROOT, COVERAGE_ROOT) and in cornet_v4_model.py (DATA).
"""
import os, re, csv, json, glob, time
from collections import defaultdict
import numpy as np
import cv2
import torch

import cornet_v4_model as cv          # model and data helpers (the v4 scripts also set ce.cv = cv)

# ----------------------------------------------------------------------------- settings
CKPT = r"C:\cornet\runs\cornet_v4\cornet_best.pt"
CASIA_ROOT = r"C:\cornet\data\CASIA-CMFD"
COVERAGE_ROOT = r"C:\cornet\data\COVERAGE"
OUT = os.path.join(os.path.dirname(CKPT), "cross_dataset")

# CASIA-CMFD ground truth (BusterNet release): 3-colour PNG, one colour per class.
# Convention of that release: RED = target (pasted copy), GREEN = source, BLUE = background.
CASIA_TARGET_RGB = (255, 0, 0)
CASIA_SOURCE_RGB = (0, 255, 0)
# COVERAGE (readme): image/N.tif original, image/Nt.tif forged,
#   mask/Ncopy.tif = duplicated region (source), mask/Nforged.tif = forged region (target)

RUN = ("besti", "comofod", "casia", "coverage")   # datasets to test (CMH stays sealed until the end)
IMG_SIZE = 512
EXTRA_THR = 0.5
MIN_PX = 50          # "distinguished": >50 correct pixels in both masks (same rule as BESTI)


# ----------------------------------------------------------------------------- helpers
def f1(p, g):
    tp = np.logical_and(p, g).sum(); fp = np.logical_and(p, ~g).sum(); fn = np.logical_and(~p, g).sum()
    return 1.0 if tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn))


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def predict(model, img, device):
    """img RGB uint8 (H,W,3) any size -> prob (2,H,W) at original size, image score."""
    H, W = img.shape[:2]
    interp = cv2.INTER_AREA if (H > IMG_SIZE or W > IMG_SIZE) else cv2.INTER_LINEAR
    x = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=interp)
    x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        out = model(x)
    p = torch.sigmoid(out["logits"].float())[0]                         # 2,S,S
    score = float(p.max(0).values.flatten().topk(64).values.mean())     # robust max, as in validation
    p = p.cpu().numpy()
    prob = np.stack([cv2.resize(c, (W, H), interpolation=cv2.INTER_LINEAR) for c in p])
    return prob, score


def pixel_record(prob, src, tgt, thr):
    ps, pt = prob[0] >= thr, prob[1] >= thr
    pu, gu = ps | pt, src | tgt
    tp_, fp_, fn_ = int((pu & gu).sum()), int((pu & ~gu).sum()), int((~pu & gu).sum())
    return dict(f1_union=f1(pu, gu), f1_src=f1(ps, src), f1_tgt=f1(pt, tgt),
                prec=tp_ / (tp_ + fp_) if tp_ + fp_ else float(not gu.any()),
                rec=tp_ / (tp_ + fn_) if tp_ + fn_ else 1.0,
                iou=tp_ / (tp_ + fp_ + fn_) if tp_ + fp_ + fn_ else 1.0,
                f1_swapped=0.5 * (f1(ps, tgt) + f1(pt, src)),
                ok=int((ps & src).sum() > MIN_PX and (pt & tgt).sum() > MIN_PX),
                ok_strict=int(f1(ps, src) > 0.5 and f1(pt, tgt) > 0.5),
                tp=int((pu & gu).sum()), fp=int((pu & ~gu).sum()), fn=int((~pu & gu).sum()),
                tp_s=int((ps & src).sum()), fp_s=int((ps & ~src).sum()), fn_s=int((~ps & src).sum()),
                tp_t=int((pt & tgt).sum()), fp_t=int((pt & ~tgt).sum()), fn_t=int((~pt & tgt).sum()),
                area_pct=100.0 * gu.mean())


def pooled(rs, a="tp", b="fp", c="fn"):
    tp, fp, fn = (sum(r[k] for r in rs) for k in (a, b, c))
    return dict(f1=2 * tp / max(2 * tp + fp + fn, 1), prec=tp / max(tp + fp, 1),
                rec=tp / max(tp + fn, 1), iou=tp / max(tp + fp + fn, 1))


def summarise(forged, authentic, thr, tag):
    """forged: list of dicts with per-threshold pixel records under key thr; authentic: list of scores."""
    rs = [r[thr] for r in forged]
    n = len(rs)
    out = dict(n_forged=n, n_authentic=len(authentic), thr=thr)
    for k in ("f1_union", "f1_src", "f1_tgt", "f1_swapped", "prec", "rec", "iou"):
        out[k] = float(np.mean([r[k] for r in rs]))
    out["f1_gt_0.5"] = int(sum(r["f1_union"] > 0.5 for r in rs))
    out["distinguished"] = int(sum(r["ok"] for r in rs))
    out["both_f1_gt_0.5"] = int(sum(r["ok_strict"] for r in rs))
    out["pooled_union"] = pooled(rs)
    out["pooled_src"] = pooled(rs, "tp_s", "fp_s", "fn_s")
    out["pooled_tgt"] = pooled(rs, "tp_t", "fp_t", "fn_t")
    # image level
    sf = [r["score"] for r in forged]
    tp = sum(s >= thr for s in sf); fn = n - tp
    fp = sum(s >= thr for s in authentic); tn = len(authentic) - fp
    out["image"] = dict(TP=tp, FN=fn, FP=fp, TN=tn,
                        acc=(tp + tn) / max(n + len(authentic), 1),
                        prec=tp / max(tp + fp, 1), rec=tp / max(n, 1),
                        f1=2 * tp / max(2 * tp + fp + fn, 1),
                        auc=auc([1] * n + [0] * len(authentic), sf + list(authentic)))
    pu, ps_, pt_ = out["pooled_union"], out["pooled_src"], out["pooled_tgt"]
    im = out["image"]
    print(f"\n[{tag}] threshold {thr:.2f}")
    print(f"  per-image F1 (union) {out['f1_union']:.4f} | SrcF1 {out['f1_src']:.4f} | TgtF1 {out['f1_tgt']:.4f}"
          f" | swapped {out['f1_swapped']:.4f}")
    print(f"  per-image P {out['prec']:.4f} R {out['rec']:.4f} IoU {out['iou']:.4f}")
    print(f"  images with F1>0.5: {out['f1_gt_0.5']}/{n} | distinguished >{MIN_PX}px: {out['distinguished']}/{n}"
          f" | both masks F1>0.5: {out['both_f1_gt_0.5']}/{n}")
    print(f"  pooled pixel: F1 {pu['f1']:.4f} P {pu['prec']:.4f} R {pu['rec']:.4f} IoU {pu['iou']:.4f}"
          f" | pooled Src F1 {ps_['f1']:.4f} | pooled Tgt F1 {pt_['f1']:.4f}")
    if authentic:
        print(f"  image level: acc {im['acc']:.4f} | P {im['prec']:.4f} R {im['rec']:.4f} F1 {im['f1']:.4f}"
              f" | AUC {im['auc']:.4f} | false alarms {fp}/{len(authentic)}")
    return out


def group_print(forged, thr, key, title):
    groups = defaultdict(list)
    for r in forged:
        groups[r[key]].append(r[thr])
    print(f"\n  {title} (threshold {thr:.2f})")
    print(f"    {'group':<16}{'n':>5}{'F1':>9}{'SrcF1':>9}{'TgtF1':>9}{'F1>0.5':>9}")
    tab = {}
    for g in sorted(groups, key=str):
        rs = groups[g]
        t = dict(n=len(rs), f1_union=float(np.mean([r["f1_union"] for r in rs])),
                 f1_src=float(np.mean([r["f1_src"] for r in rs])), f1_tgt=float(np.mean([r["f1_tgt"] for r in rs])),
                 det=int(sum(r["f1_union"] > 0.5 for r in rs)))
        tab[str(g)] = t
        print(f"    {str(g):<16}{t['n']:>5}{t['f1_union']:>9.4f}{t['f1_src']:>9.4f}{t['f1_tgt']:>9.4f}{t['det']:>9}")
    return tab


def save_fig(fig, path):
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    except OSError:                                    # file open in a viewer
        path = path.replace(".png", time.strftime("_%H%M%S.png"))
        fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  saved {path}")


def overlay(img, src, tgt, a=0.5):
    o = img.astype(np.float32).copy()
    o[src] = (1 - a) * o[src] + a * np.array([0, 200, 0])
    o[tgt] = (1 - a) * o[tgt] + a * np.array([230, 0, 0])
    return o.clip(0, 255).astype(np.uint8)


def figure(rows, path, title, thr):
    """rows: list of (label, img, src, tgt, prob)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not rows:
        return
    fig, ax = plt.subplots(len(rows), 3, figsize=(9, 2.9 * len(rows)), squeeze=False)
    for i, (lab, img, src, tgt, prob) in enumerate(rows):
        ax[i, 0].imshow(img); ax[i, 0].set_ylabel(lab, fontsize=9)
        ax[i, 1].imshow(overlay(img, src, tgt))
        ax[i, 2].imshow(overlay(img, prob[0] >= thr, prob[1] >= thr))
        for a in ax[i]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_title("Input"); ax[0, 1].set_title("Ground truth"); ax[0, 2].set_title("CorNet")
    fig.suptitle(f"{title}   (green = source, red = target)", fontsize=10)
    fig.tight_layout()
    save_fig(fig, path)
    plt.close(fig)


def pick_examples(forged, thr, n=6):
    """best, then evenly spaced percentiles down to the worst (by union F1)."""
    s = sorted(forged, key=lambda r: -r[thr]["f1_union"])
    idx = np.unique(np.linspace(0, len(s) - 1, n).round().astype(int))
    return [s[i] for i in idx]


# ----------------------------------------------------------------------------- datasets
def find_dir(root, name):
    for dp, dn, fn in os.walk(root):
        if os.path.basename(dp) == name and fn:
            return dp
    raise SystemExit(f"folder '{name}' not found under {root}")


def casia_gt(path, shape):
    m = cv2.imread(path, cv2.IMREAD_COLOR)
    if m is None:
        raise IOError(path)
    m = cv2.cvtColor(m, cv2.COLOR_BGR2RGB)
    if m.shape[:2] != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    def near(rgb):                                     # tolerant colour match
        return (np.abs(m.astype(np.int16) - np.array(rgb)).sum(-1) < 150)
    return near(CASIA_SOURCE_RGB), near(CASIA_TARGET_RGB)


def casia_items():
    tp_dir, au_dir = find_dir(CASIA_ROOT, "Tp"), find_dir(CASIA_ROOT, "Au")
    gt_dir = find_dir(CASIA_ROOT, "CASIA-CMFD-GT")
    gts = {os.path.splitext(f)[0]: os.path.join(gt_dir, f) for f in os.listdir(gt_dir)}
    forged, missing = [], 0
    for f in sorted(os.listdir(tp_dir)):
        stem = os.path.splitext(f)[0]
        if stem not in gts:
            missing += 1; continue
        parts = stem.split("_")
        forged.append(dict(id=stem, img=os.path.join(tp_dir, f), gt=gts[stem],
                           code=parts[2] if len(parts) > 2 else "?",
                           size=parts[3] if len(parts) > 3 else "?",
                           blur=parts[4] if len(parts) > 4 else "?"))
    auth = [os.path.join(au_dir, f) for f in sorted(os.listdir(au_dir))
            if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png", ".tif", ".bmp")]
    print(f"[CASIA-CMFD] {len(forged)} forged with GT ({missing} without GT skipped), {len(auth)} authentic")
    return forged, auth


def coverage_items():
    im_dir, mk_dir = os.path.join(COVERAGE_ROOT, "image"), os.path.join(COVERAGE_ROOT, "mask")
    cats = {}
    try:
        from scipy.io import loadmat
        d = loadmat(os.path.join(COVERAGE_ROOT, "label", "TFlabel.mat"))
        arr = [v for k, v in d.items() if not k.startswith("__") and isinstance(v, np.ndarray)][0]
        arr = np.asarray(arr).flatten()
        names = {1: "rotation", 2: "scaling", 3: "translation", 4: "illumination", 5: "free-form", 6: "combination"}
        if len(arr) == 100:
            cats = {i + 1: names.get(int(v), str(v)) for i, v in enumerate(arr)}
    except Exception as ex:
        print(f"[COVERAGE] TFlabel.mat not read ({ex}); no per-category table")
    forged, auth = [], []
    for n in range(1, 101):
        t, o = os.path.join(im_dir, f"{n}t.tif"), os.path.join(im_dir, f"{n}.tif")
        c, fg = os.path.join(mk_dir, f"{n}copy.tif"), os.path.join(mk_dir, f"{n}forged.tif")
        if os.path.isfile(t) and os.path.isfile(c) and os.path.isfile(fg):
            forged.append(dict(id=n, img=t, copy=c, forged=fg, category=cats.get(n, "?")))
        if os.path.isfile(o):
            auth.append(o)
    print(f"[COVERAGE] {len(forged)} forged, {len(auth)} originals (similar but genuine objects)")
    return forged, auth


def besti_items():
    _, te = cv.besti_lists(cv.BESTI)
    forged = [dict(id=os.path.basename(x["path"]), img=x["path"], mask=x["mask"]) for x in te]
    print(f"[BESTI] {len(forged)} test images")
    return forged, []


def comofod_items():
    files = cv.index_dataset(cv.cfg.root)
    gt, infos = cv.build_gt(files, cv.cfg)
    forged = [dict(id=i, img=files[i]["F"], category=infos[i]["category"]) for i in sorted(files)]
    print(f"[CoMoFoD] {len(forged)} clean forged images, {len(files)} originals")
    return forged, [files[i]["O"] for i in sorted(files)], gt


def read_bin(p, shape):
    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(p)
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


# ----------------------------------------------------------------------------- run
def run_dataset(name, forged_items, auth_paths, load_gt, model, device, thrs, n_vis=6):
    forged = []
    t0 = time.time()
    for j, it in enumerate(forged_items):
        img = cv.read_rgb(it["img"])
        src, tgt = load_gt(it, img.shape[:2])
        prob, score = predict(model, img, device)
        r = dict(it, score=score)
        for t in thrs:
            r[t] = pixel_record(prob, src, tgt, t)
        forged.append(r)
        if (j + 1) % 200 == 0:
            print(f"  [{name}] {j + 1}/{len(forged_items)} forged done ({time.time() - t0:.0f} s)")
    auth = []
    for p in auth_paths:
        auth.append(predict(model, cv.read_rgb(p), device)[1])
    print(f"  [{name}] done in {time.time() - t0:.0f} s")
    return forged, auth


def redo(items_rows, load_gt, model, device):
    """Re-run a few images to draw them (cheaper than keeping every probability map in RAM)."""
    out = []
    for lab, r in items_rows:
        img = cv.read_rgb(r["img"])
        src, tgt = load_gt(r, img.shape[:2])
        out.append((lab, img, src, tgt, predict(model, img, device)[0]))
    return out


def write_csv(forged, thr, path, extra):
    keys = ["id"] + extra + ["score", "area_pct", "f1_union", "f1_src", "f1_tgt", "f1_swapped", "prec", "rec", "iou",
                             "ok", "ok_strict"]
    try:
        fh = open(path, "w", newline="")
    except OSError:
        path = path.replace(".csv", time.strftime("_%H%M%S.csv")); fh = open(path, "w", newline="")
    with fh:
        w = csv.writer(fh); w.writerow(keys)
        for r in forged:
            rr = r[thr]
            w.writerow([r["id"]] + [r[k] for k in extra] + [f"{r['score']:.4f}", f"{rr['area_pct']:.2f}"] +
                       [f"{rr[k]:.4f}" for k in ("f1_union", "f1_src", "f1_tgt", "f1_swapped", "prec", "rec", "iou")] +
                       [rr["ok"], rr["ok_strict"]])
    print(f"  saved {path}")


def main():
    os.makedirs(OUT, exist_ok=True)
    device = cv.get_device()
    st = torch.load(CKPT, map_location=device, weights_only=False)
    model = cv.CorNet(cv.cfg).to(device)
    model.load_state_dict(st["model"]); model.eval()
    thr = float(st.get("thr", 0.5))
    thrs = sorted({thr, EXTRA_THR}, reverse=True)
    print(f"[eval] {CKPT} | epoch {st.get('epoch')} | validation threshold {thr:.2f}")
    res = dict(checkpoint=CKPT, epoch=st.get("epoch"), thr_val=thr)

    # ---------------- BESTI test
    if "besti" in RUN:
        bf, _ = besti_items()
        load_b = lambda it, shape: cv.read_besti_mask(it["mask"], *shape)
        f, _ = run_dataset("BESTI", bf, [], load_b, model, device, thrs)
        for t in thrs:
            res[f"besti_thr{t:.2f}"] = summarise(f, [], t, "BESTI test")
        write_csv(f, thr, os.path.join(OUT, "besti_per_image.csv"), [])

    # ---------------- CoMoFoD (200 clean images)
    if "comofod" in RUN:
        mf, ma, mgt = comofod_items()
        load_m = lambda it, shape: (mgt[it["id"]]["src"], mgt[it["id"]]["tgt"])
        f, a = run_dataset("CoMoFoD", mf, ma, load_m, model, device, thrs)
        for t in thrs:
            res[f"comofod_thr{t:.2f}"] = summarise(f, a, t, "CoMoFoD")
        res["comofod_by_category"] = group_print(f, thr, "category", "CoMoFoD by category")
        write_csv(f, thr, os.path.join(OUT, "comofod_per_image.csv"), ["category"])

    if "casia" not in RUN and "coverage" not in RUN:
        with open(os.path.join(OUT, "results.json"), "w") as fh:
            json.dump(res, fh, indent=2, default=float)
        return

    # ---------------- CASIA-CMFD
    cf, ca = casia_items()
    load_c = lambda it, shape: casia_gt(it["gt"], shape)
    # GT colour check: average share of each class + a picture of 4 masks
    sh = np.array([[m.mean() for m in casia_gt(it["gt"], cv2.imread(it["gt"]).shape[:2])] for it in cf[:200]])
    print(f"[CASIA-CMFD] GT check on 200 masks: source covers {100 * sh[:, 0].mean():.1f}% of the image, "
          f"target {100 * sh[:, 1].mean():.1f}% | masks with both regions: {int(((sh > 0).all(1)).sum())}/200")
    figure(redo([(it["id"][:22], it) for it in cf[:4]], load_c, model, device),
           os.path.join(OUT, "gt_check_casia.png"), "CASIA-CMFD GT colour check", thr)
    f, a = run_dataset("CASIA-CMFD", cf, ca, load_c, model, device, thrs)
    for t in thrs:
        res[f"casia_thr{t:.2f}"] = summarise(f, a, t, "CASIA-CMFD")
    res["casia_by_size"] = group_print(f, thr, "size", "CASIA-CMFD by name field 4 (region size code)")
    res["casia_by_blur"] = group_print(f, thr, "blur", "CASIA-CMFD by name field 5 (B = blurred edges)")
    write_csv(f, thr, os.path.join(OUT, "casia_per_image.csv"), ["code", "size", "blur"])
    ex = pick_examples(f, thr)
    figure(redo([(f"F1 {r[thr]['f1_union']:.2f}", r) for r in ex], load_c, model, device),
           os.path.join(OUT, "fig_casia.png"), "CASIA-CMFD", thr)

    # ---------------- COVERAGE
    vf, va = coverage_items()
    load_v = lambda it, shape: (read_bin(it["copy"], shape), read_bin(it["forged"], shape))
    f, a = run_dataset("COVERAGE", vf, va, load_v, model, device, thrs)
    for t in thrs:
        res[f"coverage_thr{t:.2f}"] = summarise(f, a, t, "COVERAGE")
    if any(r["category"] != "?" for r in f):
        res["coverage_by_category"] = group_print(f, thr, "category", "COVERAGE by tampering factor")
    write_csv(f, thr, os.path.join(OUT, "coverage_per_image.csv"), ["category"])
    ex = pick_examples(f, thr)
    figure(redo([(f"F1 {r[thr]['f1_union']:.2f}", r) for r in ex], load_v, model, device),
           os.path.join(OUT, "fig_coverage.png"), "COVERAGE", thr)
    # originals with similar but genuine objects: highest and lowest scores
    order = np.argsort(a)
    pick = [int(order[-1]), int(order[-2]), int(order[len(order) // 2]), int(order[0])]
    rows = []
    for k in pick:
        img = cv.read_rgb(va[k]); z = np.zeros(img.shape[:2], bool)
        rows.append((f"{os.path.basename(va[k])} s={a[k]:.2f}", img, z, z, predict(model, img, device)[0]))
    figure(rows, os.path.join(OUT, "fig_coverage_genuine.png"), "COVERAGE originals (no forgery)", thr)

    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    print(f"\n[eval] saved {os.path.join(OUT, 'results.json')}")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = False
    main()
