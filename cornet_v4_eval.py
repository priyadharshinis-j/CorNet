#!/usr/bin/env python
r"""
CorNet v4 - final test of the selected model (run ONCE, after training has finished).

Uses the checkpoint chosen by the GRIP rule (cornet_best.pt) with the two thresholds stored in it:
  pixel threshold  (st["thr"])     -> source/target masks
  image threshold  (st["img_thr"]) -> "is this image forged?" decisions
Both were fixed on validation data (GRIP + synthetic validation); nothing here is tuned on a test set.

Test sets (in this order):
  BESTI test (1,000)   pixel level, source/target
  CoMoFoD (200 clean)  pixel level + image level (200 originals)
  CASIA-CMFD (1,313)   pixel level, source/target + image level (authentic counterparts)
  COVERAGE (100)       pixel level + image level (100 originals with similar genuine objects)
  MICC-F220 (220)      image level only (no masks): 110 tampered, 110 originals

Pixel metrics are the standard per-image averages on forged images (same protocol as BusterNet Protocol B,
DMPS Protocol-All and D2PRL): every forged image counts, whatever its image score.
Also printed for reference: "detect-then-localise" F1, where a forged image below the image threshold counts as missed.

Run:
    conda activate cornet
    cd C:\cornet
    python -u cornet_v4_eval.py
Needs cornet_v4_model.py and cornet_eval.py in the same folder.
Output: C:\cornet\runs\cornet_v4\test_results\  (results.json, per-image CSV files, figures)
"""
import os, sys, json, time
import numpy as np
import torch

import cornet_v4_model as cv
import cornet_eval as ce

ce.cv = cv                       # the shared evaluation helpers use the v4 model file

CKPT = r"C:\cornet\runs\cornet_v4\cornet_best.pt"
MICC_ROOT = r"C:\cornet\data\MICC-F220"
OUT = os.path.join(os.path.dirname(CKPT), "test_results")
RUN = ("besti", "comofod", "casia", "coverage", "micc")
IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


# ----------------------------------------------------------------------------- image level
def image_level(forged_scores, auth_scores, img_thr, tag):
    sf, sa = list(forged_scores), list(auth_scores)
    tp = sum(s >= img_thr for s in sf); fn = len(sf) - tp
    fp = sum(s >= img_thr for s in sa); tn = len(sa) - fp
    r = dict(TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn),
             TPR=tp / max(len(sf), 1), FPR=fp / max(len(sa), 1),
             precision=tp / max(tp + fp, 1), accuracy=(tp + tn) / max(len(sf) + len(sa), 1),
             f1=2 * tp / max(2 * tp + fp + fn, 1),
             auc=ce.auc([1] * len(sf) + [0] * len(sa), sf + sa))
    print(f"  [{tag}] image level (image thr {img_thr:.3f}): TPR {r['TPR']:.4f} | FPR {r['FPR']:.4f} | "
          f"P {r['precision']:.4f} | acc {r['accuracy']:.4f} | F1 {r['f1']:.4f} | AUC {r['auc']:.4f} | "
          f"TP {tp} FN {fn} FP {fp} TN {tn}")
    return r


def gated_f1(forged, thr, img_thr):
    """detect-then-localise: forged images whose image score is below img_thr count as F1 = 0."""
    v = [r[thr]["f1_union"] if r["score"] >= img_thr else 0.0 for r in forged]
    return float(np.mean(v)) if v else float("nan")


def pixel_block(name, forged, auth, thr, img_thr, res, key):
    s = ce.summarise(forged, [], thr, name)                 # standard per-image pixel metrics
    s["detect_then_localise_f1"] = gated_f1(forged, thr, img_thr)
    print(f"  [{name}] detect-then-localise F1 (missed detections count as 0): {s['detect_then_localise_f1']:.4f}")
    if auth:
        s["image_level"] = image_level([r["score"] for r in forged], auth, img_thr, name)
    s.pop("image", None)                                    # ce.summarise's own image block used the pixel thr
    res[key] = s


# ----------------------------------------------------------------------------- MICC-F220
def micc_items(root):
    """MICC-F220 (Amerini et al. 2011): 110 tampered + 110 original JPEGs, no masks. Labels from the
    ground-truth list (groundtruthDB_220.txt) if present, otherwise from 'tamp' in the file name."""
    files = []
    for dp, _, fn in os.walk(root):
        for f in fn:
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                files.append(os.path.join(dp, f))
    labels = {}
    for dp, _, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith(".txt"):
                for line in open(os.path.join(dp, f), errors="ignore"):
                    parts = line.replace(",", " ").split()
                    if len(parts) >= 2 and parts[-1] in ("0", "1"):
                        labels[os.path.basename(parts[0]).lower()] = int(parts[-1])
    tamp, orig = [], []
    for p in sorted(files):
        b = os.path.basename(p).lower()
        lab = labels.get(b, 1 if "tamp" in b else 0)
        (tamp if lab == 1 else orig).append(p)
    src = "ground-truth list" if labels else "file names ('tamp')"
    print(f"[MICC-F220] {len(tamp)} tampered + {len(orig)} originals (labels from {src})")
    if not tamp or not orig:
        print("[MICC-F220] no images in one of the two groups - skipped")
    if (len(tamp), len(orig)) != (110, 110):
        print("[MICC-F220] WARNING: expected 110 + 110 - check the folder before trusting these numbers")
    return tamp, orig


# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    device = cv.get_device()
    st = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = cv.cfg
    for k, v in st.get("cfg", {}).items():                  # same switches as in training (match64 etc.)
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    model = cv.CorNet(cfg).to(device)
    model.load_state_dict(st["model"]); model.eval()
    thr, img_thr = float(st["thr"]), float(st["img_thr"])
    print(f"[eval] {CKPT}\n[eval] epoch {st['epoch']} | pixel threshold {thr} | image threshold {img_thr:.4f} | "
          f"GRIP F1 {st['grip_f1']:.4f} (validation) | fallback {bool(st.get('fallback', False))}")
    res = dict(checkpoint=CKPT, epoch=st["epoch"], pixel_thr=thr, img_thr=img_thr, grip_f1=st["grip_f1"],
               grip_fa=st["grip_fa"], grip_tpr=st.get("grip_tpr"), synth_score=st["synth_score"],
               time=time.strftime("%Y-%m-%d %H:%M"))
    thrs = [thr]

    if "besti" in RUN:
        bf, _ = ce.besti_items()
        load_b = lambda it, shape: cv.read_besti_mask(it["mask"], *shape)
        f, _ = ce.run_dataset("BESTI", bf, [], load_b, model, device, thrs)
        pixel_block("BESTI test", f, [], thr, img_thr, res, "besti")
        ce.write_csv(f, thr, os.path.join(OUT, "besti_per_image.csv"), [])

    if "comofod" in RUN:
        mf, ma, mgt = ce.comofod_items()
        load_m = lambda it, shape: (mgt[it["id"]]["src"], mgt[it["id"]]["tgt"])
        f, a = ce.run_dataset("CoMoFoD", mf, ma, load_m, model, device, thrs)
        pixel_block("CoMoFoD", f, a, thr, img_thr, res, "comofod")
        res["comofod_by_category"] = ce.group_print(f, thr, "category", "CoMoFoD by category")
        ce.write_csv(f, thr, os.path.join(OUT, "comofod_per_image.csv"), ["category"])

    if "casia" in RUN:
        cf, ca = ce.casia_items()
        load_c = lambda it, shape: ce.casia_gt(it["gt"], shape)
        f, a = ce.run_dataset("CASIA-CMFD", cf, ca, load_c, model, device, thrs)
        pixel_block("CASIA-CMFD", f, a, thr, img_thr, res, "casia")
        ce.write_csv(f, thr, os.path.join(OUT, "casia_per_image.csv"), ["code", "size", "blur"])
        ce.figure(ce.redo([(f"F1 {r[thr]['f1_union']:.2f}", r) for r in ce.pick_examples(f, thr)], load_c,
                          model, device), os.path.join(OUT, "fig_casia.png"), "CASIA-CMFD", thr)

    if "coverage" in RUN:
        vf, va = ce.coverage_items()
        load_v = lambda it, shape: (ce.read_bin(it["copy"], shape), ce.read_bin(it["forged"], shape))
        f, a = ce.run_dataset("COVERAGE", vf, va, load_v, model, device, thrs)
        pixel_block("COVERAGE", f, a, thr, img_thr, res, "coverage")
        ce.write_csv(f, thr, os.path.join(OUT, "coverage_per_image.csv"), ["category"])
        ce.figure(ce.redo([(f"F1 {r[thr]['f1_union']:.2f}", r) for r in ce.pick_examples(f, thr)], load_v,
                          model, device), os.path.join(OUT, "fig_coverage.png"), "COVERAGE", thr)

    if "micc" in RUN and not os.path.isdir(MICC_ROOT):
        print(f"[MICC-F220] folder {MICC_ROOT} not found - skipped")
    elif "micc" in RUN:
        tp_, og_ = micc_items(MICC_ROOT)
        t0 = time.time()
        st_ = [ce.predict(model, cv.read_rgb(p), device)[1] for p in tp_]
        so_ = [ce.predict(model, cv.read_rgb(p), device)[1] for p in og_]
        print(f"  [MICC-F220] done in {time.time() - t0:.0f} s")
        if st_ and so_:
            res["micc"] = image_level(st_, so_, img_thr, "MICC-F220")
        with open(os.path.join(OUT, "micc_scores.csv"), "w") as fh:
            fh.write("file,label,score\n")
            for p, s in zip(tp_, st_):
                fh.write(f"{os.path.basename(p)},1,{s:.6f}\n")
            for p, s in zip(og_, so_):
                fh.write(f"{os.path.basename(p)},0,{s:.6f}\n")

    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    print(f"\n[eval] saved {os.path.join(OUT, 'results.json')}")

    # ---- one summary table
    print("\n" + "=" * 96 + "\nSUMMARY (pixel: per-image averages on forged images; image: at the GRIP image threshold)")
    print(f"{'dataset':<12}{'F1':>8}{'Prec':>8}{'Rec':>8}{'IoU':>8}{'SrcF1':>8}{'TgtF1':>8}{'Dist.':>8}"
          f"{'imgF1':>8}{'imgAUC':>8}{'FPR':>8}")
    for k, name in (("besti", "BESTI"), ("comofod", "CoMoFoD"), ("casia", "CASIA"), ("coverage", "COVERAGE")):
        if k in res:
            s = res[k]; im = s.get("image_level", {})
            print(f"{name:<12}{s['f1_union']:>8.4f}{s['prec']:>8.4f}{s['rec']:>8.4f}{s['iou']:>8.4f}"
                  f"{s['f1_src']:>8.4f}{s['f1_tgt']:>8.4f}{s['distinguished']:>8d}"
                  + (f"{im['f1']:>8.4f}{im['auc']:>8.4f}{im['FPR']:>8.4f}" if im else f"{'-':>8}{'-':>8}{'-':>8}"))
    if "micc" in res:
        m = res["micc"]
        print(f"{'MICC-F220':<12}{'-':>8}{'-':>8}{'-':>8}{'-':>8}{'-':>8}{'-':>8}{'-':>8}"
              f"{m['f1']:>8.4f}{m['auc']:>8.4f}{m['FPR']:>8.4f}")
    print("=" * 96)


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = False
    main()
