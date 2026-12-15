#!/usr/bin/env python
r"""
CorNet v4 - robustness test on CoMoFoD post-processing attacks (run ONCE, with the final model).

CoMoFoD (Tralic et al. 2013) applies six post-processing attacks to the 200 base forgeries:
  JC  JPEG compression      9 levels (quality 20 ... 100)
  IB  image blurring        3 levels
  NA  noise adding          3 levels
  BC  brightness change     3 levels
  CA  contrast adjustment   3 levels
  CR  colour reduction      3 levels
= 24 versions x 200 images = 4,800 attacked images. The ground truth is the same as for the clean images.
This is the same robustness protocol as BusterNet, DMPS (Fig. 5), D2PRL (Fig. 10) and AR-Net (Fig. 7).

Model and pixel threshold: cornet_best.pt (chosen on GRIP), exactly as in cornet_v4_eval.py. Nothing is tuned here.
Metric: per-image F1 on the forged images (union of source and target) + SrcF1 / TgtF1 + pooled pixel F1.

Run:
    conda activate cornet
    cd C:\cornet
    python -u cornet_v4_robust.py
Needs cornet_v4_model.py and cornet_eval.py. About 10-20 minutes.
Output: C:\cornet\runs\cornet_v4\robustness\  (robustness.csv, robustness.json, fig_robustness.png / .pdf)
"""
import os, re, json, csv
import numpy as np
import torch

import cornet_v4_model as cv
import cornet_eval as ce

ce.cv = cv

CKPT = r"C:\cornet\runs\cornet_v4\cornet_best.pt"
OUT = os.path.join(os.path.dirname(CKPT), "robustness")
ATTACKS = [("JC", "JPEG compression"), ("IB", "Image blurring"), ("NA", "Noise adding"),
           ("BC", "Brightness change"), ("CA", "Contrast adjustment"), ("CR", "Colour reduction")]


def main():
    os.makedirs(OUT, exist_ok=True)
    device = cv.get_device()
    st = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = cv.cfg
    for k, v in st.get("cfg", {}).items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    model = cv.CorNet(cfg).to(device)
    model.load_state_dict(st["model"]); model.eval()
    thr = float(st["thr"])
    print(f"[robust] {CKPT} | epoch {st['epoch']} | pixel threshold {thr}")

    files = cv.index_dataset(cv.cfg.root)
    gt, infos = cv.build_gt(files, cv.cfg)
    load = lambda it, shape: (gt[it["gid"]]["src"], gt[it["gid"]]["tgt"])
    keys = sorted({k for d in files.values() for k in d if re.match(r"^F_[A-Z]{2}\d$", k)},
                  key=lambda k: (k[2:4], int(k[4:])))
    print(f"[robust] {len(files)} base images | attacked versions found: {', '.join(keys) or 'none'}")
    if not keys:
        raise SystemExit("no attacked CoMoFoD images (names like 001_F_JC1.jpg) found under " + cv.cfg.root)

    rows, res = [], {}
    clean_items = [dict(id=i, gid=i, img=files[i]["F"]) for i in sorted(files)]
    f, _ = ce.run_dataset("clean", clean_items, [], load, model, device, [thr])
    res["clean"] = ce.summarise(f, [], thr, "CoMoFoD clean")
    for key in keys:
        items = [dict(id=i, gid=i, img=files[i][key]) for i in sorted(files) if key in files[i]]
        f, _ = ce.run_dataset(key, items, [], load, model, device, [thr])
        res[key] = ce.summarise(f, [], thr, f"CoMoFoD {key}")
    for key, s in res.items():
        rows.append(dict(attack=key, n=s["n_forged"], f1=s["f1_union"], src_f1=s["f1_src"], tgt_f1=s["f1_tgt"],
                         prec=s["prec"], rec=s["rec"], iou=s["iou"], pooled_f1=s["pooled_union"]["f1"],
                         f1_gt_05=s["f1_gt_0.5"], distinguished=s["distinguished"]))
    with open(os.path.join(OUT, "robustness.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, "robustness.json"), "w") as fh:
        json.dump(dict(checkpoint=CKPT, epoch=st["epoch"], thr=thr, results=res), fh, indent=1, default=float)

    print("\n" + "=" * 78 + f"\n{'attack':<10}{'n':>5}{'F1':>9}{'SrcF1':>9}{'TgtF1':>9}{'Prec':>9}{'Rec':>9}{'pooledF1':>10}")
    for r in rows:
        print(f"{r['attack']:<10}{r['n']:>5}{r['f1']:>9.4f}{r['src_f1']:>9.4f}{r['tgt_f1']:>9.4f}"
              f"{r['prec']:>9.4f}{r['rec']:>9.4f}{r['pooled_f1']:>10.4f}")
    print("=" * 78)

    # ---- figure: one panel per attack, F1 / SrcF1 / TgtF1 against attack level (clean shown as a dashed line)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by = {r["attack"]: r for r in rows}
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), sharey=True)
    for ax, (code, title) in zip(axs.flat, ATTACKS):
        ks = [k for k in keys if k[2:4] == code]
        if not ks:
            ax.set_visible(False); continue
        x = [k[2:] for k in ks]
        for col, lab, colr, mk in (("f1", "F1 (union)", "#2a6fdb", "o"), ("src_f1", "Source F1", "#1a9e5c", "s"),
                                   ("tgt_f1", "Target F1", "#d1495b", "^")):
            ax.plot(x, [by[k][col] for k in ks], marker=mk, ms=5, lw=1.6, color=colr, label=lab)
        ax.axhline(by["clean"]["f1"], ls="--", lw=1, color="#777777", label="F1, no attack")
        ax.set_title(title, fontsize=10); ax.set_ylim(0, 1); ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    axs[0, 0].set_ylabel("per-image F1"); axs[1, 0].set_ylabel("per-image F1")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("png", "pdf"):
        ce.save_fig(fig, os.path.join(OUT, f"fig_robustness.{ext}"))
    plt.close(fig)
    print(f"[robust] saved results in {OUT}")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = False
    main()
