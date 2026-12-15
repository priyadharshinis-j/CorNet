#!/usr/bin/env python
r"""
CorNet - ablation on real data: every ablation variant tested on CoMoFoD and CASIA-CMFD.

Evaluation only (no training). For each variant the epoch-50 model (cornet_last.pt) is used, with the
pixel and image thresholds that the GRIP rule gave at epoch 50 (history.json) - the same models and thresholds
as in the main (BESTI) ablation table. Nothing is tuned on CoMoFoD or CASIA.
All finished variants are evaluated; results are reported whatever they show.

Run ONLY when the GPU is free (after A0b has finished):
    conda activate cornet
    cd C:\cornet
    python -u cornet_v4_ablation_real.py
Needs cornet_v4_ablation.py, cornet_v4_single.py, cornet_v4_model.py, cornet_v4_eval.py, cornet_eval.py.
About 3-5 minutes per variant. Results are cached per variant, so it can be re-run safely.
Output: C:\cornet\runs\ablation_v4\ablation_v4_real.csv  and  ablation_v4_real_table.tex
"""
import os, sys, csv, json, time
import torch

import cornet_v4_model as cv
import cornet_eval as ce
import cornet_v4_ablation as ab
import cornet_v4_eval as ev

ce.cv = cv
ORDER = ["A0", "A1", "A2", "A3", "A4", "A0b"]


def evaluate(name):
    cfg = ab.setup(name)
    last = os.path.join(cfg.out_dir, "cornet_last.pt")
    hist_p = os.path.join(cfg.out_dir, "history.json")
    if not (os.path.isfile(os.path.join(cfg.out_dir, "DONE")) and os.path.isfile(last) and os.path.isfile(hist_p)):
        print(f"[real] {name}: not finished yet - skipped")
        return None
    cache = os.path.join(cfg.out_dir, "real_metrics_epoch50.json")
    if os.path.isfile(cache):
        print(f"[real] {name}: cached")
        return json.load(open(cache))
    row = json.load(open(hist_p))[-1]
    thr, img_thr = float(row["grip_thr"]), float(row["grip_img_thr"])
    device = cv.get_device()
    st = torch.load(last, map_location=device, weights_only=False)
    model = cv.CorNet(cfg).to(device); model.load_state_dict(st["model"]); model.eval()
    print(f"\n[real] {name} ({ab.VARIANTS[name][0]}) | epoch {st['epoch']} | pixel thr {thr} | image thr {img_thr:.4f}")
    out = dict(variant=name, description=ab.VARIANTS[name][0], epoch=st["epoch"], thr=thr, img_thr=img_thr)

    mf, ma, mgt = ce.comofod_items()
    load_m = lambda it, shape: (mgt[it["id"]]["src"], mgt[it["id"]]["tgt"])
    f, a = ce.run_dataset(f"CoMoFoD {name}", mf, ma, load_m, model, device, [thr])
    s = ce.summarise(f, [], thr, f"CoMoFoD {name}")
    im = ev.image_level([r["score"] for r in f], a, img_thr, f"CoMoFoD {name}")
    out["comofod"] = dict(f1=s["f1_union"], iou=s["iou"], src_f1=s["f1_src"], tgt_f1=s["f1_tgt"],
                          swapped=s["f1_swapped"], distinguished=s["distinguished"], n=s["n_forged"],
                          img_f1=im["f1"], auc=im["auc"], fpr=im["FPR"])

    cf, ca = ce.casia_items()
    load_c = lambda it, shape: ce.casia_gt(it["gt"], shape)
    f, a = ce.run_dataset(f"CASIA {name}", cf, ca, load_c, model, device, [thr])
    s = ce.summarise(f, [], thr, f"CASIA {name}")
    im = ev.image_level([r["score"] for r in f], a, img_thr, f"CASIA {name}")
    out["casia"] = dict(f1=s["f1_union"], iou=s["iou"], src_f1=s["f1_src"], tgt_f1=s["f1_tgt"],
                        swapped=s["f1_swapped"], distinguished=s["distinguished"], n=s["n_forged"],
                        img_f1=im["f1"], auc=im["auc"], fpr=im["FPR"])

    del model; torch.cuda.empty_cache()
    json.dump(out, open(cache, "w"), indent=1, default=float)
    return out


def write_outputs(rows):
    csv_p = os.path.join(ab.ROOT, "ablation_v4_real.csv")
    keys = ["f1", "iou", "src_f1", "tgt_f1", "distinguished", "img_f1", "auc", "fpr"]
    with open(csv_p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "description"] + [f"comofod_{k}" for k in keys] + [f"casia_{k}" for k in keys])
        for r in rows:
            w.writerow([r["variant"], r["description"]] + [r["comofod"][k] for k in keys] + [r["casia"][k] for k in keys])
    tex_p = os.path.join(ab.ROOT, "ablation_v4_real_table.tex")
    short = {"A0": "Full CorNet", "A1": "No correspondence graph", "A2": "Plain graph",
             "A3": "Matching loss, coarse grid only", "A4": "No matching-ranking loss", "A0b": "Full CorNet, second run"}
    L = [r"\begin{table*}[!t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Ablation study on real data (epoch-50 model of each variant, thresholds from the GRIP rule; "
         r"per-image averages). Dist.: images with $>$50 correct pixels in both source and target.}",
         r"\label{tab:ablation_real}",
         r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{ll" + "c" * 10 + "}", r"\hline",
         r" & & \multicolumn{5}{c}{CoMoFoD (200)} & \multicolumn{5}{c}{CASIA-CMFD (1{,}311)} \\",
         r" & Variant & $F_1$ & $F_1^{src}$ & $F_1^{tgt}$ & Dist. & AUC & $F_1$ & $F_1^{src}$ & $F_1^{tgt}$ & Dist. & AUC \\",
         r"\hline"]
    for r in rows:
        m, c = r["comofod"], r["casia"]
        L.append(f"{r['variant']} & {short[r['variant']]} & {m['f1']:.3f} & {m['src_f1']:.3f} & {m['tgt_f1']:.3f} & "
                 f"{m['distinguished']} & {m['auc']:.3f} & {c['f1']:.3f} & {c['src_f1']:.3f} & {c['tgt_f1']:.3f} & "
                 f"{c['distinguished']} & {c['auc']:.3f} \\\\")
        if r["variant"] in ("A0", "A4"):
            L.append(r"\hline")
    L += [r"\hline", r"\end{tabular}}", r"\end{table*}"]
    open(tex_p, "w").write("\n".join(L) + "\n")
    print(f"\n[real] saved {csv_p}\n[real] saved {tex_p}")
    print("\nvariant | CoMoFoD F1 / Src / Tgt / Dist / AUC | CASIA F1 / Src / Tgt / Dist / AUC")
    for r in rows:
        m, c = r["comofod"], r["casia"]
        print(f"{r['variant']:4s} | {m['f1']:.4f} / {m['src_f1']:.4f} / {m['tgt_f1']:.4f} / {m['distinguished']:3d} / "
              f"{m['auc']:.4f} | {c['f1']:.4f} / {c['src_f1']:.4f} / {c['tgt_f1']:.4f} / {c['distinguished']:4d} / {c['auc']:.4f}")


def main():
    if not os.path.isfile(os.path.join(ab.ROOT, "A0b", "DONE")) and "now" not in sys.argv:
        raise SystemExit("[real] A0b is still training. Run this after it has finished, so the GPU is free.\n"
                         "       (To evaluate the finished variants anyway: python -u cornet_v4_ablation_real.py now)")
    rows = [r for r in (evaluate(n) for n in ORDER) if r]
    if rows:
        write_outputs(rows)


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = False
    main()
