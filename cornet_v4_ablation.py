#!/usr/bin/env python
r"""
CorNet - ablation study under the v4 training protocol (run BEFORE the final 50-epoch v4 training).

Same protocol as cornet_v4_single.py, on a shorter budget that is identical for every variant:
    ImageNet initialisation, 50 epochs x 12,000 images per epoch
    (~3,966 BESTI from a 30-way systematic split + 6,000 generated copy-moves [1/3 big, 1/3 seamless,
     1/3 short; 30 % small] + 2,000 authentic COCO), AdamW 1e-4 / backbone 3e-5, cosine to 1e-7, seed 42.
    Checkpoint and thresholds chosen exactly as in v4: image threshold set on GRIP's originals (<= 10 % false
    alarms), GRIP F1 with missed detections counted as 0, synthetic (Src+Tgt)/2 >= 0.90 (if no epoch reaches it,
    the best GRIP epoch is used and marked).
Each selected checkpoint is then tested once on the BESTI test set (1,000 images).

Variants
    A0  Full CorNet (matching-ranking loss on the 16-px and 8-px grids)
    A1  No correspondence graph
    A2  Plain graph: graph kept, but w = 1, no displacement, no consistency loss, no pair/direction split
    A3  Matching loss on the 16-px grid only (as in the earlier model), everything else as A0
    A4  No matching-ranking loss (neither grid)
    A0b A0 again with another initialisation seed: run-to-run noise, the yardstick for small differences

Run (about 12-13 h per variant, about 3-3.5 days in total; resumes after a crash or restart):
    conda activate cornet
    cd C:\cornet
    run_v4_ablation_autorestart.bat
Only rebuild the table:   python -u cornet_v4_ablation.py table
Needs cornet_v4_model.py, cornet_v4_single.py, cornet_eval.py and GRIP in C:\cornet\data\Grip.
Output: C:\cornet\runs\ablation_v4\<variant>\  and  ablation_v4.csv / ablation_v4_table.tex
"""
import os, sys, csv, json, time
import torch

import cornet_v4_model as cv
import cornet_v4_single as v4

ROOT = r"C:\cornet\runs\ablation_v4"

VARIANTS = {
    "A0": ("Full CorNet", {}),
    "A1": ("No correspondence graph", dict(use_graph=False)),
    "A2": ("Plain graph (w = 1, no displacement, no consistency loss, single confidence)",
           dict(use_compat=0, use_disp=0, w_cons=0.0, use_pairdir=False)),
    "A3": ("Matching loss on the 16-px grid only (no 8-px matching loss)", dict(match64=0)),
    "A4": ("No matching-ranking loss", dict(w_match=0.0)),
    "A0b": ("Full CorNet, second run (other random initialisation)", {}),
}
# A0b repeats A0 with another initialisation seed (same data, same validation set) to measure run-to-run noise
INIT_SEED = {"A0b": 1234}

BUDGET = dict(EPOCHS=50, N_PARTS=30, N_GEN=6000, N_AUTH=2000)
BASE = dict(vars(v4.cfg))                      # the v4 settings, restored before every variant


def setup(name):
    for k, val in BASE.items():
        setattr(v4.cfg, k, val)
    for k, val in BUDGET.items():
        setattr(v4, k, val)
    v4.cfg.epochs, v4.cfg.patience = BUDGET["EPOCHS"], BUDGET["EPOCHS"]
    v4.cfg.n_gen, v4.cfg.n_auth = BUDGET["N_GEN"], BUDGET["N_AUTH"]
    v4.cfg.ckpt_every = 1000
    for k, val in VARIANTS[name][1].items():
        setattr(v4.cfg, k, val)
    v4.OUT_DIR = v4.cfg.out_dir = os.path.join(ROOT, name)
    os.makedirs(v4.OUT_DIR, exist_ok=True)
    return v4.cfg


def _besti_eval(name, cfg, ckpt_path, thr, tag):
    import cornet_eval as ce
    ce.cv = cv                                   # evaluation helpers use the v4 model file
    device = cv.get_device()
    st = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = cv.CorNet(cfg).to(device); model.load_state_dict(st["model"]); model.eval()
    forged, _ = ce.besti_items()
    load = lambda it, shape: cv.read_besti_mask(it["mask"], *shape)
    f, _ = ce.run_dataset(f"BESTI {name} {tag}", forged, [], load, model, device, [thr])
    s = ce.summarise(f, [], thr, f"BESTI {name} {tag}")
    del model; torch.cuda.empty_cache()
    return st, dict(precision=s["prec"], recall=s["rec"], f1=s["f1_union"], iou=s["iou"], src_f1=s["f1_src"],
                    tgt_f1=s["f1_tgt"], swapped=s["f1_swapped"], distinguished=int(s["distinguished"]))


def besti_test(name, cfg):
    """(1) checkpoint chosen by the GRIP rule, (2) the epoch-50 model (no checkpoint selection; threshold by the
    same GRIP rule at epoch 50). Both on the BESTI test set, cached."""
    out = {}
    path = os.path.join(cfg.out_dir, "besti_metrics.json")
    if os.path.isfile(path):
        out["selected"] = json.load(open(path))
    else:
        st = torch.load(os.path.join(cfg.out_dir, "cornet_best.pt"), map_location="cpu", weights_only=False)
        thr = float(st["thr"])
        _, m = _besti_eval(name, cfg, os.path.join(cfg.out_dir, "cornet_best.pt"), thr, "selected")
        r = dict(variant=name, description=VARIANTS[name][0], epoch=st["epoch"], thr=thr,
                 img_thr=st["img_thr"], fallback=bool(st.get("fallback", False)), grip_f1=st["grip_f1"],
                 grip_fa=st["grip_fa"], grip_tpr=st["grip_tpr"], synth=st["synth_score"], **m)
        json.dump(r, open(path, "w"), indent=1, default=float)
        out["selected"] = r
    path = os.path.join(cfg.out_dir, "besti_metrics_epoch50.json")
    if os.path.isfile(path):
        out["epoch50"] = json.load(open(path))
    else:
        hist = json.load(open(os.path.join(cfg.out_dir, "history.json")))
        row = hist[-1]
        thr = float(row["grip_thr"])
        st, m = _besti_eval(name, cfg, os.path.join(cfg.out_dir, "cornet_last.pt"), thr, "epoch50")
        r = dict(variant=name, description=VARIANTS[name][0], epoch=st["epoch"], thr=thr, img_thr=row["grip_img_thr"],
                 fallback=False, grip_f1=row["grip_f1"], grip_fa=row["grip_fa"], grip_tpr=row["grip_tpr"],
                 synth=row["synth_score"], **m)
        json.dump(r, open(path, "w"), indent=1, default=float)
        out["epoch50"] = r
    return out


def run_variant(name):
    cfg = setup(name)
    done = os.path.join(cfg.out_dir, "DONE")
    if os.path.isfile(done):
        print(f"[ablation-v4] {name} already finished - skipped")
        return
    print("\n" + "#" * 78 + f"\n# {name}: {VARIANTS[name][0]}\n# changes: {VARIANTS[name][1] or 'none'}"
          f"\n# output : {cfg.out_dir}\n" + "#" * 78, flush=True)
    init_seed = INIT_SEED.get(name, cfg.seed)
    cv.seed_all(init_seed)                     # cfg.seed (data split, validation set, epoch sampling) stays 42
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as fh:
        json.dump(dict(variant=name, description=VARIANTS[name][0], budget=BUDGET, init_seed=init_seed,
                       cfg=vars(cfg)), fh,
                  indent=1, default=str)
    if not v4.run_train_v4() or not os.path.isfile(os.path.join(cfg.out_dir, "cornet_best.pt")):
        raise SystemExit(f"[ablation-v4] {name}: no checkpoint selected - send me history.json")
    besti_test(name, cfg)
    open(done, "w").write(time.strftime("%Y-%m-%d %H:%M"))
    print(f"[ablation-v4] {name} finished {time.strftime('%d-%b %H:%M')}", flush=True)


def _table(kind, fname, caption_extra):
    rows = []
    for name in VARIANTS:
        p = os.path.join(ROOT, name, fname)
        if os.path.isfile(p):
            rows.append(json.load(open(p)))
    if not rows:
        return
    cols = ["variant", "precision", "recall", "f1", "iou", "src_f1", "tgt_f1", "distinguished",
            "grip_f1", "grip_tpr", "thr", "epoch"]
    print(f"\n=== {kind} ===\n" + " ".join(f"{c:>12}" for c in cols))
    for r in rows:
        print(" ".join(f"{r[c]:>12.4f}" if isinstance(r[c], float) else f"{str(r[c]):>12}" for c in cols)
              + ("   (fallback threshold/checkpoint)" if r.get("fallback") else ""))
    by = {r["variant"]: r for r in rows}
    if "A0" in by and "A0b" in by:
        print("run-to-run difference A0 vs A0b (treat smaller differences between variants as noise): " +
              " | ".join(f"{k} {abs(by['A0'][k] - by['A0b'][k]):.4f}" for k in ("f1", "iou", "src_f1", "tgt_f1", "grip_f1")))
    tag = "selected" if kind.startswith("checkpoint") else "epoch50"
    with open(os.path.join(ROOT, f"ablation_v4_{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    keys = ["precision", "recall", "f1", "iou", "src_f1", "tgt_f1", "distinguished", "grip_f1"]
    best = {k: max(r[k] for r in rows) for k in keys}
    best_det = max(r["grip_tpr"] for r in rows)
    cell = lambda r, k, fmt: (f"\\textbf{{{fmt.format(r[k])}}}" if r[k] == best[k] else fmt.format(r[k]))
    lines = [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
             r"\caption{Ablation study (" + caption_extra + r"). All variants share the same shortened training "
             r"schedule. Prec.--Dist.: BESTI test set (1{,}000 images, per-image averages; Dist.: images with $>$50 "
             r"correct pixels in both source and target). GRIP (validation): per-image $F_1$ on the 80 forged images and "
             r"detection rate (Det.), with the image threshold set so that at most 10\% of the 80 originals are "
             r"flagged. A0b repeats A0 with another random initialisation.}",
             r"\label{tab:ablation_" + tag + "}", r"\begin{tabular}{lp{2.8cm}ccccccccc}", r"\hline",
             r" & Variant & Prec. & Rec. & $F_1$ & IoU & $F_1^{src}$ & $F_1^{tgt}$ & Dist. & GRIP $F_1$ & GRIP Det. \\",
             r"\hline"]
    for r in rows:
        fa = f"{100 * r['grip_tpr']:.1f}\\%"
        fa = f"\\textbf{{{fa}}}" if r["grip_tpr"] == best_det else fa
        lines.append(f"{r['variant']} & {r['description']} & {cell(r, 'precision', '{:.4f}')} & "
                     f"{cell(r, 'recall', '{:.4f}')} & {cell(r, 'f1', '{:.4f}')} & {cell(r, 'iou', '{:.4f}')} & "
                     f"{cell(r, 'src_f1', '{:.4f}')} & {cell(r, 'tgt_f1', '{:.4f}')} & "
                     f"{cell(r, 'distinguished', '{:d}')} & {cell(r, 'grip_f1', '{:.4f}')} & {fa} \\\\")
        if r["variant"] in ("A0", "A4"):
            lines.append(r"\hline")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(ROOT, f"ablation_v4_{tag}_table.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def table():
    for name in VARIANTS:
        if not os.path.isfile(os.path.join(ROOT, name, "besti_metrics.json")):
            print(f"[ablation-v4] {name}: not finished yet - skipped")
    _table("checkpoint chosen by the GRIP rule", "besti_metrics.json", "checkpoint chosen on GRIP")
    _table("epoch-50 model (no checkpoint selection)", "besti_metrics_epoch50.json", "final epoch, no checkpoint selection")
    print(f"\n[ablation-v4] saved tables and csv files in {ROOT}")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    os.makedirs(ROOT, exist_ok=True)
    args = sys.argv[1:]
    if args == ["table"]:
        table(); sys.exit(0)
    for name in (args or list(VARIANTS)):
        run_variant(name)
    table()
