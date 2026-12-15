#!/usr/bin/env python
r"""
CorNet v4 - qualitative figures for the paper, with the FINAL model (no training, about 15 minutes).
    conda activate cornet
    cd C:\cornet
    python -u cornet_v4_qualitative.py
Needs cornet_v4_model.py and cornet_eval.py in the same folder.
Model and pixel threshold: cornet_best.pt (chosen on GRIP), exactly as in the final test. No example is hand-picked:
every row is chosen by a fixed rule (percentiles of the per-image F1, or detected / missed), listed in chosen.csv.

Figures (PNG at 300 dpi + PDF) in  C:\cornet\runs\cornet_v4\qualitative :
  fig_besti.*     BESTI test: best / very good / typical / harder / hard / failure (percentiles of F1)
  fig_multi.*     BESTI images with 3+ target regions: best / average / weak
  fig_small.*     BESTI images with forged area < 1 %: best / average / weak
  fig_failures.*  the 4 worst BESTI images
  fig_casia.*     CASIA-CMFD: 3 detected (F1 > 0.5, best first) + 3 typical (median) + 3 missed (largest regions with F1 < 0.05)
  fig_comofod.*   CoMoFoD: detected and missed (one example per scene)
  fig_coverage.*  COVERAGE: detected and missed
  fig_genuine.*   authentic CoMoFoD photos with the strongest natural repetition: does CorNet stay silent?
  fig_genuine_coverage.*  COVERAGE originals (similar but genuine objects) with the highest and lowest image scores
Columns: image | ground truth | CorNet masks | correspondences kept by the graph.
Colours: green = source, red = target. In the last column each line joins a source cell to its target cell;
line colour = pair confidence (yellow = high, dark = low).
"""
import os, csv, time
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

import cornet_v4_model as cv
import cornet_eval as ce
ce.cv = cv

# ----------------------------- settings ---------------------------------------
CKPT = r"C:\cornet\runs\cornet_v4\cornet_best.pt"
OUT = os.path.join(os.path.dirname(CKPT), "qualitative")
N_LINES = 25            # correspondences drawn per image
# -------------------------------------------------------------------------------


def f1(p, g):
    tp = np.logical_and(p, g).sum(); fp = np.logical_and(p, ~g).sum(); fn = np.logical_and(~p, g).sum()
    return 1.0 if tp + fp + fn == 0 else float(2 * tp / (2 * tp + fp + fn))


def overlay(img, src, tgt, a=0.55):
    o = img.astype(np.float32) * 0.85
    o[src] = (1 - a) * o[src] + a * np.array([0, 200, 0])
    o[tgt] = (1 - a) * o[tgt] + a * np.array([230, 0, 0])
    for m, c in ((src, (0, 255, 0)), (tgt, (255, 0, 0))):
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        o = np.ascontiguousarray(o)
        cv2.drawContours(o, cnts, -1, c, 2)
    return np.clip(o, 0, 255).astype(np.uint8)


@torch.no_grad()
def infer(model, img, device, thr):
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        out = model(x)
    p = torch.sigmoid(out["logits"].float())[0].cpu().numpy()
    res = dict(ps=p[0] >= thr, pt=p[1] >= thr)
    if "pq" in out:
        res.update(pq=out["pq"][0].float().cpu().numpy(), src=out["src"][0].cpu().numpy(),
                   dst=out["dst"][0].cpu().numpy(),
                   dq=torch.sigmoid(out["dir_logit"][0].float()).cpu().numpy() if "dir_logit" in out else None)
    return res


def corr_lines(r, g, cell):
    """Top correspondences as (x0,y0,x1,y1,conf); oriented source -> target with the direction head."""
    if "pq" not in r:
        return []
    order = np.argsort(-r["pq"])
    seen, lines = set(), []
    for n in order:
        i, j = int(r["src"][n]), int(r["dst"][n])
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        if r["dq"] is not None and r["dq"][n] < 0.5:
            i, j = j, i
        ci = ((i % g + 0.5) * cell, (i // g + 0.5) * cell)
        cj = ((j % g + 0.5) * cell, (j // g + 0.5) * cell)
        lines.append((*ci, *cj, float(r["pq"][n])))
        if len(lines) >= N_LINES:
            break
    return lines


def draw_row(axes, img, gs, gt, r, label, lines, compact=False):
    pan = [img, overlay(img, gs, gt), overlay(img, r["ps"], r["pt"]), (img * 0.55).astype(np.uint8)]
    show = [pan[0], pan[3]] if compact else pan
    for ax, p in zip(axes, show):
        ax.imshow(p); ax.set_xticks([]); ax.set_yticks([])
    ax = axes[-1]
    for x0, y0, x1, y1, c in sorted(lines, key=lambda t: t[4]):
        col = cm.plasma(c)
        ax.plot([x0, x1], [y0, y1], color=col, lw=1.2, alpha=0.9)
        ax.plot(x0, y0, "o", ms=3, color=(0, 0.9, 0)); ax.plot(x1, y1, "o", ms=3, color=(0.95, 0, 0))
    H, W = img.shape[:2]
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    axes[0].set_ylabel(label, fontsize=7)
    return pan


def save_fig(rows, name, titles=("Image", "Ground truth", "CorNet", "Correspondences"), compact=False):
    n = len(rows)
    if compact:
        titles = ("Authentic image", "Correspondences")
    nc = len(titles)
    fig, axs = plt.subplots(n, nc, figsize=(2 * nc if nc == 4 else 4.6, 2.05 * n))
    axs = np.atleast_2d(axs)
    pdir = os.path.join(OUT, "panels"); os.makedirs(pdir, exist_ok=True)
    for k, (img, gs, gt, r, label, tag) in enumerate(rows):
        pan = draw_row(axs[k], img, gs, gt, r, label, corr_lines(r, 32, 16), compact)
        for c, p in enumerate(pan[:3]):
            cv2.imwrite(os.path.join(pdir, f"{name}_{tag}_{c}.png"), cv2.cvtColor(p, cv2.COLOR_RGB2BGR))
    for c, t in enumerate(titles):
        axs[0, c].set_title(t, fontsize=9)
    sm = cm.ScalarMappable(cmap="plasma"); sm.set_array([0, 1])
    fig.subplots_adjust(left=0.07 if nc == 4 else 0.12, right=0.9 if nc == 4 else 0.84, wspace=0.04, hspace=0.06)
    cb = fig.colorbar(sm, cax=fig.add_axes([0.915 if nc == 4 else 0.86, 0.35, 0.012 if nc == 4 else 0.025, 0.3]))
    cb.set_label("pair confidence", fontsize=7); cb.ax.tick_params(labelsize=6)
    for ext in ("png", "pdf"):
        path = os.path.join(OUT, f"{name}.{ext}")
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight")
        except OSError:                                  # file open in a viewer (Windows locks it)
            path = os.path.join(OUT, f"{name}_{time.strftime('%H%M%S')}.{ext}")
            fig.savefig(path, dpi=300, bbox_inches="tight")
            print(f"[qual][WARN] {name}.{ext} is open in another program - saved as {os.path.basename(path)}")
    plt.close(fig)
    print(f"[qual] saved {os.path.join(OUT, name)}.png / .pdf")


def ncomp(m, min_px=30):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= min_px).sum())


def bwa(group):
    """best / average (closest to the mean) / worst of a list of (f1, k)."""
    if len(group) < 3:
        return []
    g = sorted(group)
    mean = np.mean([x[0] for x in g])
    avg = min(g[1:-1], key=lambda x: abs(x[0] - mean))
    weak = g[int(0.1 * (len(g) - 1))]
    return [("best", g[-1]), ("average", avg), ("weak (10th pct)", weak)]


def resize512(img):
    if img.shape[:2] != (512, 512):
        img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA if max(img.shape[:2]) > 512 else cv2.INTER_LINEAR)
    return img


def m512(m):
    return cv2.resize(m.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0


def real_dataset_figure(model, thr, device, items, load, name, title, chosen, n_typical=3):
    """items: list of dicts with 'img' (+ gt keys); load(it, shape) -> (src, tgt) at original size."""
    res = []
    for it in items:
        img0 = cv.read_rgb(it["img"])
        s0, t0 = load(it, img0.shape[:2])
        img, s, t = resize512(img0), m512(s0), m512(t0)
        r = infer(model, img, device, thr)
        res.append((f1(r["ps"] | r["pt"], s | t), int((s | t).sum()), it))
    hits = sorted([x for x in res if x[0] > 0.5], key=lambda x: -x[0])[:3]
    srt = sorted(res, key=lambda x: x[0])
    mid = len(srt) // 2
    typ = srt[max(mid - n_typical // 2, 0): max(mid - n_typical // 2, 0) + n_typical] if name == "fig_casia" else []
    miss = sorted([x for x in res if x[0] < 0.05], key=lambda x: -x[1])[:3]
    rows = []
    for tag, group in (("detected", hits), ("typical", typ), ("missed", miss)):
        for sc, _, it in group:
            img0 = cv.read_rgb(it["img"])
            s0, t0 = load(it, img0.shape[:2])
            img, s, t = resize512(img0), m512(s0), m512(t0)
            r = infer(model, img, device, thr)
            lab = str(it.get("id", ""))[:14]
            rows.append((img, s, t, r, f"{lab}\n{tag}, F1 {sc:.2f}", f"{tag}_{lab}"))
            chosen.append(dict(figure=name, case=tag, index=lab, file=os.path.basename(it["img"]), f1=round(sc, 4)))
    if rows:
        save_fig(rows, name)
    print(f"[qual] {title}: {len(res)} images | F1>0.5: {sum(x[0] > 0.5 for x in res)} | F1<0.05: {sum(x[0] < 0.05 for x in res)}")


def main():
    os.makedirs(OUT, exist_ok=True)
    cfg = cv.cfg
    device = cv.get_device()
    st = torch.load(CKPT, map_location=device, weights_only=False)
    for k, v in st.get("cfg", {}).items():                  # same switches as in training (match64 etc.)
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    model = cv.CorNet(cfg).to(device); model.load_state_dict(st["model"]); model.eval()
    thr = float(st["thr"])
    print(f"[qual] {CKPT} (epoch {st.get('epoch')}) | threshold {thr:.2f}")
    chosen = []

    # ---------------- BESTI test ----------------
    _, te = cv.besti_lists(cv.BESTI)
    scores, stats = [], []
    for k, it in enumerate(te):
        img = cv.read_rgb(it["path"])
        if img.shape[:2] != (512, 512):
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        s, t = cv.read_besti_mask(it["mask"], 512, 512)
        r = infer(model, img, device, thr)
        sc = f1(r["ps"] | r["pt"], s | t)
        scores.append((sc, k))
        stats.append(dict(index=k, file=os.path.basename(it["path"]), f1_union=round(sc, 4),
                          f1_src=round(f1(r["ps"], s), 4), f1_tgt=round(f1(r["pt"], t), 4),
                          n_src=ncomp(s), n_tgt=ncomp(t), n_tgt_big=ncomp(t, 400),
                          area_pct=round(100 * (s | t).mean(), 3), tgt_pct=round(100 * t.mean(), 3),
                          scale=round(float(np.sqrt(t.sum() / max(s.sum(), 1))), 2)))
        if (k + 1) % 250 == 0:
            print(f"[qual] BESTI {k + 1}/{len(te)}")
    scores.sort()
    n = len(scores)
    picks = [("best", scores[-1]), ("very good", scores[int(0.9 * n)]), ("typical", scores[n // 2]),
             ("harder", scores[int(0.25 * n)]), ("hard", scores[int(0.05 * n)]), ("failure", scores[0])]
    rows = []
    for name, (sc, k) in picks:
        it = te[k]
        img = cv.read_rgb(it["path"])
        if img.shape[:2] != (512, 512):
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        s, t = cv.read_besti_mask(it["mask"], 512, 512)
        r = infer(model, img, device, thr)
        rows.append((img, s, t, r, f"{name}\nF1 {sc:.2f}", f"{name.replace(' ', '_')}_{k}"))
        chosen.append(dict(figure="besti", case=name, index=k, file=os.path.basename(it["path"]), f1=round(sc, 4)))
    save_fig(rows, "fig_besti")

    def load_besti(k):
        it = te[k]
        img = cv.read_rgb(it["path"])
        if img.shape[:2] != (512, 512):
            img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        s, t = cv.read_besti_mask(it["mask"], 512, 512)
        return img, s, t

    with open(os.path.join(OUT, "besti_per_image.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(stats[0].keys())); wr.writeheader(); wr.writerows(stats)
    print("\n[qual] BESTI test - per-image F1 (union / source / target) by group")
    groups = [("1 target region", lambda x: x["n_tgt_big"] <= 1),
              ("2 target regions", lambda x: x["n_tgt_big"] == 2),
              ("3+ target regions", lambda x: x["n_tgt_big"] >= 3),
              ("forged area < 1%", lambda x: x["area_pct"] < 1),
              ("forged area 1-5%", lambda x: 1 <= x["area_pct"] < 5),
              ("forged area 5-15%", lambda x: 5 <= x["area_pct"] < 15),
              ("forged area >= 15%", lambda x: x["area_pct"] >= 15),
              ("target scaled down (<0.7x)", lambda x: x["scale"] < 0.7),
              ("target about same size", lambda x: 0.7 <= x["scale"] <= 1.4),
              ("target scaled up (>1.4x)", lambda x: x["scale"] > 1.4)]
    for name, fn in groups:
        g = [x for x in stats if fn(x)]
        if g:
            print(f"   {name:<28} n={len(g):4d}  F1 {np.mean([x['f1_union'] for x in g]):.3f} | "
                  f"src {np.mean([x['f1_src'] for x in g]):.3f} | tgt {np.mean([x['f1_tgt'] for x in g]):.3f}")

    for fname, cond, title in (("fig_multi", lambda x: x["n_tgt_big"] >= 3, "multiple copies"),
                               ("fig_small", lambda x: x["area_pct"] < 1, "small region")):
        grp = [(x["f1_union"], x["index"]) for x in stats if cond(x)]
        rows = []
        for case, (sc, k) in bwa(grp):
            img, s, t = load_besti(k)
            r = infer(model, img, device, thr)
            nt = ncomp(t, 400)
            rows.append((img, s, t, r, f"{title}: {case}\n{nt} targets, F1 {sc:.2f}", f"{case.split()[0]}_{k}"))
            chosen.append(dict(figure=fname, case=case, index=k, file=os.path.basename(te[k]["path"]), f1=round(sc, 4)))
        if rows:
            save_fig(rows, fname)
            print(f"   ({fname}: chosen from {len(grp)} images)")

    rows = []
    for sc, k in scores[:4]:
        img, s, t = load_besti(k)
        r = infer(model, img, device, thr)
        x = stats[k]
        rows.append((img, s, t, r, f"F1 {sc:.2f}, tgt {x['tgt_pct']:.2f}%\nscale x{x['scale']:.2f}", f"fail_{k}"))
        chosen.append(dict(figure="fig_failures", case="failure", index=k, file=os.path.basename(te[k]["path"]), f1=round(sc, 4)))
    save_fig(rows, "fig_failures")

    # ---------------- CoMoFoD ----------------
    files = cv.index_dataset(cfg.root)
    if files:
        gt, infos = cv.build_gt(files, cfg, verbose=False)
        res = []
        for i in sorted(files):
            img = cv.read_rgb(files[i]["F"])
            if img.shape[:2] != (512, 512):
                img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
            g = gt[i]
            s = cv2.resize(g["src"].astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
            t = cv2.resize(g["tgt"].astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
            r = infer(model, img, device, thr)
            res.append((f1(r["ps"] | r["pt"], s | t), int((s | t).sum()), i))
        thumbs = {i: cv2.resize(cv.read_rgb(files[i]["O"]), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
                  for i in files}
        def distinct(cands, n):                        # CoMoFoD reuses photos: one example per scene
            out = []
            for c in cands:
                if all(np.abs(thumbs[c[2]] - thumbs[o[2]]).mean() > 12 for o in out):
                    out.append(c)
                if len(out) == n:
                    break
            return out
        hits = distinct(sorted([x for x in res if x[0] > 0.5], reverse=True), 3)
        miss = distinct(sorted([x for x in res if x[0] < 0.05], key=lambda x: -x[1]), 3)
        rows = []
        for tag, group in (("detected", hits), ("missed", miss)):
            for sc, _, i in group:
                img = cv.read_rgb(files[i]["F"])
                if img.shape[:2] != (512, 512):
                    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
                g = gt[i]
                s = cv2.resize(g["src"].astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                t = cv2.resize(g["tgt"].astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST) > 0
                r = infer(model, img, device, thr)
                rows.append((img, s, t, r, f"{i:03d} {infos[i]['category'][:5]}\n{tag}, F1 {sc:.2f}", f"{tag}_{i:03d}"))
                chosen.append(dict(figure="comofod", case=tag, index=i, file=os.path.basename(files[i]["F"]), f1=round(sc, 4)))
        if rows:
            save_fig(rows, "fig_comofod")

        # ---------------- similar-but-genuine: authentic photos with strong natural repetition ----------------
        rep_scores = []
        for i in sorted(files):
            img = cv.read_rgb(files[i]["O"])
            if img.shape[:2] != (512, 512):
                img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
            with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x)
            sim = out["sim32"][0].float().masked_fill(out["inv32"], -2).max(-1).values
            rep_scores.append((float(sim.mean()), i))
        rows = []
        for sc, _, i in distinct([(v, 0, i) for v, i in sorted(rep_scores, reverse=True)], 4):
            img = cv.read_rgb(files[i]["O"])
            if img.shape[:2] != (512, 512):
                img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
            r = infer(model, img, device, thr)
            z = np.zeros((512, 512), bool)
            fa = 100 * (r["ps"] | r["pt"]).mean()
            rows.append((img, z, z, r, f"{i:03d} authentic\nflagged {fa:.1f}% px", f"genuine_{i:03d}"))
            chosen.append(dict(figure="fig_genuine", case="authentic", index=i, file=os.path.basename(files[i]["O"]), f1=f"{fa:.2f}% flagged"))
        if rows:
            save_fig(rows, "fig_genuine", compact=True)

    else:
        print(f"[qual] no CoMoFoD images under {cfg.root} - CoMoFoD figures skipped")

    # ---------------- CASIA-CMFD and COVERAGE (real copy-moves) ----------------
    try:
        cf, _ = ce.casia_items()
        real_dataset_figure(model, thr, device, cf, lambda it, sh: ce.casia_gt(it["gt"], sh), "fig_casia",
                            "CASIA-CMFD", chosen)
    except SystemExit as ex:
        print(f"[qual] CASIA skipped: {ex}")
    try:
        vf, va = ce.coverage_items()
        load_v = lambda it, sh: (ce.read_bin(it["copy"], sh), ce.read_bin(it["forged"], sh))
        real_dataset_figure(model, thr, device, vf, load_v, "fig_coverage", "COVERAGE", chosen)
        img_thr = float(st["img_thr"])
        sc = sorted(((ce.predict(model, cv.read_rgb(p), device)[1], p) for p in va), key=lambda x: -x[0])
        rows = []
        for v, p in sc[:3] + sc[-1:]:
            img = resize512(cv.read_rgb(p)); r = infer(model, img, device, thr); z = np.zeros((512, 512), bool)
            verdict = "flagged" if v >= img_thr else "not flagged"
            rows.append((img, z, z, r, f"{os.path.basename(p)} genuine\nscore {v:.2f}, {verdict}", f"covgen_{os.path.basename(p)}"))
            chosen.append(dict(figure="fig_genuine_coverage", case=verdict, index=os.path.basename(p),
                               file=os.path.basename(p), f1=f"score {v:.3f}"))
        save_fig(rows, "fig_genuine_coverage", compact=True)
    except SystemExit as ex:
        print(f"[qual] COVERAGE skipped: {ex}")

    with open(os.path.join(OUT, "chosen.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["figure", "case", "index", "file", "f1"]); wr.writeheader(); wr.writerows(chosen)
    print(f"[qual] done -> {OUT}")


if __name__ == "__main__":
    main()
