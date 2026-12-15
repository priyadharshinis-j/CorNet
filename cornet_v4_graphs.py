#!/usr/bin/env python
r"""
CorNet v4 - paper graphs from the FINAL run (CPU only, about 1 minute; safe to run while the ablation trains).
    conda activate cornet
    cd C:\cornet
    python -u cornet_v4_graphs.py
Reads files that already exist and writes PNG (300 dpi) + PDF to C:\cornet\runs\cornet_v4\graphs\ :
    fig_training_curves  training loss, GRIP validation (F1 + detection rate) and synthetic validation
                         (source / target F1) over the 50 epochs; the selected epoch is marked   (history.json)
    fig_f1_by_area       per-image F1 against the forged area (% of the image) on BESTI, CASIA, CoMoFoD and COVERAGE
                         (test_results\*_per_image.csv) - shows where the small-region weakness starts
    fig_f1_distribution  share of images per F1 range on the four test sets (same CSV files)
    fig_robustness_summary  CoMoFoD per-image F1 per attack level, all six attacks in one panel  (robustness.csv)
Every number comes from these files; nothing is typed in by hand. A graph whose input file is missing is skipped.
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = r"C:\cornet\runs\cornet_v4"
OUT = os.path.join(RUN, "graphs")
SYNTH_MIN = 0.90

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.linewidth": 0.6, "xtick.color": "#444", "ytick.color": "#444",
                     "axes.labelcolor": "#222", "legend.frameon": False, "savefig.dpi": 300})
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#8e5cc8"   # blue, orange, aqua, purple (fixed order)
GREY = "#777777"
GRID = dict(color="#e6e6e6", lw=0.5, zorder=0)
DATASETS = [("besti", "BESTI test", C1), ("casia", "CASIA-CMFD", C2), ("comofod", "CoMoFoD", C3),
            ("coverage", "COVERAGE", C4)]


def save(fig, name):
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"{name}.{ext}")
        try:
            fig.savefig(p, bbox_inches="tight")
        except OSError:                                    # file open in a viewer
            fig.savefig(p.replace(f".{ext}", f"_new.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"[graphs] saved {name}.png / .pdf")


def training_curves():
    p = os.path.join(RUN, "history.json")
    if not os.path.isfile(p):
        print(f"[graphs] {p} missing - training curves skipped"); return
    h = json.load(open(p))
    ep = np.array([r["epoch"] for r in h])
    loss = np.array([r["train_loss"] for r in h])
    gf1 = np.array([r.get("grip_f1", np.nan) for r in h], dtype=float)
    det = np.array([r.get("grip_tpr", np.nan) for r in h], dtype=float)
    src = np.array([r["SrcF1"] for r in h]); tgt = np.array([r["TgtF1"] for r in h])
    elig = np.array([bool(r.get("eligible")) for r in h])
    sel = int(ep[np.nanargmax(np.where(elig, gf1, -1))]) if elig.any() else None   # same rule as training
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.2))
    a = axs[0]
    a.plot(ep, loss, color=C1, lw=1.4); a.set_ylabel("Training loss"); a.set_title("(a) Training loss", fontsize=8)
    a = axs[1]
    a.plot(ep, gf1, color=C2, lw=1.4, label="GRIP $F_1$")
    a.plot(ep, det, color=C3, lw=1.4, ls="--", label="GRIP detection rate")
    a.scatter(ep[elig], gf1[elig], s=9, color=C2, zorder=4, label="eligible epoch")
    a.scatter(ep[~elig], gf1[~elig], s=9, facecolor="white", edgecolor=C2, zorder=4, label="not eligible")
    a.set_ylim(0, 1); a.set_title("(b) Real-image validation (GRIP)", fontsize=8)
    a.legend(fontsize=6, loc="lower right")
    a = axs[2]
    a.plot(ep, src, color=C1, lw=1.4, label="Source $F_1$")
    a.plot(ep, tgt, color=C4, lw=1.4, label="Target $F_1$")
    a.plot(ep, (src + tgt) / 2, color=GREY, lw=1.0, ls=":", label="(Src+Tgt)/2")
    a.axhline(SYNTH_MIN, color=GREY, lw=0.8, ls="--", label=f"eligibility floor ({SYNTH_MIN:.2f})")
    a.set_ylim(min(0.7, np.nanmin(src) - 0.02), 1.0); a.set_title("(c) Synthetic validation", fontsize=8)
    a.legend(fontsize=6, loc="lower right")
    for a in axs:
        a.set_xlabel("Epoch"); a.grid(**GRID)
        if sel is not None:
            a.axvline(sel, color="#222", lw=0.8, ls="--", zorder=1)
    if sel is not None:
        axs[1].text(sel, 0.97, f" selected: epoch {sel}", fontsize=6, va="top")
    fig.tight_layout(); save(fig, "fig_training_curves")
    print(f"[graphs] selected epoch by the GRIP rule: {sel}")


def load_csvs():
    d = {}
    for key, name, col in DATASETS:
        p = os.path.join(RUN, "test_results", f"{key}_per_image.csv")
        if os.path.isfile(p):
            d[key] = pd.read_csv(p)
        else:
            print(f"[graphs] {p} missing - {name} left out")
    return d


def f1_by_area(d):
    if not d:
        return
    edges = [0, 1, 2, 5, 10, 20, 100]
    labels = ["<1", "1–2", "2–5", "5–10", "10–20", "≥20"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(labels))
    rows = []
    for key, name, col in DATASETS:
        if key not in d:
            continue
        g = d[key].groupby(pd.cut(d[key]["area_pct"], edges, right=False), observed=False)
        m, n = g["f1_union"].mean().values, g.size().values
        m = np.where(n >= 5, m, np.nan)                       # bins with fewer than 5 images are not drawn
        ax.plot(x, m, marker="o", ms=3.5, lw=1.4, color=col, label=name)
        rows.append((name, n))
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("Forged area (% of the image)"); ax.set_ylabel("Mean per-image $F_1$")
    ax.set_ylim(0, 1); ax.grid(**GRID); ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout(); save(fig, "fig_f1_by_area")
    print("[graphs] images per area bin (" + ", ".join(labels) + "):")
    for name, n in rows:
        print(f"    {name:<12} " + "  ".join(f"{v:>4d}" for v in n))


def f1_distribution(d):
    if not d:
        return
    edges = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    labels = ["0–0.1", "0.1–0.3", "0.3–0.5", "0.5–0.7", "0.7–0.9", "0.9–1"]
    keys = [k for k, _, _ in DATASETS if k in d]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(labels)); w = 0.8 / len(keys)
    for k, (key, name, col) in enumerate([t for t in DATASETS if t[0] in d]):
        share = np.histogram(d[key]["f1_union"].clip(0, 1), bins=edges)[0] / len(d[key])
        ax.bar(x + (k - (len(keys) - 1) / 2) * w, 100 * share, w * 0.92, color=col, label=f"{name} (n={len(d[key])})",
               zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("Per-image $F_1$"); ax.set_ylabel("Images (%)")
    ax.grid(axis="y", **GRID); ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout(); save(fig, "fig_f1_distribution")


def robustness_summary():
    p = os.path.join(RUN, "robustness", "robustness.csv")
    if not os.path.isfile(p):
        print(f"[graphs] {p} missing - robustness summary skipped"); return
    r = pd.read_csv(p)
    clean = float(r.loc[r["attack"] == "clean", "f1"].iloc[0])
    fams = [("JC", "JPEG"), ("IB", "Blur"), ("NA", "Noise"), ("BC", "Brightness"), ("CA", "Contrast"),
            ("CR", "Colour red.")]
    cols = [C1, C2, C3, C4, "#c0392b", GREY]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for (code, name), col in zip(fams, cols):
        s = r[r["attack"].str.startswith(f"F_{code}")].copy()
        if s.empty:
            continue
        s["lvl"] = s["attack"].str[4:].astype(int)
        s = s.sort_values("lvl")
        ax.plot(s["lvl"], s["f1"], marker="o", ms=3, lw=1.2, color=col, label=name)
    ax.axhline(clean, color="#222", lw=0.8, ls="--", label="no attack")
    ax.set_xlabel("Attack level (CoMoFoD index)"); ax.set_ylabel("Mean per-image $F_1$")
    ax.set_ylim(0, 1); ax.set_xticks(range(1, 10)); ax.grid(**GRID)
    ax.legend(fontsize=6, ncol=2, loc="upper right")
    fig.tight_layout(); save(fig, "fig_robustness_summary")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    training_curves()
    d = load_csvs()
    f1_by_area(d)
    f1_distribution(d)
    robustness_summary()
    print(f"[graphs] done -> {OUT}")
