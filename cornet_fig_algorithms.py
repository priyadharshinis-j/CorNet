r"""Module diagrams for Algorithm 1 (graph construction) and Algorithm 2 (pair-direction scoring).
Run:  conda activate cornet
      cd C:\cornet
      python cornet_fig_algorithms.py
Output: C:\cornet\graphs\fig_alg1_graph.png/.pdf and fig_alg2_pairdir.png/.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7.5})
SRC, TGT, EDGE, BOX, INK, MUTED = "#2f6db5", "#d9822b", "#555555", "#f2f2f2", "#1a1a1a", "#777777"
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "graphs") + os.sep


def box(ax, x, y, w, h, fc=BOX, ec="#888888", lw=0.7, r=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=1))


def arrow(ax, p, q, c=INK, lw=0.9, ls="-", ms=7, z=4, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw,
                                 linestyle=ls, zorder=z, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


def grid(ax, x0, y0, n, s, lw=0.35):
    for k in range(n + 1):
        ax.plot([x0, x0 + n * s], [y0 + k * s, y0 + k * s], color="#c8c8c8", lw=lw, zorder=1)
        ax.plot([x0 + k * s, x0 + k * s], [y0, y0 + n * s], color="#c8c8c8", lw=lw, zorder=1)


def cell(ax, x0, y0, s, c, r, fc, ec=None, alpha=1.0, z=2):
    ax.add_patch(Rectangle((x0 + c * s, y0 + r * s), s, s, fc=fc, ec=ec or fc, lw=0.5, alpha=alpha, zorder=z))


def ctr(x0, y0, s, c, r):
    return (x0 + (c + 0.5) * s, y0 + (r + 0.5) * s)


def new_fig(w, h, W, H):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(OUT + name + ".png", dpi=600); fig.savefig(OUT + name + ".pdf"); plt.close(fig)


# ---------------------------------------------------------------- Algorithm 1
def fig_graph():
    W, H = 143.2, 52
    fig, ax = new_fig(7.16, 7.16 * H / W, W, H)
    pw, top = 33.0, 47.5
    xs = [1.0, 36.6, 72.2, 107.8]
    titles = ["(a) Candidate selection", "(b) Correspondence nodes",
              "(c) Typed compatibility edges", "(d) Weights and neighbourhood"]
    for x, t in zip(xs, titles):
        box(ax, x, 1.0, pw, 49.5, fc="white", ec="#9a9a9a")
        ax.text(x + pw / 2, top + 0.6, t, ha="center", va="center", fontsize=8, weight="bold")
    for i in range(3):
        arrow(ax, (xs[i] + pw + 0.3, 26), (xs[i + 1] - 0.3, 26), ms=8, lw=1.0)

    # (a) coarse grid, region i, exclusion zone, top-K candidates
    x0, y0, n, s = 6.0, 17.0, 8, 2.9
    for c in range(1, 4):
        for r in range(4, 7):
            cell(ax, x0, y0, s, c, r, "#e4e4e4")
    cell(ax, x0, y0, s, 2, 5, SRC)
    for c, r in [(5, 2), (6, 2), (5, 1), (6, 1), (4, 0), (7, 5)]:
        cell(ax, x0, y0, s, c, r, "white", ec=TGT, z=2)
        ax.add_patch(Circle(ctr(x0, y0, s, c, r), 0.55, fc=TGT, ec="none", zorder=3))
    grid(ax, x0, y0, n, s)
    pi = ctr(x0, y0, s, 2, 5)
    for c, r in [(5, 2), (6, 1), (7, 5)]:
        arrow(ax, pi, ctr(x0, y0, s, c, r), c=TGT, lw=0.6, ms=5)
    ax.text(pi[0], pi[1], r"$i$", color="white", ha="center", va="center", fontsize=7.5, zorder=5)
    ax.text(x0 + n * s / 2, y0 - 2.2, r"coarse grid $g\times g$ ($g=32$, $N=1024$)", ha="center", fontsize=7)
    ax.text(x0 + n * s / 2, 11.0, r"$\mathcal{C}_i=\mathrm{top}\text{-}K_{\,j\in\mathcal{A}_i}\,S_{ij}$,  $K=16$",
            ha="center", fontsize=7.5)
    ax.add_patch(Rectangle((3.4, 4.6), 1.6, 1.6, fc="#e4e4e4", ec="none"))
    ax.text(5.6, 5.4, r"excluded: closer than $\delta_{\min}=32$ px", va="center", fontsize=6.6)
    ax.add_patch(Circle((4.2, 2.9), 0.55, fc=TGT, ec="none"))
    ax.text(5.6, 2.9, r"candidate $j$ (admissible set $\mathcal{A}_i$)", va="center", fontsize=6.6)

    # (b) one ordered node and its state
    bx = xs[1]
    x0, y0, s = bx + 7.05, 24.0, 2.7
    grid(ax, x0, y0, 7, s)
    cell(ax, x0, y0, s, 1, 5, SRC); cell(ax, x0, y0, s, 5, 1, TGT)
    pa, pb = ctr(x0, y0, s, 1, 5), ctr(x0, y0, s, 5, 1)
    arrow(ax, pa, pb, c=INK, lw=1.1, ms=7)
    ax.text(pa[0], pa[1], r"$i$", color="white", ha="center", va="center", zorder=5)
    ax.text(pb[0], pb[1], r"$j$", color="white", ha="center", va="center", zorder=5)
    ax.text((pa[0] + pb[0]) / 2 + 0.8, (pa[1] + pb[1]) / 2 + 1.4, r"$\mathbf{d}_a=\mathbf{p}_j-\mathbf{p}_i$",
            fontsize=7, ha="left")
    ax.text(bx + pw / 2, 20.8, r"node $a=(i,j)$: ordered pair", ha="center", fontsize=7.5)
    box(ax, bx + 2.0, 9.8, pw - 4.0, 8.2, fc=BOX)
    ax.text(bx + pw / 2, 15.6, r"$\mathbf{h}^{(0)}_a=\mathrm{MLP}_v([\,\mathbf{u}_i\,\|\,\mathbf{u}_j\,\|\,\mathbf{d}_a/g\,\|\,S_{ij}])$",
            ha="center", fontsize=7.3)
    ax.text(bx + pw / 2, 11.9, r"$\mathbf{u}_i$: matching + noise features of $i$", ha="center", fontsize=6.6, color=MUTED)
    ax.text(bx + pw / 2, 5.6, r"$|\mathcal{V}|=NK=16{,}384$ nodes", ha="center", fontsize=7.5)
    ax.text(bx + pw / 2, 2.8, r"$(j,i)$ is a separate node", ha="center", fontsize=6.6, color=MUTED)

    # (c) four edge types: node a solid, node b dashed
    cx = xs[2]
    cells = [(cx + 1.5, 26.0, "Shared first", r"$k=i$", "+1"),
             (cx + 17.5, 26.0, "Parallel", r"$k\in\mathcal{N}(i)$", "+1"),
             (cx + 1.5, 3.5, "Chain", r"$k=j$", "+1"),
             (cx + 17.5, 3.5, "Reversed", r"$k\in\mathcal{N}(j)$", "-1")]
    geo = {"Shared first": [((1.5, 4.5), (11.0, 9.0)), ((1.5, 4.5), (12.0, 7.5))],
           "Parallel": [((1.5, 5.5), (10.5, 10.0)), ((2.5, 3.0), (11.5, 7.5))],
           "Chain": [((1.0, 3.0), (6.5, 7.0)), ((6.5, 7.0), (12.0, 11.0))],
           "Reversed": [((1.5, 4.0), (11.0, 9.5)), ((11.8, 8.0), (2.3, 2.5))]}
    for x, y, name, cond, eps in cells:
        box(ax, x, y, 14.0, 17.4, fc="#fafafa", ec="#c8c8c8", r=0.4)
        ax.text(x + 7.0, y + 15.7, name, ha="center", fontsize=7.3, weight="bold")
        (a0, a1), (b0, b1) = geo[name]
        oy = y + 2.0
        arrow(ax, (x + a0[0], oy + a0[1]), (x + a1[0], oy + a1[1]), c=INK, lw=1.0, ms=6)
        arrow(ax, (x + b0[0], oy + b0[1]), (x + b1[0], oy + b1[1]), c=EDGE, lw=0.9, ms=6, ls=(0, (3, 1.6)))
        ax.text(x + 7.0, y + 1.3, cond + r"$,\ \ \epsilon_{ab}=" + eps + "$", ha="center", fontsize=6.6)
    ax.plot([cx + 6.0, cx + 9.0], [47.5 - 3.6, 47.5 - 3.6], alpha=0)  # spacer
    ax.text(cx + pw / 2, 23.0, r"$a=(i,j)$ solid,  $b=(k,l)$ dashed", ha="center", fontsize=6.6, color=MUTED)

    # (d) weights, top-M, self-loop
    dx = xs[3]
    box(ax, dx + 1.6, 32.6, pw - 3.2, 11.2, fc=BOX)
    ax.text(dx + pw / 2, 38.9, r"$w_{ab}=\exp\left(-\dfrac{\|\mathbf{d}_a-\epsilon_{ab}\mathbf{d}_b\|_2^2}{2\sigma^2}\right)$",
            ha="center", fontsize=7.5)
    ax.text(dx + pw / 2, 34.6, r"learnable $\sigma\geq\sigma_{\min}$", ha="center", fontsize=6.6, color=MUTED)
    # star neighbourhood: centre node, kept (solid) and dropped (dotted) partners
    c0 = (dx + pw / 2, 20.0)
    kept = [(-9, 5), (-10, -2), (-4, -8), (6, -8), (10, -1), (8, 6)]
    drop = [(-2, 9), (3, 9.5)]
    for (u, v), wgt in zip(kept, [1.6, 1.3, 1.1, 1.4, 0.9, 1.2]):
        ax.plot([c0[0], c0[0] + u], [c0[1], c0[1] + v], color=INK, lw=wgt, zorder=2)
        ax.add_patch(Circle((c0[0] + u, c0[1] + v), 1.0, fc="white", ec=INK, lw=0.7, zorder=3))
    for u, v in drop:
        ax.plot([c0[0], c0[0] + u], [c0[1], c0[1] + v], color="#aaaaaa", lw=0.7, ls=(0, (1, 1.2)), zorder=2)
        ax.add_patch(Circle((c0[0] + u, c0[1] + v), 1.0, fc="white", ec="#aaaaaa", lw=0.6, zorder=3))
    ax.add_patch(Circle(c0, 1.4, fc=INK, ec=INK, zorder=4))
    ax.text(c0[0] - 3.4, c0[1] - 2.6, r"$a$", fontsize=8, ha="center", va="center")
    ax.text(dx + pw / 2, 7.3, r"$\Omega_a$: top-$M$ partners ($M=16$) + self-loop",
            ha="center", fontsize=6.8)
    ax.text(dx + pw / 2, 4.6, r"line width $\propto w_{ab}$; dotted = dropped", ha="center", fontsize=6.4, color=MUTED)
    ax.text(dx + pw / 2, 2.2, r"$\rightarrow$ weighted GAT ($L=2$, $H_a=4$)", ha="center", fontsize=6.8)
    save(fig, "fig_alg1_graph")


# ---------------------------------------------------------------- Algorithm 2
def fig_pd():
    W, H = 143.2, 50
    fig, ax = new_fig(7.16, 7.16 * H / W, W, H)
    titles = [(1.0, 33.0, "(a) Pair and direction heads"), (37.0, 58.0, "(b) Role-aware voting of node $a=(i,j)$"),
              (98.0, 44.2, "(c) Graph map")]
    for x, w, t in titles:
        box(ax, x, 1.0, w, 47.5, fc="white", ec="#9a9a9a")
        ax.text(x + w / 2, 46.0, t, ha="center", va="center", fontsize=8, weight="bold")
    arrow(ax, (34.3, 25), (36.7, 25), ms=8, lw=1.0)
    arrow(ax, (95.3, 25), (97.7, 25), ms=8, lw=1.0)

    # (a) heads
    box(ax, 2.5, 21.0, 8.0, 8.0, fc="#e8e8e8")
    ax.text(6.5, 25.0, r"$\mathbf{h}^{(L)}_a$", ha="center", va="center", fontsize=9)
    heads = [(36.0, r"$\mathrm{MLP}_\pi$", r"$\pi_a$", "pair confidence"),
             (25.0, r"$\mathrm{MLP}_\theta$", r"$\theta_a$", "direction: $i$ is source"),
             (14.0, r"$\mathbf{W}_o$", r"$\mathbf{o}_a\in\mathbb{R}^{32}$", "role features")]
    for y, f, o, lab in heads:
        arrow(ax, (10.5, 25.0), (13.0, y + 2.0), lw=0.8, ms=6)
        box(ax, 13.0, y, 7.0, 4.0, fc=BOX)
        ax.text(16.5, y + 2.0, f, ha="center", va="center", fontsize=7.3)
        arrow(ax, (20.0, y + 2.0), (22.2, y + 2.0), lw=0.8, ms=6)
        ax.text(22.6, y + 2.0, o, va="center", fontsize=8)
        ax.text(13.6, y - 1.7, lab, ha="left", fontsize=6.3, color=MUTED)
    ax.text(17.5, 7.0, r"$\pi_a,\theta_a=\varsigma(\cdot)\in(0,1)$", ha="center", fontsize=6.8)
    ax.text(17.5, 3.8, r"targets: $\bar\pi_{(i,j)}=\bar\pi_{(j,i)}$, $\bar\theta_{(i,j)}=1-\bar\theta_{(j,i)}$",
            ha="center", fontsize=6.3, color=MUTED)

    # (b) voting
    ix, jx, ry = 44.0, 82.0, 33.0
    for x, lab, col in [(ix, "i", SRC), (jx, "j", TGT)]:
        ax.add_patch(Rectangle((x - 2.2, ry - 2.2), 4.4, 4.4, fc=col, ec=col, zorder=3))
        ax.text(x, ry, rf"${lab}$", color="white", ha="center", va="center", fontsize=8.5, zorder=4)
    arrow(ax, (ix + 2.4, ry), (jx - 2.4, ry), lw=1.1, ms=7)
    ax.text((ix + jx) / 2, ry + 1.6, r"node $a=(i,j)$ with $\pi_a,\ \theta_a$", ha="center", fontsize=7.2)
    ax.text(ix, ry + 4.0, "first endpoint", ha="center", fontsize=6.5, color=MUTED)
    ax.text(jx, ry + 4.0, "second endpoint", ha="center", fontsize=6.5, color=MUTED)
    rows = [("source", r"$\pi_a\theta_a$", r"$\pi_a(1-\theta_a)$"),
            ("target", r"$\pi_a(1-\theta_a)$", r"$\pi_a\theta_a$"),
            ("pair", r"$\pi_a$", r"$\pi_a$"),
            ("features", r"$\mathbf{o}_a\rightarrow\mathbf{o}^{1}_i$", r"$\mathbf{o}_a\rightarrow\mathbf{o}^{2}_j$")]
    top = 25.0
    ax.text(ix, top + 1.6, r"votes to $i$", ha="center", fontsize=6.8, weight="bold")
    ax.text(jx, top + 1.6, r"votes to $j$", ha="center", fontsize=6.8, weight="bold")
    for k, (name, vi, vj) in enumerate(rows):
        y = top - 2.0 - k * 4.0
        ax.text((ix + jx) / 2, y, name, ha="center", va="center", fontsize=6.8, color=MUTED)
        ax.text(ix, y, vi, ha="center", va="center", fontsize=7.5)
        ax.text(jx, y, vj, ha="center", va="center", fontsize=7.5)
    ax.plot([39.0, 93.0], [top - 0.1, top - 0.1], color="#cccccc", lw=0.5)
    ax.text(66.0, 6.2, r"each region keeps the maximum vote over all nodes that contain it",
            ha="center", fontsize=6.8)
    ax.text(66.0, 3.2, r"$(i,j)$ and $(j,i)$ with $\theta_{(j,i)}\approx1-\theta_{(i,j)}$ cast the same vote",
            ha="center", fontsize=6.4, color=MUTED)

    # (c) graph map: three score maps + two feature stacks
    gx = 101.0
    def heat(x, y, s, col, cells_on, lab):
        n = 6
        for c in range(n):
            for r in range(n):
                v = cells_on.get((c, r), 0.0)
                ax.add_patch(Rectangle((x + c * s, y + r * s), s, s, fc=col if v else "white",
                                       alpha=max(v, 1.0) if v else 1.0, ec="#d0d0d0", lw=0.3, zorder=2))
                if v:
                    ax.add_patch(Rectangle((x + c * s, y + r * s), s, s, fc=col, alpha=v, ec="#d0d0d0", lw=0.3, zorder=2))
        ax.text(x + n * s / 2, y - 1.8, lab, ha="center", fontsize=7.2)
    s = 1.55
    srcc = {(1, 4): 0.9, (2, 4): 0.8, (1, 3): 0.7}
    tgtc = {(4, 1): 0.9, (4, 2): 0.75, (5, 1): 0.6}
    pairc = {**{k: 0.8 for k in srcc}, **{k: 0.8 for k in tgtc}}
    heat(gx, 29.0, s, SRC, srcc, r"$s$")
    heat(gx + 12.5, 29.0, s, TGT, tgtc, r"$t$")
    heat(gx + 25.0, 29.0, s, "#666666", pairc, r"$c$")
    for k in range(4):
        ax.add_patch(Rectangle((gx + 3.0 + k * 0.7, 13.5 + k * 0.7), 9.3, 7.5, fc="white", ec="#8a8a8a", lw=0.5, zorder=2 + k))
        ax.add_patch(Rectangle((gx + 22.0 + k * 0.7, 13.5 + k * 0.7), 9.3, 7.5, fc="white", ec="#8a8a8a", lw=0.5, zorder=2 + k))
    ax.text(gx + 9.8, 18.3, r"$\mathbf{o}^{1}$", ha="center", va="center", fontsize=8, zorder=8)
    ax.text(gx + 28.8, 18.3, r"$\mathbf{o}^{2}$", ha="center", va="center", fontsize=8, zorder=8)
    ax.text(gx + 9.0, 11.2, "32 ch", ha="center", fontsize=6.6, color=MUTED)
    ax.text(gx + 28.0, 11.2, "32 ch", ha="center", fontsize=6.6, color=MUTED)
    ax.text(gx + 19.0, 6.8, r"$\mathbf{G}=[\,s,\ t,\ c,\ \mathbf{o}^{1},\ \mathbf{o}^{2}\,]\in\mathbb{R}^{67\times g\times g}$",
            ha="center", fontsize=7.4)
    ax.text(gx + 19.0, 3.4, r"$\rightarrow$ upsampled to $g'\times g'$, fusion decoder", ha="center", fontsize=6.8)
    save(fig, "fig_alg2_pairdir")


if __name__ == "__main__":
    import os; os.makedirs(OUT, exist_ok=True)
    fig_graph(); fig_pd(); print("ok")
