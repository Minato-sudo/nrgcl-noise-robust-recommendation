"""Draw the Upwork cover image and architecture diagram for the NRGCL project."""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.dirname(os.path.abspath(__file__))

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e1"
NAVY = "#14284b"
BLUE = "#2a78d6"     # NRGCL (ours)
ORANGE = "#eb6834"   # AsGCL (baseline)
TINT_BLUE = "#eaf2fc"
TINT_ORANGE = "#fdeee7"
TINT_GRAY = "#f1f0ec"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})


def box(ax, x, y, w, h, fc, ec=None, lw=1.2, r=0.012):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec or fc, lw=lw, transform=ax.transAxes))


def arrow(ax, p0, p1, color=INK2, lw=1.6, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=14, color=color,
                                 lw=lw, ls=ls, transform=ax.transAxes,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- cover image
def cover():
    fig = plt.figure(figsize=(8, 6), dpi=200, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")

    ax.add_patch(plt.Rectangle((0, 0), 0.012, 1, color=NAVY, transform=ax.transAxes))
    ax.text(0.05, 0.935, "RESEARCH PROJECT  ·  GRAPH MACHINE LEARNING  ·  RECOMMENDER SYSTEMS",
            fontsize=7.2, color=BLUE, weight="bold")
    ax.text(0.05, 0.835, "NRGCL: Noise-Robust Graph Contrastive\nLearning for Recommendation",
            fontsize=19, weight="bold", color=NAVY, linespacing=1.15, va="bottom")
    ax.text(0.05, 0.775,
            "Replicated AsGCL (Applied Sciences 2025, Q2) in PyTorch and extended it to keep\n"
            "recommendations accurate when click data contains fake interactions.",
            fontsize=8.6, color=INK2, linespacing=1.4, va="center")

    # line chart: Recall@20 vs injected noise, ML-1M, mean of 3 seeds
    cx = fig.add_axes([0.075, 0.285, 0.47, 0.38], facecolor=SURFACE)
    noise = [0, 10, 30, 50]
    asgcl = [0.2999, 0.2700, 0.2175, 0.1370]
    nrgcl = [0.2997, 0.2675, 0.2311, 0.2060]
    cx.plot(noise, asgcl, color=ORANGE, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5)
    cx.plot(noise, nrgcl, color=BLUE, lw=2, marker="o", ms=5, mec=SURFACE, mew=1.5)
    cx.text(51.5, nrgcl[-1], "NRGCL (ours)", color=INK, fontsize=7.5, va="center", weight="bold")
    cx.text(51.5, asgcl[-1], "AsGCL (baseline)", color=INK2, fontsize=7.5, va="center")
    cx.annotate("", xy=(50, nrgcl[-1] - 0.004), xytext=(50, asgcl[-1] + 0.004),
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=1))
    cx.text(52, (nrgcl[-1] + asgcl[-1]) / 2, "+50%", ha="left", va="center",
            fontsize=9, weight="bold", color=INK)
    cx.set_xlim(-3, 72); cx.set_ylim(0.11, 0.32)
    cx.set_xticks(noise); cx.set_xticklabels([f"{n}%" for n in noise])
    cx.set_yticks([0.15, 0.20, 0.25, 0.30])
    cx.tick_params(labelsize=7, colors=INK2, length=0)
    cx.grid(axis="y", color=GRID, lw=0.8); cx.set_axisbelow(True)
    for s in cx.spines.values():
        s.set_visible(False)
    cx.spines["bottom"].set_visible(True); cx.spines["bottom"].set_color(GRID)
    cx.set_xlabel("Fake interactions injected into training data", fontsize=7.5, color=INK2)
    cx.set_title("Recall@20 on MovieLens-1M (mean of 3 seeds)", fontsize=8.2, color=INK,
                 loc="left", pad=8, weight="bold")

    # stat tiles
    tiles = [("+50%", "Recall@20 at 50% noise\nvs the AsGCL baseline"),
             ("67%", "fewer parameters\n(1.86M to 0.62M)"),
             ("+12–17%", "long-tail recall,\nhelping niche items"),
             ("102", "training runs, Wilcoxon\ntests, Holm correction")]
    tx, tw, th = 0.62, 0.165, 0.175
    for i, (big, small) in enumerate(tiles):
        x = tx + (i % 2) * (tw + 0.02)
        y = 0.49 - (i // 2) * (th + 0.025)
        box(ax, x, y, tw, th, TINT_GRAY)
        ax.text(x + 0.015, y + th - 0.03, big, fontsize=15, weight="bold", color=NAVY, va="top")
        ax.text(x + 0.015, y + 0.022, small, fontsize=6.6, color=INK2, va="bottom", linespacing=1.3)

    # pipeline strip
    steps = ["Interaction data\nMovieLens · Gowalla", "Noise injection\n10% · 30% · 50%",
             "NRGCL model\ngate + edge pruning", "Evaluation\nRecall · NDCG · stats",
             "IEEE paper\n+ business case"]
    sx, sw, sgap, sy, sh = 0.05, 0.158, 0.03, 0.105, 0.085
    for i, s in enumerate(steps):
        x = sx + i * (sw + sgap)
        hi = i == 2
        box(ax, x, sy, sw, sh, NAVY if hi else SURFACE, ec=NAVY, lw=1.1)
        ax.text(x + sw / 2, sy + sh / 2, s, ha="center", va="center", fontsize=6.9,
                color=SURFACE if hi else INK, linespacing=1.35, weight="bold" if hi else "normal")
        if i < len(steps) - 1:
            arrow(ax, (x + sw + 0.004, sy + sh / 2), (x + sw + sgap - 0.004, sy + sh / 2), color=NAVY, lw=1.2)

    ax.text(0.05, 0.045,
            "Python   ·   PyTorch   ·   Graph Neural Networks   ·   Contrastive Learning   ·   "
            "Statistical Testing   ·   LaTeX",
            fontsize=7.2, color=MUTED)
    fig.savefig(os.path.join(OUT, "nrgcl_cover.png"), facecolor=SURFACE)
    plt.close(fig)


# -------------------------------------------------------- architecture diagram
def architecture():
    fig = plt.figure(figsize=(8, 6), dpi=200, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")

    ax.text(0.04, 0.945, "NRGCL architecture", fontsize=16, weight="bold", color=NAVY)
    ax.text(0.04, 0.905, "Changes to AsGCL highlighted in blue: C1 degree-aware gate, C2 similarity-guided edge pruning",
            fontsize=7.6, color=INK2)

    def node(x, y, w, h, title, body, kind="base"):
        fc, ec, tc = {"base": (SURFACE, INK2, INK), "new": (TINT_BLUE, BLUE, NAVY),
                      "loss": (TINT_ORANGE, ORANGE, INK), "data": (TINT_GRAY, TINT_GRAY, INK)}[kind]
        box(ax, x, y, w, h, fc, ec=ec, lw=1.3 if kind == "new" else 1.0)
        ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=8,
                weight="bold", color=tc)
        ax.text(x + w / 2, y + 0.02, body, ha="center", va="bottom", fontsize=6.5,
                color=INK2, linespacing=1.35)

    # row 1: data -> noise -> pruning -> pruned graph
    y1, h1 = 0.70, 0.15
    node(0.04, y1, 0.19, h1, "User-item graph", "MovieLens-1M, Gowalla\nclicks / check-ins as edges", "data")
    node(0.28, y1, 0.19, h1, "Noise injection", "10%, 30%, 50% random\nfake edges (training only)", "data")
    node(0.52, y1, 0.22, h1, "C2  Edge pruning",
         "cosine(user, item) per edge\ndrop least similar 10%\nramped over 10 epochs", "new")
    node(0.79, y1, 0.17, h1, "Pruned graph", "used only for\nmessage passing")
    for a, b in [(0.23, 0.28), (0.47, 0.52), (0.74, 0.79)]:
        arrow(ax, (a + 0.004, y1 + h1 / 2), (b - 0.004, y1 + h1 / 2))

    # row 2: embeddings -> gate -> LightGCN -> final embeddings
    y2, h2 = 0.42, 0.16
    node(0.04, y2, 0.19, h2, "Embeddings", "one 64-dim vector\nper user and item")
    node(0.28, y2, 0.22, h2, "C1  Degree-aware gate",
         r"$s_v=\sigma(w^\top e_v+\alpha(\ln(1+d_v)-\bar d)+b)$" "\n66 weights (AsGCL: ~2Nh)", "new")
    node(0.55, y2, 0.20, h2, "LightGCN propagation", "3 layers, normalised\nadjacency of pruned graph")
    node(0.80, y2, 0.16, h2, "Final embeddings", "mean over layers\n+ layer-1 view")
    for a, b in [(0.23, 0.28), (0.50, 0.55), (0.75, 0.80)]:
        arrow(ax, (a + 0.004, y2 + h2 / 2), (b - 0.004, y2 + h2 / 2))
    # pruned graph feeds propagation
    arrow(ax, (0.875, y1 - 0.004), (0.70, y2 + h2 + 0.004), rad=-0.15)

    # row 3: losses
    y3, h3 = 0.15, 0.15
    node(0.08, y3, 0.25, h3, "BPR ranking loss", "all training edges kept,\nincluding pruned ones", "loss")
    ax.text(0.37, y3 + h3 / 2, "+", ha="center", va="center", fontsize=18, color=INK2)
    node(0.41, y3, 0.25, h3, "Cross-layer InfoNCE", "final vs layer-1 view\nuniform noise ε=0.1, τ=0.2", "loss")
    node(0.75, y3 + 0.02, 0.21, h3 - 0.04, "Total loss", "BPR + λ·CL + L2")
    arrow(ax, (0.85, y2 - 0.012), (0.205, y3 + h3 + 0.004), rad=0.0)
    arrow(ax, (0.89, y2 - 0.012), (0.535, y3 + h3 + 0.004), rad=0.0)
    arrow(ax, (0.66 + 0.004, y3 + h3 / 2), (0.75 - 0.004, y3 + h3 / 2))

    # feedback: current embeddings re-score every edge at the start of each epoch
    arrow(ax, (0.20, y2 + h2 + 0.004), (0.58, y1 - 0.004), color=BLUE, ls="--", rad=-0.12)
    ax.text(0.405, 0.632, "re-scores edges\neach epoch", ha="center", va="center",
            fontsize=6.6, color=BLUE, linespacing=1.25)

    ax.text(0.04, 0.05, "Evaluation: Recall@20, NDCG@20, long-tail recall  ·  3 seeds  ·  "
            "Wilcoxon signed-rank with Holm correction, bootstrap CIs",
            fontsize=6.8, color=INK2)

    fig.savefig(os.path.join(OUT, "nrgcl_architecture.png"), facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    cover()
    architecture()
