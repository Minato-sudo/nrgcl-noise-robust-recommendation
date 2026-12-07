"""
Builds every table, statistic and figure used in the paper from results/.

    python analyse_results.py

Outputs
  ../paper/figures/*.pdf and *.png (400 DPI)
  ../paper/tables/*.tex            (table bodies included by the paper)
  results/summary_all_runs.csv     (one row per run)
  results/significance.csv         (paired tests, bootstrap CIs)
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "..", "paper", "figures")
TAB = os.path.join(ROOT, "..", "paper", "tables")
if not os.path.isdir(os.path.join(ROOT, "..", "paper")):
    # submitted zip: no paper folder next to the analysis, so write next to this script
    FIG, TAB = os.path.join(ROOT, "figures"), os.path.join(ROOT, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
BOOT_SEED, N_BOOT = 2026, 5000

# one style for every figure: serif font, white background, readable at column width
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "white", "axes.grid": True, "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
})
COL = {"asgcl": "#4C72B0", "nrgcl": "#C44E52", "lightgcn": "#7F7F7F",
       "simgcl": "#55A868", "sgl": "#8172B2", "lightgcl": "#CCB974"}
NAME = {"lightgcn": "LightGCN", "sgl": "SGL", "simgcl": "SimGCL", "lightgcl": "LightGCL",
        "asgcl": "AsGCL (base)", "nrgcl": "NRGCL (ours)",
        "nrgcl_nodeg": "w/o C1 (AsGCL gate)", "nrgcl_noprune": "w/o C2 (no pruning)",
        "nrgcl_trunc": "+ truncated BPR (alt.)", "nrgcl_af": "Aug.-free contrast (alt.)",
        "nrgcl_p20": "Pruning 20\\% (alt.)"}
DS = {"ml1m": "MovieLens-1M", "gowalla": "Gowalla", "yelp2018": "Yelp2018"}
SHORT = {"ml1m": "ML-1M", "gowalla": "Gowalla", "yelp2018": "Yelp2018"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def load_runs():
    rows = []
    for f in glob.glob(os.path.join(RES, "*", "*.json")):
        d = json.load(open(f))
        if d["tag"].startswith("tune_"):
            continue
        tag = d["tag"]
        variant = tag.rsplit("_n", 1)[0]  # e.g. nrgcl_p20, nrgcl_nodeg, asgcl
        rows.append(dict(dataset=d["dataset"], variant=variant, model=d["model"],
                         noise=d["noise"], seed=d["seed"], tag=tag,
                         recall20=d["recall20"], ndcg20=d["ndcg20"],
                         recall10=d["recall10"], ndcg10=d["ndcg10"],
                         tailr=d["tail_recall20"], coverage=d["coverage20"],
                         tail_share=d["tail_share20"], arp=d["arp20"],
                         g0=d["recall20_by_group"][0], g1=d["recall20_by_group"][1],
                         g2=d["recall20_by_group"][2],
                         sec_ep=d["sec_per_epoch"], epochs=d["epochs_run"],
                         best_epoch=d["best_epoch"], time=d["train_time_sec"],
                         params=d["n_params"], mem=d["peak_mem_mb"]))
    return pd.DataFrame(rows)


def ms(x, d=4):
    """mean +- std string for LaTeX."""
    x = np.asarray(x, dtype=float)
    if len(x) > 1:
        return f"{x.mean():.{d}f}$\\pm${x.std(ddof=1):.{d}f}"
    return f"{x.mean():.{d}f}"


def per_user(dataset, variant, noise):
    """Seed-averaged per-user Recall@20 and NDCG@20."""
    files = sorted(glob.glob(os.path.join(RES, dataset, f"{variant}_n{int(round(noise*100))}_s*_users.npz")))
    if not files:
        return None
    arrs = [np.load(f) for f in files]
    users = arrs[0]["users"]
    r = np.mean([a["recall20"] for a in arrs], 0)
    n = np.mean([a["ndcg20"] for a in arrs], 0)
    return users, r, n, arrs[0]["group"]


def bootstrap_ci(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(1)
    return np.percentile(means, [2.5, 97.5])


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_test(x_ext, x_base, rng):
    """Wilcoxon signed-rank, bootstrap CI of the mean difference and rank-biserial r."""
    diff = x_ext - x_base
    stat, p = wilcoxon(x_ext, x_base, zero_method="wilcox")
    lo, hi = bootstrap_ci(diff, rng)
    # matched-pairs rank-biserial correlation as effect size
    nz = diff[diff != 0]
    ranks = pd.Series(np.abs(nz)).rank().values
    rbc = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
    return dict(n_users=len(diff), base=x_base.mean(), ext=x_ext.mean(), diff=diff.mean(),
                ci_lo=lo, ci_hi=hi, p=p, rbc=rbc)


def significance(df):
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for d in sorted(df.dataset.unique()):
        for n in sorted(df[(df.dataset == d) & (df.variant == "nrgcl")].noise.unique()):
            a = per_user(d, "asgcl", n)
            b = per_user(d, "nrgcl", n)
            if a is None or b is None:
                continue
            for k, metric in [(1, "Recall@20"), (2, "NDCG@20")]:
                rows.append(dict(dataset=d, noise=n, metric=metric, base_model="asgcl",
                                 **paired_test(b[k], a[k], rng)))
            # H3: least active third of users (group 0)
            cold = a[3] == 0
            rows.append(dict(dataset=d, noise=n, metric="Recall@20 cold", base_model="asgcl",
                             **paired_test(b[1][cold], a[1][cold], rng)))
        # H4: full NRGCL against each ablated variant at 30% noise
        full = per_user(d, "nrgcl", 0.3)
        for v in ["nrgcl_nodeg", "nrgcl_noprune"]:
            abl = per_user(d, v, 0.3)
            if full is None or abl is None or len(abl[1]) != len(full[1]):
                continue
            rows.append(dict(dataset=d, noise=0.3, metric="Recall@20", base_model=v,
                             **paired_test(full[1], abl[1], rng)))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out.p.values)
    out.to_csv(os.path.join(RES, "significance.csv"), index=False)
    return out


def pfmt(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# Recall@20 published in the base paper (Li and Yang 2025, Table 3); SimGCL not reported
PUB = {"ml1m": dict(lightgcn=0.2647, sgl=0.2697, lightgcl=0.2717, asgcl=0.2872),
       "gowalla": dict(lightgcn=0.1882, sgl=0.2109, lightgcl=0.2112, asgcl=0.2197)}


def table_main(df):
    """Clean-data comparison of all models on each dataset (Table: main results)."""
    lines = []
    order = ["lightgcn", "sgl", "simgcl", "lightgcl", "asgcl", "nrgcl"]
    for d in ["ml1m", "gowalla", "yelp2018"]:
        sub = df[(df.dataset == d) & (df.noise == 0)]
        if sub.empty:
            continue
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{DS[d]}}}}}\\\\")
        cols = ["recall20", "ndcg20", "recall10", "tailr"]
        # best model per column, marked in bold
        best = {c: sub[sub.variant.isin(order)].groupby("variant")[c].mean().idxmax() for c in cols}
        for v in order:
            s = sub[sub.variant == v]
            if s.empty:
                continue
            cells = [f"\\textbf{{{ms(s[c])}}}" if best[c] == v else ms(s[c]) for c in cols]
            pub = PUB.get(d, {}).get(v)
            cells.append(f"{pub:.4f}" if pub else "--")
            lines.append(f"{NAME[v]} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    open(os.path.join(TAB, "main_results.tex"), "w").write("\n".join(lines) + "\n")


def table_long(df):
    """Alternative specification: 120 vs 240 training epochs (MovieLens-1M, seed 1)."""
    lines = []
    for n in [0.3, 0.5]:
        for v in ["asgcl", "nrgcl"]:
            short = os.path.join(RES, "ml1m", f"{v}_n{int(n*100)}_s1.json")
            long_ = os.path.join(RES, "ml1m", f"{v}_long_n{int(n*100)}_s1.json")
            if not (os.path.exists(short) and os.path.exists(long_)):
                continue
            a, b = json.load(open(short)), json.load(open(long_))
            c = np.array(b["curve"])
            e95 = int(c[c[:, 2] >= 0.95 * c[:, 2].max()][0, 0])
            lines.append(f"{int(n*100)}\\% & {NAME[v]} & {a['recall20']:.4f} & {b['recall20']:.4f} & "
                         f"{b['tail_recall20']:.4f} & {b['best_epoch']} & {e95} \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    open(os.path.join(TAB, "long_budget.tex"), "w").write("\n".join(lines) + "\n")


def table_noise(df, sig):
    lines = []
    for d in ["ml1m", "gowalla", "yelp2018"]:
        sub = df[(df.dataset == d) & df.variant.isin(["asgcl", "nrgcl"])]
        if sub.empty:
            continue
        clean = {v: sub[(sub.variant == v) & (sub.noise == 0)].recall20.mean() for v in ["asgcl", "nrgcl"]}
        for n in sorted(sub.noise.unique()):
            a = sub[(sub.variant == "asgcl") & (sub.noise == n)]
            b = sub[(sub.variant == "nrgcl") & (sub.noise == n)]
            if a.empty or b.empty:
                continue
            gain = 100 * (b.recall20.mean() / a.recall20.mean() - 1)
            drop_a = 100 * (1 - a.recall20.mean() / clean["asgcl"])
            drop_b = 100 * (1 - b.recall20.mean() / clean["nrgcl"])
            srow = sig[(sig.dataset == d) & (sig.noise == n) & (sig.metric == "Recall@20") & (sig.base_model == "asgcl")]
            p = pfmt(srow.p_holm.iloc[0]) if len(srow) else "--"
            ci = f"[{srow.ci_lo.iloc[0]:+.4f}, {srow.ci_hi.iloc[0]:+.4f}]" if len(srow) else "--"
            bold_b = b.recall20.mean() > a.recall20.mean()
            rb = ms(b.recall20)
            ra = ms(a.recall20)
            if bold_b:
                rb = f"\\textbf{{{rb}}}"
            else:
                ra = f"\\textbf{{{ra}}}"
            g = "0.0" if round(gain, 1) == 0 else f"{gain:+.1f}"  # avoid "-0.0"
            lines.append(f"{DS[d]} & {int(n*100)}\\% & {ra} & {rb} & {g} & "
                         f"{drop_a:.1f} / {drop_b:.1f} & {ci} & {p} \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    open(os.path.join(TAB, "noise_results.tex"), "w").write("\n".join(lines) + "\n")


def table_groups(df):
    lines = []
    for d in ["ml1m", "gowalla"]:
        for n in [0.0, 0.3]:
            for v in ["asgcl", "nrgcl"]:
                s = df[(df.dataset == d) & (df.variant == v) & (df.noise == n)]
                if s.empty:
                    continue
                # means only, so that the table fits one column
                lines.append(f"{SHORT[d]} & {int(n*100)}\\% & {NAME[v].split()[0]} & {s.g0.mean():.4f} & "
                             f"{s.g1.mean():.4f} & {s.g2.mean():.4f} & {s.tailr.mean():.4f} & "
                             f"{s.coverage.mean():.3f} \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    open(os.path.join(TAB, "group_results.tex"), "w").write("\n".join(lines) + "\n")


def table_ablation(df):
    lines = []
    variants = ["nrgcl", "nrgcl_nodeg", "nrgcl_noprune", "nrgcl_trunc", "nrgcl_af", "nrgcl_p20", "asgcl"]
    for d in ["ml1m", "gowalla"]:
        noises = [0.0, 0.3] if d == "ml1m" else [0.3]
        for v in variants:
            cells = []
            for n in noises:
                s = df[(df.dataset == d) & (df.variant == v) & (df.noise == n)]
                full = df[(df.dataset == d) & (df.variant == "nrgcl") & (df.noise == n)].recall20.mean()
                if s.empty:
                    cells += ["--", "--"]
                else:
                    cells += [ms(s.recall20), f"{100*(s.recall20.mean()/full-1):+.1f}"]
            if all(c == "--" for c in cells):
                continue
            if d == "gowalla":
                cells = ["--", "--"] + cells
            label = NAME[v] if v != "nrgcl" else "NRGCL (full)"
            lines.append(f"{SHORT[d]} & {label} & " + " & ".join(cells) + " \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    open(os.path.join(TAB, "ablation_results.tex"), "w").write("\n".join(lines) + "\n")


def table_efficiency(df):
    lines = []
    for d in ["ml1m", "gowalla"]:
        for v in ["lightgcn", "sgl", "simgcl", "lightgcl", "asgcl", "nrgcl"]:
            s = df[(df.dataset == d) & (df.variant == v) & (df.noise == 0)]
            if s.empty:
                continue
            lines.append(f"{DS[d]} & {NAME[v]} & {s.params.iloc[0]/1e6:.2f} & {s.sec_ep.mean():.2f} & "
                         f"{s.best_epoch.mean():.1f} & {s.time.mean()/60:.1f} & {s.mem.mean():.0f} \\\\")
        lines.append("\\midrule")
    lines = lines[:-1]
    open(os.path.join(TAB, "efficiency_results.tex"), "w").write("\n".join(lines) + "\n")


def fig_main_bars(df):
    order = ["lightgcn", "sgl", "simgcl", "lightgcl", "asgcl", "nrgcl"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for ax, d in zip(axes, ["ml1m", "gowalla"]):
        sub = df[(df.dataset == d) & (df.noise == 0)]
        vs = [v for v in order if not sub[sub.variant == v].empty]
        x = np.arange(len(vs))
        for j, (m, lab) in enumerate([("recall20", "Recall@20"), ("ndcg20", "NDCG@20")]):
            means = [sub[sub.variant == v][m].mean() for v in vs]
            sds = [sub[sub.variant == v][m].std(ddof=1) if len(sub[sub.variant == v]) > 1 else 0 for v in vs]
            ax.bar(x + (j - 0.5) * 0.38, means, 0.38, yerr=sds, capsize=2,
                   color=[COL[v] for v in vs], alpha=1.0 if j == 0 else 0.55,
                   edgecolor="black", linewidth=0.4, label=lab, error_kw=dict(lw=0.6))
        ax.set_xticks(x)
        ax.set_xticklabels([NAME[v].replace(" (base)", "\n(base)").replace(" (ours)", "\n(ours)") for v in vs], fontsize=6.5)
        ax.set_title(DS[d])
        ax.set_ylabel("Score")
        ax.grid(axis="x", visible=False)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc="white", ec="black", lw=0.4),
                            plt.Rectangle((0, 0), 1, 1, fc="lightgray", ec="black", lw=0.4)],
                   labels=["Recall@20 (solid)", "NDCG@20 (light)"], loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, "fig_main_comparison")


def fig_noise(df):
    # drawn at the real column width (3.5 in) so that the text stays readable in print
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.15))
    for ax, d in zip(axes, ["ml1m", "gowalla"]):
        for v in ["lightgcn", "asgcl", "nrgcl"]:
            sub = df[(df.dataset == d) & (df.variant == v)]
            if sub.empty:
                continue
            g = sub.groupby("noise").recall20
            m, s = g.mean(), g.std(ddof=1).fillna(0)
            ax.errorbar(100 * m.index.values, m.values, yerr=s.values, marker="o", ms=2.8, lw=1.0,
                        capsize=1.5, color=COL[v], label=NAME[v])
        ax.set_xticks(sorted(100 * df[df.dataset == d].noise.unique()))  # tested levels only
        ax.set_xlabel("Noise (% of training set)")
        ax.set_title(DS[d])
    axes[0].set_ylabel("Recall@20")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="upper center", fontsize=7, handlelength=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "fig_noise_robustness")


def fig_groups(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharey=False)
    labels = ["Cold (bottom 1/3)", "Medium", "Active (top 1/3)"]
    for ax, d in zip(axes, ["ml1m", "gowalla"]):
        x = np.arange(3)
        k = 0
        for n, hatch in [(0.0, ""), (0.3, "///")]:
            for v in ["asgcl", "nrgcl"]:
                s = df[(df.dataset == d) & (df.variant == v) & (df.noise == n)]
                if s.empty:
                    continue
                vals = [s.g0.mean(), s.g1.mean(), s.g2.mean()]
                ax.bar(x + (k - 1.5) * 0.2, vals, 0.2, color=COL[v], hatch=hatch,
                       edgecolor="black", linewidth=0.4,
                       label=f"{NAME[v]}, {int(n*100)}% noise")
                k += 1
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Recall@20")
        ax.set_title(DS[d] + " (users grouped by training activity)")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    axes[0].legend(frameon=False, ncol=2, fontsize=6.0, loc="upper right")
    fig.tight_layout()
    save(fig, "fig_user_groups")


def fig_ablation(df):
    variants = ["nrgcl_nodeg", "nrgcl_noprune", "nrgcl_trunc", "nrgcl_af", "nrgcl_p20", "asgcl"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    series = [("ml1m", 0.0, "MovieLens-1M, clean", "#4C72B0", ""),
              ("ml1m", 0.3, "MovieLens-1M, 30% noise", "#C44E52", ""),
              ("gowalla", 0.3, "Gowalla, 30% noise", "#55A868", "///")]
    y = np.arange(len(variants))
    for k, (d, n, lab, c, h) in enumerate(series):
        full = df[(df.dataset == d) & (df.variant == "nrgcl") & (df.noise == n)].recall20.mean()
        vals = []
        for v in variants:
            s = df[(df.dataset == d) & (df.variant == v) & (df.noise == n)]
            vals.append(100 * (s.recall20.mean() / full - 1) if not s.empty else np.nan)
        ax.barh(y + (k - 1) * 0.26, vals, 0.26, color=c, hatch=h, edgecolor="black", lw=0.4, label=lab)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([NAME[v] for v in variants])
    ax.invert_yaxis()
    ax.set_xlabel("Change in Recall@20 vs. full NRGCL (%)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_ablation")


def fig_curves():
    # drawn at the real column width (3.5 in) so that the text stays readable in print
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True)
    for ax, n in zip(axes, [0.0, 0.3]):
        for v in ["asgcl", "nrgcl"]:
            f = os.path.join(RES, "ml1m", f"{v}_n{int(n*100)}_s1.json")
            if not os.path.exists(f):
                continue
            c = np.array(json.load(open(f))["curve"])
            ax.plot(c[:, 0], c[:, 2], color=COL[v], lw=1.0, marker="o", ms=1.4, label=NAME[v])
        ax.set_xlabel("Epoch")
        ax.set_title("Clean data" if n == 0 else f"{int(n*100)}% injected noise")
    axes[0].set_ylabel("Validation Recall@20")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=2, loc="upper center", fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "fig_training_curves")


def fig_efficiency(df):
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for d, mk in [("ml1m", "o"), ("gowalla", "s")]:
        for v in ["lightgcn", "sgl", "simgcl", "lightgcl", "asgcl", "nrgcl"]:
            s = df[(df.dataset == d) & (df.variant == v) & (df.noise == 0)]
            if s.empty:
                continue
            ax.scatter(s.time.mean() / 60, s.recall20.mean(), color=COL[v], marker=mk, s=28,
                       edgecolor="black", lw=0.4, zorder=3)
            ax.annotate(NAME[v].split(" ")[0], (s.time.mean() / 60, s.recall20.mean()),
                        fontsize=6, xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Total training time to best epoch (min, log scale)")
    ax.set_ylabel("Test Recall@20")
    ax.scatter([], [], marker="o", color="gray", label="MovieLens-1M")
    ax.scatter([], [], marker="s", color="gray", label="Gowalla")
    ax.legend(frameon=False, loc="center right")
    fig.tight_layout()
    save(fig, "fig_efficiency")


def tuning_table():
    lines = []
    for m in ["asgcl", "nrgcl"]:
        cells = []
        for lam in [0.01, 0.05, 0.2]:
            f = os.path.join(RES, "ml1m", f"tune_{m}_lam{lam}.json")
            if os.path.exists(f):
                d = json.load(open(f))
                cells.append(f"{d['best_val_recall20']:.4f} ({d['best_epoch']})")
            else:
                cells.append("--")
        lines.append(f"{NAME[m]} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TAB, "tuning_results.tex"), "w").write("\n".join(lines) + "\n")


def dataset_table():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from data import load_dataset, stats, inject_noise
    lines = []
    for d in ["ml1m", "gowalla"]:
        s = stats(load_dataset(d))
        lines.append(f"{DS[d]} & {s['users']:,} & {s['items']:,} & {s['interactions']:,} & "
                     f"{s['train']:,}/{s['val']:,}/{s['test']:,} & {100*s['sparsity']:.2f}\\% \\\\")
    open(os.path.join(TAB, "datasets.tex"), "w").write("\n".join(lines).replace(",", "{,}") + "\n")


if __name__ == "__main__":
    df = load_runs()
    df.to_csv(os.path.join(RES, "summary_all_runs.csv"), index=False)
    print(df.groupby(["dataset", "variant", "noise"]).agg(n=("seed", "count"), r20=("recall20", "mean"),
                                                         n20=("ndcg20", "mean"), tail=("tailr", "mean"),
                                                         t=("time", "mean")).round(4).to_string())
    sig = significance(df)
    print(sig.round(5).to_string())
    dataset_table()
    tuning_table()
    table_main(df)
    table_noise(df, sig)
    table_groups(df)
    table_ablation(df)
    table_efficiency(df)
    table_long(df)
    fig_main_bars(df)
    fig_noise(df)
    fig_groups(df)
    fig_ablation(df)
    fig_curves()
    fig_efficiency(df)
    print("tables and figures written")
