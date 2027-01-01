"""
Generate publication-quality vector PDF and PNG figures from preregistered
benchmark CSVs (E1, E1b, E2, E4) with unified journal serif typography.
"""

import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("results/figures", exist_ok=True)
os.makedirs("paper/figures", exist_ok=True)
os.makedirs("docs/figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 240,
})

COL_NAVY = "#1B263B"
COL_SLATE = "#415A77"
COL_CRIMSON = "#B23A48"
COL_TEAL = "#2A6F97"


def read_csv(path):
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_both(fig, stem):
    fig.savefig(f"results/figures/{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(f"paper/figures/{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(f"results/figures/{stem}.png", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(f"docs/figures/{stem}.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def plot_e1_topology():
    rows = [r for r in read_csv("results/exp1_topology.csv") if int(r["d"]) == 8]
    labels = [f"{r['solver']}\n{r['mode'].replace('_', ' ')}" for r in rows]
    evals = [int(r["n_evals"]) for r in rows]
    times = [float(r["build_sec"]) for r in rows]
    colors = [COL_NAVY if r["solver"] == "TT" else COL_CRIMSON for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))
    x = np.arange(len(labels))

    ax1.bar(x, evals, color=colors, width=0.60)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    ax1.set_ylabel("Function Evaluations (log scale)")
    ax1.set_title("(a) Evaluation Count: 1D TT vs. Hierarchical TTN ($d=8$)")
    ax1.grid(axis="y", linestyle=":", alpha=0.35)

    ax2.bar(x, times, color=colors, width=0.60)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    ax2.set_ylabel("Wall-Clock Build Time (s, log scale)")
    ax2.set_title("(b) Single-Threaded Build Time ($d=8$)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig1_topology_e1")


def plot_e1b_work_precision():
    rows = read_csv("results/exp1b_work_precision.csv")
    fig, ax = plt.subplots(figsize=(6.8, 3.9))
    styles = [
        ("QMC_SOTA", "PCA-Sobol QMC + LOO-CV", COL_NAVY, "o", "-"),
        ("TT_PCA", "1D TT-Cross (PCA)", COL_SLATE, "^", "--"),
        ("TTN_PCA", "Hierarchical TTN-Cross (PCA)", COL_CRIMSON, "s", "-"),
    ]
    for key, label, col, mk, ls in styles:
        sub = [r for r in rows if r["solver"] == key]
        secs = [float(r["sec"]) for r in sub]
        errs = [float(r["rel_err"]) for r in sub]
        ax.loglog(secs, errs, marker=mk, markersize=6, linestyle=ls, linewidth=1.8, color=col, label=label)

    ax.set_xlabel("Median Single-Threaded Wall-Clock Time (s)")
    ax.set_ylabel("Relative Pricing Error")
    ax.set_title("E1b ($d=8$, Scrambled Hierarchical \\texttt{P1\\_arith}): Work--Precision Trade-Off".replace("\\texttt{P1\\_arith}", "P1_arith"))
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save_both(fig, "fig6_work_precision_e1b")


def plot_e2_phase_transition():
    rows = read_csv("results/exp2_phase_transition.csv")
    ds = [2, 4, 8]
    rhos = [0.0, 0.30, 0.60, 0.85]
    payoffs = [
        ("P0_geom", "(a) P0: Geometric ($C^0$, Rank-1 Reducible)"),
        ("P1_arith", "(b) P1: Arithmetic ($C^0$ Kink)"),
        ("P2_barrier", "(c) P2: Worst-of Barrier (Discontinuous)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), sharey=True, constrained_layout=True)
    for ax, (pkey, title) in zip(axes, payoffs):
        grid = np.zeros((len(ds), len(rhos)))
        for r in rows:
            if r["payoff"] == pkey:
                i = ds.index(int(r["d"]))
                j = rhos.index(float(r["rho"]))
                grid[i, j] = np.log10(max(float(r["tt_rel_err"]), 1e-6))
        im = ax.imshow(grid, cmap="magma_r", vmin=-4.5, vmax=0.0, aspect="auto")
        ax.set_xticks(range(len(rhos)))
        ax.set_xticklabels([f"{v:.2f}" for v in rhos])
        ax.set_yticks(range(len(ds)))
        ax.set_yticklabels([f"$d={d}$" for d in ds])
        ax.set_xlabel(r"Equicorrelation $\rho$")
        ax.set_title(title, fontsize=9.0)
        for i in range(len(ds)):
            for j in range(len(rhos)):
                val = 10.0 ** grid[i, j]
                txt_col = "white" if grid[i, j] > -2.0 else "black"
                ax.text(j, i, f"{val:.1e}", ha="center", va="center", color=txt_col, fontsize=7.6)

    axes[0].set_ylabel("Basket Dimension $d$")
    cbar = fig.colorbar(im, ax=axes, shrink=0.92, pad=0.02)
    cbar.set_label(r"$\log_{10}(\mathrm{TT\ Relative\ Error})$")
    save_both(fig, "fig2_phase_transition_e2")


def plot_e4_amortization():
    rows = read_csv("results/exp4_amortization.csv")
    qs = np.logspace(0, 5, 240)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9), sharey=True)
    palette = {
        ("P1_arith", 1e-3): (COL_TEAL, "P1 ($10^{-3}$)"),
        ("P1_arith", 1e-4): (COL_NAVY, "P1 ($10^{-4}$)"),
        ("P2_barrier", 1e-3): (COL_CRIMSON, "P2 ($10^{-3}$)"),
    }
    for ax, regime, title in [
        (axes[0], "normal_low_vol", "(a) 2017 Normal Regime ($d=8$)"),
        (axes[1], "crisis_high_corr", "(b) 2020 Crisis Regime ($d=8$)"),
    ]:
        for r in [x for x in rows if x["regime"] == regime]:
            key = (r["payoff"], float(r["target_err"]))
            col, lbl = palette[key]
            t_qmc = float(r["qmc_query_sec"])
            t_off = float(r["offline_sec"])
            t_on = float(r["online_us"]) * 1e-6
            n_be = float(r["breakeven_queries"])
            ax.loglog(qs, qs * t_qmc, linestyle="--", color=col, linewidth=1.2, alpha=0.75)
            ax.loglog(qs, t_off + qs * t_on, linestyle="-", color=col, linewidth=1.9,
                      label=f"{lbl}: $N_{{\\mathrm{{be}}}}={int(n_be)}$")
            ax.scatter([n_be], [n_be * t_qmc], color=col, s=30, zorder=5)

        ax.plot([], [], linestyle="--", color="#555555", linewidth=1.2, label="Dashed: QMC-SOTA baseline")
        ax.set_xlabel("Cumulative Number of Pricing Queries $N$")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.30)
        ax.legend(fontsize=7.6, frameon=False, loc="upper left")

    axes[0].set_ylabel("Cumulative Wall-Clock Time (s)")
    fig.tight_layout(w_pad=1.8)
    save_both(fig, "fig3_amortization_e4")


if __name__ == "__main__":
    plot_e1_topology()
    plot_e1b_work_precision()
    plot_e2_phase_transition()
    plot_e4_amortization()
    print("[OK] Regenerated fig1, fig2, fig3, and fig6 (Work-Precision)")
