"""
Generate publication-quality vector PDF and PNG figures from preregistered
benchmark CSVs (E1, E2, E4) with unified journal serif typography.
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
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 240,
})

COL_NAVY = "#1B263B"
COL_SLATE = "#415A77"
COL_CRIMSON = "#B23A48"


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

    ax1.bar(x, evals, color=colors, width=0.60, edgecolor="none")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    ax1.set_ylabel("Function Evaluations (log scale)")
    ax1.set_title("(a) Evaluation Count: 1D TT vs. Hierarchical TTN ($d=8$)")
    ax1.grid(axis="y", linestyle=":", alpha=0.35)

    ax2.bar(x, times, color=colors, width=0.60, edgecolor="none")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    ax2.set_ylabel("Wall-Clock Build Time (s, log scale)")
    ax2.set_title("(b) Single-Threaded Build Time ($d=8$)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35)

    fig.tight_layout(w_pad=2.0)
    save_both(fig, "fig1_topology_e1")


def plot_e2_phase_transition():
    rows = read_csv("results/exp2_phase_transition.csv")
    ds = [2, 4, 8]
    rhos = [0.0, 0.30, 0.60, 0.85]
    payoffs = [
        ("P0_geom", "(a) P0: Geometric (Smooth)"),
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
        ax.set_title(title, fontsize=9.2)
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

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), sharey=True)
    for ax, regime, title in [
        (axes[0], "normal_low_vol", "(a) 2017 Normal Regime ($d=8$)"),
        (axes[1], "crisis_high_corr", "(b) 2020 Crisis Regime ($d=8$)"),
    ]:
        for r, col in zip([x for x in rows if x["regime"] == regime], [COL_NAVY, COL_CRIMSON]):
            t_qmc = float(r["qmc_query_sec"])
            t_off = float(r["offline_sec"])
            t_on = float(r["online_us"]) * 1e-6
            n_be = float(r["breakeven_queries"])
            lbl = "P1 Arith." if r["payoff"] == "P1_arith" else "P2 Barrier"
            ax.loglog(qs, qs * t_qmc, linestyle="--", color=col, linewidth=1.3, alpha=0.80, label=f"{lbl} QMC-SOTA")
            ax.loglog(qs, t_off + qs * t_on, linestyle="-", color=col, linewidth=2.0, label=f"{lbl} Cheb-TT ($N_{{\\mathrm{{be}}}}={int(n_be)}$)")
            ax.scatter([n_be], [n_be * t_qmc], color=col, s=34, zorder=5)

        ax.set_xlabel("Cumulative Number of Pricing Queries $N$")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.30)
        ax.legend(fontsize=7.8, frameon=False, loc="upper left")

    axes[0].set_ylabel("Cumulative Wall-Clock Time (s)")
    fig.tight_layout(w_pad=1.8)
    save_both(fig, "fig3_amortization_e4")


if __name__ == "__main__":
    plot_e1_topology()
    plot_e2_phase_transition()
    plot_e4_amortization()
    print("[OK] Regenerated journal-styled fig1-fig3")
