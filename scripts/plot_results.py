"""
Generate publication-quality figures from the preregistered benchmark CSVs
in `results/` and save them to `results/figures/`.
"""

import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("results/figures", exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def read_csv(path):
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def plot_e1_topology():
    rows = [r for r in read_csv("results/exp1_topology.csv") if int(r["d"]) == 8]
    labels = [f"{r['solver']}\n{r['mode']}" for r in rows]
    evals = [int(r["n_evals"]) for r in rows]
    times = [float(r["build_sec"]) for r in rows]
    colors = ["#101010" if r["solver"] == "TT" else "#C84B31" for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(labels))

    ax1.bar(x, evals, color=colors, width=0.62)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("Function Evaluations (log scale)")
    ax1.set_title("E1 (d=8): Evaluation Count — TT vs TTN")
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(x, times, color=colors, width=0.62)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("Build Time (s, log scale)")
    ax2.set_title("E1 (d=8): Wall-Clock Build Time (1 BLAS Thread)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig("results/figures/fig1_topology_e1.png", bbox_inches="tight")
    fig.savefig("results/figures/fig1_topology_e1.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_e2_phase_transition():
    rows = read_csv("results/exp2_phase_transition.csv")
    ds = [2, 4, 8]
    rhos = [0.0, 0.30, 0.60, 0.85]
    payoffs = [("P0_geom", "P0: Geometric (Smooth)"),
               ("P1_arith", "P1: Arithmetic ($C^0$ Kink)"),
               ("P2_barrier", "P2: Worst-of Barrier (Discontinuous)")]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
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
        ax.set_yticklabels([f"d={d}" for d in ds])
        ax.set_xlabel(r"Equicorrelation $\rho$")
        ax.set_title(title, fontsize=9.5)
        for i in range(len(ds)):
            for j in range(len(rhos)):
                val = 10.0 ** grid[i, j]
                txt_col = "white" if grid[i, j] > -2.0 else "black"
                ax.text(j, i, f"{val:.1e}", ha="center", va="center", color=txt_col, fontsize=7.5)

    axes[0].set_ylabel("Basket Dimension $d$")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label(r"$\log_{10}(\mathrm{TT\ Relative\ Error})$")
    fig.suptitle("E2: TT-Cross (PCA) Phase Transition Across Payoff Regularity & Correlation", y=1.02)
    fig.savefig("results/figures/fig2_phase_transition_e2.png", bbox_inches="tight")
    fig.savefig("results/figures/fig2_phase_transition_e2.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_e4_amortization():
    rows = read_csv("results/exp4_amortization.csv")
    qs = np.logspace(0, 5, 200)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, regime, title in [
        (axes[0], "normal_low_vol", "2017 Normal Regime (d=8)"),
        (axes[1], "crisis_high_corr", "2020 Crisis Regime (d=8)"),
    ]:
        for r, col in zip([x for x in rows if x["regime"] == regime], ["#101010", "#C84B31"]):
            t_qmc = float(r["qmc_query_sec"])
            t_off = float(r["offline_sec"])
            t_on = float(r["online_us"]) * 1e-6
            n_be = float(r["breakeven_queries"])
            lbl = r["payoff"]
            ax.loglog(qs, qs * t_qmc, linestyle="--", color=col, alpha=0.75, label=f"{lbl} QMC-SOTA")
            ax.loglog(qs, t_off + qs * t_on, linestyle="-", color=col, linewidth=2.0, label=f"{lbl} Cheb-TT (N_be={int(n_be)})")
            ax.scatter([n_be], [n_be * t_qmc], color=col, s=36, zorder=5)

        ax.set_xlabel("Number of Pricing Queries $N$")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.2)
        ax.legend(fontsize=8, frameon=False)

    axes[0].set_ylabel("Cumulative Wall-Clock Time (s)")
    fig.suptitle("E4: Honest Offline + Online Amortization vs Digitally-Shifted PCA-Sobol QMC", y=1.02)
    fig.tight_layout()
    fig.savefig("results/figures/fig3_amortization_e4.png", bbox_inches="tight")
    fig.savefig("results/figures/fig3_amortization_e4.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_e1_topology()
    plot_e2_phase_transition()
    plot_e4_amortization()
    print("[OK] Generated figures in results/figures/")
