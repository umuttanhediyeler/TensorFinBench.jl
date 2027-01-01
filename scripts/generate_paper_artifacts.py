"""
Automatically generate all LaTeX tables (`paper/tables/*.tex`), environment
macros (`paper/tables/env_macros.tex`), and supplementary publication figures
(`paper/figures/fig4_*.pdf`, `paper/figures/fig5_*.pdf`) directly from
`results/*.csv` and `*.toml` to guarantee zero code-to-manuscript drift.
"""

import csv
import math
import os
import tomllib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("paper/tables", exist_ok=True)
os.makedirs("paper/figures", exist_ok=True)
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


def tex_sci(val, sig=2):
    v = float(val)
    if math.isnan(v):
        return "---"
    if v == 0.0:
        return r"$0$"
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / (10.0 ** exp)
    if -1 <= exp <= 2:
        return f"${v:.{sig}f}$"
    return f"${mant:.{sig}f} \\times 10^{{{exp}}}$"


def tex_time(sec):
    s = float(sec)
    if s < 0.001:
        return f"{s * 1e6:.0f}\\,$\\mu$s"
    if s < 1.0:
        return f"{s * 1e3:.1f}\\,ms"
    return f"{s:.3f}\\,s"


def tex_int(val):
    return f"{int(round(float(val))):,}".replace(",", "{,}")


def clean_mode(s):
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def write_file(path, content):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(content)
    print(f"[GENERATED] {path}")


def gen_env_macros():
    with open("results/environment_info.toml", "rb") as fh:
        env = tomllib.load(fh)
    with open("data/empirical_meta.toml", "rb") as fh:
        meta = tomllib.load(fh)

    lines = [
        f"\\newcommand{{\\EnvJuliaVersion}}{{{env['julia_version']}}}",
        f"\\newcommand{{\\EnvCPU}}{{{env['cpu_model']}}}",
        f"\\newcommand{{\\EnvOS}}{{{env['os']}}}",
        f"\\newcommand{{\\EnvArch}}{{{env['arch']}}}",
        f"\\newcommand{{\\EnvRAMGB}}{{{env['total_memory_gb']}}}",
        f"\\newcommand{{\\EnvBLASThreads}}{{{env['blas_threads']}}}",
        f"\\newcommand{{\\EnvCommit}}{{\\texttt{{{env['git_commit']}}}}}",
    ]
    write_file("paper/tables/env_macros.tex", "\n".join(lines) + "\n")

    # Empirical regime summary table from data/empirical_meta.toml
    tlines = [
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Regime & Window & $d$ & Mean $\bar{\rho}_{ij}$ & $\lambda_1 / d$ & $\lambda_{\min}(C)$ \\",
        r"\midrule",
    ]
    for key, label in [
        ("normal_low_vol_8", ("2017 Normal", "2017-01--2017-12", 8)),
        ("normal_low_vol_16", ("2017 Normal", "2017-01--2017-12", 16)),
        ("crisis_high_corr_8", ("2020 Crisis", "2020-02--2020-06", 8)),
        ("crisis_high_corr_16", ("2020 Crisis", "2020-02--2020-06", 16)),
    ]:
        if key in meta:
            e = meta[key]
            mean_rho = e.get("mean_offdiag_corr", e.get("mean_corr", float("nan")))
            lam1_frac = e.get("top_eigenvalue_share", e.get("lambda1_ratio", float("nan")))
            lmin = e.get("min_eigenvalue", e.get("lambda_min", float("nan")))
            rname, win, dim = label
            tlines.append(
                f"{rname} & {win} & {dim} & {mean_rho:.3f} & {lam1_frac * 100:.1f}\\% & {lmin:.4f} \\\\"
            )
    tlines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_empirical_regimes.tex", "\n".join(tlines) + "\n")


def gen_tab_e1():
    rows = [r for r in read_csv("results/exp1_topology.csv") if int(r["d"]) == 8]
    lines = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Solver & Coordinate / Ordering & Rel.\ Error & Max Rank & Params & Function Evals & Build Time & $I_{\mathrm{dist}}$ \\",
        r"\midrule",
    ]
    for r in rows:
        idist = "---" if math.isnan(float(r["i_dist"])) else f"{float(r['i_dist']):.2f}"
        lines.append(
            f"{r['solver']} & {clean_mode(r['mode'])} & {tex_sci(r['rel_error'])} & "
            f"{r['max_rank']} & {tex_int(r['n_params'])} & {tex_int(r['n_evals'])} & "
            f"{tex_time(r['build_sec'])} & {idist} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e1_topology.tex", "\n".join(lines) + "\n")


def gen_tab_e3_e5():
    rows3 = read_csv("results/exp3_empirical_regimes.csv")
    rows5 = read_csv("results/exp5_d16_scaling.csv")
    lines = [
        r"\begin{tabular}{llc|cc|ccc|ccc}",
        r"\toprule",
        r"Regime & Payoff & $d$ & \multicolumn{2}{c|}{QMC-SOTA} & \multicolumn{3}{c|}{TT-Cross (PCA)} & \multicolumn{3}{c}{TTN-Cross (PCA)} \\",
        r" & & & Rel.\ Err. & Time & Rel.\ Err. & $r_{\max}$ & Time & Rel.\ Err. & $r_{\max}$ & Time \\",
        r"\midrule",
    ]
    for r in rows3 + rows5:
        reg = "2017 Normal" if r["regime"] == "normal_low_vol" else "2020 Crisis"
        lines.append(
            f"{reg} & {clean_mode(r['payoff'])} & {r['d']} & "
            f"{tex_sci(r['qmc_rel_err'])} & {tex_time(r['qmc_sec'])} & "
            f"{tex_sci(r['tt_rel_err'])} & {r['tt_max_rank']} & {tex_time(r['tt_sec'])} & "
            f"{tex_sci(r['ttn_rel_err'])} & {r['ttn_max_rank']} & {tex_time(r['ttn_sec'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e3_e5_empirical.tex", "\n".join(lines) + "\n")


def gen_tab_e4():
    rows = read_csv("results/exp4_amortization.csv")
    lines = [
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Regime & Payoff & QMC-SOTA & Offline (Unique Evals) & Online & Speedup & $N_{\mathrm{be}}$ & Test Rel.\ Err. \\",
        r"\midrule",
    ]
    for r in rows:
        reg = "2017 Normal" if r["regime"] == "normal_low_vol" else "2020 Crisis"
        lines.append(
            f"{reg} & {clean_mode(r['payoff'])} & {tex_time(r['qmc_query_sec'])} & "
            f"{float(r['offline_sec']):.2f}\\,s ({tex_int(r['unique_oracle_evals'])}) & "
            f"{float(r['online_us']):.2f}\\,$\\mu$s & {tex_int(r['online_speedup'])}$\\times$ & "
            f"\\textbf{{{tex_int(r['breakeven_queries'])}}} & {tex_sci(r['test_rel_err'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e4_amortization.tex", "\n".join(lines) + "\n")


def gen_tab_e6():
    rows = read_csv("results/exp6_p2_ablation.csv")
    lines = [
        r"\begin{tabular}{ccc|ccc|ccc}",
        r"\toprule",
        r"$\rho$ & $n_q$ & $r_{\mathrm{cap}}$ & \multicolumn{3}{c|}{TT-Cross (PCA)} & \multicolumn{3}{c}{TTN-Cross (PCA)} \\",
        r" & & & Rel.\ Err. & $r_{\max}$ & Time & Rel.\ Err. & $r_{\max}$ & Time \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{float(r['rho']):.2f} & {r['n_quad']} & {r['max_rank_cap']} & "
            f"{tex_sci(r['tt_rel_err'])} & {r['tt_rank']} & {tex_time(r['tt_sec'])} & "
            f"{tex_sci(r['ttn_rel_err'])} & {r['ttn_rank']} & {tex_time(r['ttn_sec'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e6_ablation.tex", "\n".join(lines) + "\n")


def gen_tab_e7():
    rows = read_csv("results/exp7_greeks_benchmark.csv")
    lines = [
        r"\begin{tabular}{ll|ccc|cccc}",
        r"\toprule",
        r"Regime & Payoff & \multicolumn{3}{c|}{CRN-QMC (65k)} & \multicolumn{4}{c}{Cheb-TT Spectral Greeks} \\",
        r" & & $\Delta$-Err & $\mathcal{V}$-Err & Time & $\Delta$-Err & $\mathcal{V}$-Err & Time & Speedup \\",
        r"\midrule",
    ]
    for r in rows:
        reg = "2017 Normal" if r["regime"] == "normal_low_vol" else "2020 Crisis"
        lines.append(
            f"{reg} & {clean_mode(r['payoff'])} & "
            f"{tex_sci(r['qmc_dspot_rel_err'])} & {tex_sci(r['qmc_dvol_rel_err'])} & {tex_time(r['qmc_greeks_sec'])} & "
            f"{tex_sci(r['spec_dspot_rel_err'])} & {tex_sci(r['spec_dvol_rel_err'])} & "
            f"{float(r['spec_greeks_us']):.2f}\\,$\\mu$s & {tex_int(r['online_greeks_speedup'])}$\\times$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e7_greeks.tex", "\n".join(lines) + "\n")


def gen_tab_e8():
    rows = read_csv("results/exp8_multiseed_stability.csv")
    lines = [
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Regime & Payoff & Solver & Median Rel.\ Err. & Error IQR & Max Error & Median Time \\",
        r"\midrule",
    ]
    for r in rows:
        reg = "2017 Normal" if r["regime"] == "normal_low_vol" else "2020 Crisis"
        lines.append(
            f"{reg} & {clean_mode(r['payoff'])} & {clean_mode(r['solver'])} & "
            f"{tex_sci(r['err_median'])} & {tex_sci(r['err_iqr'])} & {tex_sci(r['err_max'])} & "
            f"{tex_time(r['sec_median'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e8_multiseed.tex", "\n".join(lines) + "\n")


def gen_fig4_d16():
    rows = read_csv("results/exp5_d16_scaling.csv")
    labels = [f"{'2017' if r['regime']=='normal_low_vol' else '2020'}\n{r['payoff']}" for r in rows]
    x = np.arange(len(labels))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))
    for i, (key, name, col) in enumerate([
        ("qmc_rel_err", "QMC-SOTA", "#101010"),
        ("tt_rel_err", "TT-Cross (PCA)", "#5C6BC0"),
        ("ttn_rel_err", "TTN-Cross (PCA)", "#C84B31"),
    ]):
        ax1.bar(x + (i - 1) * w, [float(r[key]) for r in rows], width=w, color=col, label=name)
    ax1.set_yscale("log")
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Relative Error (log scale)")
    ax1.set_title("E5 (d=16): Pricing Accuracy on Empirical S&P 500")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(frameon=False, fontsize=8)

    for i, (key, name, col) in enumerate([
        ("qmc_sec", "QMC-SOTA", "#101010"),
        ("tt_sec", "TT-Cross (PCA)", "#5C6BC0"),
        ("ttn_sec", "TTN-Cross (PCA)", "#C84B31"),
    ]):
        ax2.bar(x + (i - 1) * w, [float(r[key]) for r in rows], width=w, color=col, label=name)
    ax2.set_yscale("log")
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=8)
    ax2.set_ylabel("Wall-Clock Time (s, log scale)")
    ax2.set_title("E5 (d=16): Single-Threaded Build / Pricing Time")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig("paper/figures/fig4_d16_scaling_e5.pdf", bbox_inches="tight")
    fig.savefig("results/figures/fig4_d16_scaling_e5.png", bbox_inches="tight")
    plt.close(fig)
    print("[GENERATED] paper/figures/fig4_d16_scaling_e5.pdf")


def gen_fig5_ablation():
    rows = read_csv("results/exp6_p2_ablation.csv")
    caps = [16, 24, 32]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0))

    for ax, rho, title in [
        (ax1, 0.0, r"E6: $\rho = 0.00$ (Structural Pivot Starvation)"),
        (ax2, 0.85, r"E6: $\rho = 0.85$ (Rank-Convergent Regime)"),
    ]:
        sub = [r for r in rows if abs(float(r["rho"]) - rho) < 1e-9]
        for nq, ls in [(16, "--"), (24, "-")]:
            s_nq = [r for r in sub if int(r["n_quad"]) == nq]
            ax.semilogy(caps, [float(r["tt_rel_err"]) for r in s_nq], marker="o", linestyle=ls, color="#101010", label=f"TT ($n_q={nq}$)")
            ax.semilogy(caps, [float(r["ttn_rel_err"]) for r in s_nq], marker="s", linestyle=ls, color="#C84B31", label=f"TTN ($n_q={nq}$)")
        ax.set_xticks(caps)
        ax.set_xlabel(r"Maximum Bond Rank Cap $r_{\mathrm{cap}}$")
        ax.set_ylabel("Relative Error (log scale)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig("paper/figures/fig5_ablation_e6.pdf", bbox_inches="tight")
    fig.savefig("results/figures/fig5_ablation_e6.png", bbox_inches="tight")
    plt.close(fig)
    print("[GENERATED] paper/figures/fig5_ablation_e6.pdf")


if __name__ == "__main__":
    gen_env_macros()
    gen_tab_e1()
    gen_tab_e3_e5()
    gen_tab_e4()
    gen_tab_e6()
    gen_tab_e7()
    gen_tab_e8()
    gen_fig4_d16()
    gen_fig5_ablation()
