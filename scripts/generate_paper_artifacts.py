"""
Automatically generate all booktabs-compliant LaTeX tables (`paper/tables/*.tex`),
environment macros (`paper/tables/env_macros.tex`), and journal-styled figures
(`fig4`, `fig5`) directly from `results/*.csv` and `*.toml` with uniform
scientific notation across all error columns.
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
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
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


def tex_sci(val, sig=2):
    v = float(val)
    if math.isnan(v):
        return "---"
    if v == 0.0:
        return r"$0.00\times 10^{0}$"
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / (10.0 ** exp)
    return f"${mant:.{sig}f}\\times 10^{{{exp}}}$"


def tex_pow10(val):
    exp = int(round(math.log10(float(val))))
    return f"$10^{{{exp}}}$"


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

    tlines = [
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\toprule",
        r"Regime & Year ($N_{\mathrm{obs}}$) & $d$ & $\bar{\sigma}$ & $\bar{\rho}_{ij}$ & $\bar{\rho}_{\mathrm{intra}}$ & $\lambda_1 / d$ & $\lambda_{\min}$ & $\kappa(C)$ \\",
        r"\midrule",
    ]
    items = [
        ("normal_low_vol_8", ("2017 Normal", "2017", 8)),
        ("normal_low_vol_16", ("2017 Normal", "2017", 16)),
        ("crisis_high_corr_8", ("2020 Crisis", "2020", 8)),
        ("crisis_high_corr_16", ("2020 Crisis", "2020", 16)),
    ]
    for idx, (key, (rname, yr, dim)) in enumerate(items):
        if idx == 2:
            tlines.append(r"\addlinespace[4pt]")
        e = meta[key]
        nobs = int(e["n_obs_returns"])
        mvol = float(e["mean_annualized_vol"])
        mrho = float(e["mean_off_diag_corr"])
        intra = float(e["mean_intra_sector_corr"])
        lam1_pct = 100.0 * float(e["max_eigval"]) / float(dim)
        lmin = float(e["min_eigval"])
        cond = float(e["cond_number"])
        tlines.append(
            f"{rname} & {yr} ({nobs}) & {dim} & {mvol:.3f} & {mrho:.3f} & {intra:.3f} & {lam1_pct:.1f}\\% & {lmin:.4f} & {cond:.1f} \\\\"
        )
    tlines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_empirical_regimes.tex", "\n".join(tlines) + "\n")


def gen_tab_e1():
    rows = [r for r in read_csv("results/exp1_topology.csv") if int(r["d"]) == 8]
    lines = [
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Solver & Coordinate / Ordering & Rel.\ Error & $r_{\max}$ & Params & Function Evals & Build Time & $I_{\mathrm{dist}}$ \\",
        r"\midrule",
    ]
    prev_solver = None
    for r in rows:
        if prev_solver is not None and r["solver"] != prev_solver:
            lines.append(r"\addlinespace[4pt]")
        prev_solver = r["solver"]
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
        r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{QMC-SOTA} & \multicolumn{3}{c}{TT-Cross (PCA)} & \multicolumn{3}{c}{TTN-Cross (PCA)} \\",
        r"\cmidrule(lr){4-5} \cmidrule(lr){6-8} \cmidrule(lr){9-11}",
        r"Regime & Payoff & $d$ & Rel.\ Err. & Time & Rel.\ Err. & $r_{\max}$ & Time & Rel.\ Err. & $r_{\max}$ & Time \\",
        r"\midrule",
    ]
    all_rows = rows3 + rows5
    for idx, r in enumerate(all_rows):
        if idx in (3, 6, 9):
            lines.append(r"\addlinespace[4pt]")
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
        r"\begin{tabular}{@{}llcrrrrrrr@{}}",
        r"\toprule",
        r"Regime & Payoff & Target & QMC-SOTA & Offline (Evals) & Online & Speedup & $N_{\mathrm{be}}$ & Rel.\ $L^2$ & Rel.\ $L^\infty$ \\",
        r"\midrule",
    ]
    for idx, r in enumerate(rows):
        if idx == 3:
            lines.append(r"\addlinespace[4pt]")
        reg = "2017 Normal" if r["regime"] == "normal_low_vol" else "2020 Crisis"
        lines.append(
            f"{reg} & {clean_mode(r['payoff'])} & {tex_pow10(r['target_err'])} & "
            f"{tex_time(r['qmc_query_sec'])} & "
            f"{float(r['offline_sec']):.2f}\\,s ({tex_int(r['unique_oracle_evals'])}) & "
            f"{float(r['online_us']):.2f}\\,$\\mu$s & {tex_int(r['online_speedup'])}$\\times$ & "
            f"\\textbf{{{tex_int(r['breakeven_queries'])}}} & "
            f"{tex_sci(r['test_rel_l2'])} & {tex_sci(r['test_rel_linf'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e4_amortization.tex", "\n".join(lines) + "\n")


def gen_tab_e6():
    rows = read_csv("results/exp6_p2_ablation.csv")
    lines = [
        r"\begin{tabular}{@{}rrrrrrrrr@{}}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{TT-Cross (PCA)} & \multicolumn{3}{c}{TTN-Cross (PCA)} \\",
        r"\cmidrule(lr){4-6} \cmidrule(lr){7-9}",
        r"$\rho$ & $n_q$ & $r_{\mathrm{cap}}$ & Rel.\ Err. & $r_{\max}$ & Med.\ Time & Rel.\ Err. & $r_{\max}$ & Med.\ Time \\",
        r"\midrule",
    ]
    for idx, r in enumerate(rows):
        if idx == 6:
            lines.append(r"\addlinespace[4pt]")
        lines.append(
            f"{float(r['rho']):.2f} & {r['n_quad']} & {r['max_rank_cap']} & "
            f"{tex_sci(r['tt_rel_err'])} & {r['tt_rank']} & {tex_time(r['tt_sec'])} & "
            f"{tex_sci(r['ttn_rel_err'])} & {r['ttn_rank']} & {tex_time(r['ttn_sec'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e6_ablation.tex", "\n".join(lines) + "\n")


def gen_tab_e6b():
    rows = read_csv("results/exp6b_quad_floor.csv")
    lines = [
        r"\begin{tabular}{@{}rrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{TT-Cross (PCA)} & \multicolumn{3}{c}{TTN-Cross (PCA)} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"$n_q$ & Rel.\ Err. & $r_{\max}$ & Time & Rel.\ Err. & $r_{\max}$ & Time \\",
        r"\midrule",
    ]
    for r in rows:
        lines.append(
            f"{r['n_quad']} & {tex_sci(r['tt_rel_err'])} & {r['tt_rank']} & {tex_time(r['tt_sec'])} & "
            f"{tex_sci(r['ttn_rel_err'])} & {r['ttn_rank']} & {tex_time(r['ttn_sec'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e6b_quad_floor.tex", "\n".join(lines) + "\n")


def gen_tab_e7():
    rows = read_csv("results/exp7_greeks_benchmark.csv")
    lines = [
        r"\begin{tabular}{@{}llrrrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Parallel CRN-QMC (32k)} & \multicolumn{6}{c}{Cheb-TT Spectral Greeks ($M_{\mathrm{test}}=50$)} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-11}",
        r"Regime & Payoff & $\Delta$-$L^2$ & $\mathcal{V}$-$L^2$ & Time & Offline & $\Delta$-$L^2$ & $\mathcal{V}$-$L^2$ & Online & Speedup & $N_{\mathrm{be}}^{\mathrm{G}}$ \\",
        r"\midrule",
    ]
    for idx, r in enumerate(rows):
        if idx == 2:
            lines.append(r"\addlinespace[4pt]")
        reg = "2017 Normal" if r["regime"] == "normal_low_vol" else "2020 Crisis"
        lines.append(
            f"{reg} & {clean_mode(r['payoff'])} & "
            f"{tex_sci(r['qmc_dspot_l2'])} & {tex_sci(r['qmc_dvol_l2'])} & {tex_time(r['qmc_greeks_sec'])} & "
            f"{tex_time(r['offline_sec'])} & "
            f"{tex_sci(r['spec_dspot_l2'])} & {tex_sci(r['spec_dvol_l2'])} & "
            f"{float(r['spec_greeks_us']):.2f}\\,$\\mu$s & {tex_int(r['online_greeks_speedup'])}$\\times$ & "
            f"\\textbf{{{tex_int(r['breakeven_greeks'])}}} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_file("paper/tables/tab_e7_greeks.tex", "\n".join(lines) + "\n")


def gen_tab_e8():
    rows = read_csv("results/exp8_multiseed_stability.csv")
    lines = [
        r"\begin{tabular}{@{}lllrrrr@{}}",
        r"\toprule",
        r"Regime & Payoff & Solver & Median Rel.\ Err. & Error IQR & Max Error & Median Time \\",
        r"\midrule",
    ]
    for idx, r in enumerate(rows):
        if idx in (3, 6, 9):
            lines.append(r"\addlinespace[4pt]")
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
    labels = [f"{'2017' if r['regime']=='normal_low_vol' else '2020'}\n{r['payoff'].replace('_', ' ')}" for r in rows]
    x = np.arange(len(labels))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.8))
    for i, (key, name, col) in enumerate([
        ("qmc_rel_err", "QMC-SOTA", COL_NAVY),
        ("tt_rel_err", "TT-Cross (PCA)", COL_SLATE),
        ("ttn_rel_err", "TTN-Cross (PCA)", COL_CRIMSON),
    ]):
        ax1.bar(x + (i - 1) * w, [float(r[key]) for r in rows], width=w, color=col, label=name)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylabel("Relative Error (log scale)")
    ax1.set_title("(a) Pricing Accuracy on S&P 500 ($d=16$)")
    ax1.grid(axis="y", linestyle=":", alpha=0.35)
    ax1.legend(frameon=False, fontsize=8.0)

    for i, (key, name, col) in enumerate([
        ("qmc_sec", "QMC-SOTA", COL_NAVY),
        ("tt_sec", "TT-Cross (PCA)", COL_SLATE),
        ("ttn_sec", "TTN-Cross (PCA)", COL_CRIMSON),
    ]):
        ax2.bar(x + (i - 1) * w, [float(r[key]) for r in rows], width=w, color=col, label=name)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8)
    ax2.set_ylabel("Wall-Clock Time (s, log scale)")
    ax2.set_title("(b) Single-Threaded Build / Pricing Time ($d=16$)")
    ax2.grid(axis="y", linestyle=":", alpha=0.35)

    fig.tight_layout(w_pad=1.8)
    fig.savefig("paper/figures/fig4_d16_scaling_e5.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig("results/figures/fig4_d16_scaling_e5.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("[GENERATED] paper/figures/fig4_d16_scaling_e5.pdf")


def gen_fig5_ablation():
    rows = read_csv("results/exp6_p2_ablation.csv")
    caps = [16, 24, 32]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.7))

    for ax, rho, title in [
        (ax1, 0.0, r"(a) $\rho = 0.00$ (Structural Pivot Starvation)"),
        (ax2, 0.85, r"(b) $\rho = 0.85$ (Rank-Convergent Regime)"),
    ]:
        sub = [r for r in rows if abs(float(r["rho"]) - rho) < 1e-9]
        for nq, ls in [(16, "--"), (24, "-")]:
            s_nq = [r for r in sub if int(r["n_quad"]) == nq]
            ax.semilogy(caps, [float(r["tt_rel_err"]) for r in s_nq], marker="o", markersize=5, linestyle=ls, color=COL_NAVY, label=f"TT ($n_q={nq}$)")
            ax.semilogy(caps, [float(r["ttn_rel_err"]) for r in s_nq], marker="s", markersize=5, linestyle=ls, color=COL_CRIMSON, label=f"TTN ($n_q={nq}$)")
        ax.set_xticks(caps)
        ax.set_xlabel(r"Maximum Bond Rank Cap $r_{\mathrm{cap}}$")
        ax.set_ylabel("Relative Error (log scale)")
        ax.set_title(title)
        ax.grid(True, which="both", linestyle=":", alpha=0.30)
        ax.legend(frameon=False, fontsize=8.0)

    fig.tight_layout(w_pad=1.8)
    fig.savefig("paper/figures/fig5_ablation_e6.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig("results/figures/fig5_ablation_e6.png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("[GENERATED] paper/figures/fig5_ablation_e6.pdf")


if __name__ == "__main__":
    gen_env_macros()
    gen_tab_e1()
    gen_tab_e3_e5()
    gen_tab_e4()
    gen_tab_e6()
    gen_tab_e6b()
    gen_tab_e7()
    gen_tab_e8()
    gen_fig4_d16()
    gen_fig5_ablation()
