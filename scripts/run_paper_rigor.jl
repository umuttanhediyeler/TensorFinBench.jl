"""
Reviewer-Proofing Benchmark Suite (E6-E8) and Environment Provenance Logger
for TensorFinBench.jl. Runs under strict single-threaded BLAS parity.
"""

using CSV
using DataFrames
using Dates
using LinearAlgebra
using Printf
using Statistics
using TOML
using TensorFinBench

set_benchmark_threading!(blas_threads = 1)
mkpath("results")

const BASE_SEED = 20261228
const SEEDS = [20261228, 20261229, 20261230, 20261231, 20270101]


function warmup_jit()
    C4 = equicorrelated_matrix(4, 0.3)
    m4 = MarketModel(S0 = fill(100.0, 4), sigma = fill(0.25, 4), r = 0.05, T = 1.0, corr = C4)
    p0 = GeometricBasketCall(100.0, 4)
    p1 = ArithmeticBasketCall(100.0, 4)
    p2 = WorstOfBarrierCall(100.0, 85.0, 4)
    price_qmc(m4, p1; n_samples = 256, n_shifts = 4, use_cv = true)
    price_qmc_adaptive(m4, p1; target_rel_error = 5e-3, n_shifts = 4, init_pow2 = 5, max_pow2 = 8, use_cv = true)
    qmc_delta(m4, p0; n_samples = 256, n_shifts = 4)
    qmc_vega(m4, p0; n_samples = 256, n_shifts = 4)
    price_tt_quadrature(m4, p2; n_quad = 8, ordering = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    price_ttn_quadrature(m4, p2; n_quad = 8, coord_mode = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    return nothing
end

function log_environment_info()
    git_hash = try
        strip(read(`git rev-parse --short HEAD`, String))
    catch
        "unknown"
    end
    cpu_model = try
        strip(read(`sysctl -n machdep.cpu.brand_string`, String))
    catch
        string(Sys.CPU_NAME)
    end
    info = Dict(
        "timestamp_utc" => string(now(UTC)),
        "git_commit" => git_hash,
        "julia_version" => string(VERSION),
        "os" => string(Sys.KERNEL),
        "arch" => string(Sys.ARCH),
        "cpu_model" => cpu_model,
        "cpu_threads" => Sys.CPU_THREADS,
        "blas_threads" => BLAS.get_num_threads(),
        "total_memory_gb" => round(Sys.total_memory() / 1024^3; digits = 2),
    )
    open("results/environment_info.toml", "w") do io
        TOML.print(io, info)
    end
    println("[OK] Environment provenance written to results/environment_info.toml")
    return info
end

function run_e6_p2_ablation()
    println("\n=== RUNNING E6: P2 BARRIER RANK & QUADRATURE ABLATION (d=8) ===")
    rows = NamedTuple[]
    d = 8
    p2 = WorstOfBarrierCall(100.0, 85.0, d)

    for rho in (0.0, 0.85)
        C = equicorrelated_matrix(d, rho)
        m = MarketModel(S0 = fill(100.0, d), sigma = fill(0.25, d), r = 0.05, T = 1.0, corr = C)
        ref_val = price_qmc(m, p2; n_samples = 262_144, n_shifts = 16, seed = BASE_SEED, use_cv = false).price

        for nq in (16, 24), mr in (16, 24, 32)
            r_tt = price_tt_quadrature(
                m, p2;
                n_quad = nq, ordering = :pca, tol = 1e-3, max_rank = mr, max_sweeps = 4, seed = BASE_SEED,
            )
            r_ttn = price_ttn_quadrature(
                m, p2;
                n_quad = nq, coord_mode = :pca, tol = 1e-3, max_rank = mr,
                init_rank = 8, enrich_rank = 8, max_sweeps = 4, seed = BASE_SEED,
            )
            err_tt = abs(r_tt.price - ref_val) / max(ref_val, 1e-12)
            err_ttn = abs(r_ttn.price - ref_val) / max(ref_val, 1e-12)

            push!(rows, (
                d = d, rho = rho, n_quad = nq, max_rank_cap = mr, ref_price = ref_val,
                tt_rel_err = err_tt, tt_rank = r_tt.max_rank, tt_sec = r_tt.build_time_sec,
                ttn_rel_err = err_ttn, ttn_rank = r_ttn.max_rank, ttn_sec = r_ttn.build_time_sec,
            ))
            @printf("  rho=%.2f nq=%2d cap=%2d | TT err=%.2e (r=%2d, %.3fs) | TTN err=%.2e (r=%2d, %.3fs)\n",
                    rho, nq, mr, err_tt, r_tt.max_rank, r_tt.build_time_sec, err_ttn, r_ttn.max_rank, r_ttn.build_time_sec)
        end
    end

    df = DataFrame(rows)
    CSV.write("results/exp6_p2_ablation.csv", df)
    return df
end

function run_e7_greeks_benchmark()
    println("\n=== RUNNING E7: SPECTRAL GREEKS (CHEB-TT) vs CRN-QMC GREEKS (d=8) ===")
    rows = NamedTuple[]
    theta_q = [1.03, 0.97, 1.08, 0.045]

    for regime in ("normal_low_vol", "crisis_high_corr")
        emp = load_empirical_regime(regime, 8)
        m_base = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
        m_q = MarketModel(
            S0 = m_base.S0 .* theta_q[1],
            sigma = m_base.sigma .* theta_q[3],
            r = theta_q[4],
            T = m_base.T,
            corr = m_base.corr,
        )

        # P0 Geometric Basket (exact analytical Delta & Vega ground truth)
        p0_base = GeometricBasketCall(100.0, 8)
        p0_q = GeometricBasketCall(100.0 * theta_q[2], 8)
        exact_ds = dot(m_base.S0, analytical_delta(m_q, p0_q))
        exact_dv = dot(m_base.sigma, analytical_vega(m_q, p0_q))

        dq0 = qmc_delta(m_q, p0_q; n_samples = 65_536, n_shifts = 16, seed = BASE_SEED)
        vq0 = qmc_vega(m_q, p0_q; n_samples = 65_536, n_shifts = 16, seed = BASE_SEED)
        qmc_ds0 = dot(m_base.S0, dq0.values)
        qmc_dv0 = dot(m_base.sigma, vq0.values)
        t_qmc_greeks0 = dq0.wall_time_sec + vq0.wall_time_sec

        pctt0 = build_market_parametric_tt(
            m_base, p0_base;
            n_nodes = [11, 11, 9, 7], oracle = :analytical, tol = 1e-6, max_rank = 14, max_sweeps = 5, seed = BASE_SEED,
        )
        grad_parametric(pctt0, theta_q)
        t0 = time_ns()
        g0 = zeros(4)
        for _ in 1:1000
            g0 = grad_parametric(pctt0, theta_q)
        end
        t_spec0 = ((time_ns() - t0) * 1e-9) / 1000.0

        push!(rows, (
            regime = regime, payoff = "P0_geom",
            ref_dV_dspot = exact_ds, ref_dV_dvol = exact_dv,
            qmc_dspot_rel_err = abs(qmc_ds0 - exact_ds) / abs(exact_ds),
            qmc_dvol_rel_err = abs(qmc_dv0 - exact_dv) / abs(exact_dv),
            qmc_greeks_sec = t_qmc_greeks0,
            spec_dspot_rel_err = abs(g0[1] - exact_ds) / abs(exact_ds),
            spec_dvol_rel_err = abs(g0[3] - exact_dv) / abs(exact_dv),
            spec_greeks_us = t_spec0 * 1e6,
            online_greeks_speedup = t_qmc_greeks0 / t_spec0,
        ))
        @printf("  %-16s P0_geom  | QMC err=(%.2e, %.2e) %.4fs | Spec err=(%.2e, %.2e) %.2fus (%.0fx)\n",
                regime, abs(qmc_ds0 - exact_ds) / abs(exact_ds), abs(qmc_dv0 - exact_dv) / abs(exact_dv), t_qmc_greeks0,
                abs(g0[1] - exact_ds) / abs(exact_ds), abs(g0[3] - exact_dv) / abs(exact_dv), t_spec0 * 1e6, t_qmc_greeks0 / t_spec0)

        # P1 Arithmetic Basket (high-precision CRN-QMC reference)
        p1_base = ArithmeticBasketCall(100.0, 8)
        p1_q = ArithmeticBasketCall(100.0 * theta_q[2], 8)
        ref_dq1 = qmc_delta(m_q, p1_q; n_samples = 262_144, n_shifts = 16, seed = BASE_SEED + 77)
        ref_vq1 = qmc_vega(m_q, p1_q; n_samples = 262_144, n_shifts = 16, seed = BASE_SEED + 77)
        ref_ds1 = dot(m_base.S0, ref_dq1.values)
        ref_dv1 = dot(m_base.sigma, ref_vq1.values)

        dq1 = qmc_delta(m_q, p1_q; n_samples = 65_536, n_shifts = 16, seed = BASE_SEED)
        vq1 = qmc_vega(m_q, p1_q; n_samples = 65_536, n_shifts = 16, seed = BASE_SEED)
        qmc_ds1 = dot(m_base.S0, dq1.values)
        qmc_dv1 = dot(m_base.sigma, vq1.values)
        t_qmc_greeks1 = dq1.wall_time_sec + vq1.wall_time_sec

        pctt1 = build_market_parametric_tt(
            m_base, p1_base;
            n_nodes = [9, 9, 7, 5], oracle = :qmc_cv, qmc_samples = 16_384, qmc_shifts = 8,
            tol = 2e-4, max_rank = 10, max_sweeps = 4, seed = BASE_SEED,
        )
        grad_parametric(pctt1, theta_q)
        t0 = time_ns()
        g1 = zeros(4)
        for _ in 1:1000
            g1 = grad_parametric(pctt1, theta_q)
        end
        t_spec1 = ((time_ns() - t0) * 1e-9) / 1000.0

        push!(rows, (
            regime = regime, payoff = "P1_arith",
            ref_dV_dspot = ref_ds1, ref_dV_dvol = ref_dv1,
            qmc_dspot_rel_err = abs(qmc_ds1 - ref_ds1) / abs(ref_ds1),
            qmc_dvol_rel_err = abs(qmc_dv1 - ref_dv1) / abs(ref_dv1),
            qmc_greeks_sec = t_qmc_greeks1,
            spec_dspot_rel_err = abs(g1[1] - ref_ds1) / abs(ref_ds1),
            spec_dvol_rel_err = abs(g1[3] - ref_dv1) / abs(ref_dv1),
            spec_greeks_us = t_spec1 * 1e6,
            online_greeks_speedup = t_qmc_greeks1 / t_spec1,
        ))
        @printf("  %-16s P1_arith | QMC err=(%.2e, %.2e) %.4fs | Spec err=(%.2e, %.2e) %.2fus (%.0fx)\n",
                regime, abs(qmc_ds1 - ref_ds1) / abs(ref_ds1), abs(qmc_dv1 - ref_dv1) / abs(ref_dv1), t_qmc_greeks1,
                abs(g1[1] - ref_ds1) / abs(ref_ds1), abs(g1[3] - ref_dv1) / abs(ref_dv1), t_spec1 * 1e6, t_qmc_greeks1 / t_spec1)
    end

    df = DataFrame(rows)
    CSV.write("results/exp7_greeks_benchmark.csv", df)
    return df
end

function run_e8_multiseed_stability()
    println("\n=== RUNNING E8: 5-SEED STABILITY ANALYSIS (d=8 EMPIRICAL REGIMES) ===")
    rows = NamedTuple[]
    for regime in ("normal_low_vol", "crisis_high_corr")
        emp = load_empirical_regime(regime, 8)
        m = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)

        for (pname, p) in [("P1_arith", ArithmeticBasketCall(100.0, 8)), ("P2_barrier", WorstOfBarrierCall(100.0, 85.0, 8))]
            use_cv = (p isa ArithmeticBasketCall)
            ref_val = price_qmc(m, p; n_samples = use_cv ? 131_072 : 262_144, n_shifts = 16, seed = 999999, use_cv = use_cv).price

            qmc_errs = Float64[]; qmc_secs = Float64[]
            tt_errs = Float64[]; tt_secs = Float64[]; tt_ranks = Int[]
            ttn_errs = Float64[]; ttn_secs = Float64[]; ttn_ranks = Int[]

            for s in SEEDS
                rq = price_qmc_adaptive(m, p; target_rel_error = 1e-3, n_shifts = 16, init_pow2 = 7, max_pow2 = 17, seed = s, use_cv = use_cv)
                rt = price_tt_quadrature(m, p; n_quad = 16, ordering = :pca, tol = 1e-3, max_rank = 20, max_sweeps = 4, seed = s)
                rn = price_ttn_quadrature(m, p; n_quad = 16, coord_mode = :pca, tol = 1e-3, max_rank = 20, init_rank = 8, enrich_rank = 8, max_sweeps = 4, seed = s)

                push!(qmc_errs, abs(rq.price - ref_val) / ref_val); push!(qmc_secs, rq.wall_time_sec)
                push!(tt_errs, abs(rt.price - ref_val) / ref_val); push!(tt_secs, rt.build_time_sec); push!(tt_ranks, rt.max_rank)
                push!(ttn_errs, abs(rn.price - ref_val) / ref_val); push!(ttn_secs, rn.build_time_sec); push!(ttn_ranks, rn.max_rank)
            end

            for (sname, errs, secs, rnks) in [
                ("QMC_SOTA", qmc_errs, qmc_secs, fill(0, length(SEEDS))),
                ("TT_PCA", tt_errs, tt_secs, tt_ranks),
                ("TTN_PCA", ttn_errs, ttn_secs, ttn_ranks),
            ]
                push!(rows, (
                    regime = regime, payoff = pname, solver = sname, n_seeds = length(SEEDS),
                    err_median = median(errs), err_iqr = quantile(errs, 0.75) - quantile(errs, 0.25),
                    err_min = minimum(errs), err_max = maximum(errs),
                    sec_median = median(secs), sec_iqr = quantile(secs, 0.75) - quantile(secs, 0.25),
                    rank_median = median(rnks),
                ))
                @printf("  %-16s %-10s %-8s | err med=%.2e (IQR=%.2e) | time med=%.4fs\n",
                        regime, pname, sname, median(errs), quantile(errs, 0.75) - quantile(errs, 0.25), median(secs))
            end
        end
    end

    df = DataFrame(rows)
    CSV.write("results/exp8_multiseed_stability.csv", df)
    return df
end

function main()
    warmup_jit()
    t_all = time_ns()
    log_environment_info()
    run_e6_p2_ablation()
    run_e7_greeks_benchmark()
    run_e8_multiseed_stability()
    @printf("\n=== E6-E8 REVIEWER-PROOFING SUITE COMPLETED IN %.2f SECONDS ===\n", (time_ns() - t_all) * 1e-9)
end

main()
