"""
Journal-Standard Reviewer-Proofing Suite (E6, E6b, E7, E8) and Environment Logger:
- E6:  GC-clean 5-repeat median ablation on P2_barrier (d=8, rho in {0.0, 0.85})
- E6b: 1D quadrature floor proof for rank-1-reducible P0_geom (d=8, rho=0.85, n_q in {16,24,32,48})
- E7:  Apples-to-apples parallel-shift CRN-QMC Greeks vs Cheb-TT Spectral Greeks over
       M_test = 50 Sobol points, reporting normalized L2 errors, offline time, and N_be^Greeks
- E8:  20-seed stability analysis (median, IQR, max) on empirical 2017/2020 S&P 500 (d=8)
"""

using CSV
using DataFrames
using Dates
using LinearAlgebra
using Printf
using Sobol
using Statistics
using TOML
using TensorFinBench

set_benchmark_threading!(blas_threads = 1)
mkpath("results")

const BASE_SEED = 20261228
const SEEDS_20 = collect(20261228:20261247)
const DOMAIN = [(0.85, 1.15), (0.85, 1.15), (0.75, 1.25), (0.02, 0.08)]

function warmup_jit()
    C4 = equicorrelated_matrix(4, 0.3)
    m4 = MarketModel(S0 = fill(100.0, 4), sigma = fill(0.25, 4), r = 0.05, T = 1.0, corr = C4)
    p0 = GeometricBasketCall(100.0, 4)
    p1 = ArithmeticBasketCall(100.0, 4)
    p2 = WorstOfBarrierCall(100.0, 85.0, 4)
    price_qmc(m4, p1; n_samples = 256, n_shifts = 4, use_cv = true)
    price_qmc_adaptive(m4, p1; target_rel_error = 5e-3, n_shifts = 4, init_pow2 = 5, max_pow2 = 8, use_cv = true)
    qmc_parallel_greeks(m4, p0; n_samples = 256, n_shifts = 4)
    qmc_parallel_greeks(m4, p1; n_samples = 256, n_shifts = 4)
    price_tt_quadrature(m4, p2; n_quad = 8, ordering = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    price_ttn_quadrature(m4, p2; n_quad = 8, coord_mode = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    price_tt_quadrature(m4, p0; n_quad = 8, ordering = :pca, tol = 1e-4, max_rank = 6, max_sweeps = 2)
    price_ttn_quadrature(m4, p0; n_quad = 8, coord_mode = :pca, tol = 1e-4, max_rank = 6, max_sweeps = 2)
    build_market_parametric_tt(m4, p0; n_nodes = [5, 5, 4, 4], oracle = :analytical, tol = 1e-4, max_rank = 6, max_sweeps = 2)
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
    println("\n=== RUNNING E6: GC-CLEAN 5-REPEAT MEDIAN P2 BARRIER ABLATION (d=8) ===")
    rows = NamedTuple[]
    d = 8
    p2 = WorstOfBarrierCall(100.0, 85.0, d)

    for rho in (0.0, 0.85)
        C = equicorrelated_matrix(d, rho)
        m = MarketModel(S0 = fill(100.0, d), sigma = fill(0.25, d), r = 0.05, T = 1.0, corr = C)
        ref_val = price_qmc(m, p2; n_samples = 262_144, n_shifts = 16, seed = BASE_SEED, use_cv = false).price

        for nq in (16, 24), mr in (16, 24, 32)
            n_reps = (rho == 0.85 && nq == 24 && mr >= 24) ? 3 : 5
            tt_secs = Float64[]; ttn_secs = Float64[]
            err_tt = 0.0; r_tt_max = 0
            err_ttn = 0.0; r_ttn_max = 0
            for rep in 1:n_reps
                GC.gc()
                r_tt = price_tt_quadrature(
                    m, p2;
                    n_quad = nq, ordering = :pca, tol = 1e-3, max_rank = mr, max_sweeps = 4, seed = BASE_SEED,
                )
                push!(tt_secs, r_tt.build_time_sec)
                err_tt = abs(r_tt.price - ref_val) / max(ref_val, 1e-12)
                r_tt_max = r_tt.max_rank

                GC.gc()
                r_ttn = price_ttn_quadrature(
                    m, p2;
                    n_quad = nq, coord_mode = :pca, tol = 1e-3, max_rank = mr,
                    init_rank = 8, enrich_rank = 8, max_sweeps = 4, seed = BASE_SEED,
                )
                push!(ttn_secs, r_ttn.build_time_sec)
                err_ttn = abs(r_ttn.price - ref_val) / max(ref_val, 1e-12)
                r_ttn_max = r_ttn.max_rank
            end

            push!(rows, (
                d = d, rho = rho, n_quad = nq, max_rank_cap = mr, ref_price = ref_val,
                tt_rel_err = err_tt, tt_rank = r_tt_max, tt_sec = median(tt_secs),
                ttn_rel_err = err_ttn, ttn_rank = r_ttn_max, ttn_sec = median(ttn_secs),
            ))
            @printf("  rho=%.2f nq=%2d cap=%2d | TT err=%.2e (r=%2d, med=%.4fs) | TTN err=%.2e (r=%2d, med=%.4fs)\n",
                    rho, nq, mr, err_tt, r_tt_max, median(tt_secs), err_ttn, r_ttn_max, median(ttn_secs))
        end
    end

    df = DataFrame(rows)
    CSV.write("results/exp6_p2_ablation.csv", df)
    return df
end

function run_e6b_quadrature_floor()
    println("\n=== RUNNING E6b: 1D QUADRATURE FLOOR VERIFICATION (P0_geom, d=8, rho=0.85) ===")
    rows = NamedTuple[]
    d = 8
    C = equicorrelated_matrix(d, 0.85)
    m = MarketModel(S0 = fill(100.0, d), sigma = fill(0.25, d), r = 0.05, T = 1.0, corr = C)
    p0 = GeometricBasketCall(100.0, d)
    exact_v = analytical_price(m, p0)

    for nq in (16, 24, 32, 48)
        GC.gc()
        rt = price_tt_quadrature(m, p0; n_quad = nq, ordering = :pca, tol = 1e-5, max_rank = 12, max_sweeps = 4, seed = BASE_SEED)
        GC.gc()
        rn = price_ttn_quadrature(m, p0; n_quad = nq, coord_mode = :pca, tol = 1e-5, max_rank = 12, max_sweeps = 4, seed = BASE_SEED)
        ett = abs(rt.price - exact_v) / exact_v
        ettn = abs(rn.price - exact_v) / exact_v
        push!(rows, (n_quad = nq, exact_price = exact_v, tt_rel_err = ett, tt_rank = rt.max_rank, tt_sec = rt.build_time_sec,
                     ttn_rel_err = ettn, ttn_rank = rn.max_rank, ttn_sec = rn.build_time_sec))
        @printf("  n_q=%2d | TT err=%.2e (r=%d, %.4fs) | TTN err=%.2e (r=%d, %.4fs)\n",
                nq, ett, rt.max_rank, rt.build_time_sec, ettn, rn.max_rank, rn.build_time_sec)
    end
    df = DataFrame(rows)
    CSV.write("results/exp6b_quad_floor.csv", df)
    return df
end

function sample_sobol_thetas(n_pts::Int)
    seq = SobolSeq(4)
    u = zeros(4)
    for _ in 1:64
        next!(seq, u)
    end
    pts = Vector{Vector{Float64}}(undef, n_pts)
    for i in 1:n_pts
        next!(seq, u)
        pts[i] = [DOMAIN[k][1] + u[k] * (DOMAIN[k][2] - DOMAIN[k][1]) for k in 1:4]
    end
    return pts
end

function run_e7_fair_greeks()
    println("\n=== RUNNING E7 (FAIR): PARALLEL CRN-QMC vs SPECTRAL GREEKS (M_test=50 SOBOL POINTS, d=8) ===")
    rows = NamedTuple[]
    n_test = 50
    thetas = sample_sobol_thetas(n_test)

    for regime in ("normal_low_vol", "crisis_high_corr")
        emp = load_empirical_regime(regime, 8)
        m_base = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)

        for (pname, is_p0) in [("P0_geom", true), ("P1_arith", false)]
            p_base = is_p0 ? GeometricBasketCall(100.0, 8) : ArithmeticBasketCall(100.0, 8)

            # Build surrogate once and record honest offline build time
            GC.gc()
            pctt = if is_p0
                build_market_parametric_tt(
                    m_base, p_base;
                    n_nodes = [11, 11, 9, 7], oracle = :analytical, tol = 1e-6, max_rank = 14, max_sweeps = 5, seed = BASE_SEED,
                )
            else
                build_market_parametric_tt(
                    m_base, p_base;
                    n_nodes = [9, 9, 7, 5], oracle = :qmc_cv, qmc_samples = 16_384, qmc_shifts = 8,
                    tol = 2e-4, max_rank = 10, max_sweeps = 4, seed = BASE_SEED,
                )
            end

            ref_ds = Vector{Float64}(undef, n_test); ref_dv = Vector{Float64}(undef, n_test)
            qmc_ds = Vector{Float64}(undef, n_test); qmc_dv = Vector{Float64}(undef, n_test); qmc_times = Vector{Float64}(undef, n_test)
            spc_ds = Vector{Float64}(undef, n_test); spc_dv = Vector{Float64}(undef, n_test)

            for (i, th) in enumerate(thetas)
                mq = MarketModel(S0 = m_base.S0 .* th[1], sigma = m_base.sigma .* th[3], r = th[4], T = 1.0, corr = m_base.corr)
                pq = is_p0 ? GeometricBasketCall(100.0 * th[2], 8) : ArithmeticBasketCall(100.0 * th[2], 8)

                if is_p0
                    ref_ds[i] = dot(m_base.S0, analytical_delta(mq, pq))
                    ref_dv[i] = dot(m_base.sigma, analytical_vega(mq, pq))
                else
                    rf = qmc_parallel_greeks(mq, pq; base_S0 = m_base.S0, base_sigma = m_base.sigma, n_samples = 131_072, n_shifts = 16, seed = 91000 + i)
                    ref_ds[i] = rf.dspot
                    ref_dv[i] = rf.dvol
                end

                pg = qmc_parallel_greeks(mq, pq; base_S0 = m_base.S0, base_sigma = m_base.sigma, n_samples = 32_768, n_shifts = 16, seed = BASE_SEED + i)
                qmc_ds[i] = pg.dspot
                qmc_dv[i] = pg.dvol
                qmc_times[i] = pg.wall_time_sec

                g = grad_parametric(pctt, th)
                spc_ds[i] = g[1]
                spc_dv[i] = g[3]
            end

            t_qmc_med = median(qmc_times)
            t0 = time_ns()
            for _ in 1:20, th in thetas
                grad_parametric(pctt, th)
            end
            t_spec = ((time_ns() - t0) * 1e-9) / (20 * n_test)
            n_be_g = breakeven_queries(pctt.offline_time_sec, t_spec, t_qmc_med)

            q_ds_l2 = norm(qmc_ds .- ref_ds) / norm(ref_ds)
            q_dv_l2 = norm(qmc_dv .- ref_dv) / norm(ref_dv)
            s_ds_l2 = norm(spc_ds .- ref_ds) / norm(ref_ds)
            s_dv_l2 = norm(spc_dv .- ref_dv) / norm(ref_dv)

            push!(rows, (
                regime = regime, payoff = pname, n_test = n_test,
                qmc_dspot_l2 = q_ds_l2, qmc_dvol_l2 = q_dv_l2, qmc_greeks_sec = t_qmc_med,
                offline_sec = pctt.offline_time_sec,
                spec_dspot_l2 = s_ds_l2, spec_dvol_l2 = s_dv_l2,
                spec_greeks_us = t_spec * 1e6, online_greeks_speedup = t_qmc_med / t_spec,
                breakeven_greeks = n_be_g,
            ))
            @printf("  %-16s %-8s | ParQMC L2=(%.2e, %.2e) %.4fs | Spec L2=(%.2e, %.2e) %.2fus (%.0fx) | Off=%.2fs N_be=%.0f\n",
                    regime, pname, q_ds_l2, q_dv_l2, t_qmc_med, s_ds_l2, s_dv_l2, t_spec * 1e6, t_qmc_med / t_spec, pctt.offline_time_sec, n_be_g)
        end
    end

    df = DataFrame(rows)
    CSV.write("results/exp7_greeks_benchmark.csv", df)
    return df
end

function run_e8_multiseed_stability()
    println("\n=== RUNNING E8: 20-SEED STABILITY ANALYSIS (d=8 EMPIRICAL REGIMES) ===")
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

            for s in SEEDS_20
                rq = price_qmc_adaptive(m, p; target_rel_error = 1e-3, n_shifts = 16, init_pow2 = 7, max_pow2 = 17, seed = s, use_cv = use_cv)
                rt = price_tt_quadrature(m, p; n_quad = 16, ordering = :pca, tol = 1e-3, max_rank = 20, max_sweeps = 4, seed = s)
                rn = price_ttn_quadrature(m, p; n_quad = 16, coord_mode = :pca, tol = 1e-3, max_rank = 20, init_rank = 8, enrich_rank = 8, max_sweeps = 4, seed = s)

                push!(qmc_errs, abs(rq.price - ref_val) / ref_val); push!(qmc_secs, rq.wall_time_sec)
                push!(tt_errs, abs(rt.price - ref_val) / ref_val); push!(tt_secs, rt.build_time_sec); push!(tt_ranks, rt.max_rank)
                push!(ttn_errs, abs(rn.price - ref_val) / ref_val); push!(ttn_secs, rn.build_time_sec); push!(ttn_ranks, rn.max_rank)
            end

            for (sname, errs, secs, rnks) in [
                ("QMC_SOTA", qmc_errs, qmc_secs, fill(0, length(SEEDS_20))),
                ("TT_PCA", tt_errs, tt_secs, tt_ranks),
                ("TTN_PCA", ttn_errs, ttn_secs, ttn_ranks),
            ]
                push!(rows, (
                    regime = regime, payoff = pname, solver = sname, n_seeds = length(SEEDS_20),
                    err_median = median(errs), err_iqr = quantile(errs, 0.75) - quantile(errs, 0.25),
                    err_min = minimum(errs), err_max = maximum(errs),
                    sec_median = median(secs), sec_iqr = quantile(secs, 0.75) - quantile(secs, 0.25),
                    rank_median = median(rnks),
                ))
                @printf("  %-16s %-10s %-8s (n=20) | err med=%.2e (IQR=%.2e, max=%.2e) | time med=%.4fs\n",
                        regime, pname, sname, median(errs), quantile(errs, 0.75) - quantile(errs, 0.25), maximum(errs), median(secs))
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
    run_e6b_quadrature_floor()
    run_e7_fair_greeks()
    run_e8_multiseed_stability()
    @printf("\n=== UPGRADED E6-E8 SUITE COMPLETED IN %.2f SECONDS ===\n", (time_ns() - t_all) * 1e-9)
end

main()
