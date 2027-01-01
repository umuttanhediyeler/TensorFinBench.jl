"""
Upgraded Fair-Comparison Runners for:
- E1b: Equal-accuracy Work-Precision curve (QMC-SOTA vs TT-PCA vs TTN-PCA, d=8 hierarchical P1)
- E4:  Amortization aligned to BOTH target_err = 1e-3 (matching E3/E8) and 1e-4,
       evaluated over M_test = 200 Sobol points in the 4D parameter hyperrectangle
       reporting normalized L2 (RMS) and L_inf (Max) errors per Glau et al. (2020).
"""

using CSV
using DataFrames
using LinearAlgebra
using Printf
using Sobol
using Statistics
using TensorFinBench

set_benchmark_threading!(blas_threads = 1)
mkpath("results")

const SEED = 20261228
const DOMAIN = [(0.85, 1.15), (0.85, 1.15), (0.75, 1.25), (0.02, 0.08)]

function warmup_jit()
    C4 = equicorrelated_matrix(4, 0.3)
    m4 = MarketModel(S0 = fill(100.0, 4), sigma = fill(0.25, 4), r = 0.05, T = 1.0, corr = C4)
    p1 = ArithmeticBasketCall(100.0, 4)
    p2 = WorstOfBarrierCall(100.0, 85.0, 4)
    price_qmc(m4, p1; n_samples = 256, n_shifts = 4, use_cv = true)
    price_qmc_adaptive(m4, p1; target_rel_error = 5e-3, n_shifts = 4, init_pow2 = 5, max_pow2 = 8, use_cv = true)
    price_tt_quadrature(m4, p1; n_quad = 8, ordering = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    price_ttn_quadrature(m4, p1; n_quad = 8, coord_mode = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    build_market_parametric_tt(m4, p1; n_nodes = [5, 5, 4, 4], oracle = :qmc_cv, qmc_samples = 256, qmc_shifts = 4, tol = 1e-2, max_rank = 4, max_sweeps = 2)
    price_qmc(m4, p2; n_samples = 256, n_shifts = 4, use_cv = false)
    return nothing
end

function run_e1b_work_precision()
    println("\n=== RUNNING E1b: WORK-PRECISION CURVE (d=8 HIERARCHICAL P1_arith) ===")
    rows = NamedTuple[]
    d = 8
    C_h, _ = hierarchical_factor_matrix(d; beta_market = 0.30, beta_sector = 0.45, sectors = 4)
    perm = deterministic_scramble(d, 42)
    C_scr = scramble_matrix(C_h, perm)
    m = MarketModel(S0 = fill(100.0, d), sigma = fill(0.25, d), r = 0.05, T = 1.0, corr = C_scr)
    p1 = ArithmeticBasketCall(100.0, d)
    ref_val = price_qmc(m, p1; n_samples = 262_144, n_shifts = 16, seed = 99999, use_cv = true).price

    # QMC-SOTA sweep over target tolerances (3-repeat median time)
    for tgt in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
        errs = Float64[]; secs = Float64[]; evals = Int[]
        for rep in 1:3
            GC.gc()
            r = price_qmc_adaptive(m, p1; target_rel_error = tgt, n_shifts = 16, init_pow2 = 7, max_pow2 = 17, seed = SEED + rep, use_cv = true)
            push!(errs, abs(r.price - ref_val) / ref_val)
            push!(secs, r.wall_time_sec)
            push!(evals, r.n_samples)
        end
        push!(rows, (solver = "QMC_SOTA", setting = @sprintf("tgt=%.0e", tgt), rel_err = median(errs), sec = median(secs), evals = Int(round(median(evals))), max_rank = 0))
        @printf("  QMC_SOTA tgt=%.0e | err=%.2e | time=%.4fs | evals=%d\n", tgt, median(errs), median(secs), Int(round(median(evals))))
    end

    # TT-PCA and TTN-PCA sweep over (n_quad, tol, max_rank)
    configs = [
        (12, 1e-2, 12),
        (16, 3e-3, 16),
        (20, 1e-3, 20),
        (24, 3e-4, 24),
        (32, 1e-4, 28),
    ]
    for (nq, tol, mr) in configs
        tt_errs = Float64[]; tt_secs = Float64[]; tt_evals = Int[]; tt_rnks = Int[]
        ttn_errs = Float64[]; ttn_secs = Float64[]; ttn_evals = Int[]; ttn_rnks = Int[]
        for rep in 1:3
            GC.gc()
            rt = price_tt_quadrature(m, p1; n_quad = nq, ordering = :pca, tol = tol, max_rank = mr, max_sweeps = 4, seed = SEED + rep)
            push!(tt_errs, abs(rt.price - ref_val) / ref_val); push!(tt_secs, rt.build_time_sec); push!(tt_evals, rt.n_evals); push!(tt_rnks, rt.max_rank)
            GC.gc()
            rn = price_ttn_quadrature(m, p1; n_quad = nq, coord_mode = :pca, tol = tol, max_rank = mr, init_rank = 6, enrich_rank = 6, max_sweeps = 4, seed = SEED + rep)
            push!(ttn_errs, abs(rn.price - ref_val) / ref_val); push!(ttn_secs, rn.build_time_sec); push!(ttn_evals, rn.n_evals); push!(ttn_rnks, rn.max_rank)
        end
        lbl = @sprintf("nq=%d,tol=%.0e", nq, tol)
        push!(rows, (solver = "TT_PCA", setting = lbl, rel_err = median(tt_errs), sec = median(tt_secs), evals = Int(round(median(tt_evals))), max_rank = Int(round(median(tt_rnks)))))
        push!(rows, (solver = "TTN_PCA", setting = lbl, rel_err = median(ttn_errs), sec = median(ttn_secs), evals = Int(round(median(ttn_evals))), max_rank = Int(round(median(ttn_rnks)))))
        @printf("  %-14s | TT err=%.2e (%.4fs, r=%2d) | TTN err=%.2e (%.4fs, r=%2d)\n",
                lbl, median(tt_errs), median(tt_secs), Int(round(median(tt_rnks))), median(ttn_errs), median(ttn_secs), Int(round(median(ttn_rnks))))
    end

    df = DataFrame(rows)
    CSV.write("results/exp1b_work_precision.csv", df)
    return df
end

function sample_test_thetas(n_pts::Int)
    seq = SobolSeq(4)
    # Skip first 32 points to stay away from boundary/origin
    u = zeros(4)
    for _ in 1:32
        next!(seq, u)
    end
    pts = Vector{Vector{Float64}}(undef, n_pts)
    for i in 1:n_pts
        next!(seq, u)
        pts[i] = [DOMAIN[k][1] + u[k] * (DOMAIN[k][2] - DOMAIN[k][1]) for k in 1:4]
    end
    return pts
end

function run_e4_fair_amortization()
    println("\n=== RUNNING E4 (FAIR): ALIGNED PRECISION TIERS & M_test=200 SOBOL VALIDATION (d=8) ===")
    rows = NamedTuple[]
    n_test = 200
    test_thetas = sample_test_thetas(n_test)

    for regime in ("normal_low_vol", "crisis_high_corr")
        emp = load_empirical_regime(regime, 8)
        m = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)

        # Precompute 200 high-precision reference prices for P1_arith and P2_barrier
        refs = Dict{String, Vector{Float64}}()
        for (pname, is_p1) in [("P1_arith", true), ("P2_barrier", false)]
            vref = Vector{Float64}(undef, n_test)
            for (idx, th) in enumerate(test_thetas)
                mq = MarketModel(S0 = m.S0 .* th[1], sigma = m.sigma .* th[3], r = th[4], T = m.T, corr = m.corr)
                pq = is_p1 ? ArithmeticBasketCall(100.0 * th[2], 8) : WorstOfBarrierCall(100.0 * th[2], 85.0, 8)
                vref[idx] = price_qmc(mq, pq; n_samples = is_p1 ? 32_768 : 65_536, n_shifts = 8, seed = 88000 + idx, use_cv = is_p1).price
            end
            refs[pname] = vref
        end

        # Aligned precision tiers:
        # - P1_arith at 1e-3 (exact match to E3/E8!) using light 4096-sample oracle
        # - P1_arith at 1e-4 (high-precision) using 16384-sample oracle
        # - P2_barrier at 1e-3 (exact match to E3/E8!) using 32768-sample oracle
        specs = [
            ("P1_arith", ArithmeticBasketCall(100.0, 8), 1e-3, :qmc_cv, [7, 7, 5, 5], 4_096, 8, 1e-3, 8),
            ("P1_arith", ArithmeticBasketCall(100.0, 8), 1e-4, :qmc_cv, [9, 9, 7, 5], 16_384, 8, 2e-4, 10),
            ("P2_barrier", WorstOfBarrierCall(100.0, 85.0, 8), 1e-3, :qmc, [9, 9, 7, 5], 32_768, 8, 2e-4, 10),
        ]

        for (pname, p, target_err, orc, nnodes, qmc_n, qmc_s, ttol, mrank) in specs
            use_cv = (p isa ArithmeticBasketCall)
            # Measure QMC-SOTA median query time across 20 test points at the EXACT same target_err
            qmc_times = Float64[]
            for idx in 1:20
                th = test_thetas[idx]
                mq = MarketModel(S0 = m.S0 .* th[1], sigma = m.sigma .* th[3], r = th[4], T = m.T, corr = m.corr)
                pq = use_cv ? ArithmeticBasketCall(100.0 * th[2], 8) : WorstOfBarrierCall(100.0 * th[2], 85.0, 8)
                GC.gc()
                rq = price_qmc_adaptive(mq, pq; target_rel_error = target_err, n_shifts = 16, init_pow2 = 7, max_pow2 = 17, seed = 500 + idx, use_cv = use_cv)
                push!(qmc_times, rq.wall_time_sec)
            end
            t_qmc = median(qmc_times)

            GC.gc()
            pctt = build_market_parametric_tt(
                m, p;
                n_nodes = nnodes, oracle = orc, qmc_samples = qmc_n, qmc_shifts = qmc_s,
                tol = ttol, max_rank = mrank, max_sweeps = 4, seed = SEED,
            )

            # Evaluate across all 200 Sobol test points
            vref = refs[pname]
            vsurr = [eval_parametric(pctt, th) for th in test_thetas]
            diffs = abs.(vsurr .- vref)
            rel_l2 = norm(diffs) / norm(vref)
            rel_linf = maximum(diffs) / maximum(abs.(vref))

            # Online timing across all 200 test points × 5 loops = 1000 evaluations
            t0 = time_ns()
            acc = 0.0
            for _ in 1:5, th in test_thetas
                acc += eval_parametric(pctt, th)
            end
            t_online = ((time_ns() - t0) * 1e-9) / (5 * n_test)
            n_be = breakeven_queries(pctt.offline_time_sec, t_online, t_qmc)

            push!(rows, (
                regime = regime, payoff = pname, target_err = target_err, n_test = n_test,
                qmc_query_sec = t_qmc, offline_sec = pctt.offline_time_sec,
                unique_oracle_evals = pctt.n_oracle_evals, max_rank = pctt.max_rank, n_params = pctt.n_params,
                online_us = t_online * 1e6, online_speedup = t_qmc / t_online,
                breakeven_queries = n_be, test_rel_l2 = rel_l2, test_rel_linf = rel_linf,
            ))
            @printf("  %-16s %-10s (tgt=%.0e) | QMC=%.4fs | Off=%.2fs (%4d) | On=%.2fus (%.0fx) | N_be=%5.0f | L2=%.2e Linf=%.2e\n",
                    regime, pname, target_err, t_qmc, pctt.offline_time_sec, pctt.n_oracle_evals,
                    t_online * 1e6, t_qmc / t_online, n_be, rel_l2, rel_linf)
        end
    end

    df = DataFrame(rows)
    CSV.write("results/exp4_amortization.csv", df)
    return df
end

function main()
    warmup_jit()
    t0 = time_ns()
    run_e1b_work_precision()
    run_e4_fair_amortization()
    @printf("\n=== E1b + FAIR E4 COMPLETED IN %.2f SECONDS ===\n", (time_ns() - t0) * 1e-9)
end

main()
