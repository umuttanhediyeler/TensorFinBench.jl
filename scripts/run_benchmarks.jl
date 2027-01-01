"""
Full Preregistered Experimental Benchmark Suite (E1–E4) for TensorFinBench.jl.
Enforces single-threaded BLAS parity and writes reproducible CSV artifacts to `results/`.
"""

using CSV
using DataFrames
using LinearAlgebra
using Printf
using Statistics
using TensorFinBench

set_benchmark_threading!(blas_threads = 1)
mkpath("results")

const SEED = 20261228

function warmup_jit()
    C4 = equicorrelated_matrix(4, 0.3)
    m4 = MarketModel(S0 = fill(100.0, 4), sigma = fill(0.25, 4), r = 0.05, T = 1.0, corr = C4)
    p1 = ArithmeticBasketCall(100.0, 4)
    price_mc(m4, p1; n_samples = 256)
    price_qmc(m4, p1; n_samples = 256, n_shifts = 4, use_cv = true)
    price_qmc_adaptive(m4, p1; target_rel_error = 5e-3, n_shifts = 4, init_pow2 = 5, max_pow2 = 8, use_cv = true)
    price_tt_quadrature(m4, p1; n_quad = 8, ordering = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    price_ttn_quadrature(m4, p1; n_quad = 8, coord_mode = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    return nothing
end

# ---------------------------------------------------------------------------
# E1: Correlation Topology & Variable Ordering (TT vs TTN)
# ---------------------------------------------------------------------------
function run_e1_topology()
    println("\n=== RUNNING E1: TOPOLOGY & VARIABLE ORDERING (TT vs TTN) ===")
    rows = NamedTuple[]
    for d in (4, 8)
        n_sec = d == 4 ? 2 : 4
        C_hier, _ = hierarchical_factor_matrix(d; sectors = n_sec, beta_market = 0.30, beta_sector = 0.45)
        C_scr = scramble_matrix(C_hier, deterministic_scramble(d, SEED))
        m = MarketModel(S0 = fill(100.0, d), sigma = fill(0.25, d), r = 0.05, T = 1.0, corr = C_scr)
        p1 = ArithmeticBasketCall(100.0, d)
        ref = price_qmc(m, p1; n_samples = 131_072, n_shifts = 16, seed = SEED, use_cv = true)

        for ord in (:cholesky_natural, :cholesky_fiedler, :sym_sqrt_natural, :sym_sqrt_fiedler, :pca)
            r = price_tt_quadrature(m, p1; n_quad = 16, ordering = ord, tol = 1e-3, max_rank = 20, max_sweeps = 5, seed = SEED)
            rel_err = abs(r.price - ref.price) / ref.price
            push!(rows, (
                d = d, solver = "TT", mode = string(ord),
                price = r.price, ref_price = ref.price, rel_error = rel_err,
                max_rank = r.max_rank, n_params = r.n_params, n_evals = r.n_evals,
                build_sec = r.build_time_sec, contract_sec = r.contract_time_sec,
                i_dist = r.entanglement_dist,
            ))
            @printf("  d=%d | TT  %-18s | relErr=%.2e | rank=%2d | evals=%7d | build=%.3fs | I_dist=%.2f\n",
                    d, string(ord), rel_err, r.max_rank, r.n_evals, r.build_time_sec, r.entanglement_dist)
        end

        for (cm, ts) in ((:sym_sqrt, :natural), (:sym_sqrt, :spectral), (:pca, :natural))
            r = price_ttn_quadrature(m, p1; n_quad = 16, coord_mode = cm, tree_strategy = ts,
                                     tol = 1e-3, max_rank = 20, init_rank = 10, enrich_rank = 10, max_sweeps = 5, seed = SEED)
            rel_err = abs(r.price - ref.price) / ref.price
            push!(rows, (
                d = d, solver = "TTN", mode = "$(cm)_$(ts)",
                price = r.price, ref_price = ref.price, rel_error = rel_err,
                max_rank = r.max_rank, n_params = r.n_params, n_evals = r.n_evals,
                build_sec = r.build_time_sec, contract_sec = r.contract_time_sec,
                i_dist = NaN,
            ))
            @printf("  d=%d | TTN %-18s | relErr=%.2e | rank=%2d | evals=%7d | build=%.3fs\n",
                    d, "$(cm)_$(ts)", rel_err, r.max_rank, r.n_evals, r.build_time_sec)
        end
    end
    df = DataFrame(rows)
    CSV.write("results/exp1_topology.csv", df)
    return df
end

# ---------------------------------------------------------------------------
# E2: (rho, d) Payoff Regularity & Discontinuity Phase Transition Map
# ---------------------------------------------------------------------------
function run_e2_phase_transition()
    println("\n=== RUNNING E2: (rho, d) DISCONTINUITY PHASE TRANSITION MAP ===")
    rows = NamedTuple[]
    for d in (2, 4, 8), rho in (0.0, 0.30, 0.60, 0.85)
        C = equicorrelated_matrix(d, rho)
        m = MarketModel(S0 = fill(100.0, d), sigma = fill(0.25, d), r = 0.05, T = 1.0, corr = C)
        payoffs = [
            ("P0_geom", GeometricBasketCall(100.0, d)),
            ("P1_arith", ArithmeticBasketCall(100.0, d)),
            ("P2_barrier", WorstOfBarrierCall(100.0, 85.0, d)),
        ]
        for (pname, p) in payoffs
            ref_val = if p isa GeometricBasketCall
                analytical_price(m, p)
            elseif p isa ArithmeticBasketCall
                price_qmc(m, p; n_samples = 131_072, n_shifts = 16, seed = SEED, use_cv = true).price
            else
                price_qmc(m, p; n_samples = 262_144, n_shifts = 16, seed = SEED, use_cv = false).price
            end

            r_qmc = price_qmc_adaptive(m, p; target_rel_error = 1e-3, n_shifts = 16, init_pow2 = 7, max_pow2 = 16,
                                       seed = SEED + 7, use_cv = (p isa ArithmeticBasketCall))
            r_tt = price_tt_quadrature(m, p; n_quad = 16, ordering = :pca, tol = 1e-3, max_rank = 24, max_sweeps = 5, seed = SEED)
            r_ttn = price_ttn_quadrature(m, p; n_quad = 16, coord_mode = :pca, tol = 1e-3, max_rank = 24, init_rank = 8, enrich_rank = 8, max_sweeps = 5, seed = SEED)

            err_qmc = abs(r_qmc.price - ref_val) / max(ref_val, 1e-12)
            err_tt = abs(r_tt.price - ref_val) / max(ref_val, 1e-12)
            err_ttn = abs(r_ttn.price - ref_val) / max(ref_val, 1e-12)

            push!(rows, (
                d = d, rho = rho, payoff = pname, ref_price = ref_val,
                qmc_price = r_qmc.price, qmc_rel_err = err_qmc, qmc_samples = r_qmc.n_samples, qmc_sec = r_qmc.wall_time_sec,
                tt_price = r_tt.price, tt_rel_err = err_tt, tt_max_rank = r_tt.max_rank, tt_evals = r_tt.n_evals, tt_sec = r_tt.build_time_sec,
                ttn_price = r_ttn.price, ttn_rel_err = err_ttn, ttn_max_rank = r_ttn.max_rank, ttn_evals = r_ttn.n_evals, ttn_sec = r_ttn.build_time_sec,
            ))
            @printf("  d=%d rho=%.2f %-10s | QMC err=%.2e (%.3fs) | TT err=%.2e (r=%2d, %.3fs) | TTN err=%.2e (r=%2d, %.3fs)\n",
                    d, rho, pname, err_qmc, r_qmc.wall_time_sec, err_tt, r_tt.max_rank, r_tt.build_time_sec, err_ttn, r_ttn.max_rank, r_ttn.build_time_sec)
        end
    end
    df = DataFrame(rows)
    CSV.write("results/exp2_phase_transition.csv", df)
    return df
end

# ---------------------------------------------------------------------------
# E3: Frozen Empirical Market Regimes (2017 Normal vs 2020 Crisis, d=8)
# ---------------------------------------------------------------------------
function run_e3_empirical()
    println("\n=== RUNNING E3: EMPIRICAL MARKET REGIMES (2017 NORMAL vs 2020 CRISIS, d=8) ===")
    rows = NamedTuple[]
    for regime in ("normal_low_vol", "crisis_high_corr")
        emp = load_empirical_regime(regime, 8)
        m = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
        payoffs = [
            ("P0_geom", GeometricBasketCall(100.0, 8)),
            ("P1_arith", ArithmeticBasketCall(100.0, 8)),
            ("P2_barrier", WorstOfBarrierCall(100.0, 85.0, 8)),
        ]
        for (pname, p) in payoffs
            ref_val = if p isa GeometricBasketCall
                analytical_price(m, p)
            elseif p isa ArithmeticBasketCall
                price_qmc(m, p; n_samples = 131_072, n_shifts = 16, seed = SEED, use_cv = true).price
            else
                price_qmc(m, p; n_samples = 262_144, n_shifts = 16, seed = SEED, use_cv = false).price
            end

            r_qmc = price_qmc_adaptive(m, p; target_rel_error = 1e-3, n_shifts = 16, init_pow2 = 7, max_pow2 = 17,
                                       seed = SEED + 11, use_cv = (p isa ArithmeticBasketCall))
            r_tt = price_tt_quadrature(m, p; n_quad = 16, ordering = :pca, tol = 1e-3, max_rank = 24, max_sweeps = 5, seed = SEED)
            r_ttn = price_ttn_quadrature(m, p; n_quad = 16, coord_mode = :pca, tol = 1e-3, max_rank = 24, init_rank = 8, enrich_rank = 8, max_sweeps = 5, seed = SEED)

            err_qmc = abs(r_qmc.price - ref_val) / max(ref_val, 1e-12)
            err_tt = abs(r_tt.price - ref_val) / max(ref_val, 1e-12)
            err_ttn = abs(r_ttn.price - ref_val) / max(ref_val, 1e-12)

            push!(rows, (
                regime = regime, d = 8, payoff = pname, ref_price = ref_val,
                qmc_rel_err = err_qmc, qmc_samples = r_qmc.n_samples, qmc_sec = r_qmc.wall_time_sec,
                tt_rel_err = err_tt, tt_max_rank = r_tt.max_rank, tt_evals = r_tt.n_evals, tt_sec = r_tt.build_time_sec,
                ttn_rel_err = err_ttn, ttn_max_rank = r_ttn.max_rank, ttn_evals = r_ttn.n_evals, ttn_sec = r_ttn.build_time_sec,
            ))
            @printf("  %-16s %-10s | QMC err=%.2e (%.3fs) | TT err=%.2e (r=%2d, %.3fs) | TTN err=%.2e (r=%2d, %.3fs)\n",
                    regime, pname, err_qmc, r_qmc.wall_time_sec, err_tt, r_tt.max_rank, r_tt.build_time_sec, err_ttn, r_ttn.max_rank, r_ttn.build_time_sec)
        end
    end
    df = DataFrame(rows)
    CSV.write("results/exp3_empirical_regimes.csv", df)
    return df
end

# ---------------------------------------------------------------------------
# E4: Parametric Chebyshev-TT Amortization & Break-Even Analysis (Memoized)
# ---------------------------------------------------------------------------
function run_e4_amortization()
    println("\n=== RUNNING E4: PARAMETRIC CHEBYSHEV-TT AMORTIZATION (MEMOIZED ORACLE, d=8) ===")
    rows = NamedTuple[]
    theta_q = [1.04, 0.96, 1.12, 0.042]

    for regime in ("normal_low_vol", "crisis_high_corr")
        emp = load_empirical_regime(regime, 8)
        m = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
        m_q = MarketModel(S0 = m.S0 .* theta_q[1], sigma = m.sigma .* theta_q[3], r = theta_q[4], T = m.T, corr = m.corr)

        for (pname, p, p_q, target_err, orc, qmc_n) in [
            ("P1_arith", ArithmeticBasketCall(100.0, 8), ArithmeticBasketCall(100.0 * theta_q[2], 8), 1e-4, :qmc_cv, 16_384),
            ("P2_barrier", WorstOfBarrierCall(100.0, 85.0, 8), WorstOfBarrierCall(100.0 * theta_q[2], 85.0, 8), 1e-3, :qmc, 32_768),
        ]
            use_cv = (p isa ArithmeticBasketCall)
            qmc_times = [price_qmc_adaptive(m, p; target_rel_error = target_err, n_shifts = 16, init_pow2 = 8, max_pow2 = 17,
                                            seed = 500 + i, use_cv = use_cv).wall_time_sec for i in 1:5]
            t_qmc = median(qmc_times)

            pctt = build_market_parametric_tt(m, p; n_nodes = [9, 9, 7, 5], oracle = orc,
                                              qmc_samples = qmc_n, qmc_shifts = 8, tol = 2e-4, max_rank = 10, max_sweeps = 4, seed = SEED)
            v_surr = eval_parametric(pctt, theta_q)
            v_ref = price_qmc(m_q, p_q; n_samples = 131_072, n_shifts = 16, seed = 999, use_cv = use_cv).price
            rel_err = abs(v_surr - v_ref) / max(v_ref, 1e-12)

            t0 = time_ns()
            for _ in 1:1000
                eval_parametric(pctt, theta_q)
            end
            t_online = ((time_ns() - t0) * 1e-9) / 1000.0
            n_be = breakeven_queries(pctt.offline_time_sec, t_online, t_qmc)

            push!(rows, (
                regime = regime, payoff = pname, target_err = target_err,
                qmc_query_sec = t_qmc, offline_sec = pctt.offline_time_sec,
                unique_oracle_evals = pctt.n_oracle_evals, max_rank = pctt.max_rank, n_params = pctt.n_params,
                online_us = t_online * 1e6, online_speedup = t_qmc / t_online,
                breakeven_queries = n_be, test_rel_err = rel_err,
            ))
            @printf("  %-16s %-10s | QMC=%.4fs | Offline=%.2fs (%d evals) | Online=%.2fus (%.0fx) | N_be=%.0f | relErr=%.2e\n",
                    regime, pname, t_qmc, pctt.offline_time_sec, pctt.n_oracle_evals, t_online * 1e6, t_qmc / t_online, n_be, rel_err)
        end
    end
    df = DataFrame(rows)
    CSV.write("results/exp4_amortization.csv", df)
    return df
end

function main()
    t_all = time_ns()
    warmup_jit()
    run_e1_topology()
    run_e2_phase_transition()
    run_e3_empirical()
    # E4 is executed via scripts/run_e4_and_wp.jl (aligned 1e-3/1e-4 tiers, M_test=200)
    @printf("\n=== ALL BENCHMARKS COMPLETED IN %.2f SECONDS ===\n", (time_ns() - t_all) * 1e-9)
end

main()
