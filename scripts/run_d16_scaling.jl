"""
High-dimensional empirical scaling benchmark (E5: d = 16) comparing
digitally-shifted PCA-Sobol QMC (+ Kemna-Vorst CV), PCA TT-Cross, and
PCA Hierarchical TTN-Cross on the frozen 2017 normal and 2020 crisis
S&P 500 correlation matrices.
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

function run_e5_d16_scaling()
    println("\n=== RUNNING E5: EMPIRICAL d=16 SCALING (2017 NORMAL vs 2020 CRISIS) ===")
    t_all = time_ns()
    rows = NamedTuple[]

    for regime in ("normal_low_vol", "crisis_high_corr")
        emp = load_empirical_regime(regime, 16)
        m = MarketModel(S0 = fill(100.0, 16), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
        payoffs = [
            ("P0_geom", GeometricBasketCall(100.0, 16)),
            ("P1_arith", ArithmeticBasketCall(100.0, 16)),
            ("P2_barrier", WorstOfBarrierCall(100.0, 85.0, 16)),
        ]

        for (pname, p) in payoffs
            ref_val = if p isa GeometricBasketCall
                analytical_price(m, p)
            elseif p isa ArithmeticBasketCall
                price_qmc(m, p; n_samples = 131_072, n_shifts = 16, seed = SEED, use_cv = true).price
            else
                price_qmc(m, p; n_samples = 262_144, n_shifts = 16, seed = SEED, use_cv = false).price
            end

            r_qmc = price_qmc_adaptive(
                m, p;
                target_rel_error = 1e-3, n_shifts = 16, init_pow2 = 7, max_pow2 = 17,
                seed = SEED + 19, use_cv = (p isa ArithmeticBasketCall),
            )
            r_tt = price_tt_quadrature(
                m, p;
                n_quad = 16, ordering = :pca, tol = 1e-3, max_rank = 20, max_sweeps = 4, seed = SEED,
            )
            r_ttn = price_ttn_quadrature(
                m, p;
                n_quad = 16, coord_mode = :pca, tol = 1e-3, max_rank = 20,
                init_rank = 8, enrich_rank = 8, max_sweeps = 4, seed = SEED,
            )

            err_qmc = abs(r_qmc.price - ref_val) / max(ref_val, 1e-12)
            err_tt = abs(r_tt.price - ref_val) / max(ref_val, 1e-12)
            err_ttn = abs(r_ttn.price - ref_val) / max(ref_val, 1e-12)

            push!(rows, (
                regime = regime, d = 16, payoff = pname, ref_price = ref_val,
                qmc_rel_err = err_qmc, qmc_samples = r_qmc.n_samples, qmc_sec = r_qmc.wall_time_sec,
                tt_rel_err = err_tt, tt_max_rank = r_tt.max_rank, tt_evals = r_tt.n_evals, tt_sec = r_tt.build_time_sec,
                ttn_rel_err = err_ttn, ttn_max_rank = r_ttn.max_rank, ttn_evals = r_ttn.n_evals, ttn_sec = r_ttn.build_time_sec,
            ))
            @printf("  %-16s %-10s | QMC err=%.2e (%.3fs) | TT err=%.2e (r=%2d, %.3fs) | TTN err=%.2e (r=%2d, %.3fs)\n",
                    regime, pname, err_qmc, r_qmc.wall_time_sec, err_tt, r_tt.max_rank, r_tt.build_time_sec, err_ttn, r_ttn.max_rank, r_ttn.build_time_sec)
        end
    end

    df = DataFrame(rows)
    CSV.write("results/exp5_d16_scaling.csv", df)
    @printf("\n=== E5 (d=16) COMPLETED IN %.2f SECONDS ===\n", (time_ns() - t_all) * 1e-9)
    return df
end

run_e5_d16_scaling()
