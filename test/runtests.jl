using LinearAlgebra
using Statistics
using Test
using TensorFinBench

function _richardson_central_fd(f, x::Float64, h::Float64)::Float64
    d1 = (f(x + h) - f(x - h)) / (2.0 * h)
    d2 = (f(x + 0.5 * h) - f(x - 0.5 * h)) / h
    return (4.0 * d2 - d1) / 3.0
end

@testset "TensorFinBench Full Week 2 Verification Suite" begin
    set_benchmark_threading!(blas_threads = 1)
    cfg = load_config()
    @test cfg["meta"]["experiment_version"] == "0.1.0-preregistered"

    @testset "Correlation Builders & Factorizations" begin
        for d in (2, 4, 8, 16)
            for rho in (0.0, 0.3, 0.6, 0.85)
                C = equicorrelated_matrix(d, rho)
                @test size(C) == (d, d)
                @test isposdef(Symmetric(C))
                m = MarketModel(S0 = fill(100.0, d), sigma = fill(0.25, d), r = 0.05, T = 1.0, corr = C)
                @test isapprox(m.chol_L * m.chol_L', C; atol = 1e-12)
                @test isapprox(m.pca_A * m.pca_A', C; atol = 1e-12)
            end
        end

        C_hier, sectors = hierarchical_factor_matrix(16; sectors = 4, beta_market = 0.30, beta_sector = 0.45)
        @test isposdef(Symmetric(C_hier))
        @test minimum(eigvals(Symmetric(C_hier))) >= 0.25 - 1e-12
        @test C_hier[1, 2] ≈ 0.75
        @test C_hier[1, 5] ≈ 0.30

        perm = deterministic_scramble(16, 20261228)
        C_scr = scramble_matrix(C_hier, perm)
        @test isapprox(sort(eigvals(Symmetric(C_scr))), sort(eigvals(Symmetric(C_hier))); atol = 1e-12)
    end

    @testset "Frozen Empirical Regimes" begin
        for regime in ("normal_low_vol", "crisis_high_corr"), d in (8, 16)
            emp = load_empirical_regime(regime, d)
            @test size(emp.corr) == (d, d)
            @test length(emp.vols) == d
            @test length(emp.tickers) == d
            @test isposdef(Symmetric(emp.corr))
            m = MarketModel(S0 = fill(100.0, d), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
            @test isapprox(m.pca_A * m.pca_A', emp.corr; atol = 1e-12)
        end
    end

    @testset "Payoff Properties, Zero-Allocation & Discontinuity" begin
        p0 = GeometricBasketCall(100.0, 4)
        p1 = ArithmeticBasketCall(100.0, 4)
        p2 = WorstOfBarrierCall(100.0, 85.0, 4)

        S_above = [110.0, 120.0, 105.0, 95.0]
        @test payoff(p1, S_above) > payoff(p0, S_above) > 0.0
        @test payoff(p2, S_above) == payoff(p1, S_above)

        payoff(p0, S_above); payoff(p1, S_above); payoff(p2, S_above)
        @test (@allocated payoff(p0, S_above)) == 0
        @test (@allocated payoff(p1, S_above)) == 0
        @test (@allocated payoff(p2, S_above)) == 0

        S_knocked = [140.0, 120.0, 120.0, 84.0]
        @test payoff(p1, S_knocked) == 16.0
        @test payoff(p2, S_knocked) == 0.0
    end

    @testset "Analytical Geometric Basket Price, Delta & Vega (< 1e-10 vs Richardson FD)" begin
        m1 = MarketModel(S0 = [100.0], sigma = [0.25], r = 0.05, T = 1.0, corr = ones(1, 1))
        @test isapprox(
            analytical_price(m1, GeometricBasketCall(100.0, 1)),
            black_scholes_call(100.0, 100.0, 0.05, 0.25, 1.0);
            atol = 1e-13,
        )

        emp = load_empirical_regime("normal_low_vol", 8)
        S0 = collect(range(90.0, 110.0; length = 8))
        m8 = MarketModel(S0 = S0, sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
        p8 = GeometricBasketCall(100.0, 8)

        d_ana = analytical_delta(m8, p8)
        v_ana = analytical_vega(m8, p8)

        for i in 1:8
            f_S = function (x)
                S_tmp = copy(S0); S_tmp[i] = x
                return analytical_price(MarketModel(S0 = S_tmp, sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr), p8)
            end
            fd_delta = _richardson_central_fd(f_S, S0[i], 1e-2)
            @test isapprox(d_ana[i], fd_delta; rtol = 1e-10, atol = 1e-12)

            f_sig = function (x)
                sig_tmp = copy(emp.vols); sig_tmp[i] = x
                return analytical_price(MarketModel(S0 = S0, sigma = sig_tmp, r = 0.05, T = 1.0, corr = emp.corr), p8)
            end
            fd_vega = _richardson_central_fd(f_sig, emp.vols[i], 1e-3)
            @test isapprox(v_ana[i], fd_vega; rtol = 1e-10, atol = 1e-12)
        end
    end

    @testset "Classical SOTA: Plain MC vs Digitally-Shifted PCA-Sobol QMC + Kemna-Vorst CV" begin
        for regime in ("normal_low_vol", "crisis_high_corr")
            emp = load_empirical_regime(regime, 8)
            m8 = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
            p0 = GeometricBasketCall(100.0, 8)
            p1 = ArithmeticBasketCall(100.0, 8)
            p2 = WorstOfBarrierCall(100.0, 85.0, 8)

            exact_p0 = analytical_price(m8, p0)

            # Plain MC vs digitally-shifted PCA-Sobol QMC on P0 at equal budget (65,536)
            res_mc = price_mc(m8, p0; n_samples = 65_536, seed = 20261228)
            res_qmc_small = price_qmc(m8, p0; n_samples = 8_192, n_shifts = 16, seed = 20261228, factor = :pca)
            res_qmc = price_qmc(m8, p0; n_samples = 65_536, n_shifts = 16, seed = 20261228, factor = :pca)
            @test abs(res_mc.price - exact_p0) < 4.0 * res_mc.std_error
            @test abs(res_qmc.price - exact_p0) < 4.0 * res_qmc.std_error
            @test abs(res_qmc.price - exact_p0) / exact_p0 < 5e-4
            @test res_qmc.std_error < 0.1 * res_mc.std_error
            # Faster than O(N^-0.5): 8x samples must beat 1/sqrt(8) = 0.3536
            @test res_qmc.std_error < 0.28 * res_qmc_small.std_error

            # Arithmetic Basket P1: Plain MC vs PCA-Sobol QMC vs PCA-Sobol QMC + Kemna-Vorst CV
            res_p1_mc = price_mc(m8, p1; n_samples = 65_536, seed = 20261228)
            res_p1_raw = price_qmc(m8, p1; n_samples = 65_536, n_shifts = 16, seed = 20261228, factor = :pca, use_cv = false)
            res_p1_cv = price_qmc(m8, p1; n_samples = 65_536, n_shifts = 16, seed = 20261228, factor = :pca, use_cv = true)
            total_sota_vrf = (res_p1_mc.std_error / res_p1_cv.std_error)^2

            @test res_p1_cv.price > exact_p0
            @test abs(res_p1_cv.price - res_p1_raw.price) < 4.0 * (res_p1_raw.std_error + res_p1_cv.std_error)
            @test res_p1_cv.variance_reduction_factor > 2.0
            @test total_sota_vrf > 500.0
            @test res_p1_cv.rel_std_error < 1e-4

            # Adaptive SOTA reaches preregistered 1e-4 target on P1+CV and 1e-3 on discontinuous P2
            res_p1_adap = price_qmc_adaptive(m8, p1; target_rel_error = 1e-4, n_shifts = 16, init_pow2 = 8, max_pow2 = 16, seed = 20261228, use_cv = true)
            @test res_p1_adap.rel_std_error <= 1e-4

            res_p2 = price_qmc_adaptive(m8, p2; target_rel_error = 1e-3, n_shifts = 16, init_pow2 = 8, max_pow2 = 16, seed = 20261228)
            @test 0.0 < res_p2.price < res_p1_cv.price
            @test res_p2.rel_std_error <= 1e-3
        end
    end

    @testset "Single-Pass CRN QMC Greeks vs Analytical (P0, Empirical 8D)" begin
        emp = load_empirical_regime("normal_low_vol", 8)
        m8 = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
        p0 = GeometricBasketCall(100.0, 8)

        d_exact = analytical_delta(m8, p0)
        v_exact = analytical_vega(m8, p0)

        d_qmc = qmc_delta(m8, p0; n_samples = 65_536, n_shifts = 16, seed = 20261228)
        v_qmc = qmc_vega(m8, p0; n_samples = 65_536, n_shifts = 16, seed = 20261228)

        for i in 1:8
            @test isapprox(d_qmc.values[i], d_exact[i]; rtol = 2e-3)
            @test abs(d_qmc.values[i] - d_exact[i]) <= 4.0 * d_qmc.std_errors[i]
            @test isapprox(v_qmc.values[i], v_exact[i]; rtol = 2e-2)
            @test abs(v_qmc.values[i] - v_exact[i]) <= 4.0 * v_qmc.std_errors[i]
        end
        @test mean(abs.(v_qmc.values .- v_exact) ./ abs.(v_exact)) < 8e-3
    end
end
