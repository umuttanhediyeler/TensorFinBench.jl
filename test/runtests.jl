using LinearAlgebra
using Random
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

@testset "Week 3 Part 1: Topology, Quadrature & TT-Cross Core" begin
    @testset "Fiedler Spectral Ordering & Correlation Tree" begin
        C_hier, _ = hierarchical_factor_matrix(16; sectors = 4, beta_market = 0.30, beta_sector = 0.45)
        perm_scr = deterministic_scramble(16, 20261228)
        C_scr = scramble_matrix(C_hier, perm_scr)

        p_id = collect(1:16)
        p_fied = fiedler_ordering(C_scr; weight = :mutual_info)
        @test sort(p_fied) == p_id
        @test entanglement_distance(C_scr, p_fied) < 0.70 * entanglement_distance(C_scr, p_id)

        # Verify on frozen 2017 normal empirical matrix (strong sector structure)
        emp = load_empirical_regime("normal_low_vol", 16)
        C_emp_scr = scramble_matrix(emp.corr, perm_scr)
        p_emp_fied = fiedler_ordering(C_emp_scr; weight = :mutual_info)
        @test entanglement_distance(C_emp_scr, p_emp_fied) < 0.70 * entanglement_distance(C_emp_scr, p_id)

        tree = build_correlation_tree(C_scr; strategy = :spectral)
        @test sort(tree.leaves) == p_id
        @test !is_leaf(tree)
        @test length(tree.left.leaves) == 8 && length(tree.right.leaves) == 8
    end

    @testset "Gauss-Hermite & Chebyshev Quadrature Exactness" begin
        nodes, weights = gauss_hermite_prob(12)
        @test isapprox(sum(weights), 1.0; atol = 1e-14)
        @test isapprox(sum(weights .* nodes), 0.0; atol = 1e-14)
        @test isapprox(sum(weights .* (nodes .^ 2)), 1.0; atol = 1e-14)
        @test isapprox(sum(weights .* (nodes .^ 4)), 3.0; atol = 1e-13)
        @test isapprox(sum(weights .* (nodes .^ 6)), 15.0; atol = 1e-12)
        # Moment generating function E[exp(0.3 Z)] = exp(0.045)
        @test isapprox(sum(weights .* exp.(0.3 .* nodes)), exp(0.045); atol = 1e-13)

        # Chebyshev interpolation & spectral derivative on smooth test function
        cn = chebyshev_nodes(16, 0.15, 0.35)
        fvals = exp.(2.5 .* cn) .+ sin.(4.0 .* cn)
        xq = 0.237
        w_eval = chebyshev_barycentric_weights(xq, cn)
        w_der = chebyshev_deriv_eval_weights(xq, cn)
        @test isapprox(dot(w_eval, fvals), exp(2.5 * xq) + sin(4.0 * xq); atol = 1e-12)
        @test isapprox(dot(w_der, fvals), 2.5 * exp(2.5 * xq) + 4.0 * cos(4.0 * xq); atol = 1e-10)
    end

    @testset "maxvol, TT-SVD, TT-Rounding & Exact TT-Cross Recovery" begin
        rng = Random.MersenneTwister(42)
        Q = Matrix(qr(randn(rng, 25, 5)).Q)
        piv = maxvol(Q; tol = 1e-2)
        @test length(unique(piv)) == 5
        B = Matrix((Q[piv, :]' \ Q')')
        @test maximum(abs, B) <= 1.01 + 1e-10

        # Exact TT-SVD and TT-rounding on 4D smooth tensor
        grid = collect(range(0.0, 1.0; length = 6))
        A = [sin(x1 + x2 + x3 + x4) for x1 in grid, x2 in grid, x3 in grid, x4 in grid]
        tt_exact = tt_svd(A; rel_tol = 1e-12)
        @test all(r <= 2 for r in tt_ranks(tt_exact))
        @test isapprox(tt_norm(tt_exact), norm(A); rtol = 1e-12)
        for idx in ([1, 2, 3, 4], [6, 5, 2, 1], [3, 3, 4, 6])
            @test isapprox(tt_eval(tt_exact, idx), A[idx...]; atol = 1e-12)
        end
        tt_dbl = tt_round(tt_add(tt_exact, tt_exact); rel_tol = 1e-12)
        @test all(r <= 2 for r in tt_ranks(tt_dbl))
        @test isapprox(tt_norm(tt_dbl), 2.0 * norm(A); rtol = 1e-12)

        # Black-box TT-Cross exact rank-2 recovery of sin(sum x_k) in d=8 (Oseledets & Tyrtyshnikov 2010)
        xs = collect(range(0.0, 1.0; length = 8))
        res_sin = tt_cross(idx -> sin(sum(xs[i] for i in idx)), fill(8, 8);
                           tol = 1e-10, max_rank = 10, init_rank = 4, max_sweeps = 6, seed = 123)
        @test res_sin.max_rank == 2
        for _ in 1:10
            q = rand(rng, 1:8, 8)
            @test isapprox(tt_eval(res_sin.tt, q), sin(sum(xs[i] for i in q)); atol = 1e-10)
        end
    end

    @testset "TT-Cross Financial Pricing Accuracy (d=4 & d=8)" begin
        # 4D correlated geometric basket (exact analytical ground truth)
        C4 = equicorrelated_matrix(4, 0.5)
        m4 = MarketModel(S0 = fill(100.0, 4), sigma = fill(0.25, 4), r = 0.05, T = 1.0, corr = C4)
        p0_4 = GeometricBasketCall(100.0, 4)
        exact_4 = analytical_price(m4, p0_4)

        r_pca4 = price_tt_quadrature(m4, p0_4; n_quad = 24, ordering = :pca, tol = 1e-4, max_rank = 24, max_sweeps = 6)
        @test abs(r_pca4.price - exact_4) / exact_4 < 2e-3

        # 8D empirical normal regime: P0 vs analytical and P1 vs QMC+CV
        emp = load_empirical_regime("normal_low_vol", 8)
        m8 = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
        p0_8 = GeometricBasketCall(100.0, 8)
        p1_8 = ArithmeticBasketCall(100.0, 8)
        exact_8 = analytical_price(m8, p0_8)
        ref_p1 = price_qmc(m8, p1_8; n_samples = 65_536, n_shifts = 16, use_cv = true).price

        r_p0_pca = price_tt_quadrature(m8, p0_8; n_quad = 20, ordering = :pca, tol = 1e-3, max_rank = 24, max_sweeps = 6)
        r_p1_pca = price_tt_quadrature(m8, p1_8; n_quad = 20, ordering = :pca, tol = 1e-3, max_rank = 24, max_sweeps = 6)
        @test abs(r_p0_pca.price - exact_8) / exact_8 < 5e-3
        @test abs(r_p1_pca.price - ref_p1) / ref_p1 < 5e-3
    end
end

@testset "Week 3 Part 2: Hierarchical TTN-Cross & Parametric Chebyshev-TT" begin
    @testset "TTN-Cross Exact Low-Rank Recovery (sin in d=8)" begin
        xs = collect(range(0.0, 1.0; length = 8))
        tree = build_correlation_tree(Matrix{Float64}(I, 8, 8); strategy = :natural)
        res = ttn_cross(idx -> sin(sum(xs[i] for i in idx)), fill(8, 8), tree;
                        tol = 1e-10, max_rank = 8, init_rank = 4, enrich_rank = 3, max_sweeps = 5, seed = 77)
        @test res.max_rank == 2
        rng = MersenneTwister(99)
        for _ in 1:15
            q = rand(rng, 1:8, 8)
            @test isapprox(ttn_eval(res.ttn, q), sin(sum(xs[i] for i in q)); atol = 1e-10)
        end
    end

    @testset "TTN-Cross Financial Quadrature Pricing (d=4 & d=8)" begin
        C4 = equicorrelated_matrix(4, 0.5)
        m4 = MarketModel(S0 = fill(100.0, 4), sigma = fill(0.25, 4), r = 0.05, T = 1.0, corr = C4)
        p0_4 = GeometricBasketCall(100.0, 4)
        exact_4 = analytical_price(m4, p0_4)

        r_ttn4 = price_ttn_quadrature(m4, p0_4; n_quad = 20, coord_mode = :pca, tol = 1e-3, max_rank = 16, max_sweeps = 5)
        @test abs(r_ttn4.price - exact_4) / exact_4 < 5e-3

        C_hier, _ = hierarchical_factor_matrix(8; sectors = 4, beta_market = 0.30, beta_sector = 0.45)
        C_scr = scramble_matrix(C_hier, deterministic_scramble(8, 20261228))
        m8 = MarketModel(S0 = fill(100.0, 8), sigma = fill(0.25, 8), r = 0.05, T = 1.0, corr = C_scr)
        p1_8 = ArithmeticBasketCall(100.0, 8)
        ref_p1 = price_qmc(m8, p1_8; n_samples = 65_536, n_shifts = 16, use_cv = true).price

        r_ttn_pca = price_ttn_quadrature(m8, p1_8; n_quad = 20, coord_mode = :pca, tol = 1e-3, max_rank = 16, max_sweeps = 5)
        r_ttn_sym = price_ttn_quadrature(m8, p1_8; n_quad = 16, coord_mode = :sym_sqrt, tree_strategy = :spectral, tol = 2e-3, max_rank = 20, init_rank = 8, max_sweeps = 5)
        @test abs(r_ttn_pca.price - ref_p1) / ref_p1 < 5e-3
        @test abs(r_ttn_sym.price - ref_p1) / ref_p1 < 1e-2
    end

    @testset "Parametric Chebyshev-TT Surrogate Accuracy & Exact Spectral Greeks" begin
        bounds_4 = [(0.1, 1.1), (-0.5, 0.5), (0.2, 1.2), (0.0, 1.0)]
        f_smooth(th) = exp(0.6 * th[1] - 0.3 * th[2]) * cos(th[3] + 0.5 * th[4])
        pctt_s = build_parametric_chebyshev_tt(f_smooth, bounds_4, [10, 10, 10, 10]; tol = 1e-10, max_rank = 10)
        q = [0.73, 0.12, 0.84, 0.41]
        @test isapprox(eval_parametric(pctt_s, q), f_smooth(q); atol = 1e-10)
        g_q = grad_parametric(pctt_s, q)
        g_exact = [
            0.6 * f_smooth(q),
            -0.3 * f_smooth(q),
            -exp(0.6 * q[1] - 0.3 * q[2]) * sin(q[3] + 0.5 * q[4]),
            -0.5 * exp(0.6 * q[1] - 0.3 * q[2]) * sin(q[3] + 0.5 * q[4]),
        ]
        @test isapprox(g_q, g_exact; atol = 1e-9)

        emp = load_empirical_regime("normal_low_vol", 8)
        m8 = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
        p0 = GeometricBasketCall(100.0, 8)
        pctt_p0 = build_market_parametric_tt(m8, p0; n_nodes = [11, 11, 9, 7], oracle = :analytical, tol = 1e-6, max_rank = 14)

        theta_q = [1.03, 0.97, 1.08, 0.045]
        m_q = MarketModel(S0 = m8.S0 .* theta_q[1], sigma = m8.sigma .* theta_q[3], r = theta_q[4], T = m8.T, corr = m8.corr)
        p_q = GeometricBasketCall(p0.K * theta_q[2], p0.weights)
        v_exact = analytical_price(m_q, p_q)
        @test abs(eval_parametric(pctt_p0, theta_q) - v_exact) / v_exact < 2e-4

        g_mkt = grad_parametric(pctt_p0, theta_q)
        dV_ds_exact = dot(m8.S0, analytical_delta(m_q, p_q))
        dV_dv_exact = dot(m8.sigma, analytical_vega(m_q, p_q))
        @test isapprox(g_mkt[1], dV_ds_exact; rtol = 2e-3)
        @test isapprox(g_mkt[3], dV_dv_exact; rtol = 2e-3)

        p1 = ArithmeticBasketCall(100.0, 8)
        pctt_p1 = build_market_parametric_tt(m8, p1; n_nodes = [9, 9, 7, 5], oracle = :qmc_cv,
                                             qmc_samples = 8_192, qmc_shifts = 8, tol = 5e-4, max_rank = 10)
        p1_q = ArithmeticBasketCall(p1.K * theta_q[2], p1.weights)
        v_ref = price_qmc(m_q, p1_q; n_samples = 65_536, n_shifts = 16, seed = 999, use_cv = true).price
        @test abs(eval_parametric(pctt_p1, theta_q) - v_ref) / v_ref < 2e-3
        @test breakeven_queries(1.0, 1e-5, 1e-2) == 101.0
        @test isinf(breakeven_queries(1.0, 1e-2, 1e-2))
    end
end

@testset "Idiomatic Structs & Display" begin
    emp = load_empirical_regime("normal_low_vol", 8)
    @test emp isa EmpiricalRegime
    @test occursin("EmpiricalRegime", repr(emp))

    hc = hierarchical_factor_matrix(8; sectors = 4)
    @test hc isa HierarchicalCorrelation
    C_h, sec_h = hc
    @test C_h == hc.corr && sec_h == hc.sector_ids

    qr_leg = select_normal_quadrature(12, :gauss_legendre_2panel)
    qr_her = select_normal_quadrature(12, :gauss_hermite)
    @test qr_leg isa QuadratureRule && qr_her isa QuadratureRule
    @test occursin("QuadratureRule", repr(qr_leg))

    m = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
    @test occursin("MarketModel", repr(m))

    p1 = ArithmeticBasketCall(100.0, 8)
    r_qmc = price_qmc(m, p1; n_samples = 1024, n_shifts = 4, use_cv = true)
    r_tt = price_tt_quadrature(m, p1; n_quad = 8, ordering = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    r_ttn = price_ttn_quadrature(m, p1; n_quad = 8, coord_mode = :pca, tol = 5e-3, max_rank = 6, max_sweeps = 2)
    @test occursin("PricingResult", repr(r_qmc))
    @test occursin("TTPricingResult", repr(r_tt))
    @test occursin("TTNPricingResult", repr(r_ttn))
end

@testset "Parallel CRN-QMC Greeks Verification" begin
    emp = load_empirical_regime("normal_low_vol", 8)
    m_base = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
    theta = [1.03, 0.97, 1.08, 0.045]
    m_q = MarketModel(S0 = m_base.S0 .* theta[1], sigma = m_base.sigma .* theta[3], r = theta[4], T = 1.0, corr = m_base.corr)
    p0 = GeometricBasketCall(100.0 * theta[2], 8)
    exact_ds = dot(m_base.S0, analytical_delta(m_q, p0))
    exact_dv = dot(m_base.sigma, analytical_vega(m_q, p0))
    pg = qmc_parallel_greeks(m_q, p0; base_S0 = m_base.S0, base_sigma = m_base.sigma, n_samples = 65_536, n_shifts = 16, seed = 20261228)
    @test pg isa ParallelGreeksResult
    @test abs(pg.dspot - exact_ds) / abs(exact_ds) < 5e-3
    @test abs(pg.dvol - exact_dv) < 3.5 * pg.se_dvol
    p0_atm = GeometricBasketCall(100.0, 8)
    pg_atm = qmc_parallel_greeks(m_base, p0_atm; base_S0 = m_base.S0, base_sigma = m_base.sigma, n_samples = 65_536, n_shifts = 16, seed = 20261228)
    exact_dv_atm = dot(m_base.sigma, analytical_vega(m_base, p0_atm))
    @test abs(pg_atm.dvol - exact_dv_atm) / abs(exact_dv_atm) < 5e-3
    @test occursin("ParallelGreeksResult", repr(pg))
end
