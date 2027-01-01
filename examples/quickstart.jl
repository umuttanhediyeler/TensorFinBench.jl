"""
End-to-end quickstart example for TensorFinBench.jl demonstrating:
1. Loading a frozen empirical S&P 500 correlation regime (2017 normal, d = 8).
2. Pricing an 8D arithmetic basket call with PCA-Sobol QMC + Kemna-Vorst CV.
3. Pricing the same contract with L2(N)-weighted TT-Cross and Hierarchical TTN-Cross.
4. Building a 4-parameter Chebyshev-TT surrogate and querying online price + spectral Greeks.
"""

using TensorFinBench

set_benchmark_threading!(blas_threads = 1)

emp = load_empirical_regime("normal_low_vol", 8)
println("Loaded: ", emp)

model = MarketModel(
    S0 = fill(100.0, 8),
    sigma = emp.vols,
    r = 0.05,
    T = 1.0,
    corr = emp.corr,
)
payoff_p1 = ArithmeticBasketCall(100.0, 8)
println("Model:  ", model)

res_qmc = price_qmc(model, payoff_p1; n_samples = 65_536, n_shifts = 16, use_cv = true)
res_tt  = price_tt_quadrature(model, payoff_p1; n_quad = 16, ordering = :pca, tol = 1e-3, max_rank = 20)
res_ttn = price_ttn_quadrature(model, payoff_p1; n_quad = 16, coord_mode = :pca, tol = 1e-3, max_rank = 20)

println("QMC+CV: ", res_qmc)
println("TT:     ", res_tt)
println("TTN:    ", res_ttn)

surrogate = build_market_parametric_tt(
    model, payoff_p1;
    n_nodes = [7, 7, 5, 5],
    oracle = :qmc_cv,
    qmc_samples = 8_192,
    qmc_shifts = 8,
    tol = 5e-4,
    max_rank = 8,
    max_sweeps = 3,
)
println("Surrogate: ", surrogate)

theta = [1.02, 0.98, 1.05, 0.045]
println("Online price at theta=", theta, ": ", round(eval_parametric(surrogate, theta); digits = 6))
println("Spectral gradient: ", round.(grad_parametric(surrogate, theta); digits = 4))
