"""
Parametric Chebyshev Tensor-Train surrogate for offline-build / microsecond-online
multi-parameter option pricing, exact spectral Greeks, and honest amortization
break-even analysis (Glau, Kressner & Statti 2020) in TensorFinBench.jl.
"""

"""
    ParametricChebyshevTT

Compressed Chebyshev-Lobatto Tensor-Train interpolant over a `p`-dimensional
parameter hypercube, storing precomputed spectral differentiation matrices for
instantaneous online pricing and exact analytical surrogate Greeks.
"""
struct ParametricChebyshevTT
    tt::TensorTrain
    bounds::Vector{Tuple{Float64, Float64}}
    nodes::Vector{Vector{Float64}}
    diff_mats::Vector{Matrix{Float64}}
    param_names::Vector{Symbol}
    ranks::Vector{Int}
    max_rank::Int
    n_params::Int
    n_oracle_evals::Int
    n_sweeps::Int
    offline_time_sec::Float64
end

"""
    build_parametric_chebyshev_tt(f_param, bounds, n_nodes; param_names, tol=1e-4,
                                  max_rank=16, init_rank=4, max_sweeps=6,
                                  seed=20261228) -> ParametricChebyshevTT

Construct a Chebyshev-Lobatto Tensor-Train surrogate for `f_param(theta::Vector{Float64})`
over box `bounds` using rank-adaptive two-site TT-Cross.
"""
function build_parametric_chebyshev_tt(
    f_param,
    bounds::Vector{Tuple{Float64, Float64}},
    n_nodes::Vector{Int};
    param_names::Vector{Symbol} = [Symbol("p", i) for i in 1:length(bounds)],
    tol::Float64 = 1e-4,
    max_rank::Int = 16,
    init_rank::Int = 4,
    max_sweeps::Int = 6,
    seed::Int = 20261228,
)::ParametricChebyshevTT
    p = length(bounds)
    @assert length(n_nodes) == p "Length mismatch between bounds and n_nodes."
    @assert length(param_names) == p "Length mismatch between bounds and param_names."

    t0 = time_ns()
    nodes = [chebyshev_nodes(n_nodes[k], bounds[k][1], bounds[k][2]) for k in 1:p]
    diff_mats = [chebyshev_diff_matrix(nodes[k]) for k in 1:p]
    theta_buf = Vector{Float64}(undef, p)

    cache = Dict{Vector{Int}, Float64}()
    unique_evals = Ref(0)

    function f_grid(idx::Vector{Int})::Float64
        key = copy(idx)
        val = get(cache, key, NaN)
        if !isnan(val)
            return val
        end
        @inbounds for k in 1:p
            theta_buf[k] = nodes[k][idx[k]]
        end
        out = Float64(f_param(theta_buf))
        cache[key] = out
        unique_evals[] += 1
        return out
    end

    res = tt_cross(
        f_grid,
        copy(n_nodes);
        tol = tol,
        max_rank = max_rank,
        init_rank = init_rank,
        max_sweeps = max_sweeps,
        seed = seed,
    )
    elapsed = (time_ns() - t0) * 1e-9

    return ParametricChebyshevTT(
        res.tt,
        copy(bounds),
        nodes,
        diff_mats,
        copy(param_names),
        res.ranks,
        res.max_rank,
        res.n_params,
        unique_evals[],
        res.n_sweeps,
        elapsed,
    )
end

"""
    eval_parametric(pctt, theta) -> Float64

Evaluate the Chebyshev-TT surrogate at parameter vector `theta` in `O(p n r^2)`
operations (microseconds).
"""
function eval_parametric(pctt::ParametricChebyshevTT, theta::AbstractVector{<:Real})::Float64
    p = length(pctt.nodes)
    @assert length(theta) == p "Query parameter dimension mismatch."
    vecs = [chebyshev_barycentric_weights(theta[k], pctt.nodes[k]) for k in 1:p]
    return tt_contract(pctt.tt, vecs)
end

"""
    grad_parametric(pctt, theta) -> Vector{Float64}

Evaluate the exact spectral gradient `dV / dtheta` of the Chebyshev-TT surrogate
at `theta` with zero finite-difference bump noise.
"""
function grad_parametric(pctt::ParametricChebyshevTT, theta::AbstractVector{<:Real})::Vector{Float64}
    p = length(pctt.nodes)
    @assert length(theta) == p "Query parameter dimension mismatch."
    eval_vecs = [chebyshev_barycentric_weights(theta[k], pctt.nodes[k]) for k in 1:p]
    work_vecs = copy(eval_vecs)
    grad = Vector{Float64}(undef, p)
    for k in 1:p
        work_vecs[k] = vec(eval_vecs[k]' * pctt.diff_mats[k])
        grad[k] = tt_contract(pctt.tt, work_vecs)
        work_vecs[k] = eval_vecs[k]
    end
    return grad
end

function _scale_payoff(p::GeometricBasketCall, k_scale::Float64)
    return GeometricBasketCall(p.K * k_scale, p.weights)
end
function _scale_payoff(p::ArithmeticBasketCall, k_scale::Float64)
    return ArithmeticBasketCall(p.K * k_scale, p.weights)
end
function _scale_payoff(p::WorstOfBarrierCall, k_scale::Float64)
    return WorstOfBarrierCall(p.K * k_scale, p.barrier, p.weights)
end

"""
    build_market_parametric_tt(base_model, base_payoff;
                               bounds=[(0.85, 1.15), (0.85, 1.15), (0.65, 1.35), (0.01, 0.09)],
                               n_nodes=[9, 9, 9, 7], oracle=:auto,
                               qmc_samples=16384, qmc_shifts=8, tol=1e-4,
                               max_rank=12, max_sweeps=5, seed=20261228) -> ParametricChebyshevTT

Build a 4-parameter Chebyshev-TT pricing surface over
`theta = (spot_scale, strike_scale, vol_scale, rate)` for any multi-asset
`MarketModel` and `AbstractPayoff`. Uses fixed-seed Common Random Numbers (CRN)
when querying the QMC oracle so the interpolated surface remains smooth.
"""
function build_market_parametric_tt(
    base_model::MarketModel,
    base_payoff::AbstractPayoff;
    bounds::Vector{Tuple{Float64, Float64}} = [(0.85, 1.15), (0.85, 1.15), (0.65, 1.35), (0.01, 0.09)],
    n_nodes::Vector{Int} = [9, 9, 9, 7],
    oracle::Symbol = :auto,
    qmc_samples::Int = 16_384,
    qmc_shifts::Int = 8,
    tol::Float64 = 1e-4,
    max_rank::Int = 12,
    max_sweeps::Int = 5,
    seed::Int = 20261228,
)::ParametricChebyshevTT
    chosen_oracle = if oracle === :auto
        base_payoff isa GeometricBasketCall ? :analytical :
        (base_payoff isa ArithmeticBasketCall ? :qmc_cv : :qmc)
    else
        oracle
    end

    sqrtT = sqrt(base_model.T)

    function f_market(theta::Vector{Float64})::Float64
        s_scale, k_scale, v_scale, r_val = theta[1], theta[2], theta[3], theta[4]
        S0_new = base_model.S0 .* s_scale
        sig_new = base_model.sigma .* v_scale
        drift_new = (r_val .- 0.5 .* (sig_new .^ 2)) .* base_model.T
        volT_new = sig_new .* sqrtT
        m_new = MarketModel(
            S0_new, sig_new, r_val, base_model.T,
            base_model.corr, base_model.chol_L, base_model.pca_A,
            drift_new, volT_new,
        )
        p_new = _scale_payoff(base_payoff, k_scale)

        if chosen_oracle === :analytical
            return analytical_price(m_new, p_new::GeometricBasketCall)
        elseif chosen_oracle === :qmc_cv
            return price_qmc(m_new, p_new; n_samples = qmc_samples, n_shifts = qmc_shifts,
                             seed = seed, factor = :pca, use_cv = true).price
        elseif chosen_oracle === :qmc
            return price_qmc(m_new, p_new; n_samples = qmc_samples, n_shifts = qmc_shifts,
                             seed = seed, factor = :pca, use_cv = false).price
        else
            error("Unknown parametric oracle: $chosen_oracle")
        end
    end

    return build_parametric_chebyshev_tt(
        f_market,
        bounds,
        n_nodes;
        param_names = [:spot_scale, :strike_scale, :vol_scale, :rate],
        tol = tol,
        max_rank = max_rank,
        init_rank = 4,
        max_sweeps = max_sweeps,
        seed = seed,
    )
end

"""
    breakeven_queries(offline_time_sec, online_query_sec, classical_query_sec) -> Float64

Exact query count `N_break_even` at which amortized surrogate total time
`offline_time_sec + N * online_query_sec` equals `N * classical_query_sec`.
Returns `Inf` if the surrogate online query is not strictly faster than classical.
"""
function breakeven_queries(
    offline_time_sec::Float64,
    online_query_sec::Float64,
    classical_query_sec::Float64,
)::Float64
    gain = classical_query_sec - online_query_sec
    if gain <= 0.0
        return Inf
    end
    return ceil(offline_time_sec / gain)
end
