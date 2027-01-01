module TensorFinBench

using CSV
using DataFrames
using Distributions
using LinearAlgebra
using Random
using Sobol
using Statistics
using TOML

export load_config,
       AbstractPayoff,
       GeometricBasketCall,
       ArithmeticBasketCall,
       WorstOfBarrierCall,
       payoff,
       MarketModel,
       EmpiricalRegime,
       HierarchicalCorrelation,
       equicorrelated_matrix,
       hierarchical_factor_matrix,
       scramble_matrix,
       deterministic_scramble,
       load_empirical_regime,
       set_benchmark_threading!,
       black_scholes_call,
       analytical_price,
       analytical_delta,
       analytical_vega,
       PricingResult,
       GreeksResult,
       ParallelGreeksResult,
       qmc_parallel_greeks,
       price_mc,
       price_qmc,
       price_qmc_adaptive,
       qmc_delta,
       qmc_vega,
       reference_price_qmc,
       gaussian_mutual_information,
       entanglement_distance,
       fiedler_ordering,
       BinaryTreeNode,
       is_leaf,
       build_correlation_tree,
       QuadratureRule,
       select_normal_quadrature,
       gauss_hermite_prob,
       gauss_legendre,
       gauss_legendre_normal,
       chebyshev_nodes,
       chebyshev_barycentric_weights,
       chebyshev_diff_matrix,
       chebyshev_deriv_eval_weights,
       TensorTrain,
       tt_mode_sizes,
       tt_ranks,
       tt_max_rank,
       tt_params,
       tt_eval,
       tt_contract,
       tt_dot,
       tt_norm,
       tt_add,
       tt_rel_diff,
       tt_svd,
       tt_round,
       maxvol,
       TTCrossResult,
       tt_cross,
       TTPricingResult,
       price_tt_quadrature,
       TreeTensorNetwork,
       ttn_ranks,
       ttn_max_rank,
       ttn_params,
       ttn_eval,
       ttn_contract,
       TTNCrossResult,
       ttn_cross,
       TTNPricingResult,
       price_ttn_quadrature,
       ParametricChebyshevTT,
       build_parametric_chebyshev_tt,
       eval_parametric,
       grad_parametric,
       build_market_parametric_tt,
       breakeven_queries

"""
    load_config(path)

Load the preregistered experimental configuration from `experiments.toml`.
"""
function load_config(path::AbstractString = joinpath(dirname(@__DIR__), "experiments.toml"))
    isfile(path) || error("Configuration file not found: $path")
    return TOML.parsefile(path)
end

include("models.jl")
include("analytical.jl")
include("classical_sota.jl")
include("topology.jl")
include("quadrature.jl")
include("tt_cross.jl")
include("ttn_cross.jl")
include("parametric_tt.jl")
include("display.jl")

end # module TensorFinBench
