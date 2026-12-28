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
       price_mc,
       price_qmc,
       price_qmc_adaptive,
       qmc_delta,
       qmc_vega,
       reference_price_qmc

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

end # module TensorFinBench
