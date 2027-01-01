"""
Formatted `Base.show` methods for all core TensorFinBench.jl structs,
keeping numerical computation strictly decoupled from console output.
"""

function Base.show(io::IO, m::MarketModel)
    print(io, "MarketModel(d=", ndims(m), ", r=", round(m.r; digits = 4),
          ", T=", round(m.T; digits = 3),
          ", mean_sigma=", round(mean(m.sigma); digits = 4), ")")
end

function Base.show(io::IO, e::EmpiricalRegime)
    print(io, "EmpiricalRegime(regime=\"", e.regime, "\", d=", length(e.tickers),
          ", mean_vol=", round(mean(e.vols); digits = 4), ")")
end

function Base.show(io::IO, q::QuadratureRule)
    print(io, "QuadratureRule(rule=:", q.rule, ", n=", length(q.nodes), ")")
end

function Base.show(io::IO, r::PricingResult)
    print(io, "PricingResult(method=:", r.method,
          ", price=", round(r.price; digits = 6),
          ", relSE=", round(r.rel_std_error; sigdigits = 3),
          ", N=", r.n_samples,
          ", time=", round(r.wall_time_sec; digits = 4), "s)")
end

function Base.show(io::IO, g::GreeksResult)
    print(io, "GreeksResult(method=:", g.method,
          ", d=", length(g.values),
          ", N=", g.n_samples,
          ", time=", round(g.wall_time_sec; digits = 4), "s)")
end

function Base.show(io::IO, tt::TensorTrain)
    print(io, "TensorTrain(d=", ndims(tt), ", max_rank=", tt_max_rank(tt),
          ", params=", tt_params(tt), ")")
end

function Base.show(io::IO, r::TTPricingResult)
    print(io, "TTPricingResult(ordering=:", r.ordering,
          ", price=", round(r.price; digits = 6),
          ", max_rank=", r.max_rank,
          ", evals=", r.n_evals,
          ", build=", round(r.build_time_sec; digits = 4), "s)")
end

function Base.show(io::IO, ttn::TreeTensorNetwork)
    print(io, "TreeTensorNetwork(d=", ndims(ttn), ", max_rank=", ttn_max_rank(ttn),
          ", params=", ttn_params(ttn), ")")
end

function Base.show(io::IO, r::TTNPricingResult)
    print(io, "TTNPricingResult(coord=:", r.coord_mode,
          ", tree=:", r.tree_strategy,
          ", price=", round(r.price; digits = 6),
          ", max_rank=", r.max_rank,
          ", evals=", r.n_evals,
          ", build=", round(r.build_time_sec; digits = 4), "s)")
end

function Base.show(io::IO, p::ParametricChebyshevTT)
    print(io, "ParametricChebyshevTT(p=", length(p.bounds),
          ", max_rank=", p.max_rank,
          ", unique_evals=", p.n_oracle_evals,
          ", offline=", round(p.offline_time_sec; digits = 3), "s)")
end

function Base.show(io::IO, g::ParallelGreeksResult)
    print(io, "ParallelGreeksResult(dS=", round(g.dspot; digits = 4),
          ", dVol=", round(g.dvol; digits = 4),
          ", dR=", round(g.drate; digits = 4),
          ", N=", g.n_samples,
          ", time=", round(g.wall_time_sec; digits = 4), "s)")
end
