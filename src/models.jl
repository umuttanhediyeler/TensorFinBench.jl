"""
Core financial market models, correlation matrix generators, empirical data
loaders, and payoff definitions for TensorFinBench.jl.
"""

abstract type AbstractPayoff end

"""
    GeometricBasketCall(K, weights)

European call option on the weighted geometric mean of terminal asset prices:
`max(prod(S_i^w_i) - K, 0)`.
"""
struct GeometricBasketCall <: AbstractPayoff
    K::Float64
    weights::Vector{Float64}
    function GeometricBasketCall(K::Real, weights::AbstractVector{<:Real})
        w = Float64.(collect(weights))
        @assert K >= 0.0 "Strike K must be non-negative."
        @assert !isempty(w) && all(>=(0.0), w) "Weights must be non-empty and non-negative."
        @assert isapprox(sum(w), 1.0; atol = 1e-12) "Basket weights must sum to 1."
        return new(Float64(K), w)
    end
end

GeometricBasketCall(K::Real, d::Int) = GeometricBasketCall(K, fill(1.0 / d, d))

"""
    ArithmeticBasketCall(K, weights)

European call option on the weighted arithmetic mean of terminal asset prices:
`max(sum(w_i * S_i) - K, 0)`.
"""
struct ArithmeticBasketCall <: AbstractPayoff
    K::Float64
    weights::Vector{Float64}
    function ArithmeticBasketCall(K::Real, weights::AbstractVector{<:Real})
        w = Float64.(collect(weights))
        @assert K >= 0.0 "Strike K must be non-negative."
        @assert !isempty(w) && all(>=(0.0), w) "Weights must be non-empty and non-negative."
        @assert isapprox(sum(w), 1.0; atol = 1e-12) "Basket weights must sum to 1."
        return new(Float64(K), w)
    end
end

ArithmeticBasketCall(K::Real, d::Int) = ArithmeticBasketCall(K, fill(1.0 / d, d))

"""
    WorstOfBarrierCall(K, barrier, weights)

European terminal worst-of down-and-out arithmetic basket call option:
`max(sum(w_i * S_i) - K, 0) * 1(min_i S_i > barrier)`.
Produces a genuine multi-dimensional discontinuity surface inside the
in-the-money region when `barrier < K`.
"""
struct WorstOfBarrierCall <: AbstractPayoff
    K::Float64
    barrier::Float64
    weights::Vector{Float64}
    function WorstOfBarrierCall(K::Real, barrier::Real, weights::AbstractVector{<:Real})
        w = Float64.(collect(weights))
        @assert K >= 0.0 "Strike K must be non-negative."
        @assert barrier >= 0.0 "Barrier must be non-negative."
        @assert !isempty(w) && all(>=(0.0), w) "Weights must be non-empty and non-negative."
        @assert isapprox(sum(w), 1.0; atol = 1e-12) "Basket weights must sum to 1."
        return new(Float64(K), Float64(barrier), w)
    end
end

WorstOfBarrierCall(K::Real, barrier::Real, d::Int) =
    WorstOfBarrierCall(K, barrier, fill(1.0 / d, d))

"""
    payoff(p::AbstractPayoff, S::AbstractVector{Float64}) -> Float64

Allocation-free evaluation of payoff `p` at terminal asset price vector `S`.
"""
@inline function payoff(p::GeometricBasketCall, S::AbstractVector{Float64})::Float64
    w = p.weights
    log_g = 0.0
    @inbounds for i in eachindex(w)
        log_g += w[i] * log(S[i])
    end
    return max(exp(log_g) - p.K, 0.0)
end

@inline function payoff(p::ArithmeticBasketCall, S::AbstractVector{Float64})::Float64
    w = p.weights
    acc = 0.0
    @inbounds for i in eachindex(w)
        acc += w[i] * S[i]
    end
    return max(acc - p.K, 0.0)
end

@inline function payoff(p::WorstOfBarrierCall, S::AbstractVector{Float64})::Float64
    w = p.weights
    b = p.barrier
    acc = 0.0
    @inbounds for i in eachindex(w)
        si = S[i]
        if si <= b
            return 0.0
        end
        acc += w[i] * si
    end
    return max(acc - p.K, 0.0)
end

"""
    MarketModel

Immutable multi-asset Black–Scholes risk-neutral market specification with
precomputed lower-triangular Cholesky (`chol_L`) and descending-eigenvalue
PCA (`pca_A`) correlation square roots.
"""
struct MarketModel
    S0::Vector{Float64}
    sigma::Vector{Float64}
    r::Float64
    T::Float64
    corr::Matrix{Float64}
    chol_L::Matrix{Float64}
    pca_A::Matrix{Float64}
    drift::Vector{Float64}
    vol_sqrtT::Vector{Float64}
end

function MarketModel(;
    S0::AbstractVector{<:Real},
    sigma::AbstractVector{<:Real},
    r::Real,
    T::Real,
    corr::AbstractMatrix{<:Real},
)
    S0_v = Float64.(collect(S0))
    sig_v = Float64.(collect(sigma))
    d = length(S0_v)
    @assert length(sig_v) == d "Length mismatch between S0 and sigma."
    @assert size(corr) == (d, d) "Correlation matrix must be d x d."
    @assert all(>(0.0), S0_v) "Initial spots S0 must be strictly positive."
    @assert all(>=(0.0), sig_v) "Volatilities must be non-negative."
    @assert T >= 0.0 "Maturity T must be non-negative."

    C = Matrix{Float64}(corr)
    C = 0.5 .* (C .+ C')
    for i in 1:d
        @assert isapprox(C[i, i], 1.0; atol = 1e-10) "Correlation diagonal must be 1."
        C[i, i] = 1.0
    end

    symC = Symmetric(C)
    @assert isposdef(symC) "Correlation matrix must be strictly positive definite."

    chol_L = Matrix(cholesky(symC).L)

    eig = eigen(symC)
    perm = sortperm(eig.values; rev = true)
    vals_desc = max.(eig.values[perm], 0.0)
    vecs_desc = eig.vectors[:, perm]
    pca_A = vecs_desc * Diagonal(sqrt.(vals_desc))

    r_f = Float64(r)
    T_f = Float64(T)
    drift = (r_f .- 0.5 .* (sig_v .^ 2)) .* T_f
    vol_sqrtT = sig_v .* sqrt(T_f)

    return MarketModel(S0_v, sig_v, r_f, T_f, C, chol_L, pca_A, drift, vol_sqrtT)
end

Base.ndims(m::MarketModel) = length(m.S0)

"""
    equicorrelated_matrix(d, rho) -> Matrix{Float64}

Construct a `d x d` equicorrelated matrix with off-diagonal entry `rho`.
Requires `-1/(d - 1) < rho < 1` for strict positive definiteness.
"""
function equicorrelated_matrix(d::Int, rho::Real)::Matrix{Float64}
    @assert d >= 1 "Dimension d must be >= 1."
    if d > 1
        @assert -1.0 / (d - 1) < rho < 1.0 "rho must satisfy -1/(d-1) < rho < 1."
    end
    C = fill(Float64(rho), d, d)
    C[diagind(C)] .= 1.0
    return C
end

"""
    hierarchical_factor_matrix(d; sectors=4, beta_market=0.30, beta_sector=0.45)

Construct a strictly positive definite block-hierarchical correlation matrix
under the variance-share factor model:
`Z_i = sqrt(beta_market)*M + sqrt(beta_sector)*F_{s(i)} + sqrt(1 - beta_market - beta_sector)*eps_i`.
Off-diagonal correlations are `beta_market` across sectors and
`beta_market + beta_sector` within the same sector.
Returns `(corr, sector_ids)`.
"""

"""
    EmpiricalRegime

Immutable container for a frozen empirical correlation regime loaded from disk.
"""
struct EmpiricalRegime
    regime::String
    corr::Matrix{Float64}
    vols::Vector{Float64}
    tickers::Vector{String}
    meta::Dict{String, Any}
end

"""
    HierarchicalCorrelation

Immutable container for a synthetic block-hierarchical correlation matrix
and its asset-to-sector membership vector.
"""
struct HierarchicalCorrelation
    corr::Matrix{Float64}
    sector_ids::Vector{Int}
end

Base.iterate(h::HierarchicalCorrelation) = (h.corr, 1)
Base.iterate(h::HierarchicalCorrelation, state::Int) = state == 1 ? (h.sector_ids, 2) : nothing

function hierarchical_factor_matrix(
    d::Int;
    sectors::Int = 4,
    beta_market::Real = 0.30,
    beta_sector::Real = 0.45,
)
    @assert d >= 2 "Dimension d must be >= 2."
    @assert beta_market >= 0.0 && beta_sector >= 0.0 "Factor variance shares must be >= 0."
    @assert beta_market + beta_sector < 1.0 "beta_market + beta_sector must be strictly < 1."

    n_sectors = min(sectors, d)
    sector_ids = [mod1(div((i - 1) * n_sectors, d) + 1, n_sectors) for i in 1:d]

    C = Matrix{Float64}(undef, d, d)
    rho_inter = Float64(beta_market)
    rho_intra = Float64(beta_market + beta_sector)
    for i in 1:d, j in 1:d
        if i == j
            C[i, j] = 1.0
        elseif sector_ids[i] == sector_ids[j]
            C[i, j] = rho_intra
        else
            C[i, j] = rho_inter
        end
    end
    return HierarchicalCorrelation(C, sector_ids)
end

"""
    scramble_matrix(C, perm) -> Matrix{Float64}

Permute rows and columns of symmetric matrix `C` according to `perm`.
"""
function scramble_matrix(C::AbstractMatrix{Float64}, perm::AbstractVector{Int})::Matrix{Float64}
    return Matrix{Float64}(C[perm, perm])
end

"""
    deterministic_scramble(d, seed) -> Vector{Int}

Generate a reproducible non-identity permutation of `1:d`.
"""
function deterministic_scramble(d::Int, seed::Int)::Vector{Int}
    rng = MersenneTwister(seed)
    perm = randperm(rng, d)
    if d > 1 && perm == collect(1:d)
        perm[1], perm[2] = perm[2], perm[1]
    end
    return perm
end

"""
    load_empirical_regime(regime, d; data_dir)

Load a frozen empirical correlation matrix (`normal_low_vol` or `crisis_high_corr`)
for `d in (8, 16)` together with its annualized volatilities and metadata.
"""
function load_empirical_regime(
    regime::AbstractString,
    d::Int;
    data_dir::AbstractString = joinpath(dirname(@__DIR__), "data"),
)
    key = "$(regime)_$(d)"
    meta_path = joinpath(data_dir, "empirical_meta.toml")
    isfile(meta_path) || error("Empirical metadata file not found: $meta_path")
    all_meta = TOML.parsefile(meta_path)
    haskey(all_meta, key) || error("Empirical regime key not found: $key")
    entry = all_meta[key]

    csv_path = joinpath(data_dir, "corr_$(key).csv")
    isfile(csv_path) || error("Empirical correlation CSV not found: $csv_path")
    df = CSV.read(csv_path, DataFrame)
    C = Matrix{Float64}(df)
    C = 0.5 .* (C .+ C')
    C[diagind(C)] .= 1.0

    vols = Float64.(entry["annualized_vols"])
    tickers = String.(entry["tickers"])
    return EmpiricalRegime(String(regime), C, vols, tickers, entry)
end

"""
    set_benchmark_threading!(; blas_threads=1)

Enforce deterministic BLAS threading parity as required by `experiments.toml`.
"""
function set_benchmark_threading!(; blas_threads::Int = 1)::Int
    BLAS.set_num_threads(blas_threads)
    return BLAS.get_num_threads()
end
