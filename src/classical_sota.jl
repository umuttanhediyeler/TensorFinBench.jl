"""
Classical Monte Carlo and state-of-the-art Quasi-Monte Carlo (PCA-ordered
digitally-shifted Sobol QMC with unbiased leave-one-shift-out Kemna–Vorst
control variate and Common Random Numbers Greeks) for TensorFinBench.jl.
"""

# 52-bit digital shift preserves all 32 Sobol base-2 net bits while keeping
# (Float64(s) + 0.5) / 2^52 strictly inside (0, 1) with exact Float64 arithmetic.
const _POW2_52 = 4503599627370496.0
const _INV_POW2_52 = 1.0 / _POW2_52
const _MASK_52 = (UInt64(1) << 52) - UInt64(1)

"""
    PricingResult

Immutable container for classical pricing estimates and diagnostic telemetry.
"""
struct PricingResult
    price::Float64
    std_error::Float64
    rel_std_error::Float64
    n_samples::Int
    n_shifts::Int
    wall_time_sec::Float64
    method::Symbol
    cv_beta::Float64
    variance_reduction_factor::Float64
end

"""
    GreeksResult

Immutable container for CRN finite-difference sensitivity vectors.
"""
struct GreeksResult
    values::Vector{Float64}
    std_errors::Vector{Float64}
    n_samples::Int
    n_shifts::Int
    wall_time_sec::Float64
    method::Symbol
end

@inline function _select_factor(m::MarketModel, factor::Symbol)::Matrix{Float64}
    if factor === :pca
        return m.pca_A
    elseif factor === :cholesky
        return m.chol_L
    else
        error("Unknown factor decomposition: $factor (expected :pca or :cholesky)")
    end
end

@inline function _digital_shifts(rng::AbstractRNG, d::Int, n_shifts::Int)::Vector{Vector{UInt64}}
    return [rand(rng, UInt64, d) .& _MASK_52 for _ in 1:n_shifts]
end

@inline function _apply_digital_shift_normal!(
    z_buf::Vector{Float64},
    x_buf::Vector{Float64},
    shift::Vector{UInt64},
)
    @inbounds for j in eachindex(z_buf)
        xbits = unsafe_trunc(UInt64, floor(x_buf[j] * _POW2_52))
        u = (Float64(xbits ⊻ shift[j]) + 0.5) * _INV_POW2_52
        z_buf[j] = quantile(_STD_NORMAL, u)
    end
    return nothing
end

@inline function _apply_factor_and_spots!(
    S_buf::Vector{Float64},
    y_buf::Vector{Float64},
    A::Matrix{Float64},
    z_buf::Vector{Float64},
    m::MarketModel,
)
    d = length(z_buf)
    fill!(y_buf, 0.0)
    @inbounds for j in 1:d
        zj = z_buf[j]
        for i in 1:d
            y_buf[i] += A[i, j] * zj
        end
    end
    @inbounds for i in 1:d
        S_buf[i] = m.S0[i] * exp(m.drift[i] + m.vol_sqrtT[i] * y_buf[i])
    end
    return nothing
end

@inline function _cv_geometric_payoff(p::AbstractPayoff)::GeometricBasketCall
    if p isa ArithmeticBasketCall
        return GeometricBasketCall(p.K, p.weights)
    elseif p isa WorstOfBarrierCall
        return GeometricBasketCall(p.K, p.weights)
    elseif p isa GeometricBasketCall
        return p
    else
        error("Control variate not defined for payoff type $(typeof(p))")
    end
end

"""
    price_mc(m::MarketModel, p::AbstractPayoff; n_samples=131072, seed=20261228, factor=:cholesky)

Plain pseudo-random Monte Carlo pricer (baseline without variance reduction).
"""
function price_mc(
    m::MarketModel,
    p::AbstractPayoff;
    n_samples::Int = 131_072,
    seed::Int = 20261228,
    factor::Symbol = :cholesky,
)::PricingResult
    @assert n_samples >= 2 "n_samples must be >= 2."
    t0 = time_ns()
    d = ndims(m)
    A = _select_factor(m, factor)
    disc = exp(-m.r * m.T)
    rng = MersenneTwister(seed)

    z_buf = Vector{Float64}(undef, d)
    y_buf = Vector{Float64}(undef, d)
    S_buf = Vector{Float64}(undef, d)

    # Welford online mean & variance for numerical stability
    mean_y = 0.0
    m2_y = 0.0
    @inbounds for k in 1:n_samples
        for j in 1:d
            z_buf[j] = randn(rng)
        end
        _apply_factor_and_spots!(S_buf, y_buf, A, z_buf, m)
        val = disc * payoff(p, S_buf)
        delta = val - mean_y
        mean_y += delta / k
        m2_y += delta * (val - mean_y)
    end

    var_y = m2_y / (n_samples - 1)
    se = sqrt(var_y / n_samples)
    rel_se = se / max(abs(mean_y), 1e-12)
    elapsed = (time_ns() - t0) * 1e-9

    return PricingResult(mean_y, se, rel_se, n_samples, 1, elapsed, :plain_mc, 0.0, 1.0)
end

function _summarize_shifts(
    sum_y::Vector{Float64},
    sum_x::Vector{Float64},
    sum_xx::Vector{Float64},
    sum_xy::Vector{Float64},
    n_per_shift::Int,
    use_cv::Bool,
    exact_x::Float64,
    t0::UInt64,
    factor::Symbol,
)::PricingResult
    R = length(sum_y)
    n_total = R * n_per_shift
    mean_y = sum_y ./ n_per_shift

    if !use_cv
        est = mean(mean_y)
        se = std(mean_y; corrected = true) / sqrt(R)
        rel_se = se / max(abs(est), 1e-12)
        elapsed = (time_ns() - t0) * 1e-9
        method = factor === :pca ? :qmc_pca : :qmc_chol
        return PricingResult(est, se, rel_se, n_total, R, elapsed, method, 0.0, 1.0)
    end

    # Unbiased leave-one-shift-out control variate coefficient estimation
    mean_x = sum_x ./ n_per_shift
    tot_y = sum(sum_y)
    tot_x = sum(sum_x)
    tot_xx = sum(sum_xx)
    tot_xy = sum(sum_xy)
    N_loo = (R - 1) * n_per_shift

    z_shifts = Vector{Float64}(undef, R)
    betas = Vector{Float64}(undef, R)
    @inbounds for r in 1:R
        Sy = tot_y - sum_y[r]
        Sx = tot_x - sum_x[r]
        Sxx = tot_xx - sum_xx[r]
        Sxy = tot_xy - sum_xy[r]
        cov_xy = Sxy - (Sx * Sy) / N_loo
        var_x = Sxx - (Sx * Sx) / N_loo
        b_r = var_x > 1e-24 ? (cov_xy / var_x) : 0.0
        betas[r] = b_r
        z_shifts[r] = mean_y[r] - b_r * (mean_x[r] - exact_x)
    end

    est = mean(z_shifts)
    var_raw = var(mean_y; corrected = true)
    var_cv = var(z_shifts; corrected = true)
    se = sqrt(var_cv / R)
    rel_se = se / max(abs(est), 1e-12)
    vrf = var_cv > 1e-30 ? (var_raw / var_cv) : Inf
    elapsed = (time_ns() - t0) * 1e-9
    method = factor === :pca ? :qmc_pca_cv : :qmc_chol_cv

    return PricingResult(est, se, rel_se, n_total, R, elapsed, method, mean(betas), vrf)
end

function _advance_shift_batch!(
    seq::SobolSeq,
    shift::Vector{UInt64},
    is_initial::Bool,
    n_batch::Int,
    m::MarketModel,
    A::Matrix{Float64},
    p::AbstractPayoff,
    use_cv::Bool,
    p_cv::Union{Nothing, GeometricBasketCall},
    disc::Float64,
    x_buf::Vector{Float64},
    z_buf::Vector{Float64},
    y_buf::Vector{Float64},
    S_buf::Vector{Float64},
)
    sy = 0.0
    sx = 0.0
    sxx = 0.0
    sxy = 0.0

    @inbounds for k in 1:n_batch
        if is_initial && k == 1
            # Include origin so 2^m points form a complete base-2 digital net
            fill!(x_buf, 0.0)
        else
            next!(seq, x_buf)
        end

        _apply_digital_shift_normal!(z_buf, x_buf, shift)
        _apply_factor_and_spots!(S_buf, y_buf, A, z_buf, m)
        val_y = disc * payoff(p, S_buf)
        sy += val_y

        if use_cv
            val_x = disc * payoff(p_cv::GeometricBasketCall, S_buf)
            sx += val_x
            sxx += val_x * val_x
            sxy += val_x * val_y
        end
    end
    return (sy, sx, sxx, sxy)
end

"""
    price_qmc(m, p; n_samples=16384, n_shifts=16, seed=20261228, factor=:pca, use_cv=false)

Digitally-shifted Sobol Quasi-Monte Carlo pricer using PCA correlation ordering
(by default) and optional unbiased leave-one-shift-out Kemna–Vorst control variate.
"""
function price_qmc(
    m::MarketModel,
    p::AbstractPayoff;
    n_samples::Int = 16_384,
    n_shifts::Int = 16,
    seed::Int = 20261228,
    factor::Symbol = :pca,
    use_cv::Bool = false,
)::PricingResult
    @assert n_shifts >= 2 "n_shifts must be >= 2 to estimate RQMC standard error."
    @assert n_samples >= n_shifts "n_samples must be >= n_shifts."
    t0 = time_ns()
    d = ndims(m)
    A = _select_factor(m, factor)
    disc = exp(-m.r * m.T)
    n_per_shift = cld(n_samples, n_shifts)

    p_cv = use_cv ? _cv_geometric_payoff(p) : nothing
    exact_x = use_cv ? analytical_price(m, p_cv::GeometricBasketCall) : 0.0

    rng = MersenneTwister(seed)
    shifts = _digital_shifts(rng, d, n_shifts)

    x_buf = Vector{Float64}(undef, d)
    z_buf = Vector{Float64}(undef, d)
    y_buf = Vector{Float64}(undef, d)
    S_buf = Vector{Float64}(undef, d)

    sum_y = zeros(Float64, n_shifts)
    sum_x = zeros(Float64, n_shifts)
    sum_xx = zeros(Float64, n_shifts)
    sum_xy = zeros(Float64, n_shifts)

    for r in 1:n_shifts
        seq = SobolSeq(d)
        sy, sx, sxx, sxy = _advance_shift_batch!(
            seq, shifts[r], true, n_per_shift, m, A, p, use_cv, p_cv, disc,
            x_buf, z_buf, y_buf, S_buf,
        )
        sum_y[r] = sy
        sum_x[r] = sx
        sum_xx[r] = sxx
        sum_xy[r] = sxy
    end

    return _summarize_shifts(sum_y, sum_x, sum_xx, sum_xy, n_per_shift, use_cv, exact_x, t0, factor)
end

"""
    price_qmc_adaptive(m, p; target_rel_error=1e-3, n_shifts=16, init_pow2=8, max_pow2=20,
                       seed=20261228, factor=:pca, use_cv=false)

Incrementally double the digitally-shifted Sobol net size per shift (`2^init_pow2`
up to `2^max_pow2`) without discarding prior evaluations until
`rel_std_error <= target_rel_error`.
"""
function price_qmc_adaptive(
    m::MarketModel,
    p::AbstractPayoff;
    target_rel_error::Float64 = 1e-3,
    n_shifts::Int = 16,
    init_pow2::Int = 8,
    max_pow2::Int = 20,
    seed::Int = 20261228,
    factor::Symbol = :pca,
    use_cv::Bool = false,
)::PricingResult
    @assert n_shifts >= 2 "n_shifts must be >= 2."
    @assert 1 <= init_pow2 <= max_pow2 "Require 1 <= init_pow2 <= max_pow2."
    @assert target_rel_error > 0.0 "target_rel_error must be strictly positive."

    t0 = time_ns()
    d = ndims(m)
    A = _select_factor(m, factor)
    disc = exp(-m.r * m.T)

    p_cv = use_cv ? _cv_geometric_payoff(p) : nothing
    exact_x = use_cv ? analytical_price(m, p_cv::GeometricBasketCall) : 0.0

    rng = MersenneTwister(seed)
    shifts = _digital_shifts(rng, d, n_shifts)
    seqs = [SobolSeq(d) for _ in 1:n_shifts]

    x_buf = Vector{Float64}(undef, d)
    z_buf = Vector{Float64}(undef, d)
    y_buf = Vector{Float64}(undef, d)
    S_buf = Vector{Float64}(undef, d)

    sum_y = zeros(Float64, n_shifts)
    sum_x = zeros(Float64, n_shifts)
    sum_xx = zeros(Float64, n_shifts)
    sum_xy = zeros(Float64, n_shifts)

    n_per_shift = 0
    res = nothing
    for pow2 in init_pow2:max_pow2
        target_n = 1 << pow2
        batch = target_n - n_per_shift
        is_init = (n_per_shift == 0)

        for r in 1:n_shifts
            sy, sx, sxx, sxy = _advance_shift_batch!(
                seqs[r], shifts[r], is_init, batch, m, A, p, use_cv, p_cv, disc,
                x_buf, z_buf, y_buf, S_buf,
            )
            sum_y[r] += sy
            sum_x[r] += sx
            sum_xx[r] += sxx
            sum_xy[r] += sxy
        end
        n_per_shift = target_n

        res = _summarize_shifts(sum_y, sum_x, sum_xx, sum_xy, n_per_shift, use_cv, exact_x, t0, factor)
        if res.rel_std_error <= target_rel_error
            return res
        end
    end
    return res::PricingResult
end

"""
    qmc_delta(m, p; n_samples=16384, n_shifts=16, seed=20261228, h_rel=1e-4, factor=:pca)

Single-pass Common Random Numbers (CRN) central finite-difference Delta vector
using digitally-shifted Sobol QMC.
"""
function qmc_delta(
    m::MarketModel,
    p::AbstractPayoff;
    n_samples::Int = 16_384,
    n_shifts::Int = 16,
    seed::Int = 20261228,
    h_rel::Float64 = 1e-4,
    factor::Symbol = :pca,
)::GreeksResult
    @assert n_shifts >= 2 "n_shifts must be >= 2."
    @assert 0.0 < h_rel < 0.5 "h_rel must lie in (0, 0.5)."
    t0 = time_ns()
    d = ndims(m)
    A = _select_factor(m, factor)
    disc = exp(-m.r * m.T)
    n_per_shift = cld(n_samples, n_shifts)

    rng = MersenneTwister(seed)
    shifts = _digital_shifts(rng, d, n_shifts)

    x_buf = Vector{Float64}(undef, d)
    z_buf = Vector{Float64}(undef, d)
    y_buf = Vector{Float64}(undef, d)
    S_buf = Vector{Float64}(undef, d)

    shift_deltas = zeros(Float64, d, n_shifts)
    inv_2h = [disc / (2.0 * h_rel * m.S0[i]) for i in 1:d]
    up_fac = 1.0 + h_rel
    dn_fac = 1.0 - h_rel

    for r in 1:n_shifts
        seq = SobolSeq(d)
        shift = shifts[r]
        @inbounds for k in 1:n_per_shift
            if k == 1
                fill!(x_buf, 0.0)
            else
                next!(seq, x_buf)
            end
            _apply_digital_shift_normal!(z_buf, x_buf, shift)
            _apply_factor_and_spots!(S_buf, y_buf, A, z_buf, m)

            for i in 1:d
                si = S_buf[i]
                S_buf[i] = si * up_fac
                vp = payoff(p, S_buf)
                S_buf[i] = si * dn_fac
                vm = payoff(p, S_buf)
                S_buf[i] = si
                shift_deltas[i, r] += (vp - vm) * inv_2h[i]
            end
        end
        shift_deltas[:, r] ./= n_per_shift
    end

    vals = [mean(@view shift_deltas[i, :]) for i in 1:d]
    ses = [std(@view shift_deltas[i, :]; corrected = true) / sqrt(n_shifts) for i in 1:d]
    elapsed = (time_ns() - t0) * 1e-9
    return GreeksResult(vals, ses, n_per_shift * n_shifts, n_shifts, elapsed, :qmc_crn_delta)
end

"""
    qmc_vega(m, p; n_samples=16384, n_shifts=16, seed=20261228, h_abs=1e-4, factor=:pca)

Single-pass Common Random Numbers (CRN) central finite-difference Vega vector
using digitally-shifted Sobol QMC.
"""
function qmc_vega(
    m::MarketModel,
    p::AbstractPayoff;
    n_samples::Int = 16_384,
    n_shifts::Int = 16,
    seed::Int = 20261228,
    h_abs::Float64 = 1e-4,
    factor::Symbol = :pca,
)::GreeksResult
    @assert n_shifts >= 2 "n_shifts must be >= 2."
    @assert h_abs > 0.0 "h_abs must be strictly positive."
    t0 = time_ns()
    d = ndims(m)
    A = _select_factor(m, factor)
    disc = exp(-m.r * m.T)
    sqrtT = sqrt(m.T)
    n_per_shift = cld(n_samples, n_shifts)

    sig_p = [m.sigma[i] + h_abs for i in 1:d]
    sig_m = [max(m.sigma[i] - h_abs, 0.0) for i in 1:d]
    drift_p = [(m.r - 0.5 * sig_p[i]^2) * m.T for i in 1:d]
    drift_m = [(m.r - 0.5 * sig_m[i]^2) * m.T for i in 1:d]
    volT_p = sig_p .* sqrtT
    volT_m = sig_m .* sqrtT
    inv_dh = [disc / (sig_p[i] - sig_m[i]) for i in 1:d]

    rng = MersenneTwister(seed)
    shifts = _digital_shifts(rng, d, n_shifts)

    x_buf = Vector{Float64}(undef, d)
    z_buf = Vector{Float64}(undef, d)
    y_buf = Vector{Float64}(undef, d)
    S_buf = Vector{Float64}(undef, d)

    shift_vegas = zeros(Float64, d, n_shifts)

    for r in 1:n_shifts
        seq = SobolSeq(d)
        shift = shifts[r]
        @inbounds for k in 1:n_per_shift
            if k == 1
                fill!(x_buf, 0.0)
            else
                next!(seq, x_buf)
            end
            _apply_digital_shift_normal!(z_buf, x_buf, shift)
            _apply_factor_and_spots!(S_buf, y_buf, A, z_buf, m)

            for i in 1:d
                si = S_buf[i]
                yi = y_buf[i]
                S_buf[i] = m.S0[i] * exp(drift_p[i] + volT_p[i] * yi)
                vp = payoff(p, S_buf)
                S_buf[i] = m.S0[i] * exp(drift_m[i] + volT_m[i] * yi)
                vm = payoff(p, S_buf)
                S_buf[i] = si
                shift_vegas[i, r] += (vp - vm) * inv_dh[i]
            end
        end
        shift_vegas[:, r] ./= n_per_shift
    end

    vals = [mean(@view shift_vegas[i, :]) for i in 1:d]
    ses = [std(@view shift_vegas[i, :]; corrected = true) / sqrt(n_shifts) for i in 1:d]
    elapsed = (time_ns() - t0) * 1e-9
    return GreeksResult(vals, ses, n_per_shift * n_shifts, n_shifts, elapsed, :qmc_crn_vega)
end

"""
    reference_price_qmc(m, p; cfg=load_config())

Compute the high-precision ground-truth reference price according to the
preregistered `[ground_truth]` settings in `experiments.toml`. Dispatches to
the exact analytical formula for `GeometricBasketCall` and uses Kemna–Vorst CV
for `ArithmeticBasketCall`.
"""
function reference_price_qmc(m::MarketModel, p::AbstractPayoff; cfg = load_config())::PricingResult
    if p isa GeometricBasketCall
        t0 = time_ns()
        val = analytical_price(m, p)
        return PricingResult(val, 0.0, 0.0, 0, 0, (time_ns() - t0) * 1e-9, :analytical, 0.0, Inf)
    end
    n_samples = Int(cfg["ground_truth"]["qmc_reference_samples"])
    n_shifts = Int(cfg["ground_truth"]["qmc_reference_shifts"])
    seed = Int(cfg["meta"]["seed"])
    use_cv = p isa ArithmeticBasketCall
    return price_qmc(
        m, p;
        n_samples = n_samples,
        n_shifts = n_shifts,
        seed = seed,
        factor = :pca,
        use_cv = use_cv,
    )
end
