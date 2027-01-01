"""
Exact closed-form reference prices and Greeks for 1D Black–Scholes and
multi-asset geometric basket call options (Kemna & Vorst 1990; Glasserman 2004, Sec. 4.1).
"""

const _STD_NORMAL = Normal(0.0, 1.0)

"""
    black_scholes_call(S0, K, r, sigma, T) -> Float64

Exact European call option price under 1D Black–Scholes.
"""
function black_scholes_call(S0::Real, K::Real, r::Real, sigma::Real, T::Real)::Float64
    S0_f, K_f, r_f, sig_f, T_f = Float64(S0), Float64(K), Float64(r), Float64(sigma), Float64(T)
    disc = exp(-r_f * T_f)
    if T_f == 0.0 || sig_f == 0.0
        return max(S0_f - K_f * disc, 0.0)
    end
    volT = sig_f * sqrt(T_f)
    d1 = (log(S0_f / K_f) + (r_f + 0.5 * sig_f^2) * T_f) / volT
    d2 = d1 - volT
    return S0_f * cdf(_STD_NORMAL, d1) - K_f * disc * cdf(_STD_NORMAL, d2)
end


struct GeometricBasketMoments
    F_G::Float64
    sigma_G::Float64
    sigma_G2::Float64
    ws::Vector{Float64}
end

function _geometric_basket_moments(m::MarketModel, p::GeometricBasketCall)::GeometricBasketMoments
    w = p.weights
    d = ndims(m)
    @assert length(w) == d "Payoff dimension must match MarketModel dimension."

    ws = w .* m.sigma
    sigma_G2 = dot(ws, m.corr * ws)
    sigma_G = sqrt(max(sigma_G2, 0.0))

    log_S0_bar = 0.0
    w_sig2_bar = 0.0
    @inbounds for i in 1:d
        log_S0_bar += w[i] * log(m.S0[i])
        w_sig2_bar += w[i] * (m.sigma[i]^2)
    end

    mu_G = log_S0_bar + (m.r - 0.5 * w_sig2_bar) * m.T
    F_G = exp(mu_G + 0.5 * sigma_G2 * m.T)
    return GeometricBasketMoments(F_G, sigma_G, sigma_G2, ws)
end

"""
    analytical_price(m::MarketModel, p::GeometricBasketCall) -> Float64

Exact closed-form discounted price of a multi-asset geometric basket call.
"""
function analytical_price(m::MarketModel, p::GeometricBasketCall)::Float64
    mom = _geometric_basket_moments(m, p)
    disc = exp(-m.r * m.T)
    if m.T == 0.0 || mom.sigma_G == 0.0
        return disc * max(mom.F_G - p.K, 0.0)
    end
    volT = mom.sigma_G * sqrt(m.T)
    d1 = (log(mom.F_G / p.K) + 0.5 * mom.sigma_G2 * m.T) / volT
    d2 = d1 - volT
    return disc * (mom.F_G * cdf(_STD_NORMAL, d1) - p.K * cdf(_STD_NORMAL, d2))
end

"""
    analytical_delta(m::MarketModel, p::GeometricBasketCall) -> Vector{Float64}

Exact sensitivity vector `dC / dS0_i` for a multi-asset geometric basket call.
"""
function analytical_delta(m::MarketModel, p::GeometricBasketCall)::Vector{Float64}
    mom = _geometric_basket_moments(m, p)
    disc = exp(-m.r * m.T)
    d = ndims(m)
    if m.T == 0.0 || mom.sigma_G == 0.0
        ind = mom.F_G > p.K ? 1.0 : 0.0
        return [disc * ind * p.weights[i] * mom.F_G / m.S0[i] for i in 1:d]
    end
    volT = mom.sigma_G * sqrt(m.T)
    d1 = (log(mom.F_G / p.K) + 0.5 * mom.sigma_G2 * m.T) / volT
    nd1 = cdf(_STD_NORMAL, d1)
    return [disc * nd1 * p.weights[i] * mom.F_G / m.S0[i] for i in 1:d]
end

"""
    analytical_vega(m::MarketModel, p::GeometricBasketCall) -> Vector{Float64}

Exact sensitivity vector `dC / dsigma_i` for a multi-asset geometric basket call,
accounting for both the convexity drift adjustment in `F_G` and effective
basket volatility `sigma_G`.
"""
function analytical_vega(m::MarketModel, p::GeometricBasketCall)::Vector{Float64}
    mom = _geometric_basket_moments(m, p)
    disc = exp(-m.r * m.T)
    d = ndims(m)
    if m.T == 0.0 || mom.sigma_G == 0.0
        return zeros(Float64, d)
    end
    sqrtT = sqrt(m.T)
    volT = mom.sigma_G * sqrtT
    d1 = (log(mom.F_G / p.K) + 0.5 * mom.sigma_G2 * m.T) / volT
    nd1 = cdf(_STD_NORMAL, d1)
    pd1 = pdf(_STD_NORMAL, d1)

    corr_ws = m.corr * mom.ws
    vega = Vector{Float64}(undef, d)
    @inbounds for i in 1:d
        wi = p.weights[i]
        d_half_sigG2 = wi * corr_ws[i]
        d_log_FG = (-wi * m.sigma[i] + d_half_sigG2) * m.T
        d_sigG = d_half_sigG2 / mom.sigma_G
        vega[i] = disc * mom.F_G * (nd1 * d_log_FG + pd1 * sqrtT * d_sigG)
    end
    return vega
end
