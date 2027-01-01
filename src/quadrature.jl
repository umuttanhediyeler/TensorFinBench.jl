"""
1D Gauss–Hermite probability quadrature (Golub–Welsch) and Chebyshev
interpolation/differentiation primitives for TensorFinBench.jl.
"""

"""
    gauss_hermite_prob(n) -> (nodes::Vector{Float64}, weights::Vector{Float64})

Compute `n`-point Gauss–Hermite quadrature nodes and probability weights for
expectation under the standard normal distribution `Z ~ N(0, 1)`:
`E[g(Z)] ≈ sum(weights[i] * g(nodes[i]))`, exact for polynomials of degree `<= 2n - 1`.
"""

"""
    QuadratureRule

Immutable container for 1D quadrature nodes and probability/integration weights.
Supports tuple-style destructuring (`nodes, weights = rule`) via `Base.iterate`.
"""
struct QuadratureRule
    nodes::Vector{Float64}
    weights::Vector{Float64}
    rule::Symbol
end

Base.iterate(q::QuadratureRule) = (q.nodes, 1)
Base.iterate(q::QuadratureRule, state::Int) = state == 1 ? (q.weights, 2) : nothing

function gauss_hermite_prob(n::Int)::QuadratureRule
    @assert n >= 1 "Quadrature order n must be >= 1."
    if n == 1
        return QuadratureRule([0.0], [1.0], :gauss_hermite)
    end
    # Symmetric tridiagonal Jacobi matrix for probabilist's Hermite polynomials
    # Recurrence: He_{k+1}(z) = z He_k(z) - k He_{k-1}(z) => off-diagonal sqrt(k)
    dv = zeros(Float64, n)
    ev = [sqrt(Float64(k)) for k in 1:(n - 1)]
    eig = eigen(SymTridiagonal(dv, ev))
    nodes = Vector{Float64}(eig.values)
    weights = [eig.vectors[1, i]^2 for i in 1:n]
    # Enforce exact symmetry and unit probability mass
    weights ./= sum(weights)
    return QuadratureRule(nodes, weights, :gauss_hermite)
end

"""
    chebyshev_nodes(n, a, b) -> Vector{Float64}

Return `n` Chebyshev-Lobatto (second-kind) nodes mapped onto `[a, b]` in
ascending order.
"""
function chebyshev_nodes(n::Int, a::Real, b::Real)::Vector{Float64}
    @assert n >= 2 "Chebyshev-Lobatto interpolation requires n >= 2."
    @assert b > a "Interval must satisfy b > a."
    af, bf = Float64(a), Float64(b)
    mid = 0.5 * (af + bf)
    half = 0.5 * (bf - af)
    # cos(pi * (n - k) / (n - 1)) runs strictly from -1 to +1
    return [mid + half * cos(pi * (n - k) / (n - 1)) for k in 1:n]
end

"""
    chebyshev_barycentric_weights(x, nodes) -> Vector{Float64}

Compute the exact Lagrange interpolation weight vector `w` at query point `x`
for Chebyshev-Lobatto nodes `nodes` (in ascending order) so that
`p(x) = dot(w, f_vals)`.
"""
function chebyshev_barycentric_weights(x::Real, nodes::AbstractVector{Float64})::Vector{Float64}
    n = length(nodes)
    xf = Float64(x)
    w = zeros(Float64, n)

    @inbounds for j in 1:n
        if abs(xf - nodes[j]) <= 1e-14 * max(1.0, abs(nodes[j]))
            w[j] = 1.0
            return w
        end
    end

    denom = 0.0
    @inbounds for j in 1:n
        # Barycentric weight for Chebyshev-Lobatto nodes: (-1)^(j-1) * (0.5 at endpoints else 1.0)
        c_j = (j == 1 || j == n) ? 0.5 : 1.0
        sgn = isodd(j) ? 1.0 : -1.0
        term = (sgn * c_j) / (xf - nodes[j])
        w[j] = term
        denom += term
    end
    w ./= denom
    return w
end

"""
    chebyshev_diff_matrix(nodes) -> Matrix{Float64}

Compute the `n x n` Chebyshev-Lobatto spectral differentiation matrix `D`
such that `(D * f_vals)[i] ≈ f'(nodes[i])`.
"""
function chebyshev_diff_matrix(nodes::AbstractVector{Float64})::Matrix{Float64}
    n = length(nodes)
    @assert n >= 2 "Differentiation matrix requires n >= 2."
    c = [(j == 1 || j == n) ? 2.0 : 1.0 for j in 1:n]
    D = zeros(Float64, n, n)
    @inbounds for i in 1:n
        row_sum = 0.0
        for j in 1:n
            if i != j
                val = (c[i] / c[j]) * (isodd(i + j) ? -1.0 : 1.0) / (nodes[i] - nodes[j])
                D[i, j] = val
                row_sum += val
            end
        end
        D[i, i] = -row_sum
    end
    return D
end

"""
    chebyshev_deriv_eval_weights(x, nodes) -> Vector{Float64}

Compute weight vector `w_d` such that `dot(w_d, f_vals) = p'(x)` for the
Chebyshev-Lobatto interpolant `p` evaluated at `x`.
"""
function chebyshev_deriv_eval_weights(x::Real, nodes::AbstractVector{Float64})::Vector{Float64}
    w_eval = chebyshev_barycentric_weights(x, nodes)
    D = chebyshev_diff_matrix(nodes)
    return vec(w_eval' * D)
end

"""
    gauss_legendre(n, a, b) -> (nodes::Vector{Float64}, weights::Vector{Float64})

Compute `n`-point Gauss–Legendre quadrature nodes and weights on `[a, b]`
via the Golub–Welsch symmetric tridiagonal eigendecomposition.
"""
function gauss_legendre(n::Int, a::Real, b::Real)::QuadratureRule
    @assert n >= 1 "Quadrature order n must be >= 1."
    @assert b > a "Interval must satisfy b > a."
    af, bf = Float64(a), Float64(b)
    mid = 0.5 * (af + bf)
    half = 0.5 * (bf - af)
    if n == 1
        return QuadratureRule([mid], [2.0 * half], :gauss_legendre)
    end
    dv = zeros(Float64, n)
    ev = [k / sqrt(4.0 * k * k - 1.0) for k in 1:(n - 1)]
    eig = eigen(SymTridiagonal(dv, ev))
    nodes = mid .+ half .* Vector{Float64}(eig.values)
    weights = [2.0 * half * (eig.vectors[1, i]^2) for i in 1:n]
    return QuadratureRule(nodes, weights, :gauss_legendre)
end

"""
    gauss_legendre_normal(n; L=6.0, panels=2) -> (nodes::Vector{Float64}, weights::Vector{Float64})

Compute `n`-point Gaussian-weighted composite Gauss–Legendre probability
quadrature on `[-L, L]` for `Z ~ N(0, 1)`. With `panels = 2` (`[-L, 0]` and
`[0, L]`), nodes cluster quadratically near `z = 0`, dramatically reducing
discretization error on at-the-money option payoff kinks compared to standard
Gauss–Hermite quadrature.
"""
function gauss_legendre_normal(n::Int; L::Float64 = 6.0, panels::Int = 2)::QuadratureRule
    @assert n >= panels >= 1 "Require n >= panels >= 1."
    @assert L > 0.0 "Truncation radius L must be positive."
    edges = collect(range(-L, L; length = panels + 1))
    base_m = div(n, panels)
    rem_m = mod(n, panels)

    nodes = Float64[]
    weights = Float64[]
    sizehint!(nodes, n)
    sizehint!(weights, n)

    inv_sqrt2pi = 1.0 / sqrt(2.0 * pi)
    for p in 1:panels
        mp = base_m + (p <= rem_m ? 1 : 0)
        pn, pw = gauss_legendre(mp, edges[p], edges[p + 1])
        for i in 1:mp
            z = pn[i]
            push!(nodes, z)
            push!(weights, pw[i] * inv_sqrt2pi * exp(-0.5 * z * z))
        end
    end
    weights ./= sum(weights)
    return QuadratureRule(nodes, weights, :gauss_legendre_normal)
end

"""
    select_normal_quadrature(n_quad::Int, quad_rule::Symbol) -> QuadratureRule

Dispatch 1D standard-normal quadrature construction by rule symbol
(`:gauss_legendre_2panel` or `:gauss_hermite`).
"""
function select_normal_quadrature(n_quad::Int, quad_rule::Symbol)::QuadratureRule
    if quad_rule === :gauss_legendre_2panel
        return gauss_legendre_normal(n_quad; L = 6.0, panels = 2)
    elseif quad_rule === :gauss_hermite
        return gauss_hermite_prob(n_quad)
    else
        error("Unknown quad_rule: \$quad_rule (expected :gauss_legendre_2panel or :gauss_hermite)")
    end
end
