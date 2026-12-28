"""
Correlation graph topology analysis, Gaussian mutual information entanglement
metrics (adapted from Barcza et al. 2011, Eq. 9), Fiedler spectral ordering,
and balanced binary correlation tree construction for TTN solvers.
"""

"""
    gaussian_mutual_information(C) -> Matrix{Float64}

Compute pairwise Gaussian mutual information `I_{ij} = -0.5 * log(1 - C_{ij}^2)`
for `i != j` (zero on the diagonal). Measures statistical entanglement strength
between assets independent of sign.
"""
function gaussian_mutual_information(C::AbstractMatrix{<:Real})::Matrix{Float64}
    d = size(C, 1)
    @assert size(C, 2) == d "Correlation matrix must be square."
    I_mat = zeros(Float64, d, d)
    @inbounds for i in 1:d, j in (i + 1):d
        rho = clamp(abs(Float64(C[i, j])), 0.0, 1.0 - 1e-12)
        val = -0.5 * log(1.0 - rho * rho)
        I_mat[i, j] = val
        I_mat[j, i] = val
    end
    return I_mat
end

"""
    entanglement_distance(C, perm; weight=:mutual_info) -> Float64

Compute the weighted 1D chain entanglement distance (Barcza et al. 2011, Eq. 9):
`I_dist(perm) = sum_{a < b} W[perm[a], perm[b]] * (a - b)^2`.
Lower values indicate that strongly correlated assets are placed closer along
the 1D Tensor-Train chain.
"""
function entanglement_distance(
    C::AbstractMatrix{<:Real},
    perm::AbstractVector{Int};
    weight::Symbol = :mutual_info,
)::Float64
    d = size(C, 1)
    @assert length(perm) == d "Permutation length must match matrix dimension."
    W = _affinity_matrix(C; weight = weight)
    acc = 0.0
    @inbounds for a in 1:d, b in (a + 1):d
        dist2 = Float64((b - a)^2)
        acc += W[perm[a], perm[b]] * dist2
    end
    return acc
end

function _affinity_matrix(C::AbstractMatrix{<:Real}; weight::Symbol = :mutual_info)::Matrix{Float64}
    d = size(C, 1)
    if weight === :mutual_info
        return gaussian_mutual_information(C)
    elseif weight === :abs_corr
        W = abs.(Matrix{Float64}(C))
        W[diagind(W)] .= 0.0
        return W
    else
        error("Unknown affinity weight: $weight (expected :mutual_info or :abs_corr)")
    end
end

function _fiedler_vector(W::Matrix{Float64})::Vector{Float64}
    d = size(W, 1)
    if d <= 2
        return collect(1.0:Float64(d))
    end
    deg = vec(sum(W; dims = 2))
    if all(x -> x <= 1e-14, deg)
        return collect(1.0:Float64(d))
    end

    # Normalized symmetric graph Laplacian L_sym = I - D^{-1/2} W D^{-1/2}
    inv_sqrt_deg = [di > 1e-14 ? 1.0 / sqrt(di) : 0.0 for di in deg]
    L_sym = Matrix{Float64}(I, d, d)
    @inbounds for i in 1:d, j in 1:d
        if i != j
            L_sym[i, j] = -W[i, j] * inv_sqrt_deg[i] * inv_sqrt_deg[j]
        end
    end
    L_sym = 0.5 .* (L_sym .+ L_sym')

    eig = eigen(Symmetric(L_sym))
    # Index 2 corresponds to the Fiedler vector (smallest non-trivial eigenvalue)
    v = eig.vectors[:, 2] .* inv_sqrt_deg
    # Deterministic sign convention for reproducibility
    max_idx = argmax(abs.(v))
    if v[max_idx] < 0.0
        v .= -v
    end
    return v
end

"""
    fiedler_ordering(C; weight=:mutual_info) -> Vector{Int}

Return a permutation of `1:d` ordered by the Fiedler vector of the normalized
graph Laplacian built from `C`. Ties are broken deterministically by index.
"""
function fiedler_ordering(C::AbstractMatrix{<:Real}; weight::Symbol = :mutual_info)::Vector{Int}
    d = size(C, 1)
    if d <= 2
        return collect(1:d)
    end
    W = _affinity_matrix(C; weight = weight)
    v = _fiedler_vector(W)
    return sortperm(collect(1:d); by = i -> (round(v[i]; digits = 12), i))
end

"""
    BinaryTreeNode

Node in a balanced binary dimension tree over `1:d` used by Tree Tensor Network
(Hierarchical Tucker) solvers.
"""
struct BinaryTreeNode
    id::Int
    leaves::Vector{Int}
    left::Union{Nothing, BinaryTreeNode}
    right::Union{Nothing, BinaryTreeNode}
end

is_leaf(node::BinaryTreeNode)::Bool = node.left === nothing && node.right === nothing

"""
    build_correlation_tree(C; weight=:mutual_info, strategy=:spectral) -> BinaryTreeNode

Construct a balanced binary dimension tree over `1:d` (requires `d` to be a
power of 2). Under `strategy = :spectral`, each internal node recursively splits
its subset along the local Fiedler vector of the induced affinity subgraph so
strongly correlated sectors stay grouped inside sibling subtrees.
"""
function build_correlation_tree(
    C::AbstractMatrix{<:Real};
    weight::Symbol = :mutual_info,
    strategy::Symbol = :spectral,
)::BinaryTreeNode
    d = size(C, 1)
    @assert d >= 2 && (d & (d - 1)) == 0 "Tree dimension d must be a power of 2 >= 2."
    W = _affinity_matrix(C; weight = weight)
    next_id = Ref(0)

    function _build(subset::Vector{Int})::BinaryTreeNode
        if length(subset) == 1
            next_id[] += 1
            return BinaryTreeNode(next_id[], copy(subset), nothing, nothing)
        end
        ordered = if strategy === :spectral && length(subset) > 2
            W_sub = W[subset, subset]
            v = _fiedler_vector(W_sub)
            p = sortperm(collect(1:length(subset)); by = i -> (round(v[i]; digits = 12), subset[i]))
            subset[p]
        elseif strategy === :natural || length(subset) == 2
            copy(subset)
        else
            error("Unknown tree strategy: $strategy (expected :spectral or :natural)")
        end
        mid = div(length(ordered), 2)
        left_child = _build(ordered[1:mid])
        right_child = _build(ordered[(mid + 1):end])
        next_id[] += 1
        return BinaryTreeNode(next_id[], vcat(left_child.leaves, right_child.leaves), left_child, right_child)
    end

    return _build(collect(1:d))
end
