"""
Balanced Binary Tree Tensor Network (Hierarchical Tucker / TTN) representation,
iterative interpolatory TTN-Cross black-box approximation over correlation
dendrograms, and L2(N)-weighted quadrature pricing for TensorFinBench.jl.
"""

"""
    TreeTensorNetwork

Interpolatory Hierarchical Tucker / Binary Tree Tensor Network over a balanced
binary dimension tree `root::BinaryTreeNode`.
- Leaf node `id` (single physical mode `i`): `leaf_frames[id]` of size `(n_i, r_id)`.
- Internal non-root node `id`: `transfers[id]` of size `(r_left, r_right, r_id)`.
- Root node: `root_mat` of size `(r_left, r_right)`.
"""
struct TreeTensorNetwork
    root::BinaryTreeNode
    d::Int
    mode_sizes::Vector{Int}
    leaf_frames::Dict{Int, Matrix{Float64}}
    transfers::Dict{Int, Array{Float64, 3}}
    root_mat::Matrix{Float64}
end

Base.ndims(ttn::TreeTensorNetwork) = ttn.d

function ttn_ranks(ttn::TreeTensorNetwork)::Vector{Int}
    ranks = Int[]
    function _visit(node::BinaryTreeNode)
        if node.id == ttn.root.id
            _visit(node.left::BinaryTreeNode)
            _visit(node.right::BinaryTreeNode)
        elseif is_leaf(node)
            push!(ranks, size(ttn.leaf_frames[node.id], 2))
        else
            _visit(node.left::BinaryTreeNode)
            _visit(node.right::BinaryTreeNode)
            push!(ranks, size(ttn.transfers[node.id], 3))
        end
    end
    _visit(ttn.root)
    return ranks
end

ttn_max_rank(ttn::TreeTensorNetwork)::Int = maximum(ttn_ranks(ttn))

function ttn_params(ttn::TreeTensorNetwork)::Int
    total = length(ttn.root_mat)
    for M in values(ttn.leaf_frames)
        total += length(M)
    end
    for B in values(ttn.transfers)
        total += length(B)
    end
    return total
end

function _contract_internal(B::Array{Float64, 3}, v1::Vector{Float64}, v2::Vector{Float64})::Vector{Float64}
    r1, r2, rt = size(B)
    out = zeros(Float64, rt)
    @inbounds for c in 1:rt
        acc = 0.0
        for b in 1:r2
            v2b = v2[b]
            inner = 0.0
            for a in 1:r1
                inner += B[a, b, c] * v1[a]
            end
            acc += inner * v2b
        end
        out[c] = acc
    end
    return out
end

"""
    ttn_eval(ttn, idx) -> Float64

Evaluate `TreeTensorNetwork` entry at grid index vector `idx` via bottom-up
tree contraction in `O(d r^3)` operations.
"""
function ttn_eval(ttn::TreeTensorNetwork, idx::AbstractVector{Int})::Float64
    @assert length(idx) == ttn.d "Index length must match TTN dimension."
    function _rec(node::BinaryTreeNode)::Vector{Float64}
        if is_leaf(node)
            mode = node.leaves[1]
            return Vector{Float64}(@view ttn.leaf_frames[node.id][idx[mode], :])
        end
        v1 = _rec(node.left::BinaryTreeNode)
        v2 = _rec(node.right::BinaryTreeNode)
        return _contract_internal(ttn.transfers[node.id], v1, v2)
    end
    vL = _rec(ttn.root.left::BinaryTreeNode)
    vR = _rec(ttn.root.right::BinaryTreeNode)
    return dot(vL, ttn.root_mat * vR)
end

"""
    ttn_contract(ttn, vecs) -> Float64

Exact rank-1 multidimensional contraction of `ttn` against 1D vectors `vecs`
via bottom-up tree contraction in `O(d n r + d r^3)` operations.
"""
function ttn_contract(ttn::TreeTensorNetwork, vecs::AbstractVector{<:AbstractVector{Float64}})::Float64
    @assert length(vecs) == ttn.d "Must provide one contraction vector per mode."
    function _rec(node::BinaryTreeNode)::Vector{Float64}
        if is_leaf(node)
            mode = node.leaves[1]
            return ttn.leaf_frames[node.id]' * vecs[mode]
        end
        v1 = _rec(node.left::BinaryTreeNode)
        v2 = _rec(node.right::BinaryTreeNode)
        return _contract_internal(ttn.transfers[node.id], v1, v2)
    end
    vL = _rec(ttn.root.left::BinaryTreeNode)
    vR = _rec(ttn.root.right::BinaryTreeNode)
    return dot(vL, ttn.root_mat * vR)
end

"""
    TTNCrossResult

Container for hierarchical Tree Tensor Network Cross construction and telemetry.
"""
struct TTNCrossResult
    ttn::TreeTensorNetwork
    ranks::Vector{Int}
    max_rank::Int
    n_evals::Int
    n_sweeps::Int
    rel_change::Float64
    wall_time_sec::Float64
    n_params::Int
end

function _safe_interpolatory_svd(M::Matrix{Float64}, local_tol::Float64, max_rank::Int)
    m_rows, m_cols = size(M)
    F = svd(M)
    if isempty(F.S) || F.S[1] <= 1e-15
        return (factor = zeros(Float64, m_rows, 1), piv = [1], rank = 1)
    end
    delta = local_tol * norm(F.S)
    r = _truncated_svd_rank(F.S, delta, min(max_rank, m_rows, m_cols))
    Ur = F.U[:, 1:r]
    piv = maxvol(Ur)
    factor = Matrix((Ur[piv, :]' \ Ur')')
    return (factor = factor, piv = piv, rank = r)
end

@inline function _draw_mode_index(m::Int, mode_sizes::Vector{Int}, mode_cdfs::Union{Nothing, Vector{Vector{Float64}}}, rng::AbstractRNG)::Int
    if mode_cdfs === nothing
        return rand(rng, 1:mode_sizes[m])
    end
    cdf = mode_cdfs[m]
    return min(searchsortedfirst(cdf, rand(rng)), length(cdf))
end

function _sample_exterior_tuples(
    ext_modes::Vector{Int},
    mode_sizes::Vector{Int},
    mode_cdfs::Union{Nothing, Vector{Vector{Float64}}},
    count::Int,
    rng::AbstractRNG,
    existing::Set{Vector{Int}},
)::Vector{Vector{Int}}
    out = Vector{Vector{Int}}()
    k_ext = length(ext_modes)
    k_ext == 0 && return out

    attempts = 0
    max_attempts = max(60, 15 * count)
    while length(out) < count && attempts < max_attempts
        attempts += 1
        tup = Vector{Int}(undef, k_ext)
        @inbounds for j in 1:k_ext
            tup[j] = _draw_mode_index(ext_modes[j], mode_sizes, mode_cdfs, rng)
        end
        if !(tup in existing)
            push!(existing, tup)
            push!(out, tup)
        end
    end
    return out
end

"""
    ttn_cross(f, mode_sizes, root; tol=1e-4, max_rank=24, init_rank=8, enrich_rank=8,
              max_sweeps=6, seed=20261228, mode_probs=nothing) -> TTNCrossResult

Iterative hierarchical cross approximation over binary dimension tree `root`.
Alternates bottom-up nested `maxvol` + SVD construction with top-down exterior
pivot extraction and measure-weighted rank-growth enrichment.
"""
function ttn_cross(
    f,
    mode_sizes::Vector{Int},
    root::BinaryTreeNode;
    tol::Float64 = 1e-4,
    max_rank::Int = 24,
    init_rank::Int = 8,
    enrich_rank::Int = 8,
    max_sweeps::Int = 6,
    seed::Int = 20261228,
    mode_probs::Union{Nothing, Vector{Vector{Float64}}} = nothing,
)::TTNCrossResult
    t0 = time_ns()
    d = length(mode_sizes)
    @assert d >= 2 && (d & (d - 1)) == 0 "ttn_cross requires d to be a power of 2 >= 2."
    @assert sort(root.leaves) == collect(1:d) "Tree leaves must form a permutation of 1:d."

    mode_cdfs = if mode_probs === nothing
        nothing
    else
        @assert length(mode_probs) == d "mode_probs length must match dimension d."
        cdfs = Vector{Vector{Float64}}(undef, d)
        for m in 1:d
            w = Float64.(mode_probs[m])
            s = sum(w)
            @assert length(w) == mode_sizes[m] && s > 0.0 "Invalid mode_probs at mode $m."
            c = cumsum(w ./ s)
            c[end] = 1.0
            cdfs[m] = c
        end
        cdfs
    end

    rng = MersenneTwister(seed)
    eval_count = Ref(0)
    idx_buf = Vector{Int}(undef, d)

    J_modes = Dict{Int, Vector{Int}}()
    J_node = Dict{Int, Vector{Vector{Int}}}()
    I_node = Dict{Int, Vector{Vector{Int}}}()
    M_cache = Dict{Int, Matrix{Float64}}()
    n_nonroot = Ref(0)

    function _init_exterior(node::BinaryTreeNode, ext_modes::Vector{Int})
        J_modes[node.id] = ext_modes
        if node.id != root.id
            n_nonroot[] += 1
            seen = Set{Vector{Int}}()
            n_init = min(max_rank + enrich_rank, max(init_rank + enrich_rank, 8))
            J_node[node.id] = _sample_exterior_tuples(ext_modes, mode_sizes, mode_cdfs, n_init, rng, seen)
            if isempty(J_node[node.id])
                J_node[node.id] = [[cld(mode_sizes[m], 2) for m in ext_modes]]
            end
        else
            J_node[node.id] = [Int[]]
        end
        if !is_leaf(node)
            L = node.left::BinaryTreeNode
            R = node.right::BinaryTreeNode
            _init_exterior(L, vcat(R.leaves, ext_modes))
            _init_exterior(R, vcat(L.leaves, ext_modes))
        end
    end
    _init_exterior(root, Int[])

    local_tol = tol / sqrt(Float64(max(1, n_nonroot[])))

    n_probes = 64
    probes = [[_draw_mode_index(m, mode_sizes, mode_cdfs, rng) for m in 1:d] for _ in 1:n_probes]
    prev_probe_vals = zeros(Float64, n_probes)

    leaf_frames = Dict{Int, Matrix{Float64}}()
    transfers = Dict{Int, Array{Float64, 3}}()
    root_mat = zeros(Float64, 1, 1)

    curr_ttn = nothing
    rel_change = Inf
    sweeps_done = 0

    for sweep in 1:max_sweeps
        sweeps_done = sweep

        function _bottom_up(node::BinaryTreeNode)
            if is_leaf(node)
                mode = node.leaves[1]
                nk = mode_sizes[mode]
                ext_modes = J_modes[node.id]
                J_ext = J_node[node.id]
                s_ext = length(J_ext)

                M = Matrix{Float64}(undef, nk, s_ext)
                @inbounds for j in 1:s_ext
                    ext = J_ext[j]
                    for m in eachindex(ext_modes)
                        idx_buf[ext_modes[m]] = ext[m]
                    end
                    for i in 1:nk
                        idx_buf[mode] = i
                        M[i, j] = Float64(f(idx_buf))
                    end
                end
                eval_count[] += length(M)

                res = _safe_interpolatory_svd(M, local_tol, min(max_rank, nk))
                leaf_frames[node.id] = res.factor
                I_node[node.id] = [[p] for p in res.piv]
                return nothing
            end

            L = node.left::BinaryTreeNode
            R = node.right::BinaryTreeNode
            _bottom_up(L)
            _bottom_up(R)

            IL = I_node[L.id]
            IR = I_node[R.id]
            rL = length(IL)
            rR = length(IR)

            if node.id == root.id
                Broot = Matrix{Float64}(undef, rL, rR)
                @inbounds for b in 1:rR
                    ir = IR[b]
                    for m in eachindex(R.leaves)
                        idx_buf[R.leaves[m]] = ir[m]
                    end
                    for a in 1:rL
                        il = IL[a]
                        for m in eachindex(L.leaves)
                            idx_buf[L.leaves[m]] = il[m]
                        end
                        Broot[a, b] = Float64(f(idx_buf))
                    end
                end
                eval_count[] += length(Broot)
                root_mat = Broot
                return nothing
            end

            ext_modes = J_modes[node.id]
            J_ext = J_node[node.id]
            s_ext = length(J_ext)

            M = Matrix{Float64}(undef, rL * rR, s_ext)
            @inbounds for j in 1:s_ext
                ext = J_ext[j]
                for m in eachindex(ext_modes)
                    idx_buf[ext_modes[m]] = ext[m]
                end
                for b in 1:rR
                    ir = IR[b]
                    for m in eachindex(R.leaves)
                        idx_buf[R.leaves[m]] = ir[m]
                    end
                    row_base = (b - 1) * rL
                    for a in 1:rL
                        il = IL[a]
                        for m in eachindex(L.leaves)
                            idx_buf[L.leaves[m]] = il[m]
                        end
                        M[row_base + a, j] = Float64(f(idx_buf))
                    end
                end
            end
            eval_count[] += length(M)
            M_cache[node.id] = M

            res = _safe_interpolatory_svd(M, local_tol, max_rank)
            transfers[node.id] = reshape(res.factor, rL, rR, res.rank)

            new_I = Vector{Vector{Int}}(undef, res.rank)
            @inbounds for c in 1:res.rank
                row = res.piv[c]
                a = mod1(row, rL)
                b = div(row - 1, rL) + 1
                new_I[c] = vcat(IL[a], IR[b])
            end
            I_node[node.id] = new_I
            return nothing
        end

        _bottom_up(root)
        curr_ttn = TreeTensorNetwork(root, d, copy(mode_sizes), deepcopy(leaf_frames), deepcopy(transfers), copy(root_mat))

        probe_vals = [ttn_eval(curr_ttn, p) for p in probes]
        if sweep > 1
            denom = max(norm(probe_vals), 1e-15)
            rel_change = norm(probe_vals .- prev_probe_vals) / denom
            if rel_change <= tol
                break
            end
        end
        prev_probe_vals = probe_vals

        if sweep < max_sweeps
            J_prev = Dict(k => copy(v) for (k, v) in J_node)
            function _top_down(node::BinaryTreeNode)
                is_leaf(node) && return nothing
                L = node.left::BinaryTreeNode
                R = node.right::BinaryTreeNode
                IL = I_node[L.id]
                IR = I_node[R.id]
                rL = length(IL)
                rR = length(IR)

                if node.id == root.id
                    seenL = Set{Vector{Int}}()
                    new_JL = Vector{Vector{Int}}()
                    for tup in IR
                        if !(tup in seenL)
                            push!(seenL, tup); push!(new_JL, tup)
                        end
                    end
                    append!(new_JL, _sample_exterior_tuples(J_modes[L.id], mode_sizes, mode_cdfs, enrich_rank, rng, seenL))
                    J_node[L.id] = new_JL

                    seenR = Set{Vector{Int}}()
                    new_JR = Vector{Vector{Int}}()
                    for tup in IL
                        if !(tup in seenR)
                            push!(seenR, tup); push!(new_JR, tup)
                        end
                    end
                    append!(new_JR, _sample_exterior_tuples(J_modes[R.id], mode_sizes, mode_cdfs, enrich_rank, rng, seenR))
                    J_node[R.id] = new_JR
                else
                    M = M_cache[node.id]
                    J_ext = J_prev[node.id]
                    s_ext = length(J_ext)

                    W_L = reshape(M, rL, rR * s_ext)
                    FL = svd(W_L)
                    seenL = Set{Vector{Int}}()
                    new_JL = Vector{Vector{Int}}()
                    if !isempty(FL.S) && FL.S[1] > 1e-15
                        r_eff = _truncated_svd_rank(FL.S, local_tol * norm(FL.S), min(max_rank, size(W_L, 1), size(W_L, 2)))
                        pivL = maxvol(Matrix(FL.V[:, 1:r_eff]))
                        for idx_col in pivL
                            b = mod1(idx_col, rR)
                            j = div(idx_col - 1, rR) + 1
                            tup = vcat(IR[b], J_ext[j])
                            if !(tup in seenL)
                                push!(seenL, tup); push!(new_JL, tup)
                            end
                        end
                    end
                    append!(new_JL, _sample_exterior_tuples(J_modes[L.id], mode_sizes, mode_cdfs, enrich_rank, rng, seenL))
                    if !isempty(new_JL)
                        J_node[L.id] = new_JL
                    end

                    M3 = reshape(M, rL, rR, s_ext)
                    W_R = reshape(permutedims(M3, (2, 1, 3)), rR, rL * s_ext)
                    FR = svd(W_R)
                    seenR = Set{Vector{Int}}()
                    new_JR = Vector{Vector{Int}}()
                    if !isempty(FR.S) && FR.S[1] > 1e-15
                        r_eff = _truncated_svd_rank(FR.S, local_tol * norm(FR.S), min(max_rank, size(W_R, 1), size(W_R, 2)))
                        pivR = maxvol(Matrix(FR.V[:, 1:r_eff]))
                        for idx_col in pivR
                            a = mod1(idx_col, rL)
                            j = div(idx_col - 1, rL) + 1
                            tup = vcat(IL[a], J_ext[j])
                            if !(tup in seenR)
                                push!(seenR, tup); push!(new_JR, tup)
                            end
                        end
                    end
                    append!(new_JR, _sample_exterior_tuples(J_modes[R.id], mode_sizes, mode_cdfs, enrich_rank, rng, seenR))
                    if !isempty(new_JR)
                        J_node[R.id] = new_JR
                    end
                end

                _top_down(L)
                _top_down(R)
                return nothing
            end
            _top_down(root)
        end
    end

    final_ttn = curr_ttn::TreeTensorNetwork
    elapsed = (time_ns() - t0) * 1e-9

    return TTNCrossResult(
        final_ttn,
        ttn_ranks(final_ttn),
        ttn_max_rank(final_ttn),
        eval_count[],
        sweeps_done,
        rel_change,
        elapsed,
        ttn_params(final_ttn),
    )
end

"""
    TTNPricingResult

Pricing output and structural telemetry from L2(N)-weighted TTN-Cross quadrature.
"""
struct TTNPricingResult
    price::Float64
    coord_mode::Symbol
    tree_strategy::Symbol
    leaf_order::Vector{Int}
    ranks::Vector{Int}
    max_rank::Int
    n_params::Int
    n_evals::Int
    n_sweeps::Int
    build_time_sec::Float64
    contract_time_sec::Float64
    total_time_sec::Float64
end

"""
    price_ttn_quadrature(m, p; n_quad=20, quad_rule=:gauss_legendre_2panel,
                         coord_mode=:sym_sqrt, tree_strategy=:spectral,
                         tol=1e-3, max_rank=24, init_rank=10, enrich_rank=10,
                         max_sweeps=6, seed=20261228) -> TTNPricingResult

Price a multi-asset derivative via L2(N)-weighted Hierarchical Tree Tensor
Network Cross on a correlation dendrogram (`d` must be a power of 2).
Exterior enrichment fibers are drawn from the exact 1D Gaussian quadrature
probability distribution so sampling concentrates on active L2(N) mass.
"""
function _ttn_coordinate_matrix(m::MarketModel, tree::BinaryTreeNode, coord_mode::Symbol)::Matrix{Float64}
    d = ndims(m)
    if coord_mode === :sym_sqrt
        eig = eigen(Symmetric(m.corr))
        return eig.vectors * Diagonal(sqrt.(max.(eig.values, 0.0))) * eig.vectors'
    elseif coord_mode === :pca
        return m.pca_A
    elseif coord_mode === :cholesky
        perm = tree.leaves
        C_p = scramble_matrix(m.corr, perm)
        L_p = Matrix(cholesky(Symmetric(C_p)).L)
        A_mat = Matrix{Float64}(undef, d, d)
        @inbounds for a in 1:d
            A_mat[perm[a], :] .= @view L_p[a, :]
        end
        A_reindexed = Matrix{Float64}(undef, d, d)
        @inbounds for a in 1:d
            A_reindexed[:, perm[a]] .= @view A_mat[:, a]
        end
        return A_reindexed
    else
        error("Unknown coord_mode: $coord_mode (expected :sym_sqrt, :pca, or :cholesky)")
    end
end

function price_ttn_quadrature(
    m::MarketModel,
    p::AbstractPayoff;
    n_quad::Int = 20,
    quad_rule::Symbol = :gauss_legendre_2panel,
    coord_mode::Symbol = :sym_sqrt,
    tree_strategy::Symbol = :spectral,
    tol::Float64 = 1e-3,
    max_rank::Int = 24,
    init_rank::Int = 10,
    enrich_rank::Int = 10,
    max_sweeps::Int = 6,
    seed::Int = 20261228,
)::TTNPricingResult
    t_total = time_ns()
    d = ndims(m)
    @assert d >= 2 && (d & (d - 1)) == 0 "price_ttn_quadrature requires d to be a power of 2 >= 2."
    disc = exp(-m.r * m.T)

    qrule = select_normal_quadrature(n_quad, quad_rule)
    nodes, weights = qrule.nodes, qrule.weights

    tree = if coord_mode === :pca
        build_correlation_tree(Matrix{Float64}(I, d, d); strategy = :natural)
    else
        build_correlation_tree(m.corr; weight = :mutual_info, strategy = tree_strategy)
    end

    A = _ttn_coordinate_matrix(m, tree, coord_mode)

    sqrt_w = sqrt.(weights)
    w_scale = maximum(sqrt_w)
    alpha_w = sqrt_w ./ w_scale
    contract_w = sqrt_w .* w_scale

    z_buf = Vector{Float64}(undef, d)
    y_buf = Vector{Float64}(undef, d)
    S_buf = Vector{Float64}(undef, d)

    function f_payoff_weighted(idx::Vector{Int})::Float64
        w_prod = 1.0
        @inbounds for j in 1:d
            ij = idx[j]
            z_buf[j] = nodes[ij]
            w_prod *= alpha_w[ij]
        end
        if w_prod <= 1e-18
            return 0.0
        end
        _apply_factor_and_spots!(S_buf, y_buf, A, z_buf, m)
        return disc * payoff(p, S_buf) * w_prod
    end

    res = ttn_cross(
        f_payoff_weighted,
        fill(n_quad, d),
        tree;
        tol = tol,
        max_rank = max_rank,
        init_rank = init_rank,
        enrich_rank = enrich_rank,
        max_sweeps = max_sweeps,
        seed = seed,
        mode_probs = fill(weights, d),
    )

    t_con = time_ns()
    price = ttn_contract(res.ttn, fill(contract_w, d))
    contract_time = (time_ns() - t_con) * 1e-9
    total_time = (time_ns() - t_total) * 1e-9

    return TTNPricingResult(
        price,
        coord_mode,
        tree_strategy,
        copy(tree.leaves),
        res.ranks,
        res.max_rank,
        res.n_params,
        res.n_evals,
        res.n_sweeps,
        res.wall_time_sec,
        contract_time,
        total_time,
    )
end
