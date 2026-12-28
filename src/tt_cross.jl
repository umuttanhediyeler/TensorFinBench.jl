"""
Tensor-Train (TT) algebra (Oseledets 2011), maxvol pivot selection, and
rank-adaptive two-site DMRG TT-Cross black-box approximation (Oseledets &
Tyrtyshnikov 2010; Savostyanov & Oseledets 2011) for TensorFinBench.jl.
"""

"""
    TensorTrain

Tensor-Train representation with `d` 3-way cores `G_k` of size `(r_{k-1}, n_k, r_k)`,
with boundary ranks `r_0 = r_d = 1`.
"""
struct TensorTrain
    cores::Vector{Array{Float64, 3}}
    function TensorTrain(cores::Vector{Array{Float64, 3}})
        d = length(cores)
        @assert d >= 1 "TensorTrain must have at least one core."
        @assert size(cores[1], 1) == 1 "First core must have left rank 1."
        @assert size(cores[d], 3) == 1 "Last core must have right rank 1."
        for k in 1:(d - 1)
            @assert size(cores[k], 3) == size(cores[k + 1], 1) "Bond rank mismatch at bond $k."
        end
        return new(cores)
    end
end

Base.ndims(tt::TensorTrain) = length(tt.cores)
tt_mode_sizes(tt::TensorTrain)::Vector{Int} = [size(G, 2) for G in tt.cores]
tt_ranks(tt::TensorTrain)::Vector{Int} = [size(tt.cores[k], 3) for k in 1:(ndims(tt) - 1)]
tt_max_rank(tt::TensorTrain)::Int = ndims(tt) == 1 ? 1 : maximum(tt_ranks(tt))
tt_params(tt::TensorTrain)::Int = sum(length, tt.cores)

"""
    tt_eval(tt, idx) -> Float64

Evaluate `TensorTrain` entry `tt[idx[1], ..., idx[d]]` via sequential
vector-matrix products in `O(d r^2)` operations.
"""
function tt_eval(tt::TensorTrain, idx::AbstractVector{Int})::Float64
    d = ndims(tt)
    @assert length(idx) == d "Index length must match TensorTrain dimension."
    v = vec(@view tt.cores[1][1, idx[1], :])
    @inbounds for k in 2:d
        Gk = tt.cores[k]
        r_prev = size(Gk, 1)
        r_next = size(Gk, 3)
        ik = idx[k]
        v_next = zeros(Float64, r_next)
        for c in 1:r_next
            acc = 0.0
            for a in 1:r_prev
                acc += v[a] * Gk[a, ik, c]
            end
            v_next[c] = acc
        end
        v = v_next
    end
    return v[1]
end

"""
    tt_contract(tt, vecs) -> Float64

Multidimensional rank-1 contraction `sum_{i_1..i_d} tt[i_1..i_d] prod_k vecs[k][i_k]`
in `O(d n r^2)` operations (Oseledets 2011, Algorithm 3).
"""
function tt_contract(tt::TensorTrain, vecs::AbstractVector{<:AbstractVector{Float64}})::Float64
    d = ndims(tt)
    @assert length(vecs) == d "Must provide one contraction vector per mode."
    G1 = tt.cores[1]
    n1, r1 = size(G1, 2), size(G1, 3)
    w1 = vecs[1]
    v = zeros(Float64, r1)
    @inbounds for c in 1:r1
        acc = 0.0
        for i in 1:n1
            acc += G1[1, i, c] * w1[i]
        end
        v[c] = acc
    end

    @inbounds for k in 2:d
        Gk = tt.cores[k]
        r_prev, nk, r_next = size(Gk)
        wk = vecs[k]
        v_next = zeros(Float64, r_next)
        for c in 1:r_next
            acc = 0.0
            for i in 1:nk
                wi = wk[i]
                inner = 0.0
                for a in 1:r_prev
                    inner += v[a] * Gk[a, i, c]
                end
                acc += inner * wi
            end
            v_next[c] = acc
        end
        v = v_next
    end
    return v[1]
end

"""
    tt_dot(A, B) -> Float64

Exact inner product `<A, B>` in `O(d n r^3)` operations (Oseledets 2011, Alg. 4).
"""
function tt_dot(A::TensorTrain, B::TensorTrain)::Float64
    d = ndims(A)
    @assert ndims(B) == d "Dimension mismatch in tt_dot."
    V = ones(Float64, 1, 1)
    for k in 1:d
        Ga = A.cores[k]
        Gb = B.cores[k]
        ra1, nk, ra2 = size(Ga)
        rb1, nbk, rb2 = size(Gb)
        @assert nk == nbk "Mode size mismatch at mode $k."
        V_next = zeros(Float64, ra2, rb2)
        for i in 1:nk
            # V_next += Ga[:, i, :]' * V * Gb[:, i, :]
            Ma = @view Ga[:, i, :]
            Mb = @view Gb[:, i, :]
            V_next .+= Ma' * (V * Mb)
        end
        V = V_next
    end
    return V[1, 1]
end

"""
    tt_norm(A) -> Float64

Exact Frobenius norm `||A||_F` computed stably via right-to-left QR
orthogonalization (avoids catastrophic cancellation in `sqrt(tt_dot(A, A))`).
"""
function tt_norm(A::TensorTrain)::Float64
    d = ndims(A)
    cores = [copy(G) for G in A.cores]
    for k in d:-1:2
        r_prev, nk, r_next = size(cores[k])
        M = reshape(cores[k], r_prev, nk * r_next)
        F = qr(Matrix(M'))
        R = Matrix(F.R)'  # r_prev x r_new
        Gk_prev = reshape(cores[k - 1], :, r_prev) * R
        cores[k - 1] = reshape(Gk_prev, size(cores[k - 1], 1), size(cores[k - 1], 2), size(R, 2))
    end
    return norm(cores[1])
end

"""
    tt_add(A, B; alpha=1.0, beta=1.0) -> TensorTrain

Exact TT linear combination `alpha * A + beta * B` (ranks sum at internal bonds).
"""
function tt_add(A::TensorTrain, B::TensorTrain; alpha::Float64 = 1.0, beta::Float64 = 1.0)::TensorTrain
    d = ndims(A)
    @assert ndims(B) == d "Dimension mismatch in tt_add."
    if d == 1
        return TensorTrain([alpha .* A.cores[1] .+ beta .* B.cores[1]])
    end
    cores = Vector{Array{Float64, 3}}(undef, d)
    for k in 1:d
        Ga = A.cores[k]
        Gb = B.cores[k]
        ra1, nk, ra2 = size(Ga)
        rb1, nbk, rb2 = size(Gb)
        @assert nk == nbk "Mode size mismatch at mode $k."
        if k == 1
            C = zeros(Float64, 1, nk, ra2 + rb2)
            C[1, :, 1:ra2] .= alpha .* Ga[1, :, :]
            C[1, :, (ra2 + 1):(ra2 + rb2)] .= beta .* Gb[1, :, :]
            cores[k] = C
        elseif k == d
            C = zeros(Float64, ra1 + rb1, nk, 1)
            C[1:ra1, :, 1] .= Ga[:, :, 1]
            C[(ra1 + 1):(ra1 + rb1), :, 1] .= Gb[:, :, 1]
            cores[k] = C
        else
            C = zeros(Float64, ra1 + rb1, nk, ra2 + rb2)
            C[1:ra1, :, 1:ra2] .= Ga
            C[(ra1 + 1):(ra1 + rb1), :, (ra2 + 1):(ra2 + rb2)] .= Gb
            cores[k] = C
        end
    end
    return TensorTrain(cores)
end

"""
    tt_rel_diff(A, B) -> Float64

Exact relative Frobenius distance `||A - B||_F / max(||A||_F, 1e-15)`.
"""
function tt_rel_diff(A::TensorTrain, B::TensorTrain)::Float64
    denom = tt_norm(A)
    diff_tt = tt_add(A, B; alpha = 1.0, beta = -1.0)
    return tt_norm(diff_tt) / max(denom, 1e-15)
end

function _truncated_svd_rank(s::Vector{Float64}, delta::Float64, max_rank::Int)::Int
    m = length(s)
    if m == 0 || s[1] <= 1e-15
        return 1
    end
    # Tail energy truncation: find smallest r such that sqrt(sum_{j>r} s_j^2) <= delta
    tail_sq = 0.0
    r = m
    delta_sq = delta * delta
    @inbounds for j in m:-1:2
        tail_sq += s[j] * s[j]
        if tail_sq <= delta_sq
            r = j - 1
        else
            break
        end
    end
    # Guard against numerically zero singular values (for maxvol stability)
    while r > 1 && s[r] <= 1e-14 * s[1]
        r -= 1
    end
    return clamp(r, 1, min(max_rank, m))
end

"""
    tt_svd(A::Array{Float64}; rel_tol=1e-12, max_rank=typemax(Int)) -> TensorTrain

Exact / truncated TT-SVD algorithm (Oseledets 2011, Algorithm 1) with
quasi-optimal Frobenius guarantee `||A - B||_F <= rel_tol * ||A||_F`.
Intended for low-dimensional exact verification (`d <= 4`).
"""
function tt_svd(A::Array{Float64}; rel_tol::Float64 = 1e-12, max_rank::Int = typemax(Int))::TensorTrain
    dims = size(A)
    d = length(dims)
    @assert d >= 1 "Input array must have at least 1 dimension."
    if d == 1
        return TensorTrain([reshape(copy(A), 1, dims[1], 1)])
    end

    nrm = norm(A)
    delta = (rel_tol / sqrt(Float64(d - 1))) * nrm
    cores = Vector{Array{Float64, 3}}(undef, d)
    C = copy(A)
    r_prev = 1

    for k in 1:(d - 1)
        nk = dims[k]
        M = reshape(C, r_prev * nk, div(length(C), r_prev * nk))
        F = svd(M)
        r_k = _truncated_svd_rank(F.S, delta, max_rank)
        cores[k] = reshape(F.U[:, 1:r_k], r_prev, nk, r_k)
        C = Diagonal(F.S[1:r_k]) * F.Vt[1:r_k, :]
        r_prev = r_k
    end
    cores[d] = reshape(C, r_prev, dims[d], 1)
    return TensorTrain(cores)
end

"""
    tt_round(A::TensorTrain; rel_tol=1e-12, max_rank=typemax(Int)) -> TensorTrain

Fast TT-rounding algorithm (Oseledets 2011, Algorithm 2) in `O(d n r^3)` operations.
"""
function tt_round(A::TensorTrain; rel_tol::Float64 = 1e-12, max_rank::Int = typemax(Int))::TensorTrain
    d = ndims(A)
    cores = [copy(G) for G in A.cores]
    if d == 1
        return TensorTrain(cores)
    end

    # Right-to-left QR orthogonalization
    for k in d:-1:2
        r_prev, nk, r_next = size(cores[k])
        M = reshape(cores[k], r_prev, nk * r_next)
        F = qr(Matrix(M'))
        Q_t = Matrix(F.Q)'  # r_new x (nk * r_next)
        R_t = Matrix(F.R)'  # r_prev x r_new
        r_new = size(Q_t, 1)
        cores[k] = reshape(Q_t, r_new, nk, r_next)
        Gk_prev = reshape(cores[k - 1], :, r_prev) * R_t
        cores[k - 1] = reshape(Gk_prev, size(cores[k - 1], 1), size(cores[k - 1], 2), r_new)
    end

    nrm = norm(cores[1])
    delta = (rel_tol / sqrt(Float64(d - 1))) * nrm

    # Left-to-right delta-truncated SVD sweep
    for k in 1:(d - 1)
        r_prev, nk, r_next = size(cores[k])
        M = reshape(cores[k], r_prev * nk, r_next)
        F = svd(M)
        r_k = _truncated_svd_rank(F.S, delta, max_rank)
        cores[k] = reshape(F.U[:, 1:r_k], r_prev, nk, r_k)
        SVt = Diagonal(F.S[1:r_k]) * F.Vt[1:r_k, :]
        Gk_next = SVt * reshape(cores[k + 1], r_next, :)
        cores[k + 1] = reshape(Gk_next, r_k, size(cores[k + 1], 2), size(cores[k + 1], 3))
    end
    return TensorTrain(cores)
end

"""
    maxvol(A::AbstractMatrix{Float64}; tol=1e-2, max_iter=100) -> Vector{Int}

Find `r` row indices of tall matrix `A` (`m x r`, `m >= r`) forming a
quasi-maximal volume `r x r` submatrix `A[piv, :]` such that
`maximum(abs, A * inv(A[piv, :])) <= 1 + tol` (Goreinov et al. 2010;
Oseledets & Tyrtyshnikov 2010).
"""
function maxvol(A::AbstractMatrix{Float64}; tol::Float64 = 1e-2, max_iter::Int = 100)::Vector{Int}
    m, r = size(A)
    @assert m >= r "maxvol requires tall matrix with m >= r (got $m x $r)."
    if m == r
        return collect(1:r)
    end

    # Rank-revealing column-pivoted QR on A' gives a well-conditioned initial pivot set
    F = qr(Matrix(A'), ColumnNorm())
    piv = Vector{Int}(F.p[1:r])

    # Coefficient matrix B = A * inv(A[piv, :]) solved via linear system without explicit inverse
    A_piv = A[piv, :]
    B = Matrix((A_piv' \ Matrix(A'))')

    threshold = 1.0 + tol
    for _ in 1:max_iter
        max_val = 0.0
        i_max = 1
        j_max = 1
        @inbounds for j in 1:r, i in 1:m
            v = abs(B[i, j])
            if v > max_val
                max_val = v
                i_max = i
                j_max = j
            end
        end
        if max_val <= threshold
            break
        end
        piv[j_max] = i_max
        pivot_elem = B[i_max, j_max]
        col = copy(@view B[:, j_max])
        row = copy(@view B[i_max, :])
        row[j_max] -= 1.0
        # Sherman–Morrison rank-1 update of B
        inv_p = 1.0 / pivot_elem
        @inbounds for j in 1:r
            rj = row[j] * inv_p
            for i in 1:m
                B[i, j] -= col[i] * rj
            end
        end
    end
    return piv
end

"""
    TTCrossResult

Container for rank-adaptive two-site DMRG TT-Cross construction and telemetry.
"""
struct TTCrossResult
    tt::TensorTrain
    ranks::Vector{Int}
    max_rank::Int
    n_evals::Int
    n_sweeps::Int
    rel_change::Float64
    wall_time_sec::Float64
    n_params::Int
end

function _init_nested_right_indices(
    mode_sizes::Vector{Int},
    init_rank::Int,
    rng::AbstractRNG,
)::Vector{Vector{Vector{Int}}}
    d = length(mode_sizes)
    J_right = Vector{Vector{Vector{Int}}}(undef, d)
    J_right[d] = [Int[]]

    for k in (d - 1):-1:1
        n_next = mode_sizes[k + 1]
        prev = J_right[k + 1]
        r_prev = length(prev)
        max_possible = n_next * r_prev
        r_k = min(init_rank, max_possible)

        # Stratified quantile-like coverage across mode k+1 to hit active ITM support
        chosen = Vector{Vector{Int}}()
        seen = Set{Vector{Int}}()

        # First cover evenly spaced indices across the mode (including upper tail)
        lo = max(1, cld(n_next, 5)); hi = min(n_next, n_next - div(n_next, 5)); grid_pts = unique(round.(Int, range(lo, hi; length = min(hi - lo + 1, max(2, r_k)))))
        for i_val in Iterators.cycle(grid_pts)
            length(chosen) >= r_k && break
            p_idx = rand(rng, 1:r_prev)
            cand = vcat(i_val, prev[p_idx])
            if !(cand in seen)
                push!(seen, cand)
                push!(chosen, cand)
            else
                # Fallback random draw to fill distinct tuples
                for _ in 1:20
                    cand2 = vcat(rand(rng, 1:n_next), prev[rand(rng, 1:r_prev)])
                    if !(cand2 in seen)
                        push!(seen, cand2)
                        push!(chosen, cand2)
                        break
                    end
                end
            end
        end
        # Guarantee exact size r_k deterministically if small grid
        if length(chosen) < r_k
            for i_val in 1:n_next, p_idx in 1:r_prev
                length(chosen) >= r_k && break
                cand = vcat(i_val, prev[p_idx])
                if !(cand in seen)
                    push!(seen, cand)
                    push!(chosen, cand)
                end
            end
        end
        J_right[k] = chosen
    end
    return J_right
end

"""
    tt_cross(f, mode_sizes; tol=1e-4, max_rank=32, init_rank=4, max_sweeps=10,
             seed=20261228, round_final=true) -> TTCrossResult

Rank-adaptive two-site DMRG TT-Cross black-box tensor approximation using
SVD rank adaptation and `maxvol` nested index selection. `f` accepts a
`Vector{Int}` of length `d` and returns `Float64`.
"""
function tt_cross(
    f,
    mode_sizes::Vector{Int};
    tol::Float64 = 1e-4,
    max_rank::Int = 32,
    init_rank::Int = 4,
    max_sweeps::Int = 10,
    seed::Int = 20261228,
    round_final::Bool = true,
)::TTCrossResult
    t0 = time_ns()
    d = length(mode_sizes)
    @assert d >= 2 "tt_cross requires d >= 2."
    @assert max_rank >= 1 "max_rank must be >= 1."
    @assert tol > 0.0 "tol must be strictly positive."

    eval_count = Ref(0)
    idx_buf = Vector{Int}(undef, d)

    # Exact 2D fast path: single full evaluation + truncated SVD
    if d == 2
        n1, n2 = mode_sizes[1], mode_sizes[2]
        M = Matrix{Float64}(undef, n1, n2)
        @inbounds for j in 1:n2, i in 1:n1
            idx_buf[1] = i
            idx_buf[2] = j
            M[i, j] = Float64(f(idx_buf))
        end
        eval_count[] = n1 * n2
        tt = tt_svd(M; rel_tol = tol, max_rank = max_rank)
        elapsed = (time_ns() - t0) * 1e-9
        return TTCrossResult(tt, tt_ranks(tt), tt_max_rank(tt), eval_count[], 1, 0.0, elapsed, tt_params(tt))
    end

    rng = MersenneTwister(seed)
    I_left = Vector{Vector{Vector{Int}}}(undef, d)
    I_left[1] = [Int[]]
    J_right = _init_nested_right_indices(mode_sizes, min(init_rank, max_rank), rng)

    cores = Vector{Array{Float64, 3}}(undef, d)
    local_tol = tol / sqrt(Float64(d - 1))

    function eval_supercore(k::Int)::Matrix{Float64}
        IL = I_left[k]
        JR = J_right[k + 1]
        rL = length(IL)
        rR = length(JR)
        nk = mode_sizes[k]
        nk1 = mode_sizes[k + 1]
        M = Matrix{Float64}(undef, rL * nk, nk1 * rR)

        @inbounds for b in 1:rR
            jr = JR[b]
            for s in (k + 2):d
                idx_buf[s] = jr[s - k - 1]
            end
            col_base = (b - 1) * nk1
            for i2 in 1:nk1
                idx_buf[k + 1] = i2
                col = col_base + i2
                for i1 in 1:nk
                    idx_buf[k] = i1
                    row_base = (i1 - 1) * rL
                    for a in 1:rL
                        il = IL[a]
                        for s in 1:(k - 1)
                            idx_buf[s] = il[s]
                        end
                        M[row_base + a, col] = Float64(f(idx_buf))
                    end
                end
            end
        end
        eval_count[] += length(M)
        return M
    end

    prev_tt = nothing
    curr_tt = nothing
    rel_change = Inf
    sweeps_done = 0

    for sweep in 1:max_sweeps
        sweeps_done = sweep

        # Left-to-right two-site sweep
        for k in 1:(d - 1)
            rL = length(I_left[k])
            nk = mode_sizes[k]
            nk1 = mode_sizes[k + 1]
            rR = length(J_right[k + 1])

            M = eval_supercore(k)
            F = svd(M)
            delta = local_tol * norm(F.S)
            r_k = _truncated_svd_rank(F.S, delta, max_rank)

            Ur = F.U[:, 1:r_k]
            piv = maxvol(Ur)

            # Update nested left index set I_left[k+1]
            new_IL = Vector{Vector{Int}}(undef, r_k)
            @inbounds for g in 1:r_k
                row = piv[g]
                a = mod1(row, rL)
                i1 = div(row - 1, rL) + 1
                new_IL[g] = vcat(I_left[k][a], i1)
            end
            I_left[k + 1] = new_IL

            # Interpolatory left core G_k = Ur * inv(Ur[piv, :])
            Gk_mat = Matrix((Ur[piv, :]' \ Ur')')
            cores[k] = reshape(Gk_mat, rL, nk, r_k)

            if k == d - 1
                # Exact last core on selected pivots
                cores[d] = reshape(M[piv, :], r_k, nk1, rR)
            end
        end

        # Right-to-left two-site sweep
        for k in (d - 1):-1:1
            rL = length(I_left[k])
            nk = mode_sizes[k]
            nk1 = mode_sizes[k + 1]
            rR = length(J_right[k + 1])

            M = eval_supercore(k)
            F = svd(M)
            delta = local_tol * norm(F.S)
            r_k = _truncated_svd_rank(F.S, delta, max_rank)

            Vr = Matrix(F.V[:, 1:r_k])  # (nk1 * rR) x r_k
            piv = maxvol(Vr)

            # Update nested right index set J_right[k]
            new_JR = Vector{Vector{Int}}(undef, r_k)
            @inbounds for g in 1:r_k
                col = piv[g]
                i2 = mod1(col, nk1)
                b = div(col - 1, nk1) + 1
                new_JR[g] = vcat(i2, J_right[k + 1][b])
            end
            J_right[k] = new_JR

            # Interpolatory right core G_{k+1} = (Vr * inv(Vr[piv, :]))'
            Wk = (Vr[piv, :]' \ Vr')  # r_k x (nk1 * rR)
            cores[k + 1] = reshape(Matrix(Wk), r_k, nk1, rR)

            if k == 1
                cores[1] = reshape(M[:, piv], rL, nk, r_k)
            end
        end

        curr_tt = TensorTrain(copy(cores))
        if prev_tt !== nothing
            rel_change = tt_rel_diff(curr_tt, prev_tt)
            if rel_change <= tol
                break
            end
        end
        prev_tt = curr_tt
    end

    final_tt = round_final ? tt_round(curr_tt::TensorTrain; rel_tol = tol, max_rank = max_rank) : (curr_tt::TensorTrain)
    elapsed = (time_ns() - t0) * 1e-9

    return TTCrossResult(
        final_tt,
        tt_ranks(final_tt),
        tt_max_rank(final_tt),
        eval_count[],
        sweeps_done,
        rel_change,
        elapsed,
        tt_params(final_tt),
    )
end

"""
    TTPricingResult

Pricing output and structural telemetry from Gauss–Hermite TT-Cross integration.
"""
struct TTPricingResult
    price::Float64
    ordering::Symbol
    permutation::Vector{Int}
    entanglement_dist::Float64
    ranks::Vector{Int}
    max_rank::Int
    n_params::Int
    n_evals::Int
    n_sweeps::Int
    build_time_sec::Float64
    contract_time_sec::Float64
    total_time_sec::Float64
end

function _ordered_coordinate_map(m::MarketModel, ordering::Symbol, seed::Int)
    d = ndims(m)
    if ordering === :pca
        return (A = m.pca_A, perm = collect(1:d), idist = NaN)
    elseif ordering === :cholesky_natural
        perm = collect(1:d)
        return (A = m.chol_L, perm = perm, idist = entanglement_distance(m.corr, perm))
    elseif ordering === :cholesky_fiedler
        perm = fiedler_ordering(m.corr; weight = :mutual_info)
        C_p = scramble_matrix(m.corr, perm)
        L_p = Matrix(cholesky(Symmetric(C_p)).L)
        # Map permuted Cholesky factor back to original asset rows: Y = P' * L_p * Z
        A = Matrix{Float64}(undef, d, d)
        @inbounds for a in 1:d
            A[perm[a], :] .= @view L_p[a, :]
        end
        return (A = A, perm = perm, idist = entanglement_distance(m.corr, perm))
    elseif ordering === :cholesky_scrambled
        perm = deterministic_scramble(d, seed)
        C_p = scramble_matrix(m.corr, perm)
        L_p = Matrix(cholesky(Symmetric(C_p)).L)
        A = Matrix{Float64}(undef, d, d)
        @inbounds for a in 1:d
            A[perm[a], :] .= @view L_p[a, :]
        end
        return (A = A, perm = perm, idist = entanglement_distance(m.corr, perm))
    elseif ordering === :sym_sqrt_natural || ordering === :sym_sqrt_fiedler || ordering === :sym_sqrt_scrambled
        perm = if ordering === :sym_sqrt_natural
            collect(1:d)
        elseif ordering === :sym_sqrt_fiedler
            fiedler_ordering(m.corr; weight = :mutual_info)
        else
            deterministic_scramble(d, seed)
        end
        eig = eigen(Symmetric(m.corr))
        S_sqrt = eig.vectors * Diagonal(sqrt.(max.(eig.values, 0.0))) * eig.vectors'
        # Column k corresponds to asset perm[k] while rows remain in original asset order
        A = S_sqrt[:, perm]
        return (A = A, perm = perm, idist = entanglement_distance(m.corr, perm))
    else
        error("Unknown TT ordering: $ordering")
    end
end

"""
    price_tt_quadrature(m, p; n_quad=12, ordering=:pca, tol=1e-4, max_rank=32,
                        init_rank=4, max_sweeps=8, seed=20261228) -> TTPricingResult

Price a multi-asset derivative by approximating the discounted terminal payoff on
an `n_quad^d` Gauss–Hermite tensor grid via rank-adaptive two-site TT-Cross and
contracting with 1D probability weights in `O(d n r^2)` time.
"""
function price_tt_quadrature(
    m::MarketModel,
    p::AbstractPayoff;
    n_quad::Int = 20,
    quad_rule::Symbol = :gauss_legendre_2panel,
    ordering::Symbol = :pca,
    tol::Float64 = 1e-4,
    max_rank::Int = 32,
    init_rank::Int = 4,
    max_sweeps::Int = 8,
    seed::Int = 20261228,
)::TTPricingResult
    t_total = time_ns()
    d = ndims(m)
    disc = exp(-m.r * m.T)
    nodes, weights = if quad_rule === :gauss_legendre_2panel
        gauss_legendre_normal(n_quad; L = 6.0, panels = 2)
    elseif quad_rule === :gauss_hermite
        gauss_hermite_prob(n_quad)
    else
        error("Unknown quad_rule: $quad_rule (expected :gauss_legendre_2panel or :gauss_hermite)")
    end
    coord = _ordered_coordinate_map(m, ordering, seed)
    A = coord.A

    # L2(N) measure weighting: G(i) = payoff(z_i) * prod_k (sqrt(w_{i_k}) / s),
    # contracted against v_k = s * sqrt(w_k). Preserves exact TT-ranks, keeps
    # central core entries O(1) for high d, and bounds |I - I_hat| <= ||G - G_hat||_F.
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

    res = tt_cross(
        f_payoff_weighted,
        fill(n_quad, d);
        tol = tol,
        max_rank = max_rank,
        init_rank = init_rank,
        max_sweeps = max_sweeps,
        seed = seed,
    )

    t_con = time_ns()
    price = tt_contract(res.tt, fill(contract_w, d))
    contract_time = (time_ns() - t_con) * 1e-9
    total_time = (time_ns() - t_total) * 1e-9

    return TTPricingResult(
        price,
        ordering,
        coord.perm,
        coord.idist,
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
