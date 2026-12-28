"""
Build, validate, and freeze empirical correlation matrices and diagnostic
metadata from the raw daily adjusted close CSV files in `data/`.
"""

using CSV
using DataFrames
using LinearAlgebra
using Statistics
using TOML

const TICKERS_16 = [
    "AAPL", "MSFT", "NVDA", "ORCL",
    "JPM",  "BAC",  "GS",   "WFC",
    "XOM",  "CVX",  "COP",  "SLB",
    "JNJ",  "PFE",  "UNH",  "MRK",
]
const TICKERS_8 = ["AAPL", "MSFT", "JPM", "BAC", "XOM", "CVX", "JNJ", "PFE"]

function build_and_freeze(price_csv::String, regime_name::String)
    df = CSV.read(price_csv, DataFrame)
    meta = Dict{String, Any}()

    for (label, cols) in [("16", TICKERS_16), ("8", TICKERS_8)]
        d = length(cols)
        sector_size = div(d, 4)
        P = Matrix{Float64}(df[:, cols])
        @assert !any(isnan, P) && all(>(0.0), P) "Invalid price entries in $price_csv"

        R = diff(log.(P); dims = 1)
        C = cor(R; dims = 1)
        C = 0.5 .* (C .+ C')
        C[diagind(C)] .= 1.0

        eigvals_C = eigvals(Symmetric(C))
        @assert isposdef(Symmetric(C)) "Correlation matrix is not positive definite: $(regime_name)_$(label)"

        out_csv = "data/corr_$(regime_name)_$(label).csv"
        CSV.write(out_csv, DataFrame(C, Symbol.(cols)))

        intra = Float64[]
        inter = Float64[]
        for i in 1:d, j in (i + 1):d
            si = div(i - 1, sector_size) + 1
            sj = div(j - 1, sector_size) + 1
            if si == sj
                push!(intra, C[i, j])
            else
                push!(inter, C[i, j])
            end
        end
        off_diag = vcat(intra, inter)
        ann_vols = vec(std(R; dims = 1)) .* sqrt(252.0)

        meta["$(regime_name)_$(label)"] = Dict(
            "source_csv" => price_csv,
            "matrix_csv" => out_csv,
            "n_obs_returns" => size(R, 1),
            "min_eigval" => round(minimum(eigvals_C); digits = 6),
            "max_eigval" => round(maximum(eigvals_C); digits = 6),
            "cond_number" => round(maximum(eigvals_C) / minimum(eigvals_C); digits = 3),
            "mean_off_diag_corr" => round(mean(off_diag); digits = 4),
            "mean_intra_sector_corr" => round(mean(intra); digits = 4),
            "mean_inter_sector_corr" => round(mean(inter); digits = 4),
            "min_off_diag_corr" => round(minimum(off_diag); digits = 4),
            "max_off_diag_corr" => round(maximum(off_diag); digits = 4),
            "mean_annualized_vol" => round(mean(ann_vols); digits = 4),
            "annualized_vols" => round.(ann_vols; digits = 6),
            "tickers" => cols,
        )
    end
    return meta
end

function main()
    meta_all = merge(
        build_and_freeze("data/raw_prices_2017.csv", "normal_low_vol"),
        build_and_freeze("data/raw_prices_2020.csv", "crisis_high_corr"),
    )

    open("data/empirical_meta.toml", "w") do io
        TOML.print(io, meta_all; sorted = true)
    end

    println("\n=== EMPIRICAL CORRELATION DIAGNOSTICS ===")
    println(read("data/empirical_meta.toml", String))
end

main()
