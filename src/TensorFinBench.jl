module TensorFinBench

using TOML

export load_config

"""
    load_config(path)

Load the preregistered experimental configuration from `experiments.toml`.
"""
function load_config(path::AbstractString = joinpath(dirname(@__DIR__), "experiments.toml"))
    isfile(path) || error("Configuration file not found: $path")
    return TOML.parsefile(path)
end

end # module TensorFinBench
