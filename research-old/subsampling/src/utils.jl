module SubsamplingUtils

using JSON
using Printf

export ensure_dir, save_json, load_json, run_basename

function ensure_dir(path::String)
    isdir(path) || mkpath(path)
    return nothing
end

_nan_to_null(x::Float64) = isnan(x) ? nothing : x
_nan_to_null(x::Dict)   = Dict(k => _nan_to_null(v) for (k, v) in x)
_nan_to_null(x::Vector) = [_nan_to_null(v) for v in x]
_nan_to_null(x)         = x

function save_json(path::String, data)
    open(path, "w") do io
        JSON.print(io, _nan_to_null(data), 2)
    end
    return nothing
end

function load_json(path::String)::Dict
    open(path, "r") do io
        JSON.parse(io)
    end
end

"""
    run_basename(N, alpha, g_ratio, seed) -> String

Canonical file stem for one simulation run.
Example: "N3000_alpha1.90_gratio1.00_seed42"
"""
function run_basename(N::Int, alpha::Float64, g_ratio::Float64, seed::Int)::String
    @sprintf("N%d_alpha%.2f_gratio%.2f_seed%d", N, alpha, g_ratio, seed)
end

end
