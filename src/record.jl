# Recorded trajectories: writing them, reading them back, and the index that makes them
# findable. See data/README.md for the contract this implements.
#
# WHY THIS EXISTS. Until now every run simulated X into a thread-local buffer, reduced it
# to scalars and discarded it; `save_trajectories` sat in the Q1 config as a declared
# intention that no code read. The consequence is that adding a metric means re-running
# the sweep. A recording is the thing that breaks that coupling -- and it is also the
# shape the in-vivo data will arrive in, where you get the recording and never get to
# re-run the animal.
#
# FORMAT: NPZ, because it is already a dependency and both NPZ.jl and numpy read it with
# no new install. NPZ cannot hold strings, so the arrays carry only numbers and ALL
# metadata lives in data/index.csv -- which is also what makes recordings selectable
# without opening them.

using NPZ, CSV, DataFrames, Dates, SHA, Printf

export recording_id, write_recording, read_recording, recording_path,
       append_index!, read_index, select_recordings, data_root, RECORD_INDEX_COLUMNS

const RECORD_INDEX_COLUMNS = [
    # identity + provenance
    :rec_id, :dataset, :path, :sha256, :bytes, :dtype, :created, :git_sha,
    # geometry
    :N, :T_rec, :stride, :warmup_T, :total_T,
    # the network
    :alpha, :realization, :seed, :rho_W0,
    # where on the gain axis
    :gain_index, :g, :label, :u, :g_star_eig, :g_star_mle,
    # how it was driven
    :drive, :sigma, :x0_scale,
]

"Repo-relative `data/` directory. Resolved from this file, so it survives a move."
data_root() = abspath(joinpath(@__DIR__, "..", "data"))

recording_path(dataset::AbstractString, rec_id::AbstractString; root = data_root()) =
    joinpath(root, dataset, "rec", rec_id * ".npz")

"""
    recording_id(; alpha, realization, gain_index, drive) -> String

Human-readable and deterministic, e.g. `a2.0_r1_g07_auto`. Readable matters: these names
appear in metric tables, in error messages and in figure captions, and an opaque hash
there costs more than it saves. Uniqueness within a dataset is asserted by the index.
"""
function recording_id(; alpha, realization, gain_index, drive::AbstractString)
    return @sprintf("a%.4g_r%d_g%02d_%s", alpha, realization, gain_index, drive)
end

"""
    write_recording(dataset, rec_id, X, x0; meta, root = data_root()) -> NamedTuple

Write one trajectory and return the index row. `X` is N x T_rec with **rows = neurons**,
matching every metric in `src/analysis/`.

Float64 is required, and that is deliberate rather than lazy. Float32 would halve the
disk, but `studies/s7_recover_N_PR/src/sim_gpu.jl` already documents why it is unsafe
here: storing a near-saturated tanh state in Float32 rounds it to exactly +/-1 and erases
its variance -- which is the high-gain regime Q1 measures and the quantity PR is built
from. `compute_svca_spectrum` is typed to `AbstractMatrix{Float64}` besides.

The write is atomic (temp file + rename), so an interrupted sweep cannot leave a
half-written array that later reads as a valid-looking NPZ.
"""
function write_recording(dataset::AbstractString, rec_id::AbstractString,
                         X::AbstractMatrix, x0::AbstractVector;
                         meta::NamedTuple, root::AbstractString = data_root())
    eltype(X) === Float64 || throw(ArgumentError(
        "recordings must be Float64, got $(eltype(X)). Float32 rounds a saturated tanh " *
        "state to exactly +/-1 and erases the variance that PR is computed from."))
    size(X, 1) == length(x0) || throw(ArgumentError(
        "x0 has $(length(x0)) entries but X has $(size(X,1)) rows"))

    path = recording_path(dataset, rec_id; root = root)
    mkpath(dirname(path))
    tmp = path * ".tmp"
    npzwrite(tmp, Dict{String,Any}("X" => Array(X), "x0" => Array(x0)))
    mv(tmp, path; force = true)

    bytes = filesize(path)
    digest = open(path, "r") do io; bytes2hex(sha256(io)); end

    row = merge((rec_id = rec_id, dataset = dataset,
                 path = relpath(path, root), sha256 = digest, bytes = bytes,
                 dtype = string(eltype(X)),
                 created = string(Dates.now()),
                 N = size(X, 1), T_rec = size(X, 2)), meta)
    return row
end

"""
    read_recording(dataset, rec_id; root = data_root()) -> (X, x0)

`X` comes back exactly as written, Float64, rows = neurons.
"""
function read_recording(dataset::AbstractString, rec_id::AbstractString;
                        root::AbstractString = data_root())
    path = recording_path(dataset, rec_id; root = root)
    isfile(path) || error("no recording at $path")
    d = npzread(path)
    return (X = d["X"], x0 = d["x0"])
end

index_path(root::AbstractString = data_root()) = joinpath(root, "index.csv")

"""
    append_index!(rows; root = data_root())

Append index rows under a lock, writing the header only when the file is new.

`CSV.write(...; append=true)` does not validate the header -- it writes whatever fields
the row happens to carry, in that row's order (the same hazard Q2 v3 flags at
`q2.jl:706`). So the frame is reindexed onto RECORD_INDEX_COLUMNS first, and a row
missing a column gets `missing` rather than silently shifting every later column.
"""
const _INDEX_LOCK = ReentrantLock()

function append_index!(rows; root::AbstractString = data_root())
    isempty(rows) && return nothing
    df = DataFrame(rows)
    for c in RECORD_INDEX_COLUMNS
        hasproperty(df, c) || (df[!, c] = fill(missing, nrow(df)))
    end
    extra = setdiff(Symbol.(names(df)), RECORD_INDEX_COLUMNS)
    df = df[!, vcat(RECORD_INDEX_COLUMNS, collect(extra))]

    p = index_path(root)
    mkpath(dirname(p))
    lock(_INDEX_LOCK) do
        CSV.write(p, df; append = isfile(p))
    end
    return nothing
end

"""
    read_index(; root = data_root()) -> DataFrame

The catalogue of every recording. Empty frame with the right columns if nothing has been
recorded yet, so a caller can filter it without a special case.
"""
function read_index(; root::AbstractString = data_root())
    p = index_path(root)
    isfile(p) || return DataFrame([c => Union{Missing,Any}[] for c in RECORD_INDEX_COLUMNS])
    return CSV.read(p, DataFrame)
end

"""
    select_recordings(; root = data_root(), kwargs...) -> DataFrame

Select by value, never by path:

    select_recordings(alpha = 2.0, drive = "auto")
    select_recordings(dataset = "q1auto_a2", gain_index = 11:18)

Each keyword is matched against the column of that name: a scalar by equality, anything
iterable by membership. An unknown column is an error rather than an empty result -- a
silent empty selection is how an analysis quietly reports nothing.
"""
function select_recordings(; root::AbstractString = data_root(), kwargs...)
    df = read_index(root = root)
    for (k, v) in kwargs
        hasproperty(df, k) || error("no column $k in the index; have: $(names(df))")
        keep = v isa AbstractString || !(v isa Union{AbstractArray,AbstractRange,Tuple,Set}) ?
               (df[!, k] .== v) : map(x -> x in v, df[!, k])
        df = df[coalesce.(keep, false), :]
    end
    return df
end
