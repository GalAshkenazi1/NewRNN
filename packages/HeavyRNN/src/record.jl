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
# metadata lives in results/data/<corpus>/index.csv -- which is also what makes recordings selectable
# without opening them.

using NPZ, CSV, DataFrames, Dates, SHA, Printf, JSON

export recording_id, recording_dir, set_data_root!, recording_relpath, drive_token,
       write_recording, read_recording, read_recording_config,
       append_index!, read_index, select_recordings, data_root, RECORD_INDEX_COLUMNS,
       family_token,
       record_eltype, set_record_eltype!

const RECORD_INDEX_COLUMNS = [
    # identity + provenance
    :rec_id, :dataset, :path, :sha256, :bytes, :dtype, :created, :git_sha,
    # geometry
    :N, :T_rec, :stride, :warmup_T, :total_T,
    # the network
    :family, :family_param, :alpha, :realization, :seed, :rho_W0,
    # where on the gain axis
    :gain_index, :g, :label, :u, :g_star_eig, :g_star_mle,
    # how it was driven
    :drive, :sigma, :x0_scale,
]

# The data root. Defaults to the repo's data/, resolved from this file so it survives a
# move; `set_data_root!` redirects it, which is how a smoke or scratch run avoids writing
# into the real store (and how --data-root is implemented).
const _DATA_ROOT = Ref{String}("")
data_root() = isempty(_DATA_ROOT[]) ? abspath(joinpath(@__DIR__, "..", "data")) : _DATA_ROOT[]
set_data_root!(p::AbstractString) = (_DATA_ROOT[] = abspath(p))

# The element type recorded trajectories are STORED in. Float32 since 2026-12-01: it halves
# the store (360 -> 180 MB per N=3000 recording) and these sweeps are disk-bound, so it
# halves the time of every metric pass too. The simulation still runs in Float64 and
# `read_recording` widens the array back to Float64, so no metric sees a narrower number
# than it did before -- only the bytes on disk changed.
#
# What it costs, stated plainly so it is not rediscovered later: `tanh` output lives in
# [-1, 1], where Float32 steps by 1.2e-7. A neuron driven past |x| ~ 8.3 therefore stores
# as exactly +/-1 and its fluctuation is gone, where Float64 keeps the distinction out to
# |x| ~ 19. That is the high-gain heavy-tail regime, and PR is built from exactly that
# variance (`studies/s7_recover_N_PR/src/sim_gpu.jl` hit this and stored pre-activations
# instead). `set_record_eltype!(Float64)` restores the old behaviour per run, and the
# `dtype` index column says which one any given recording got.
const _RECORD_ELTYPE = Ref{DataType}(Float32)
record_eltype() = _RECORD_ELTYPE[]
set_record_eltype!(T::Type{<:AbstractFloat}) = (_RECORD_ELTYPE[] = T)

# -------------------------------------------------------------------------------------
# The layout. A recording is addressed by WHAT IT IS, not by which run produced it:
#
#   data/<drive>/<family>/gain_<ii>_<label>/realization_<rr>/{trajectory.npz, config.json}
#
# where <family> is `alpha_<a>` for the symmetric alpha-stable corpus and `<law>_<param>`
# for the weight families added 2026-12-03 (src/weight_families.jl), e.g. `lognormal_1p00`.
#
# Two consequences worth stating, because they are the reason for this shape rather than a
# flat store:
#
#  * The driven/autonomous pairing falls out of the path. Q1 v1 and v2 draw from the SAME
#    Q2 seeds and share rungs 1-14, so `driven/alpha_2p00/gain_04_gstar-eig/realization_03`
#    and `autonomous/...` with the same tail are the same network at the same gain with
#    only the input removed. Comparing them is a path substitution.
#
#  * The gain folder is keyed on the RUNG, not on g. It has to be: g is computed per
#    network from that realization's own g*_eig and g*_MLE, so the gain VALUE differs
#    across realizations of one rung. Keying on g would scatter the realizations that
#    belong together. The rung's g is in each realization's config.json.
#
# The flip side is that the path has no run id in it, so two runs that record the same
# (drive, alpha, rung, realization) at different N or T collide. write_recording refuses
# that collision rather than silently overwriting -- see the conflict check below.
# -------------------------------------------------------------------------------------

"1.0 -> \"1p00\", 1.95 -> \"1p95\", 1.375 -> \"1p375\": two decimals unless that would round."
function _num_token(x::Real)
    s = @sprintf("%.2f", x)
    parse(Float64, s) == float(x) || (s = rstrip(rstrip(@sprintf("%.6f", x), '0'), '.'))
    return replace(s, "." => "p", "-" => "m")
end

"""A rung label as a path component: `g*_eig` -> `gstar-eig`, `mle x 1.05` -> `mle-x-1p05`."""
function _slug(label)
    s = lowercase(string(label))
    s = replace(s, "*" => "star", "." => "p", "=" => " ")
    s = replace(s, r"[^a-z0-9]+" => "-")
    s = strip(s, '-')
    return isempty(s) ? "rung" : s
end

drive_token(drive) = begin
    d = lowercase(string(drive))
    d in ("auto", "autonomous") ? "autonomous" :
    d in ("driven", "drive")    ? "driven"     :
    throw(ArgumentError("drive must be autonomous or driven, got $(repr(drive))"))
end

alpha_token(alpha::Real)       = "alpha_" * _num_token(alpha)

"""
    family_token(family, alpha, family_param) -> String

The second path level: which weight law this recording's network was drawn from.

`levy` keeps `alpha_1p00`, unchanged, so the alpha-stable corpus already on disk does not
move. Every other family is named by its law and its one shape parameter -- sigma for
`lognormal`, lambda for the spatial sums -- e.g. `lognormal_1p00`.

The family has to be in the PATH and not only in the index: `_IDENTITY_KEYS` deliberately
omits it because the path is supposed to separate recordings, so two families sharing a
(drive, rung, realization) would otherwise be read as the same recording.
"""
function family_token(family, alpha, family_param)
    f = lowercase(string(family))
    f == "levy" && return alpha_token(alpha)
    return _slug(f) * "_" * _num_token(family_param)
end
gain_token(gi::Integer, label) = @sprintf("gain_%02d_%s", gi, _slug(label))
realization_token(r::Integer)  = @sprintf("realization_%02d", r)

"""
    recording_dir(; drive, alpha, gain_index, label, realization, root = data_root())

The directory one recording lives in. Everything in it belongs to that recording.
"""
recording_dir(; drive, alpha, gain_index, label, realization, root = data_root(),
              family = "levy", family_param = NaN) =
    joinpath(root, drive_token(drive), family_token(family, alpha, family_param),
             gain_token(gain_index, label), realization_token(realization))

"The recording's path relative to the data root -- what `index.csv` stores."
recording_relpath(; kwargs...) = relpath(recording_dir(; kwargs...), data_root())

const TRAJECTORY_FILE = "trajectory.npz"
const RECORDING_CONFIG = "config.json"

"""
    recording_id(; drive, alpha, gain_index, realization) -> String

A compact handle, e.g. `autonomous_a2p00_g07_r01`. Used as the key in metric tables and in
the permutation seeding, where a full path would be unwieldy -- and readable, because these
names appear in error messages and figure captions, where an opaque hash costs more than it
saves. The path is the address; this is the name.
"""
function recording_id(; drive, alpha, gain_index, realization,
                      family = "levy", family_param = NaN)
    tag = lowercase(string(family)) == "levy" ? "a" * _num_token(alpha) :
          family_token(family, alpha, family_param)
    return @sprintf("%s_%s_g%02d_r%02d", drive_token(drive), tag, gain_index, realization)
end

# Changing any of these means the recording is a different measurement, so finding one of
# them already on disk with a different value is a collision, not a re-run.
const _IDENTITY_KEYS = ["N", "T_rec", "stride", "warmup_T", "total_T", "seed",
                        "sigma", "x0_scale", "g",
                        # The family fields were absent until 2026-12-08, which left a
                        # silent hole: the path is keyed on (family, family_param) only, so
                        # two runs differing in a FIXED knob -- the DoG's surround width,
                        # the sparse family's mean degree -- landed on the same folder and
                        # the second was accepted as a re-run of the first.
                        "family", "family_param", "family_lambda", "family_lambda2",
                        "family_degree", "family_exc_frac"]

"""
    write_recording(X, x0; meta, root = data_root(), overwrite = false) -> NamedTuple

Write one trajectory plus its own `config.json`, and return the index row. `X` is
N x T_rec with **rows = neurons**, matching every metric in `src/analysis/`.

`meta` must carry `drive, alpha, gain_index, label, realization`; those choose the path.
Everything else in it is recorded alongside.

Each recording folder is SELF-DESCRIBING: `config.json` holds the same fields as the index
row, so a folder copied somewhere else still says what it is. `results/data/<corpus>/index.csv` duplicates
them, and that duplication is deliberate -- the index is there so a study can select across
thousands of recordings without opening thousands of files.

`store_eltype` is what lands on disk, Float32 by default; see `_RECORD_ELTYPE` above for
what that trades away. `X` itself may be any real matrix and is converted on write, so the
simulation is unaffected. The `dtype` index column records what was actually stored.

Writes are atomic (temp file + rename), so an interrupted sweep cannot leave a
half-written array that later reads as a valid-looking NPZ.
"""
function write_recording(X::AbstractMatrix, x0::AbstractVector;
                         meta::NamedTuple, root::AbstractString = data_root(),
                         overwrite::Bool = false,
                         store_eltype::Type{<:AbstractFloat} = record_eltype())
    eltype(X) <: Real || throw(ArgumentError(
        "recordings must hold real numbers, got $(eltype(X))"))
    size(X, 1) == length(x0) || throw(ArgumentError(
        "x0 has $(length(x0)) entries but X has $(size(X,1)) rows"))
    for k in (:drive, :alpha, :gain_index, :label, :realization)
        haskey(meta, k) || throw(ArgumentError("meta needs $k to place the recording"))
    end

    # Defaulted rather than required, so every call site that predates weight families
    # keeps working and keeps writing to exactly the path it wrote to before.
    family = get(meta, :family, "levy")
    family_param = get(meta, :family_param, NaN)

    dir = recording_dir(; drive = meta.drive, alpha = meta.alpha,
                        gain_index = meta.gain_index, label = meta.label,
                        realization = meta.realization, root = root,
                        family = family, family_param = family_param)
    cfg_path = joinpath(dir, RECORDING_CONFIG)
    npz_path = joinpath(dir, TRAJECTORY_FILE)

    # The path encodes the physics, not the run, so a second run at a different N or T
    # would land here too. Refuse rather than overwrite: the alternative is a store whose
    # contents silently stop matching the config.json next to them.
    if isfile(cfg_path) && !overwrite
        old = JSON.parsefile(cfg_path)
        # Compare against what WOULD be written, not against `meta`: N and T_rec come from
        # X itself and are absent from meta, and they are exactly the fields a smoke run at
        # a smaller N would differ in -- i.e. the collision most likely to actually happen.
        incoming = merge(Dict{String,Any}("N" => size(X, 1), "T_rec" => size(X, 2)),
                         Dict(string(k) => v for (k, v) in pairs(meta)))
        diffs = [k for k in _IDENTITY_KEYS if haskey(incoming, k) &&
                 haskey(old, k) && !isapprox_or_equal(old[k], incoming[k])]
        isempty(diffs) || error(
            "a different recording already occupies\n  $dir\n" *
            "differing in: $(join(diffs, ", "))\n" *
            "The path is keyed on (drive, alpha, rung, realization), not on the run, so two " *
            "runs with different settings collide here. Delete that folder, or record into " *
            "another root with --data-root.")
    end

    mkpath(dir)
    tmp = npz_path * ".tmp"
    npzwrite(tmp, Dict{String,Any}("X" => Array{store_eltype}(X),
                                   "x0" => Array{store_eltype}(x0)))
    mv(tmp, npz_path; force = true)

    bytes = filesize(npz_path)
    digest = open(npz_path, "r") do io; bytes2hex(sha256(io)); end

    row = merge((rec_id = recording_id(; drive = meta.drive, alpha = meta.alpha,
                                       gain_index = meta.gain_index,
                                       realization = meta.realization,
                                       family = family, family_param = family_param),
                 family = string(family), family_param = family_param,
                 drive = drive_token(meta.drive),
                 path = relpath(npz_path, root),
                 sha256 = digest, bytes = bytes, dtype = string(store_eltype),
                 created = string(Dates.now()),
                 N = size(X, 1), T_rec = size(X, 2)),
                Base.structdiff(meta, NamedTuple{(:drive,)}))

    open(cfg_path, "w") do io
        JSON.print(io, Dict(string(k) => v for (k, v) in pairs(row)), 2)
    end
    return row
end

"Equality that tolerates the float round-trip through JSON."
isapprox_or_equal(a, b) = (a isa Real && b isa Real) ? isapprox(float(a), float(b); rtol = 1e-12) : a == b

"""
    read_recording(x; root = data_root()) -> (X, x0)

`x` is a row of `index.csv`, a path relative to the data root, or an absolute path --
either to the `.npz` or to the recording's folder.

`X` comes back as `as` (Float64 by default) with rows = neurons, whatever it was stored
as -- recordings are Float32 on disk since 2026-12-01 but every metric is written against
Float64, and widening here keeps that one fact in one place. Pass `as = Float32` to keep
the narrow copy and halve the memory.
"""
function read_recording(x; root::AbstractString = data_root(),
                        as::Type{<:AbstractFloat} = Float64)
    p = x isa AbstractString ? x : String(x.path)
    isabspath(p) || (p = joinpath(root, p))
    isdir(p) && (p = joinpath(p, TRAJECTORY_FILE))
    isfile(p) || error("no recording at $p")
    d = npzread(p)
    return (X = Array{as}(d["X"]), x0 = Array{as}(d["x0"]))
end

"The config.json written beside a recording, as a Dict."
function read_recording_config(x; root::AbstractString = data_root())
    p = x isa AbstractString ? x : String(x.path)
    isabspath(p) || (p = joinpath(root, p))
    isfile(p) && (p = dirname(p))
    return JSON.parsefile(joinpath(p, RECORDING_CONFIG))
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
