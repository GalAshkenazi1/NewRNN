# Where everything lives. Include this instead of counting `..` to the repo root.
#
#     include(joinpath(@__DIR__, "..", "..", "common", "paths.jl"))
#     const Q2V2 = study("q2_critical_gain", "v2", "results", "q2v2_mle_20261102T120953")
#
# The one `..` count above is shallow and uniform -- every study sits at
# `studies/<name>/src/`, so `../../common` is the same string in every file and does not
# drift. Everything deeper is resolved here.
#
# REPO is found by walking up until a directory contains `Project.toml`, NOT by counting
# directory levels. That is the point: the 2026-11-30 reorganization moved
# the studies out from under a `research-new/` parent, and every hardcoded
# `joinpath(@__DIR__, "..", "..", "..")` that pointed at a sibling study silently started
# resolving one level too high. A search for a marker file cannot break that way.
#
# Guarded, because this project has no include guards anywhere else and a study that
# includes both a sibling's source and this file would otherwise redefine these consts.

if !isdefined(@__MODULE__, :REPO_ROOT)

    """
        repo_root(start) -> String

    Nearest ancestor of `start` holding `Project.toml`. Throws if there is none.
    """
    function repo_root(start::AbstractString = @__DIR__)
        p = abspath(start)
        isfile(p) && (p = dirname(p))
        while true
            isfile(joinpath(p, "Project.toml")) && return p
            parent = dirname(p)
            parent == p && error("no Project.toml above $start -- paths.jl is not inside the repo")
            p = parent
        end
    end

    const REPO_ROOT = repo_root(@__DIR__)
    const STUDIES_DIR = joinpath(REPO_ROOT, "studies")
    const DATA_DIR    = joinpath(REPO_ROOT, "data")
    const METRICS_DIR = joinpath(REPO_ROOT, "metrics")
    const NOTES_DIR   = joinpath(REPO_ROOT, "notes")
    const TOOLS_DIR   = joinpath(REPO_ROOT, "tools")

    "A path inside studies/, e.g. `study(\"q2_critical_gain\", \"v3\", \"src\", \"q2.jl\")`."
    study(parts::AbstractString...) = joinpath(STUDIES_DIR, parts...)

    """
        run_dir(parts...) -> String

    A finished run directory. Identical to `study` today; it exists as a separate name so
    the places that consume a *run* are greppable -- those are what has to be re-pointed
    when a newer run supersedes an older one, and most still hardcode a timestamp.
    """
    run_dir(parts::AbstractString...) = joinpath(STUDIES_DIR, parts...)

end
