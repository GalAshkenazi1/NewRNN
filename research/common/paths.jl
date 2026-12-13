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

    # The three top-level trees, which are also the agent contract:
    #   packages/  the simulation package. Changing it changes what the numbers mean.
    #   research/  the code that drives it: pipeline stages and per-question studies.
    #   results/   everything measured. Never hand-edited.
    const PACKAGES_DIR = joinpath(REPO_ROOT, "packages")
    const RESEARCH_DIR = joinpath(REPO_ROOT, "research")
    const RESULTS_DIR  = joinpath(REPO_ROOT, "results")
    const NOTES_DIR    = joinpath(REPO_ROOT, "notes")

    # Where trajectory .npz actually live. results/data by default; a machine that keeps
    # the bulk on another volume sets HEAVYRNN_DATA. index.csv stores the relative path,
    # the seed and the sha256 either way, so a recording stays identifiable whether or not
    # its bytes are present locally.
    # Normally results/<corpus>/data. HEAVYRNN_DATA names a directory OF CORPORA on
    # another volume, so corpus_data(c) becomes $HEAVYRNN_DATA/<c>.
    const DATA_ROOT = get(ENV, "HEAVYRNN_DATA", "")

    const CORPORA = ("levy_n2000", "levy_n3000", "families_n3025", "spatial_n625")

    "results/<corpus>/data/... -- index.csv and the recording tree."
    corpus_data(corpus::AbstractString, parts::AbstractString...) =
        isempty(DATA_ROOT) ? joinpath(RESULTS_DIR, corpus, "data", parts...) :
                             joinpath(DATA_ROOT, corpus, parts...)

    "results/<corpus>/landmarks/... -- units.csv, the g*_eig / g*_MLE tables."
    landmarks_dir(corpus::AbstractString, parts::AbstractString...) =
        joinpath(RESULTS_DIR, corpus, "landmarks", parts...)

    "results/<corpus>/metrics/<set>/values.csv"
    metrics_dir(corpus::AbstractString, parts::AbstractString...) =
        joinpath(RESULTS_DIR, corpus, "metrics", parts...)

    "results/<corpus>/pcs/ -- pcs_index.csv and scores/*.npz"
    pcs_dir(corpus::AbstractString, parts::AbstractString...) =
        joinpath(RESULTS_DIR, corpus, "pcs", parts...)

    "results/<corpus>/plots/<topic>/ -- the only tree a figure may write to."
    plots_dir(corpus::AbstractString, parts::AbstractString...) =
        joinpath(RESULTS_DIR, corpus, "plots", parts...)

    "research/studies/<name>/... (closed ones live under research/studies/closed/)."
    study(parts::AbstractString...) = joinpath(RESEARCH_DIR, "studies", parts...)

    "research/pipeline/<stage>/... -- stage is landmarks|recordings|metrics|plots."
    pipeline(parts::AbstractString...) = joinpath(RESEARCH_DIR, "pipeline", parts...)

    """
        run_dir(parts...) -> String

    A finished run directory under results/. It exists as a separate name so the places
    that consume a *run* are greppable -- those are what has to be re-pointed when a newer
    run supersedes an older one, and most still hardcode a timestamp.
    """
    run_dir(parts::AbstractString...) = joinpath(RESULTS_DIR, parts...)

    "results/studies/<name>/ -- output that belongs to a QUESTION, not to a corpus."
    studies_dir(name::AbstractString, parts::AbstractString...) =
        joinpath(RESULTS_DIR, "studies", name, parts...)

end
