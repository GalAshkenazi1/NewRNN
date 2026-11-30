"""Where everything lives. Import this instead of counting `..` to the repo root.

    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "common"))
    from paths import REPO, STUDIES, DATA, METRICS, study, run

The one `..` count above is shallow and uniform -- every study sits at
`studies/<name>/src/`, so `../../common` is the same string in every file and does not
drift. Everything deeper is resolved here.

REPO is found by walking up until a directory contains `Project.toml`, NOT by counting
directory levels. That is the whole point: the 2026-11-30 reorganization moved
the studies out from under a `research-new/` parent, and every hardcoded
`os.path.join(STUDY, "..", "..", "..")` in the project silently started resolving one
level above the repo. A search for a marker file cannot break that way.
"""
import os

__all__ = ["REPO", "STUDIES", "DATA", "METRICS", "NOTES", "TOOLS",
           "study", "run", "repo_root"]


def repo_root(start=None):
    """Nearest ancestor of `start` containing Project.toml. Raises if there is none."""
    p = os.path.abspath(start or __file__)
    if os.path.isfile(p):
        p = os.path.dirname(p)
    while True:
        if os.path.isfile(os.path.join(p, "Project.toml")):
            return p
        parent = os.path.dirname(p)
        if parent == p:
            raise RuntimeError(
                "no Project.toml in any ancestor of %r -- paths.py is not inside the repo"
                % (start or __file__))
        p = parent


REPO = repo_root()
STUDIES = os.path.join(REPO, "studies")
DATA = os.path.join(REPO, "data")
METRICS = os.path.join(REPO, "metrics")
NOTES = os.path.join(REPO, "notes")
TOOLS = os.path.join(REPO, "tools")


def study(*parts):
    """A path inside studies/, e.g. study("q2_critical_gain", "v3", "results")."""
    return os.path.join(STUDIES, *parts)


def run(*parts):
    """A finished run directory, e.g. run("q2_critical_gain", "v3", "results", RUN_ID).

    Identical to study() today. It exists as a separate name so that the places which
    consume a *run* are greppable -- those are what a study has to be re-pointed at when
    a newer run supersedes an older one, and most of them still hardcode a timestamp.
    """
    return os.path.join(STUDIES, *parts)
