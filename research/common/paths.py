"""Where everything lives. Import this instead of counting `..` to the repo root.

    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "common"))
    from paths import REPO, RESULTS, data, metrics, landmarks, plots, pcs

REPO is found by walking up until a directory contains `Project.toml`, NOT by counting
directory levels. That is the whole point: this repo has now been reorganized twice, and
every hardcoded `os.path.join(X, "..", "..", "..")` silently started resolving to the wrong
place each time. A search for a marker file cannot break that way.

THE THREE TOP-LEVEL TREES, which are also the agent contract:

    packages/   the simulation package. Changing it changes what the numbers mean.
    research/   the code that drives it: pipeline stages and per-question studies.
    results/    everything measured. Never hand-edited.

TRAJECTORIES. `results/<corpus>/data/` holds the recordings, with index.csv and every
per-recording config.json tracked and the trajectory .npz ignored. A machine that keeps the
bulk on another volume sets $HEAVYRNN_DATA, and DATA_ROOT follows it; index.csv stores the
relative path, the seed and the sha256 either way, so a recording is identifiable whether
or not its bytes are present locally.
"""
import os

__all__ = ["REPO", "PACKAGES", "RESEARCH", "RESULTS", "NOTES", "DATA_ROOT",
           "CORPORA", "data", "landmarks", "metrics", "pcs", "plots",
           "study", "studies", "pipeline", "repo_root"]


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


REPO     = repo_root()
PACKAGES = os.path.join(REPO, "packages")
RESEARCH = os.path.join(REPO, "research")
RESULTS  = os.path.join(REPO, "results")
NOTES    = os.path.join(REPO, "notes")

# Where trajectory .npz actually live. Defaults to inside results/, overridable per machine.
# Where trajectory .npz live. Normally results/<corpus>/data; $HEAVYRNN_DATA names a
# directory OF CORPORA on another volume, so `data(c)` becomes $HEAVYRNN_DATA/<c>.
DATA_ROOT = os.environ.get("HEAVYRNN_DATA")

CORPORA = ("levy_n2000", "levy_n3000", "families_n3025", "spatial_n625")


def data(corpus, *parts):
    """results/<corpus>/data/... — index.csv and the recording tree."""
    if DATA_ROOT:
        return os.path.join(DATA_ROOT, corpus, *parts)
    return os.path.join(RESULTS, corpus, "data", *parts)


def landmarks(corpus, *parts):
    """results/<corpus>/landmarks/... — units.csv, the g*_eig / g*_MLE tables."""
    return os.path.join(RESULTS, corpus, "landmarks", *parts)


def metrics(corpus, *parts):
    """results/<corpus>/metrics/<set>/values.csv"""
    return os.path.join(RESULTS, corpus, "metrics", *parts)


def pcs(corpus, *parts):
    """results/<corpus>/pcs/ — pcs_index.csv and scores/*.npz"""
    return os.path.join(RESULTS, corpus, "pcs", *parts)


def plots(corpus, *parts):
    """results/<corpus>/plots/<topic>/ — figures. The only tree a figure may write to."""
    return os.path.join(RESULTS, corpus, "plots", *parts)


def study(name, *parts):
    """research/studies/<name>/... (closed ones are under research/studies/closed/)."""
    return os.path.join(RESEARCH, "studies", name, *parts)


def pipeline(stage, *parts):
    """research/pipeline/<stage>/... — stage is landmarks|recordings|metrics|plots."""
    return os.path.join(RESEARCH, "pipeline", stage, *parts)


# ---------------------------------------------------------------------------
# Back-compatible names for the nine CLOSED studies. Their code is frozen -- the
# findings are recorded and nothing re-runs them routinely -- so rewriting each
# call site would be churn with no reader. These keep them importable, pointed
# at where their outputs now live.
#
# DATA used to mean "the one data/ directory". There are three corpora now and no
# single default is right, so it resolves to the corpus root and the caller picks.
DATA = RESULTS          # corpora are the top level now; DATA/<corpus>/data
STUDIES = os.path.join(RESEARCH, "studies")
METRICS = RESULTS       # METRICS/<corpus>/metrics
TOOLS = os.path.join(RESEARCH, "tools")


def run(*parts):
    """A finished run directory under results/."""
    return os.path.join(RESULTS, *parts)


def studies(name, *parts):
    """results/studies/<name>/ — output that belongs to a QUESTION, not to a corpus."""
    return os.path.join(RESULTS, "studies", name, *parts)
