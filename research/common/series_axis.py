#!/usr/bin/env python3
"""The SERIES AXIS: what distinguishes one panel/curve from the next.

Every plotting script in this directory was written against one corpus, in which the only
thing that varied between networks was the tail index, so `alpha` was hard-coded as the
series axis -- the panel rows, the x of the "D against series" figures, the 3D surface's
x, the per-figure filename. The weight-families corpus varies the weight LAW instead and
has no alpha at all (`results/<corpus>/data/index.csv` carries `family` + `family_param`; `alpha` is empty).

This module is the one place that knows which it is. A script asks for an axis, gets back
a numeric key per row plus the strings to label it with, and is otherwise unchanged -- so
the family figures are the same figures, drawn from the same code, with a different axis.

    AX = axis_from_args(args)          # --axis alpha (default) | family
    rows = [r for r in rows if AX.key(r) is not None]
    v = AX.key(row)                    # float, sortable: 1.0..2.0, or 0/1/2 per family
    AX.label(v)                        # "$\\alpha$ = 1.5"      "signed log-normal"
    AX.tick(v)                         # "1.5"                  "signed\\nlog-normal"
    AX.slug(v)                         # "alpha_1p5"            "lognormal"

WHY A FLOAT KEY and not the family name. Sorting, `set_xticks`, the jitter offsets in the
3D scatter and the band interpolation in `fig_d_of_alpha` are all numeric. Handing the
family a position on the same numeric line keeps every one of them working untouched; only
the strings differ. The ORDER of the codes is the order families are listed here, which is
increasing structure: unstructured first, then the two spatial sums.

NOTE ON THE FAMILY AXIS AND LINES BETWEEN POINTS. alpha is a continuous parameter and a
line across it means something. The three families are categorical, and the line drawn
between them in the "at the landmark rung" figures does NOT mean an interpolation exists.
It is kept because these figures are deliberate replicas of the alpha ones; read the three
markers, not the segments joining them.
"""
import csv
import os
import sys

def _research_common():
    """research/common/, found by walking up to the Project.toml that marks the repo root.

    Counting `..` is what broke on both previous reorganizations: the hop is different for
    a pipeline stage, an active study and a closed one, and a file that moves one level
    starts importing from somewhere that happens to exist. A marker search cannot drift.
    """
    import os as _os
    p = _os.path.dirname(_os.path.abspath(__file__))
    while p != _os.path.dirname(p):
        if _os.path.isfile(_os.path.join(p, "Project.toml")):
            return _os.path.join(p, "research", "common")
        p = _os.path.dirname(p)
    raise RuntimeError("no Project.toml above %s" % __file__)
sys.path.insert(0, _research_common())   # see research/common/paths.py
from paths import DATA  # noqa: E402

# ((index.csv `family`, alpha-or-None), long label, tick label, filename slug), in
# display order. The alpha slot is None for everything that has no alpha, and pins the
# exact tail index for the one series that is drawn out of the Levy corpus.
FAMILIES = [
    (("lognormal", None),              "signed log-normal",    "signed\nlog-normal",    "lognormal"),
    (("gauss_plus_spatial", None),     "Gaussian + spatial",   "Gaussian\n+ spatial",   "gauss_plus_spatial"),
    (("lognormal_plus_spatial", None), "log-normal + spatial", "log-normal\n+ spatial", "lognormal_plus_spatial"),
]

# The QUAD axis: the two unstructured bases next to their spatial twins, in that order,
# so each base sits directly above the version of itself that has structure added.
#
# IT SPANS BOTH CORPORA, which the family axis deliberately does not, and the Gaussian
# row comes out of the LEVY corpus. That is not a substitution: a symmetric alpha-stable
# law at alpha = 2 IS a Gaussian. The two samplers differ only by a factor sqrt(2) in
# scale, and the gain ladder is built from each network's own landmarks, so the factor
# divides out -- which is exactly what the Gaussian landmark run R1 was there to test,
# and it reproduced the alpha = 2 ratio. There is no recorded `gauss` family because
# there did not need to be one.
#
# The consequence to keep in mind: the Gaussian row is N = 3000 and the other three are
# N = 3025 (55 x 55, the sheet the spatial kernel needs). `n_text` reports the range
# rather than one number, and no figure on this axis should claim a single N.
QUAD = [
    (("levy", 2.0),                    "Gaussian",             "Gaussian",              "gauss"),
    (("gauss_plus_spatial", None),     "Gaussian + spatial",   "Gaussian\n+ spatial",   "gauss_plus_spatial"),
    (("lognormal", None),              "signed log-normal",    "signed\nlog-normal",    "lognormal"),
    (("lognormal_plus_spatial", None), "log-normal + spatial", "log-normal\n+ spatial", "lognormal_plus_spatial"),
]

KINDS = {"family": FAMILIES, "quad": QUAD}

_INDEX = None


def _index():
    """rec_id -> the whole index row. Loaded once; every axis needs the same join."""
    global _INDEX
    if _INDEX is None:
        with open(os.path.join(DATA, "index.csv")) as fh:
            _INDEX = {r["rec_id"]: r for r in csv.DictReader(fh)}
    return _INDEX


class Axis:
    """One series axis. `kind` is "alpha" or "family"."""

    def __init__(self, kind):
        if kind != "alpha" and kind not in KINDS:
            raise SystemExit("--axis must be alpha, %s (got %r)"
                             % (" or ".join(sorted(KINDS)), kind))
        self.kind = kind
        if kind != "alpha":
            table = KINDS[kind]
            self._code = {f[0]: float(i) for i, f in enumerate(table)}
            self._long = {float(i): f[1] for i, f in enumerate(table)}
            self._tick = {float(i): f[2] for i, f in enumerate(table)}
            self._slug = {float(i): f[3] for i, f in enumerate(table)}

    # -- the key -------------------------------------------------------------
    def key(self, row):
        """The series value of a values.csv / pcs_index.csv row, or None to drop it.

        Dropping is how the two corpora are kept apart: they share `results/<corpus>/data/index.csv` and a
        values.csv may hold either, so an alpha axis returns None on a family recording
        and a family axis returns None on a Levy one. No script needs its own filter.
        """
        if self.kind == "alpha":
            a = row.get("alpha", "")
            if a in ("", "NaN", None):
                return None
            return float(a)
        r = _index().get(row["rec_id"])
        if r is None:
            return None
        a = r.get("alpha", "")
        return self._code.get((r["family"],
                               None if a in ("", "NaN", None) else float(a)))

    # -- the strings ---------------------------------------------------------
    @property
    def name(self):
        return r"stability index  $\alpha$" if self.kind == "alpha" else "weight family"

    @property
    def short(self):
        return r"$\alpha$" if self.kind == "alpha" else "family"

    @property
    def word(self):
        """Plain text, for running prose. Mathtext inside a sentence sets in a different
        face and reads as a different size, so captions take this and axes take `short`."""
        return "\u03b1" if self.kind == "alpha" else "family"

    def label(self, v):
        """Long form, for a panel title or a row header."""
        return (r"$\alpha$ = %g" % v) if self.kind == "alpha" else self._long[v]

    def tick(self, v):
        """Short form for an axis tick. May contain a newline on the family axis."""
        return ("%g" % v) if self.kind == "alpha" else self._tick[v]

    def slug(self, v):
        """Filename token."""
        return (("alpha_%g" % v).replace(".", "p")) if self.kind == "alpha" \
            else self._slug[v]

    # -- corpus facts --------------------------------------------------------
    def _Ns(self):
        """Every network size this axis draws on, ascending, read from the index rather
        than assumed. The corpora differ -- 3000 against 3025 (55 x 55) -- and the figure
        titles say so, so the number is looked up instead of written into the captions."""
        return sorted({int(r["N"]) for r in _index().values()
                       if self.key(r) is not None})

    def N(self, rows=None):
        """The largest network size on this axis. Single-corpus axes have only one."""
        Ns = self._Ns()
        return max(Ns) if Ns else 0

    @property
    def n_text(self):
        """`N` for a caption. A range when the axis spans corpora of different sizes --
        writing one number there would be a quiet lie about three quarters of the rows."""
        Ns = self._Ns()
        if not Ns:
            return "0"
        return str(Ns[0]) if len(Ns) == 1 else "%d\u2013%d" % (Ns[0], Ns[-1])

    def values(self, rows):
        """The sorted series values actually present in `rows`."""
        return sorted({v for v in (self.key(r) for r in rows) if v is not None})


def add_axis_arg(ap):
    ap.add_argument("--axis", default="alpha", choices=["alpha", "family", "quad"],
                    help="series axis: alpha (the Levy corpus), family (the "
                         "weight-families corpus), or quad (the two bases and their "
                         "spatial twins, across both corpora)")


def axis_from_args(args):
    return Axis(args.axis)
