#!/usr/bin/env python3
"""Move a flat figures/ directory into the four-group Q1 figure tree.

`generate_q1_figures` writes this layout directly; this script is for figure directories
produced before that change, and as a repair tool if anything lands flat again.

    figures/dg_M/dg_M512/dg_M512_pr_cov_sb.png        D vs gain at fixed M      (curve per alpha)
    figures/dgM_a/dgM_a2p0/dgM_a2p0_pr_cov_sb.png     D vs gain at fixed alpha  (curve per M)
    figures/dm_GAIN/dm_g_MLE/dm_g_MLE_pr_cov_sb.png   D vs M    at fixed rung
    figures/var_inq/var_inq_g_MLE/prratio_g_MLE.png   PR(:pear)/PR(:cov) at fixed rung

Leaf names can themselves contain underscores (`dm_g_MLE_...`), so the leaf is recovered by
stripping a KNOWN metric suffix, never by splitting on "_".

Usage:
  python3 organize_figures.py <figures_dir> [...]        # move
  python3 organize_figures.py --dry-run <figures_dir>    # show what would move
"""
import os, sys, shutil

# Longest first, so pr_cov_sb is matched before pr_cov.
METRICS = sorted(
    ["pr_cov_sb", "pr_cov", "pr_pear_sb", "pr_pear", "svca_ev_n",
     "svca_slope_full", "svca_slope"],
    key=len, reverse=True,
)

def classify(fname):
    """-> (group, leaf) for a figure filename, or None if it isn't one we place."""
    if not fname.endswith(".png"):
        return None
    stem = fname[:-4]

    if stem.startswith("prratio_"):
        leaf_key = stem[len("prratio_"):]
        return "var_inq", f"var_inq_{leaf_key}"

    for prefix, group in (("dgM_a", "dgM_a"), ("dg_M", "dg_M"), ("dm_", "dm_GAIN")):
        if not stem.startswith(prefix):
            continue
        body = stem[len(prefix):]
        for m in METRICS:                       # strip the metric suffix to recover the leaf
            if body.endswith("_" + m):
                body = body[: -len(m) - 1]
                break
        return group, prefix + body
    return None

def organize(figdir, dry_run=False):
    if not os.path.isdir(figdir):
        print(f"  skip (not a directory): {figdir}")
        return 0, 0
    moved = skipped = 0
    for name in sorted(os.listdir(figdir)):
        src = os.path.join(figdir, name)
        if not os.path.isfile(src):
            continue
        hit = classify(name)
        if hit is None:
            print(f"  ?  unrecognised, left in place: {name}")
            skipped += 1
            continue
        group, leaf = hit
        dst_dir = os.path.join(figdir, group, leaf)
        dst = os.path.join(dst_dir, name)
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        print(f"  {name}  ->  {group}/{leaf}/")
        if not dry_run:
            os.makedirs(dst_dir, exist_ok=True)
            shutil.move(src, dst)
        moved += 1
    return moved, skipped

if __name__ == "__main__":
    args = sys.argv[1:]
    dry = "--dry-run" in args
    dirs = [a for a in args if a != "--dry-run"]
    if not dirs:
        sys.exit(__doc__)
    tm = ts = 0
    for d in dirs:
        print(f"{d}:")
        m, s = organize(d, dry_run=dry)
        tm += m; ts += s
    print(f"\n{'would move' if dry else 'moved'} {tm} figures"
          + (f", left {ts} unrecognised" if ts else ""))
