#!/usr/bin/env python3
"""Combine metrics.csv from several Q1 sweeps into one analysable "conj" dataset.

Two runs are only combinable if every config field that affects a measured value is identical --
otherwise concatenating them silently mixes incomparable numbers. This refuses to combine unless
that holds, listing the offending fields.

Output goes under results/conj/ (conjoined datasets), keeping it separate from results/sweeps/
(one directory per simulated run). A bare name is resolved against results/conj/; an explicit
path containing a separator is used as given.

Usage:
  python3 combine_runs.py <name|out_dir> <sweep_dir> <sweep_dir> [...]

Example:
  python3 combine_runs.py a1-a2 results/sweeps/q1_2026... results/sweeps/q1gap_2026...
    -> results/conj/a1-a2/
"""
import json, csv, os, sys, shutil

RESULTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
CONJ_ROOT    = os.path.join(RESULTS_ROOT, "conj")
SWEEPS_ROOT  = os.path.join(RESULTS_ROOT, "sweeps")

def resolve_out(name):
    """A bare name lands in results/conj/; anything with a separator is taken literally."""
    return name if os.sep in name else os.path.join(CONJ_ROOT, name)

# Fields allowed to differ between runs. Everything else must match exactly.
EXEMPT = {"alphas",          # the whole point: each run covers a different slice
          "output_root",     # path, not a measurement
          }

def load_cfg(d):
    with open(os.path.join(d, "config.json")) as f:
        return json.load(f)

def main(out_dir, run_dirs):
    if len(run_dirs) < 2:
        sys.exit("need at least two run dirs")
    cfgs = [load_cfg(d) for d in run_dirs]
    base = cfgs[0]["config"]

    bad = []
    for d, c in zip(run_dirs[1:], cfgs[1:]):
        cc = c["config"]
        for k in sorted(set(base) | set(cc)):
            if k in EXEMPT:
                continue
            if base.get(k) != cc.get(k):
                bad.append(f"  {k}: {run_dirs[0]} = {base.get(k)!r}  vs  {d} = {cc.get(k)!r}")
    if bad:
        print("REFUSING to combine — these config fields differ:", file=sys.stderr)
        print("\n".join(bad), file=sys.stderr)
        sys.exit(1)

    # Concatenate metrics.csv, keyed so a repeated (alpha, realization, gain_index, M, repeat)
    # cannot be double-counted if runs overlap.
    KEY = ("alpha", "realization", "gain_index", "M", "repeat")
    rows, seen, header, dupes = [], set(), None, 0
    per_run = {}
    for d in run_dirs:
        p = os.path.join(d, "metrics.csv")
        with open(p, newline="") as f:
            rd = csv.DictReader(f)
            if header is None:
                header = rd.fieldnames
            elif rd.fieldnames != header:
                sys.exit(f"metrics.csv column mismatch in {d}")
            n = 0
            for r in rd:
                k = tuple(r[c] for c in KEY)
                if k in seen:
                    dupes += 1
                    continue
                seen.add(k); rows.append(r); n += 1
            per_run[d] = n

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header); w.writeheader(); w.writerows(rows)

    alphas = sorted({float(r["alpha"]) for r in rows})
    merged = dict(cfgs[0]); merged["config"] = dict(base); merged["config"]["alphas"] = alphas
    merged["combined_from"] = [{"run": d, "rows_taken": per_run[d]} for d in run_dirs]
    merged["note"] = ("Combined run: metrics.csv concatenated from the runs listed in "
                      "combined_from. All config fields except alphas/output_root verified "
                      "identical. Duplicate (alpha,realization,gain_index,M,repeat) keys dropped.")
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(merged, f, indent=2)

    print(f"combined -> {out_dir}")
    for d, n in per_run.items():
        print(f"  {n:7d} rows from {d}")
    if dupes:
        print(f"  {dupes:7d} duplicate rows dropped (runs overlapped)")
    print(f"  {len(rows):7d} rows total, alphas = {alphas}")

if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(resolve_out(sys.argv[1]), sys.argv[2:])
