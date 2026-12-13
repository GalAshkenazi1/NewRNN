#!/usr/bin/env python3
"""Build or extend results/log.json, the ledger of every run that wrote into results/.

    python3 research/tools/build_log.py            # backfill from what is on disk
    python3 research/tools/build_log.py --check    # verify, write nothing

WHY THIS IS BACKFILLED AND NOT HAND-WRITTEN. Every finished run already records most of
what the ledger needs -- metric sets carry manifest.json with git_sha and timestamps,
landmark runs carry state.json and config.json, and the run id is the directory name. The
one field no file holds is what the run was FOR, so backfilled entries get
`"description": null` rather than a guess. New runs fill it from a required --note flag.

Written via write-temp-then-rename so a crash mid-write cannot truncate the ledger.
"""
import argparse, json, os, sys, datetime

HERE = os.path.dirname(os.path.abspath(__file__))


def repo_root():
    p = HERE
    while p != os.path.dirname(p):
        if os.path.isfile(os.path.join(p, "Project.toml")):
            return p
        p = os.path.dirname(p)
    raise RuntimeError("no Project.toml above %s" % HERE)


REPO = repo_root()
RESULTS = os.path.join(REPO, "results")


def rel(p):
    return os.path.relpath(p, REPO)


def read_json(p):
    try:
        with open(p) as fh:
            return json.load(fh)
    except Exception:
        return {}


def entries():
    out = []

    # --- landmark runs: results/landmarks/<corpus>/<family>/<run id>/
    base = os.path.join(RESULTS, "landmarks")
    for corpus in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        cdir = os.path.join(base, corpus)
        if not os.path.isdir(cdir):
            continue
        for fam in sorted(os.listdir(cdir)):
            fdir = os.path.join(cdir, fam)
            if not os.path.isdir(fdir):
                continue
            for run in sorted(os.listdir(fdir)):
                rdir = os.path.join(fdir, run)
                units = os.path.join(rdir, "units.csv")
                if not os.path.isfile(units):
                    continue
                cfg = read_json(os.path.join(rdir, "config.json"))
                meta = read_json(os.path.join(rdir, "family.json"))
                n = sum(1 for _ in open(units)) - 1
                out.append(dict(
                    id=run, stage="landmarks", corpus=corpus,
                    started=cfg.get("started") or stamp_from(run),
                    description=None,
                    command=None,
                    outputs=[rel(rdir)],
                    produced={"units": n,
                              "family": meta.get("family", fam),
                              "params": meta.get("params")},
                    git_sha=cfg.get("git_sha"), status="ok"))

    # --- metric sets: results/metrics/<corpus>/<set>/
    base = os.path.join(RESULTS, "metrics")
    for corpus in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        cdir = os.path.join(base, corpus)
        if not os.path.isdir(cdir):
            continue
        for s in sorted(os.listdir(cdir)):
            sdir = os.path.join(cdir, s)
            man = os.path.join(sdir, "manifest.json")
            val = os.path.join(sdir, "values.csv")
            if not os.path.isfile(val):
                continue
            m = read_json(man)
            n = sum(1 for _ in open(val)) - 1
            out.append(dict(
                id="%s/%s" % (corpus, s), stage="metrics", corpus=corpus,
                started=m.get("when") or m.get("started"),
                description=None,
                command=None,
                outputs=[rel(sdir)],
                produced={"rows": n, "m_grid": m.get("m_grid"),
                          "metrics": sorted((m.get("metrics") or {}).keys()) or None},
                git_sha=m.get("git_sha"), status="ok"))

    # --- recorded corpora: results/data/<corpus>/index.csv
    base = os.path.join(RESULTS, "data")
    for corpus in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        idx = os.path.join(base, corpus, "index.csv")
        if not os.path.isfile(idx):
            continue
        n = sum(1 for _ in open(idx)) - 1
        npz = sum(len([f for f in fs if f.endswith(".npz")])
                  for _, _, fs in os.walk(os.path.join(base, corpus)))
        out.append(dict(
            id=corpus, stage="recordings", corpus=corpus, started=None,
            description=None, command=None,
            outputs=[rel(os.path.join(base, corpus))],
            produced={"recordings": n, "trajectories_present": npz},
            git_sha=None, status="ok"))

    return sorted(out, key=lambda e: (e["corpus"], e["stage"], str(e["id"])))


def stamp_from(run_id):
    for tok in run_id.replace("_", " ").split():
        if len(tok) == 15 and tok[8] == "T":
            try:
                return datetime.datetime.strptime(tok, "%Y%m%dT%H%M%S").isoformat()
            except ValueError:
                pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    es = entries()
    path = os.path.join(RESULTS, "log.json")

    bad = [e for e in es for p in e["outputs"] if not os.path.exists(os.path.join(REPO, p))]
    if bad:
        print("FAIL: %d entries name an output that does not exist" % len(bad))
        return 1

    by = {}
    for e in es:
        by[e["stage"]] = by.get(e["stage"], 0) + 1
    print("%d entries: %s" % (len(es), ", ".join("%s %d" % kv for kv in sorted(by.items()))))
    print("entries without a description (backfilled): %d"
          % sum(1 for e in es if not e["description"]))

    if a.check:
        if not os.path.isfile(path):
            print("FAIL: %s does not exist" % rel(path)); return 1
        json.load(open(path))
        print("OK: %s parses" % rel(path))
        return 0

    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(es, fh, indent=2)
        fh.write("\n")
    os.replace(tmp, path)
    print("wrote " + rel(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
