#!/usr/bin/env python3
"""make_shards.py — split the remaining worklist into cost-balanced shards.

Estimates GPU-hours per pending structure and greedy-packs (LPT) into N
shards so no instance gets stuck with a long tail (the pilot's row-order
split left one instance running 5 h after the other went idle).

    python aws/make_shards.py --shards 2                 # writes aws/shards/shard{0,1}.txt
    python aws/make_shards.py --shards 2 --exact         # build real supercells (needs pymatgen)

Then per instance i:
    ./aws/run_all_gpus.sh --ids-file aws/shards/shard<i>.txt

Skips anything already done (*.json) or failed (*.failed) in the ledger, so
the pilot's 20 never re-run. Structures without a CIF are skipped and listed.
"""
import os, sys, csv, glob, argparse

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "data", "features", "md_runs")
WORKLIST = os.path.join(BASE, "data", "features", "md_worklist.csv")
CIF_DIRS = ["data/raw/test_cifs/test_randomized_cifs",
            "data/raw/train_cifs/train_randomized_cifs",
            "data/cifs/training", "data/raw/cifs"]
MS_PER_ATOM_STEP = 0.35        # measured A10G fp32 (plain kernels — conservative)
FLOOR_MS = 60.0
STEPS = 4 * 55.0 * 1000 / 2.0  # 4 temps x (5+50) ps @ 2 fs


def cif_index():
    idx = {}
    for dd in CIF_DIRS:
        for p in glob.glob(os.path.join(BASE, dd, "*.cif")):
            idx.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    return idx


def est_hours(n_atoms):
    return max(n_atoms * MS_PER_ATOM_STEP, FLOOR_MS) * STEPS / 3.6e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--exact", action="store_true",
                    help="build the real MD supercell per structure for exact "
                         "atom counts (needs pymatgen; run on an instance)")
    ap.add_argument("--max-atoms", type=int, default=400)
    ap.add_argument("--min-len", type=float, default=10.0)
    args = ap.parse_args()

    with open(WORKLIST, newline="") as f:
        rows = list(csv.DictReader(f))
    cifs = cif_index()

    excl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "shards", "excluded.txt")
    excluded = set()
    if os.path.exists(excl_path):
        with open(excl_path) as f:
            excluded = {ln.strip() for ln in f
                        if ln.strip() and not ln.startswith("#")}

    pending, skipped = [], []
    for w in rows:
        sid = w["id"]
        if sid in excluded:
            continue                                     # method-inapplicable
        if os.path.exists(os.path.join(RUNS, sid + ".json")):
            continue                                     # already done
        if os.path.exists(os.path.join(RUNS, sid + ".failed")):
            continue                                     # known-failed: exclude
        if sid not in cifs:
            skipped.append(sid)
            continue
        if args.exact:
            sys.path.insert(0, BASE)
            from pymatgen.io.cif import CifParser
            from mlip_md_pilot import to_md_atoms
            try:
                atoms, _ = to_md_atoms(
                    CifParser(cifs[sid]).get_structures(primitive=False)[0],
                    min_len=args.min_len, max_atoms=args.max_atoms)
                n = len(atoms)
            except Exception:
                skipped.append(sid)
                continue
        else:
            # heuristic: worklist primitive-cell n_atoms, scaled to the MD cell.
            # Disordered cells expand up to 6x for occupancies then ~min_len
            # supercell; 4x median primitive->MD ratio observed in the pilot.
            n = min(max(int(float(w.get("n_atoms") or 100) * 4), 100), 1200)
        pending.append((sid, w.get("composition", "?"), n, est_hours(n)))

    # LPT greedy: biggest first into the currently-lightest shard
    pending.sort(key=lambda x: -x[3])
    shards = [{"ids": [], "hours": 0.0} for _ in range(args.shards)]
    for sid, comp, n, h in pending:
        s = min(shards, key=lambda s: s["hours"])
        s["ids"].append((sid, comp, n, h))
        s["hours"] += h

    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shards")
    os.makedirs(outdir, exist_ok=True)
    mode = "exact" if args.exact else "heuristic"
    for i, s in enumerate(shards):
        path = os.path.join(outdir, f"shard{i}.txt")
        with open(path, "w") as f:
            f.write(f"# shard {i}: {len(s['ids'])} structures, "
                    f"~{s['hours']:.0f} GPU-h ({mode} estimate)\n")
            for sid, comp, n, h in s["ids"]:
                f.write(f"{sid}\n")
        print(f"shard{i}.txt  {len(s['ids']):>3} structures  ~{s['hours']:.0f} GPU-h "
              f"-> ~{s['hours']/4:.1f} h wall on 4 GPUs")
    if excluded:
        print(f"excluded (method-inapplicable, aws/shards/excluded.txt): "
              f"{len(excluded)}: {', '.join(sorted(excluded))}")
    if skipped:
        print(f"skipped (no CIF or unbuildable): {len(skipped)}: {', '.join(skipped[:12])}"
              + (" ..." if len(skipped) > 12 else ""))
    print(f"\ntotal pending: {len(pending)} structures, "
          f"~{sum(s['hours'] for s in shards):.0f} GPU-h ({mode})")


if __name__ == "__main__":
    main()
