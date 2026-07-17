#!/usr/bin/env python3
"""cueq_ab_benchmark.py — measure plain vs cuEquivariance MACE-MD throughput
on this instance's GPU 0, using a real worklist structure.

Run AFTER the shard drains (do not steal GPU time from live workers):
    source ~/mlip-venv/bin/activate
    pip install cuequivariance cuequivariance-torch cuequivariance-ops-torch-cu12
    python ~/ionic_conductivity/aws/cueq_ab_benchmark.py

Posts the measured speedup to Discord and prints it. The result calibrates
the full-run cost estimate (see RUNBOOK "Speedups queued for FUTURE runs").
"""
import os, sys, time, argparse

BASE = os.path.expanduser("~/ionic_conductivity")
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "aws"))


def bench(calc, atoms0, steps):
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    atoms = atoms0.copy()
    atoms.calc = calc
    MaxwellBoltzmannDistribution(atoms, temperature_K=800)
    dyn = Langevin(atoms, timestep=2.0 * units.fs, temperature_K=800,
                   friction=0.01 / units.fs)
    dyn.run(10)                                   # warmup / JIT / autotune
    t0 = time.time()
    dyn.run(steps)
    return (time.time() - t0) / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="ywe", help="worklist structure id to time")
    ap.add_argument("--steps", type=int, default=100)
    args = ap.parse_args()

    from pymatgen.io.cif import CifParser
    from mace.calculators import mace_mp
    from mlip_md_pilot import to_md_atoms
    from md_queue_runner import build_cif_index, notify

    cifs = build_cif_index()
    atoms, _ = to_md_atoms(CifParser(cifs[args.id]).get_structures(primitive=False)[0])
    print(f"benchmark structure {args.id}: {len(atoms)} atoms, {args.steps} timed steps")

    res = {}
    for label, kw in [("plain", {}), ("cueq", {"enable_cueq": True})]:
        try:
            calc = mace_mp(model="medium", dispersion=False,
                           default_dtype="float32", device="cuda", **kw)
            res[label] = bench(calc, atoms, args.steps)
            print(f"  {label}: {res[label]*1000:.0f} ms/step")
        except Exception as e:
            print(f"  {label}: FAILED — {type(e).__name__}: {str(e)[:120]}")

    if "plain" in res and "cueq" in res:
        sp = res["plain"] / res["cueq"]
        print(f"  speedup: {sp:.2f}x")
        notify(embed={
            "title": f"🧪 cuEquivariance A/B — {sp:.2f}× speedup",
            "color": 0x9B59B6,
            "fields": [
                {"name": "plain", "value": f"{res['plain']*1000:.0f} ms/step", "inline": True},
                {"name": "cueq", "value": f"{res['cueq']*1000:.0f} ms/step", "inline": True},
                {"name": "structure", "value": f"{args.id} ({len(atoms)} atoms)", "inline": True},
            ],
            "footer": {"text": "A10G fp32, MACE-MP-0 medium — calibrates full-run estimate"},
        })


if __name__ == "__main__":
    main()
