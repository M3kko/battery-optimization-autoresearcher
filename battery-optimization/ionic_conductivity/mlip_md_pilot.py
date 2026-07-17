#!/usr/bin/env python3
"""mlip_md_pilot.py — MLIP molecular dynamics -> Eₐ, D₀, σ(300K) for Li conductors.

The Layer-0 workhorse. Runs MACE-MP-0 (a pretrained universal potential) molecular
dynamics at several temperatures, extracts the Li self-diffusivity D(T) from the
mean-squared displacement, Arrhenius-fits to get the activation energy Eₐ AND the
prefactor D₀, then converts to conductivity via Nernst-Einstein. Works on
disordered/doped supercells — the structures BVSE cannot touch.

PILOT MODE (default): runs the built-in validation set of well-characterised
conductors and prints extracted Eₐ vs literature. If the pipeline reproduces
LLZO ~0.30 eV / LGPS ~0.25 eV, it's trustworthy and we scale to md_worklist.csv.

REQUIREMENTS (GPU strongly recommended — MACE is a neural net):
    pip install mace-torch ase
    # a CUDA GPU; on CPU it runs but ~10-50x slower
USAGE:
    python mlip_md_pilot.py                      # validation set
    python mlip_md_pilot.py --cif path/to.cif    # one structure
    python mlip_md_pilot.py --worklist           # full data/features/md_worklist.csv
    python mlip_md_pilot.py --device cpu --quick  # tiny smoke run (not physical)
"""
import os, sys, argparse, warnings
import numpy as np

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))

# literature Eₐ (eV) and σ(300K, S/cm) for the validation set — order-of-magnitude anchors
VALIDATION = {
    "Li7La3Zr2O12":  dict(name="LLZO (garnet)",      Ea=0.30, sigma=3e-4),
    "Li10GeP2S12":   dict(name="LGPS",               Ea=0.25, sigma=1.2e-2),
    "Li6PS5Cl":      dict(name="argyrodite",         Ea=0.33, sigma=1e-3),
    "Li3YCl6":       dict(name="halide",             Ea=0.40, sigma=5e-4),
    "Li3InCl6":      dict(name="halide",             Ea=0.35, sigma=1e-3),
}

KB_eV = 8.617333e-5      # eV/K
E_CHG = 1.602176634e-19  # C
KB_SI = 1.380649e-23     # J/K


# ─────────────────────────── structure prep ──────────────────────────────────
def _near_cubic(abc, mult):
    """Distribute integer `mult` across 3 axes, scaling the shortest first."""
    reps = [1, 1, 1]
    f, factors, d = mult, [], 2
    while f > 1:
        while f % d == 0:
            factors.append(d); f //= d
        d += 1
        if d * d > f and f > 1:
            factors.append(f); break
    for fac in sorted(factors, reverse=True):
        i = int(np.argmin([abc[k] * reps[k] for k in range(3)]))
        reps[i] *= fac
    return reps


def to_md_atoms(structure, min_len=10.0, max_atoms=400, seed=0):
    """pymatgen Structure -> ASE Atoms MD supercell.

    Disordered structures are turned into a RANDOM ordered approximant (SQS-like):
    scale to an integer-occupancy supercell, then randomly assign species/vacancies
    per disordered site-group. (Production should use a proper SQS via icet/ATAT;
    this is a fast deterministic stand-in for the pilot.)"""
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    from collections import defaultdict

    if structure.is_ordered:
        base = structure
    else:
        rng = np.random.default_rng(seed)
        occs = [float(o) for site in structure for o in site.species.values()]
        mult = next((k for k in range(1, 7) if all(abs(o * k - round(o * k)) < 0.1 for o in occs)), 6)
        sup = structure.copy(); sup.make_supercell(_near_cubic(structure.lattice.abc, mult))
        groups = defaultdict(list)
        for i, site in enumerate(sup):
            sig = tuple(sorted((str(s), round(float(o), 3)) for s, o in site.species.items()))
            groups[sig].append(i)
        assign = {}
        for sig, idxs in groups.items():
            if len(sig) == 1 and abs(sig[0][1] - 1.0) < 1e-6:        # fully occupied
                for i in idxs:
                    assign[i] = sig[0][0]
                continue
            n = len(idxs)
            pool = []
            for sp, occ in sup[idxs[0]].species.items():
                pool += [str(sp)] * round(float(occ) * n)
            pool += [None] * (n - len(pool))                          # remainder = vacancies
            order = list(idxs); rng.shuffle(order)
            for i, sp in zip(order, pool[:n]):
                assign[i] = sp
        species, coords = [], []
        for i, site in enumerate(sup):
            if assign.get(i) is not None:
                species.append(assign[i]); coords.append(site.frac_coords)
        base = Structure(sup.lattice, species, coords)

    abc = np.array(base.lattice.abc)
    reps = np.maximum(1, np.ceil(min_len / abc).astype(int))
    while np.prod(reps) * len(base) > max_atoms and reps.max() > 1:
        reps[reps.argmax()] -= 1
    base = base * reps
    return AseAtomsAdaptor.get_atoms(base), reps


# ─────────────────────────── MD + diffusivity ────────────────────────────────
def diffusivity_at_T(atoms, calc, T, timestep_fs=2.0, equil_ps=5.0, prod_ps=50.0,
                     sample_every=20):
    """NVT MD at temperature T; return Li self-diffusivity D (cm^2/s) and MSD slope R^2."""
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    atoms = atoms.copy(); atoms.calc = calc
    MaxwellBoltzmannDistribution(atoms, temperature_K=T)
    dyn = Langevin(atoms, timestep=timestep_fs * units.fs, temperature_K=T,
                   friction=0.01 / units.fs)
    dyn.run(int(equil_ps * 1000 / timestep_fs))                      # equilibrate

    li = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "Li"]
    r0 = atoms.get_positions()[li].copy()
    t_list, msd_list = [], []

    def sample():
        disp = atoms.get_positions()[li] - r0                       # ASE MD positions are unwrapped
        msd_list.append(np.mean(np.sum(disp**2, axis=1)))           # Å^2
        t_list.append(dyn.get_time() / units.fs)                    # fs

    dyn.attach(sample, interval=sample_every)
    dyn.run(int(prod_ps * 1000 / timestep_fs))                      # production

    t = np.array(t_list); msd = np.array(msd_list)
    keep = t > t[-1] * 0.2                                          # drop ballistic onset
    A = np.vstack([t[keep], np.ones(keep.sum())]).T
    slope, _ = np.linalg.lstsq(A, msd[keep], rcond=None)[0]         # Å^2 / fs
    pred = A @ np.linalg.lstsq(A, msd[keep], rcond=None)[0]
    ss = 1 - np.sum((msd[keep] - pred)**2) / (np.sum((msd[keep] - msd[keep].mean())**2) + 1e-12)
    D_cm2s = max(slope, 1e-12) / 6.0 * 0.1                          # Å²/fs -> cm²/s (1 Å²/fs = 0.1 cm²/s)
    return D_cm2s, ss


def arrhenius(Ts, Ds):
    """ln D = ln D0 - Ea/(kB T). Returns Ea (eV), D0 (cm^2/s), R^2."""
    x = 1.0 / (KB_eV * np.array(Ts)); y = np.log(np.array(Ds))
    A = np.vstack([-x, np.ones(len(x))]).T
    (Ea, lnD0), *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ np.array([Ea, lnD0])
    r2 = 1 - np.sum((y - pred)**2) / (np.sum((y - y.mean())**2) + 1e-12)
    return Ea, np.exp(lnD0), r2


def nernst_einstein_sigma(D_cm2s, n_li, volume_A3, T=300.0):
    """σ = n e² D / (kB T). D in cm²/s, returns S/cm. Haven ratio assumed 1 (caveat)."""
    n_si = n_li / (volume_A3 * 1e-30)            # 1/m^3
    D_si = D_cm2s * 1e-4                          # cm²/s -> m²/s
    sigma_sm = n_si * E_CHG**2 * D_si / (KB_SI * T)
    return sigma_sm / 100.0                       # S/m -> S/cm


# ─────────────────────────── one structure ───────────────────────────────────
def run_structure(structure, calc, temps, md_kw, max_atoms=400, min_len=10.0, label="",
                  atoms=None):
    if atoms is None:
        atoms, reps = to_md_atoms(structure, min_len=min_len, max_atoms=max_atoms)
    else:
        reps = ("pre", "built")            # supercell supplied by caller (e.g. SQS)
    n_li = atoms.get_chemical_symbols().count("Li")
    vol = atoms.get_volume()
    print(f"    cell {tuple(reps)} -> {len(atoms)} atoms, {n_li} Li, V={vol:.0f} Å³")
    Ds, used_T = [], []
    for T in temps:
        D, r2 = diffusivity_at_T(atoms, calc, T, **md_kw)
        print(f"      T={T:>5}K  D={D:.2e} cm²/s  (MSD R²={r2:.2f})")
        Ds.append(D); used_T.append(T)
    Ea, D0, r2 = arrhenius(used_T, Ds)
    D300 = D0 * np.exp(-Ea / (KB_eV * 300.0))
    sigma300 = nernst_einstein_sigma(D300, n_li, vol, T=300.0)
    return dict(Ea=Ea, D0=D0, arr_r2=r2, sigma300=sigma300, logsigma=np.log10(max(sigma300, 1e-30)))


# ─────────────────────────── drivers ─────────────────────────────────────────
def load_calc(device, model="medium"):
    from mace.calculators import mace_mp
    return mace_mp(model=model, dispersion=False, default_dtype="float64", device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif"); ap.add_argument("--worklist", action="store_true")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--model", default="medium")
    ap.add_argument("--temps", type=int, nargs="+", default=[600, 800, 1000, 1200],
                    help="MD temperatures (K); fewer = cheaper")
    ap.add_argument("--max-atoms", type=int, default=400, dest="max_atoms",
                    help="cap supercell size — keeps big garnets from ballooning")
    ap.add_argument("--min-len", type=float, default=10.0, dest="min_len")
    ap.add_argument("--prod-ps", type=float, default=None, dest="prod_ps",
                    help="production MD length (ps); shorter = cheaper")
    ap.add_argument("--quick", action="store_true", help="tiny non-physical smoke run")
    args = ap.parse_args()

    md_kw = dict(equil_ps=0.1, prod_ps=0.4, sample_every=5) if args.quick \
        else dict(equil_ps=5.0, prod_ps=50.0, sample_every=20)
    if args.prod_ps is not None:
        md_kw['prod_ps'] = args.prod_ps
    rk = dict(max_atoms=args.max_atoms, min_len=args.min_len)

    from pymatgen.core import Composition, Structure
    from pymatgen.io.cif import CifParser
    calc = load_calc(args.device, args.model)

    if args.cif:
        s = CifParser(args.cif).get_structures(primitive=False)[0]
        r = run_structure(s, calc, args.temps, md_kw, label=args.cif, **rk)
        print(f"\n  {args.cif}:  Eₐ={r['Ea']:.3f} eV  D₀={r['D0']:.2e}  "
              f"logσ(300K)={r['logsigma']:.2f}  (Arrhenius R²={r['arr_r2']:.2f})\n")
        return

    if args.worklist:
        import pandas as pd
        wl = pd.read_csv(os.path.join(BASE, 'data', 'features', 'md_worklist.csv'))
        idx = {}
        for dd in ['data/raw/test_cifs/test_randomized_cifs', 'data/raw/train_cifs/train_randomized_cifs',
                   'data/cifs/training', 'data/raw/cifs']:
            import glob
            for p in glob.glob(os.path.join(BASE, dd, '*.cif')):
                idx.setdefault(os.path.splitext(os.path.basename(p))[0], p)
        rows = []
        for _, w in wl.iterrows():
            if w['id'] not in idx:
                continue
            print(f"  {w['id']}  {w['composition']}  ({w['family']})")
            try:
                s = CifParser(idx[w['id']]).get_structures(primitive=False)[0]
                r = run_structure(s, calc, args.temps, md_kw, **rk)
                rows.append({**w.to_dict(), **{k: r[k] for k in ['Ea', 'D0', 'logsigma', 'arr_r2']}})
            except Exception as e:
                print(f"    FAILED: {type(e).__name__}: {str(e)[:60]}")
        pd.DataFrame(rows).to_csv(os.path.join(BASE, 'data', 'features', 'md_results.csv'), index=False)
        print(f"\n  Wrote {len(rows)} results -> data/features/md_results.csv")
        return

    # default: validation set
    print("\n" + "=" * 72)
    print("  MLIP-MD VALIDATION  —  extracted vs literature")
    print("=" * 72)
    print("  %-16s %-14s %7s %7s | %7s %9s" % ("formula", "name", "Ea_md", "Ea_lit", "logσ_md", "logσ_lit"))
    print("-" * 72)
    for formula, ref in VALIDATION.items():
        try:
            from mp_api.client import MPRester
            key = os.environ.get("MP_API_KEY")
            with MPRester(key) as mpr:
                docs = mpr.materials.search(formula=formula, fields=["structure", "entries"])
                docs.sort(key=lambda dd: getattr(next(iter(dd.entries.values()), None),
                                                 "energy_above_hull", 1e9))
                s = docs[0].structure
            r = run_structure(s, calc, args.temps, md_kw, label=formula, **rk)
            print("  %-16s %-14s %7.3f %7.3f | %7.2f %9.2f"
                  % (formula, ref['name'], r['Ea'], ref['Ea'], r['logsigma'], np.log10(ref['sigma'])))
        except Exception as e:
            print("  %-16s %-14s  FAILED: %s" % (formula, ref['name'], str(e)[:34]))
    print("=" * 72)
    print("  PASS if Ea_md within ~0.1 eV and logσ within ~1 of literature.\n")


if __name__ == "__main__":
    main()
