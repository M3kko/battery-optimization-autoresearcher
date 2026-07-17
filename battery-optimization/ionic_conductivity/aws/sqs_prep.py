#!/usr/bin/env python3
"""sqs_prep.py — proper disorder handling for MD supercells.

Pipeline (each step falls back gracefully):
  1. merge_split_sites: collapse partial-occupancy sites closer than ~0.7 Å
     (a double-filled split site — Li–Li at 0.69 Å in ywe — deterministically
     hung MACE's neighbour list in the pilot).
  2. build_sqs_atoms: icet Special Quasirandom Structure over the disordered
     sublattices — best-match to true statistical disorder instead of one
     arbitrary random draw. Vacancies handled as icet species 'X'.
  3. On any failure the caller falls back to mlip_md_pilot.to_md_atoms
     (the pilot's random approximant), so the queue never blocks on icet.

Returns (ase_atoms, method) where method ∈ {"ordered", "sqs"} — the caller
records it in the result JSON for auditability.
"""
import sys
import numpy as np


def merge_split_sites(structure, tol=0.85):
    """Collapse clusters of SAME-species partial-occupancy sites closer than
    tol Å into one site at their centroid (occupancy summed, capped at 1).
    Handles split crystallographic positions (e.g. argyrodite Li 48h pairs
    ~0.7 Å apart) that a random or SQS fill would double-occupy — physically
    impossible and a deterministic neighbour-list hang in the pilot.
    Different-species close contacts are left untouched."""
    from pymatgen.core import Structure
    s = structure
    n = len(s)
    dm = s.distance_matrix
    # union-find over same-species partial sites within tol
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def key(site):
        return tuple(sorted(str(sp) for sp in site.species))

    merged_any = False
    for i in range(n):
        if s[i].is_ordered and abs(sum(s[i].species.values()) - 1) < 1e-6:
            continue
        for j in range(i + 1, n):
            if dm[i][j] < tol and key(s[i]) == key(s[j]):
                pi, pj = find(i), find(j)
                if pi != pj:
                    parent[pj] = pi
                    merged_any = True
    if not merged_any:
        return structure

    from collections import defaultdict
    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(i)
    species, coords = [], []
    for idxs in clusters.values():
        ref = s[idxs[0]].frac_coords
        # centroid via minimum-image deltas relative to the first member
        deltas = []
        for i in idxs:
            d = s[i].frac_coords - ref
            deltas.append(d - np.round(d))
        centroid = ref + np.mean(deltas, axis=0)
        occ = defaultdict(float)
        for i in idxs:
            for sp, o in s[i].species.items():
                occ[str(sp)] += float(o)
        tot = sum(occ.values())
        if tot > 1.0:
            occ = {sp: o / tot for sp, o in occ.items()}
        species.append(dict(occ))
        coords.append(centroid % 1.0)
    return Structure(s.lattice, species, coords)


TARGET_LI = 24          # empirical: every pilot pass had >=24 Li; gwu failed with 8
MAX_ATOMS_LOW_LI = 800  # budget boost for Li-poor cells (cueq is 2.46x up here)


def _supercell_reps(lattice_abc, n_sites, min_len, max_atoms,
                    li_per_cell=0.0, target_li=0):
    abc = np.array(lattice_abc)
    reps = np.maximum(1, np.ceil(min_len / abc).astype(int))
    while np.prod(reps) * n_sites > max_atoms and reps.max() > 1:
        reps[int(np.argmax(reps))] -= 1
    if target_li and li_per_cell > 0:
        # grow the shortest axis until Li statistics suffice or budget is hit
        while np.prod(reps) * li_per_cell < target_li:
            trial = reps.copy()
            trial[int(np.argmin(abc * reps))] += 1
            if np.prod(trial) * n_sites > max_atoms:
                break
            reps = trial
    return [int(r) for r in reps]


def _li_per_cell(structure):
    return sum(float(o) for site in structure
               for sp, o in site.species.items() if str(sp) == "Li")


def _effective_max_atoms(structure, min_len, max_atoms):
    """Li-poor structures get a bigger atom budget so the cell can hold
    TARGET_LI lithiums (the gwu lesson: 8 Li -> R^2 = 0.01)."""
    li = _li_per_cell(structure)
    if li <= 0:
        return max_atoms
    default_cells = max(1, max_atoms // max(len(structure), 1))
    if li * default_cells >= TARGET_LI:
        return max_atoms
    return max(max_atoms, MAX_ATOMS_LOW_LI)


def build_sqs_atoms(structure, min_len=10.0, max_atoms=400, n_steps=10000, seed=0):
    """pymatgen Structure (possibly disordered) -> (ASE Atoms supercell, method)."""
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    s = merge_split_sites(structure)
    max_eff = _effective_max_atoms(s, min_len, max_atoms)
    li_cell = _li_per_cell(s)

    if s.is_ordered:
        reps = _supercell_reps(s.lattice.abc, len(s), min_len, max_eff,
                               li_per_cell=li_cell, target_li=TARGET_LI)
        sup = s * reps
        return AseAtomsAdaptor.get_atoms(sup), "ordered"

    from icet import ClusterSpace
    from icet.tools.structure_generation import generate_sqs_from_supercells
    from collections import defaultdict

    # ── group disordered sites into sublattices by identical species signature.
    # icet forbids one element on multiple ACTIVE sublattices (common for Li
    # conductors: Li on several partial Wyckoff sites), so each sublattice's
    # species — including its vacancy — are relabeled to UNIQUE placeholder
    # elements, mapped back after generation. icet is element-agnostic.
    present = {str(sp) for site in s for sp in site.species}
    pool = [e for e in ["He", "Ne", "Ar", "Kr", "Xe", "Rn", "Fr", "Ra", "Ac",
                        "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
                        "Es", "Fm", "Md", "No", "Lr"] if e not in present]

    def signature(site):
        return tuple(sorted((str(sp), round(float(o), 4))
                            for sp, o in site.species.items()))

    groups = defaultdict(list)                     # signature -> site indices
    for i, site in enumerate(s):
        groups[signature(site)].append(i)

    placeholder_of = {}   # (signature, orig_symbol_or_VAC) -> placeholder
    original_of = {}      # placeholder -> orig symbol ('VAC' = delete later)
    chemical_symbols = [None] * len(s)
    template_species = [None] * len(s)
    group_info = []       # (signature, site_idxs, {orig: mean_occ}, has_vac)

    for sig, idxs in groups.items():
        site0 = s[idxs[0]]
        occ = {str(sp): float(o) for sp, o in site0.species.items()}
        tot = sum(occ.values())
        ordered_site = len(occ) == 1 and abs(tot - 1.0) < 1e-3
        if ordered_site:
            sym = next(iter(occ))
            for i in idxs:
                chemical_symbols[i] = [sym]
                template_species[i] = sym
            continue
        allowed = []
        for sp in sorted(occ):
            ph = pool.pop(0)
            placeholder_of[(sig, sp)] = ph
            original_of[ph] = sp
            allowed.append(ph)
        has_vac = tot < 0.999
        if has_vac:
            ph = pool.pop(0)
            placeholder_of[(sig, "VAC")] = ph
            original_of[ph] = "VAC"
            allowed.append(ph)
        for i in idxs:
            chemical_symbols[i] = allowed
            template_species[i] = allowed[0]
        group_info.append((sig, idxs, occ, has_vac))

    prim = Structure(s.lattice, template_species, [site.frac_coords for site in s])
    prim_ase = AseAtomsAdaptor.get_atoms(prim)
    reps = _supercell_reps(s.lattice.abc, len(s), min_len, max_eff,
                           li_per_cell=li_cell, target_li=TARGET_LI)
    supercell = prim_ase.repeat(tuple(reps))
    n_rep = int(np.prod(reps))

    # SQS pair cutoff must fit inside the supercell
    cell_lens = np.linalg.norm(np.array(supercell.cell), axis=1)
    cutoff = float(min(5.0, 0.45 * cell_lens.min()))
    cs = ClusterSpace(prim_ase, cutoffs=[cutoff], chemical_symbols=chemical_symbols)

    # target concentrations per sublattice (placeholder sets are disjoint, so
    # match icet's sublattices to our groups by species-set equality)
    target = {}
    for sl in cs.get_sublattices(supercell):
        allowed = set(sl.chemical_symbols)
        if len(allowed) < 2:
            continue
        for sig, idxs, occ, has_vac in group_info:
            phs = {placeholder_of[(sig, sp)] for sp in occ}
            if has_vac:
                phs.add(placeholder_of[(sig, "VAC")])
            if phs != allowed:
                continue
            n_total = len(idxs) * n_rep
            counts, assigned = {}, 0
            for sp in sorted(occ):
                c = int(round(occ[sp] * n_total))
                counts[placeholder_of[(sig, sp)]] = c
                assigned += c
            if has_vac:
                counts[placeholder_of[(sig, "VAC")]] = max(n_total - assigned, 0)
                if assigned > n_total:                 # rounding overshoot
                    big = max(counts, key=counts.get)
                    counts[big] -= assigned - n_total
            else:
                big = max(counts, key=counts.get)
                counts[big] += n_total - assigned
            target[sl.symbol] = {sp: c / n_total for sp, c in counts.items()}
            break

    try:
        sqs = generate_sqs_from_supercells(
            cluster_space=cs, supercells=[supercell],
            target_concentrations=target, n_steps=n_steps, random_seed=seed)
    except TypeError:                                   # older icet: no random_seed
        sqs = generate_sqs_from_supercells(
            cluster_space=cs, supercells=[supercell],
            target_concentrations=target, n_steps=n_steps)

    # map placeholders back; vacancy placeholders are deleted
    kill = []
    for a in sqs:
        orig = original_of.get(a.symbol)
        if orig == "VAC":
            kill.append(a.index)
        elif orig is not None:
            a.symbol = orig
    del sqs[kill]
    return sqs, "sqs"


if __name__ == "__main__":
    # quick CLI test:  python sqs_prep.py <id> [n_steps]
    import os
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, BASE)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pymatgen.io.cif import CifParser
    from md_queue_runner import build_cif_index
    import time
    sid = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    s = CifParser(build_cif_index()[sid]).get_structures(primitive=False)[0]
    t0 = time.time()
    atoms, method = build_sqs_atoms(s, n_steps=steps)
    d = atoms.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    print(f"{sid}: method={method}  {len(atoms)} atoms  dmin={d.min():.3f} A  "
          f"formula={atoms.get_chemical_formula()}  ({time.time()-t0:.0f}s)")
