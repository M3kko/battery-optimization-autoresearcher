#!/usr/bin/env python3
"""Compute BVSE barriers for test-set compounds so Model 1 stops running them in
'guessed' mode. Two sources, in order of fidelity:
  (1) local CIF  — the actual measured structure (faithful; no MP needed)
  (2) MP-by-formula — only for test ids with no local CIF (needs MP_API_KEY)
Writes data/features/bvse_test_computed.csv  (cols: cif_id,barrier_1d/2d/3d,source).
Same bvlain settings as FINAL_ensemble.py (Li1+, r_cut=10, resolution=0.2)."""
import os, sys, csv, glob, warnings
import numpy as np
from pymatgen.core import Element
from pymatgen.io.cif import CifParser
from bvlain import Lain

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
d = lambda *p: os.path.join(BASE, 'data', *p)

OXI = {'Li': 1, 'Na': 1, 'K': 1, 'Mg': 2, 'Ca': 2, 'Ba': 2, 'Sr': 2, 'Zn': 2, 'Cd': 2,
       'Al': 3, 'Ga': 3, 'In': 3, 'B': 3, 'La': 3, 'Y': 3, 'Sc': 3, 'Bi': 3, 'Sb': 3,
       'Si': 4, 'Ge': 4, 'Sn': 4, 'Ti': 4, 'Zr': 4, 'Hf': 4, 'Ce': 4, 'Mn': 2, 'Fe': 3,
       'Co': 2, 'Ni': 2, 'Cu': 2, 'V': 5, 'Cr': 3, 'Mo': 6, 'W': 6, 'Te': 4,
       'P': 5, 'As': 5, 'Nb': 5, 'Ta': 5, 'O': -2, 'S': -2, 'Se': -2,
       'F': -1, 'Cl': -1, 'Br': -1, 'I': -1, 'H': 1, 'N': -3, 'C': 4}


def barriers_from_structure(structure):
    if not structure.is_ordered:
        raise ValueError("disordered structure — BVSE cannot process (needs ordering)")
    comp = structure.composition
    structure = structure.copy()
    missing = [el.symbol for el in comp.elements if el.symbol not in OXI]
    if missing:
        # let pymatgen guess everything for unusual chemistries (ordered only)
        structure.add_oxidation_state_by_guess()
        charge = sum(getattr(sp, "oxi_state", 0) * structure.composition[sp]
                     for sp in structure.composition)
    else:
        oxi = {el.symbol: OXI[el.symbol] for el in comp.elements}
        charge = sum(comp[Element(s)] * o for s, o in oxi.items())
        structure.add_oxidation_state_by_element(oxi)
    calc = Lain(verbose=False)
    calc.read_structure(structure, oxi_check=False)
    calc.bvse_distribution(mobile_ion="Li1+", r_cut=10.0, resolution=0.2)
    b = calc.percolation_barriers()
    return b["E_1D"], b["E_2D"], b["E_3D"], charge


def load_targets():
    test_ids = [r['id'] for r in csv.DictReader(open(d('splits', 'comp_test.csv')))]
    have = {r['cif_id'] for r in csv.DictReader(open(d('features', 'bvse_features_combined.csv')))}
    cif_map = {}
    for dd in ['data/raw/test_cifs/test_randomized_cifs', 'data/cifs/test_candidates',
               'data/cifs/training', 'data/raw/cifs']:
        for p in glob.glob(os.path.join(BASE, dd, '*.cif')):
            cif_map.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    local = [(i, cif_map[i]) for i in test_ids if i not in have and i in cif_map]
    nocif = [i for i in test_ids if i not in have and i not in cif_map]
    return local, nocif


def main(do_mp=False):
    local, nocif = load_targets()
    local_map = dict(local)
    missing = [cid for cid, _ in local] + nocif       # ALL test ids lacking BVSE
    comp_by_id = {r['id']: r['composition'] for r in csv.DictReader(open(d('splits', 'comp_test.csv')))}
    out_path = d('features', 'bvse_test_computed.csv')
    rows = []
    ok = fail = diso = 0
    mpr = None
    if do_mp:
        from mp_api.client import MPRester
        mpr = MPRester(os.environ.get("MP_API_KEY"))

    def eh(doc):
        try:
            return doc.entries["GGA+U"].energy_above_hull
        except Exception:
            try:
                return next(iter(doc.entries.values())).energy_above_hull
            except Exception:
                return float("inf")

    print(f"Resolving BVSE for {len(missing)} test compounds (local CIF -> MP fallback) ...")
    for k, cid in enumerate(missing, 1):
        formula = comp_by_id.get(cid, '')
        # 1) faithful: local ordered CIF
        if cid in local_map:
            try:
                s = CifParser(local_map[cid]).get_structures(primitive=False)[0]
                b1, b2, b3, q = barriers_from_structure(s)
                rows.append({'cif_id': cid, 'barrier_1d': b1, 'barrier_2d': b2,
                             'barrier_3d': b3, 'source': 'local_cif'})
                ok += 1
                print(f"  [{k:>3}/{len(missing)}] {cid:>5} {formula:>16} local  E3D={b3:.3f}")
                continue
            except ValueError as e:
                if "disordered" in str(e):
                    diso += 1
        # 2) production behavior: ordered MP polymorph by formula
        if mpr is not None:
            try:
                docs = mpr.materials.search(formula=formula, fields=["structure", "entries"])
                if not docs:
                    fail += 1
                    print(f"  [{k:>3}/{len(missing)}] {cid:>5} {formula:>16} no MP entry")
                    continue
                docs.sort(key=eh)
                b1, b2, b3, q = barriers_from_structure(docs[0].structure)
                rows.append({'cif_id': cid, 'barrier_1d': b1, 'barrier_2d': b2,
                             'barrier_3d': b3, 'source': 'mp_formula'})
                ok += 1
                print(f"  [{k:>3}/{len(missing)}] {cid:>5} {formula:>16} MP     E3D={b3:.3f}")
            except Exception as e:
                fail += 1
                print(f"  [{k:>3}/{len(missing)}] {cid:>5} {formula:>16} FAIL {type(e).__name__}:{str(e)[:34]}")
        else:
            fail += 1
    if mpr is not None:
        mpr.session.close()

    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['cif_id', 'barrier_1d', 'barrier_2d', 'barrier_3d', 'source'])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {len(rows)} rows  (ok={ok}, failed={fail}, of which disordered-local={diso}) -> {out_path}")


if __name__ == "__main__":
    main(do_mp="--mp" in sys.argv)
