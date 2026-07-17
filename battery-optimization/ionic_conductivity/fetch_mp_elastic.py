#!/usr/bin/env python3
"""
fetch_mp_elastic.py — A4: pull Materials Project elastic data and derive
lattice-softness features per composition (train + test), cached to
data/features/mp_elastic_cache.csv.

Matching strategy (doped/off-stoichiometric compositions rarely have an exact
MP entry):
  1. exact reduced-formula match (batch query)
  2. fallback: same chemical system (chemsys), lowest energy_above_hull entry
     that has elasticity data — the undoped parent phase's stiffness is the
     relevant lattice-softness proxy for a lightly doped variant
  3. none -> NaNs + elastic_available=0

Derived features (VRH moduli in GPa, density g/cm3, volume A^3):
  el_K, el_G, el_G_over_K, el_vs (shear sound velocity, m/s),
  el_vl (longitudinal), el_vm (mean), el_debye (Debye temperature, K)
"""
import os, sys, math
import numpy as np
import pandas as pd
from pymatgen.core import Composition

BASE = os.path.dirname(os.path.abspath(__file__))
d = lambda *p: os.path.join(BASE, 'data', *p)
CACHE = d('features', 'mp_elastic_cache.csv')
H = 6.62607015e-34; KB = 1.380649e-23

FIELDS = ["material_id", "formula_pretty", "energy_above_hull",
          "bulk_modulus", "shear_modulus", "density", "volume", "nsites"]


def derive(K, G, rho_gcc, vol_A3, nsites):
    """Sound velocities + Debye temperature from VRH moduli."""
    if not (K and G and rho_gcc and vol_A3 and nsites) or K <= 0 or G <= 0:
        return {}
    rho = rho_gcc * 1000.0
    vs = math.sqrt(G * 1e9 / rho)
    vl = math.sqrt((K + 4.0 * G / 3.0) * 1e9 / rho)
    vm = (3.0 / (1.0 / vl ** 3 + 2.0 / vs ** 3)) ** (1.0 / 3.0)
    n_dens = nsites / (vol_A3 * 1e-30)
    debye = (H / KB) * vm * (3.0 * n_dens / (4.0 * math.pi)) ** (1.0 / 3.0)
    return {'el_K': K, 'el_G': G, 'el_G_over_K': G / K,
            'el_vs': vs, 'el_vl': vl, 'el_vm': vm, 'el_debye': debye}


def kg(doc):
    b = getattr(doc, 'bulk_modulus', None) or {}
    g = getattr(doc, 'shear_modulus', None) or {}
    return (b.get('vrh') if isinstance(b, dict) else None,
            g.get('vrh') if isinstance(g, dict) else None)


def main():
    from mp_api.client import MPRester
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("MP_API_KEY not set")

    tr = pd.read_csv(d('features', 'comp_train_features.csv'))
    te = pd.read_csv(d('features', 'comp_test_features.csv'))
    comps = sorted(set(tr['composition']) | set(te['composition']))
    print(f"{len(comps)} unique compositions")

    red, chemsys = {}, {}
    for c in comps:
        try:
            pc = Composition(c)
            red[c] = pc.reduced_formula
            chemsys[c] = "-".join(sorted({e.symbol for e in pc.elements}))
        except Exception:
            pass

    rows = []
    with MPRester(key) as mpr:
        # pass 1: exact reduced-formula batch
        formulas = sorted(set(red.values()))
        by_formula = {}
        for i in range(0, len(formulas), 80):
            chunk = formulas[i:i + 80]
            docs = mpr.materials.summary.search(formula=chunk, fields=FIELDS)
            for doc in docs:
                K, G = kg(doc)
                if K is None or G is None:
                    continue
                f = doc.formula_pretty
                eh = doc.energy_above_hull if doc.energy_above_hull is not None else 9e9
                if f not in by_formula or eh < by_formula[f][0]:
                    by_formula[f] = (eh, doc, K, G)
            print(f"  formula batch {i//80 + 1}: {len(by_formula)} matched so far", flush=True)

        need_cs = sorted({chemsys[c] for c in comps
                          if c in red and red[c] not in by_formula and c in chemsys})
        by_cs = {}
        for i in range(0, len(need_cs), 40):
            chunk = need_cs[i:i + 40]
            try:
                docs = mpr.materials.summary.search(chemsys=chunk, fields=FIELDS)
            except Exception as e:
                print(f"  chemsys batch failed: {e}", flush=True); continue
            for doc in docs:
                K, G = kg(doc)
                if K is None or G is None:
                    continue
                cs = "-".join(sorted({e.symbol for e in doc.formula_pretty and
                                      Composition(doc.formula_pretty).elements}))
                eh = doc.energy_above_hull if doc.energy_above_hull is not None else 9e9
                if cs not in by_cs or eh < by_cs[cs][0]:
                    by_cs[cs] = (eh, doc, K, G)
            print(f"  chemsys batch {i//40 + 1}: {len(by_cs)} systems matched", flush=True)

    n_f = n_c = 0
    for c in comps:
        rec = {'composition': c, 'match': 'none', 'mp_id': '', 'elastic_available': 0.0}
        hit = None
        if c in red and red[c] in by_formula:
            hit = by_formula[red[c]]; rec['match'] = 'formula'; n_f += 1
        elif c in chemsys and chemsys[c] in by_cs:
            hit = by_cs[chemsys[c]]; rec['match'] = 'chemsys'; n_c += 1
        if hit:
            _, doc, K, G = hit
            feats = derive(K, G, doc.density, doc.volume, doc.nsites)
            if feats:
                rec.update(feats)
                rec['mp_id'] = str(doc.material_id)
                rec['elastic_available'] = 1.0
            else:
                rec['match'] = 'none'
        rows.append(rec)

    out = pd.DataFrame(rows)
    out.to_csv(CACHE, index=False)
    ok = out['elastic_available'] == 1.0
    te_ids = set(te['composition'])
    print(f"\nmatched: {n_f} by formula, {n_c} by chemsys, "
          f"{int((~ok).sum())} unmatched of {len(comps)}")
    print(f"test-composition coverage: "
          f"{int(out[ok]['composition'].isin(te_ids).sum())} / "
          f"{len(te_ids & set(comps))}")
    print(f"wrote {CACHE}")


if __name__ == "__main__":
    main()
