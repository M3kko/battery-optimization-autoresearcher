#!/usr/bin/env python3
"""select_structures_for_md.py — pick the highest-value structures for MLIP-MD.

Value to simulate = (how wrong the current best model is here)
                  + (is this material invisible to BVSE? — disordered/doped)
                  + (is its chemistry under-represented?)

Ranks every labelled material, stratifies across families so we don't just pick
sulfides, and writes a worklist with the structural info MLIP-MD needs
(local CIF? ordered? atom count → supercell size). Runs on CPU, no MP key.

Output: data/features/md_worklist.csv
"""
import os, glob, warnings
import numpy as np, pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold, train_test_split
from pymatgen.io.cif import CifParser
from pymatgen.core import Element
from engine_v2_ablation import add_defects, magpie_table, load_params, d, BASE, META, EARLY

warnings.filterwarnings("ignore")
N_PILOT = 20          # how many to flag for the first GPU pilot
N_WORKLIST = 150      # full Tier-B sweep size


def cif_index():
    m = {}
    for dd in ['data/raw/test_cifs/test_randomized_cifs', 'data/raw/train_cifs/train_randomized_cifs',
               'data/cifs/test_candidates', 'data/cifs/training', 'data/cifs/ordered', 'data/raw/cifs']:
        for p in glob.glob(os.path.join(BASE, dd, '*.cif')):
            m.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    return m


def cif_info(path):
    """Return (has_cif, is_ordered, n_atoms, n_li) for a CIF, or Nones on failure."""
    try:
        s = CifParser(path).get_structures(primitive=False)[0]
        nli = float(s.composition[Element('Li')]) if Element('Li') in s.composition.elements else 0.0
        return True, bool(s.is_ordered), len(s), nli
    except Exception:
        return True, None, None, None


def anion_class(row):
    for a in ['sulfide', 'oxide', 'halide', 'mixed', 'other']:
        if row.get(f'anion_{a}', 0) == 1:
            return a
    return 'unknown'


def main():
    # ── features (comp + defects + Magpie), matching the validated best model ──
    tr = pd.read_csv(d('features', 'comp_train_features.csv'))
    te = pd.read_csv(d('features', 'comp_test_features.csv'))
    comp_cols = [c for c in tr.columns if c not in META]
    tr = tr[~tr[comp_cols].isna().any(axis=1)].reset_index(drop=True)
    te = te[~te[comp_cols].isna().any(axis=1)].reset_index(drop=True)
    tr, te = add_defects(tr), add_defects(te)
    mtr, ml = magpie_table(tr['composition'].tolist())
    mte, _ = magpie_table(te['composition'].tolist())
    med = mtr[ml].median()
    tr = pd.concat([tr, mtr[ml].fillna(med).reset_index(drop=True)], axis=1)
    te = pd.concat([te, mte[ml].fillna(med).reset_index(drop=True)], axis=1)
    fc = comp_cols + ['li_stoich_deviation', 'dopant_presence', 'defect_strength'] + ml

    params = load_params(os.path.join(BASE, 'xgb_comp_magpie_params.json'))

    # ── honest residuals: OOF on train, held-out on test ──
    Xtr, ytr = tr[fc].values, tr['log_conductivity'].values
    oof = np.full(len(tr), np.nan)
    for ti, vi in KFold(5, shuffle=True, random_state=42).split(Xtr):
        a, b, c, e = train_test_split(Xtr[ti], ytr[ti], test_size=0.15, random_state=42)
        m = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY, verbosity=0)
        m.fit(a, c, eval_set=[(b, e)], verbose=False)
        oof[vi] = m.predict(Xtr[vi])
    tr['residual'] = np.abs(ytr - oof)
    mfull = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY, verbosity=0)
    aa, bb, cc, ee = train_test_split(Xtr, ytr, test_size=0.15, random_state=42)
    mfull.fit(aa, cc, eval_set=[(bb, ee)], verbose=False)
    te['residual'] = np.abs(te['log_conductivity'].values - mfull.predict(te[fc].values))

    tr['split'], te['split'] = 'train', 'test'
    df = pd.concat([tr, te])[['id', 'composition', 'log_conductivity', 'residual', 'split'] +
                             [c for c in tr.columns if c.startswith('anion_')]].reset_index(drop=True)

    # ── metadata: family, BVSE availability, structure facts ──
    meta = pd.concat([pd.read_csv(d('splits', 'comp_train.csv')),
                      pd.read_csv(d('splits', 'comp_test.csv'))])[['id', 'family']]
    df = df.merge(meta, on='id', how='left')

    bvse_ids = set(pd.read_csv(d('features', 'bvse_features_combined.csv'))['cif_id'])
    ctp = d('features', 'bvse_test_computed.csv')
    if os.path.exists(ctp):
        bvse_ids |= set(pd.read_csv(ctp)['cif_id'])
    df['has_bvse'] = df['id'].isin(bvse_ids)

    idx = cif_index()
    info = df['id'].map(lambda i: cif_info(idx[i]) if i in idx else (False, None, None, None))
    df[['has_cif', 'is_ordered', 'n_atoms', 'n_li']] = pd.DataFrame(info.tolist(), index=df.index)
    df['anion'] = df.apply(anion_class, axis=1)

    # BVSE-invisible = the materials only MLIP can reach (disordered, or doped w/ no barrier)
    df['bvse_blind'] = (~df['has_bvse']) | (df['is_ordered'] == False)

    # MLIP-MD can only resolve an Eₐ if the material actually conducts — a dead
    # insulator shows ~no Li hops in feasible MD time, so it's a wasted run (and we
    # don't need a simulation to know LiF doesn't conduct). Gate on measured σ.
    LOGSIG_FLOOR = -7.0
    df['md_feasible'] = df['log_conductivity'] > LOGSIG_FLOOR

    # ── scoring: prioritise BVSE-blind conductors, residual as a capped tiebreaker ──
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    fam_freq = df['family'].map(df['family'].value_counts())
    df['rarity'] = z(-np.log(fam_freq.fillna(fam_freq.median())))
    df['resid_clip'] = df['residual'].clip(0, 3.0)        # stop insulator outliers dominating
    df['score'] = (1.5 * (df['bvse_blind'] & df['md_feasible']).astype(float)
                   + 0.7 * z(df['resid_clip'])
                   + 0.5 * df['rarity']
                   - 5.0 * (~df['md_feasible']).astype(float))   # bury non-conductors

    # MLIP feasibility: need a structure we can build an MD cell from AND it must conduct
    df['md_ready'] = df['has_cif'] & df['n_atoms'].notna() & df['md_feasible']
    df['method'] = np.where(df['is_ordered'] == True, 'MLIP-MD (direct)',
                   np.where(df['is_ordered'] == False, 'MLIP-MD (SQS/enumerated supercell)',
                            'needs structure (MP/build)'))

    ranked = df.sort_values('score', ascending=False).reset_index(drop=True)

    # stratified worklist: round-robin across families to keep chemistry diverse
    work = []
    for _, g in ranked.groupby('family', sort=False):
        pass
    seen_fam = {}
    for _, r in ranked.iterrows():
        if len(work) >= N_WORKLIST:
            break
        f = r['family']
        if seen_fam.get(f, 0) >= max(3, N_WORKLIST // 12):   # cap per family
            continue
        if not r['md_ready']:        # must have a buildable structure AND actually conduct
            continue
        seen_fam[f] = seen_fam.get(f, 0) + 1
        work.append(r)
    worklist = pd.DataFrame(work)

    cols = ['id', 'composition', 'family', 'anion', 'split', 'log_conductivity', 'residual',
            'has_cif', 'is_ordered', 'n_atoms', 'n_li', 'has_bvse', 'bvse_blind', 'method', 'score']
    out = d('features', 'md_worklist.csv')
    worklist[cols].to_csv(out, index=False)
    worklist[cols].head(N_PILOT).to_csv(d('features', 'md_pilot20.csv'), index=False)

    # ── summary ──
    tot = len(df)
    print("\n" + "=" * 78)
    print("  MLIP-MD STRUCTURE SELECTION  (%d labelled materials scored)" % tot)
    print("=" * 78)
    print("  BVSE-blind (disordered or no barrier) : %d / %d  (%.0f%%)"
          % (df['bvse_blind'].sum(), tot, 100 * df['bvse_blind'].mean()))
    print("  MD-feasible (measured logσ > %.0f)      : %d   (insulators excluded)"
          % (LOGSIG_FLOOR, df['md_feasible'].sum()))
    print("  BVSE-blind AND conducting (prime MLIP) : %d"
          % (df['bvse_blind'] & df['md_feasible']).sum())
    print("  have a local CIF                       : %d" % df['has_cif'].sum())
    print("    └ ordered (MLIP direct)              : %d" % (df['is_ordered'] == True).sum())
    print("    └ disordered (MLIP via supercell)    : %d" % (df['is_ordered'] == False).sum())
    print("  no structure (needs sourcing)          : %d" % (~df['has_cif']).sum())
    print("-" * 78)
    print("  Worklist written: %d structures (%s)" % (len(worklist), out))
    print("  Pilot subset:     %d structures (md_pilot20.csv)" % min(N_PILOT, len(worklist)))
    print("-" * 78)
    print("  Worklist by family:")
    for fam, n in worklist['family'].value_counts().items():
        print("     %-22s %d" % (str(fam), n))
    print("-" * 78)
    print("  Top 12 targets (highest value to simulate):")
    print("  %-5s %-26s %-10s %5s %7s  %s" % ("id", "composition", "family", "ord?", "resid", "method"))
    for _, r in worklist.head(12).iterrows():
        print("  %-5s %-26s %-10s %5s %7.2f  %s"
              % (r['id'], str(r['composition'])[:26], str(r['family'])[:10],
                 {True: 'yes', False: 'NO', None: '?'}[r['is_ordered']], r['residual'], r['method']))
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
