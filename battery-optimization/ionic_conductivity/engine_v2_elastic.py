#!/usr/bin/env python3
"""
engine_v2_elastic.py — A4: do MP elastic / lattice-softness features improve
held-out MAE on top of the current best config?

M3 = Magpie + raw MD (no QC) + per-class calibrated physics (best: 0.931 avg)
M4 = M3 + elastic features from data/features/mp_elastic_cache.csv
     (el_K, el_G, el_G_over_K, el_vs, el_vm, el_debye, elastic_available)

Both configs run over the SAME 5 seeds -> paired per-seed deltas (single-seed
noise is ±0.032, so pairing matters), plus seed-averaged ensembles.
"""
import os, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import engine_v2_ablation as ea
import engine_v2_md_ablation as mda
import engine_v2_md_calibration as cal
from engine_v2_multiseed import make_fit_xgb, SEEDS

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
d = lambda *p: os.path.join(BASE, 'data', *p)
EL_COLS = ['el_K', 'el_G', 'el_G_over_K', 'el_vs', 'el_vm', 'el_debye',
           'elastic_available']


def run():
    comp_train_raw = pd.read_csv(d('splits', 'comp_train.csv'))
    obelix_ids = set(comp_train_raw.loc[comp_train_raw['source'] == 'obelix', 'id'])
    tr = pd.read_csv(d('features', 'comp_train_features.csv'))
    te = pd.read_csv(d('features', 'comp_test_features.csv'))
    bvse = pd.read_csv(d('features', 'bvse_features_combined.csv'))
    _ctp = d('features', 'bvse_test_computed.csv')
    if os.path.exists(_ctp):
        extra = pd.read_csv(_ctp)[['cif_id', 'barrier_1d', 'barrier_2d', 'barrier_3d']]
        bvse = pd.concat([bvse, extra]).drop_duplicates('cif_id').reset_index(drop=True)
    comp_cols = [c for c in tr.columns if c not in ea.META]
    tr = tr[~tr[comp_cols].isna().any(axis=1)].reset_index(drop=True)
    te = te[~te[comp_cols].isna().any(axis=1)].reset_index(drop=True)
    tr = ea.add_defects(tr); te = ea.add_defects(te)
    mtr, mlabels = ea.magpie_table(tr['composition'].tolist())
    mte, _ = ea.magpie_table(te['composition'].tolist())
    med = mtr[mlabels].median()
    tr = pd.concat([tr, mtr[mlabels].fillna(med).reset_index(drop=True)], axis=1)
    te = pd.concat([te, mte[mlabels].fillna(med).reset_index(drop=True)], axis=1)
    li_counts = ea.build_li_counts(set(tr['id']) | set(te['id']),
                                   [d('cifs', 'training'), d('cifs', 'test_candidates'),
                                    d('raw', 'test_cifs', 'test_randomized_cifs'), d('raw', 'cifs')])
    p_comp = ea.load_params(os.path.join(BASE, 'xgb_comp_only_best_params.json'))
    p_bvse = ea.load_params(os.path.join(BASE, 'xgb_best_params.json'))
    defect2 = ['li_stoich_deviation', 'dopant_presence', 'defect_strength']
    overlap = set(tr['composition']) & set(te['composition'])
    te_keep = ~te['composition'].isin(overlap)
    y_te = te['log_conductivity'].values

    md_all = mda.md_table(qc=False)
    md_qc = mda.md_table(qc=True)
    fits = cal.fit_calibration(tr[['id', 'composition', 'log_conductivity']], md_all, md_qc)
    trx = cal.apply_calibration(mda.attach_md(tr, md_all), md_all, fits)
    tex = cal.apply_calibration(mda.attach_md(te, md_all), md_all, fits)

    el = pd.read_csv(d('features', 'mp_elastic_cache.csv'))
    trx = trx.merge(el[['composition'] + EL_COLS], on='composition', how='left')
    tex = tex.merge(el[['composition'] + EL_COLS], on='composition', how='left')
    trx['elastic_available'] = trx['elastic_available'].fillna(0.0)
    tex['elastic_available'] = tex['elastic_available'].fillna(0.0)
    print("  elastic coverage: train %d/%d rows, test %d/%d rows"
          % ((trx['elastic_available'] == 1).sum(), len(trx),
             (tex['elastic_available'] == 1).sum(), len(tex)), flush=True)

    fc3 = comp_cols + defect2 + mlabels + list(mda.MD_COLS) + ['md_logsigma_cal']
    fc4 = fc3 + EL_COLS

    def one(fc, seed):
        ea.fit_xgb = make_fit_xgb(seed)
        mc = ea.fit_xgb(trx[fc].values, trx['log_conductivity'].values, None, p_comp)
        comp_test = mc.predict(tex[fc].values)
        tr_ob = trx[trx['id'].isin(obelix_ids)].reset_index(drop=True)
        tr_ob, bcols = ea.attach_bvse(tr_ob, bvse, li_counts)
        te_b, _ = ea.attach_bvse(tex, bvse, li_counts)
        fb = fc + bcols
        wb = tr_ob['bvse_source'].map({'real': 1.0, 'proxy': 0.5, 'guessed': 0.1}).values
        mb = ea.fit_xgb(tr_ob[fb].values, tr_ob['log_conductivity'].values, wb, p_bvse)
        bvse_test = mb.predict(te_b[fb].values)
        wc, _ = ea.oof_weight(trx, tr_ob, obelix_ids, fc, fb, p_comp, p_bvse, False, True)
        return comp_test, bvse_test, wc

    out = {}
    for name, fc in [("M3", fc3), ("M4 +elastic", fc4)]:
        comps, bvses, wcs, maes = [], [], [], []
        for seed in SEEDS:
            c, bv, wc = one(fc, seed)
            ens = wc * c + (1 - wc) * bv
            maes.append(mean_absolute_error(y_te, ens))
            comps.append(c); bvses.append(bv); wcs.append(wc)
            print(f"  {name:<12} seed {seed:>6}: ens MAE={maes[-1]:.3f} (w={wc:.2f})",
                  flush=True)
        wc_avg = float(np.mean(wcs))
        ens_avg = wc_avg * np.mean(comps, axis=0) + (1 - wc_avg) * np.mean(bvses, axis=0)
        out[name] = dict(maes=maes, avg=ens_avg, wc=wc_avg)

    b = 1.531
    print("\n" + "=" * 80)
    print("  A4 ELASTIC ABLATION — paired 5-seed, OBELiX held-out test (n=%d)" % len(te))
    print("=" * 80)
    for name, r in out.items():
        m = mean_absolute_error(y_te, r['avg'])
        print("  %-12s per-seed %.3f±%.3f | seed-avg ens %.3f / ng %.3f (%+.1f%% vs baseline)"
              % (name, np.mean(r['maes']), np.std(r['maes']), m,
                 mean_absolute_error(y_te[te_keep.values], r['avg'][te_keep.values]),
                 100 * (b - m) / b))
    dl = np.array(out["M4 +elastic"]['maes']) - np.array(out["M3"]['maes'])
    print("  paired per-seed delta (M4-M3): mean=%+.3f  std=%.3f  (negative = elastic helps)"
          % (dl.mean(), dl.std()))
    ea_mask = (tex['elastic_available'] == 1).values
    print("  elastic-covered test rows (n=%d): M3=%.3f  M4=%.3f"
          % (int(ea_mask.sum()),
             mean_absolute_error(y_te[ea_mask], out["M3"]['avg'][ea_mask]),
             mean_absolute_error(y_te[ea_mask], out["M4 +elastic"]['avg'][ea_mask])))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run()
