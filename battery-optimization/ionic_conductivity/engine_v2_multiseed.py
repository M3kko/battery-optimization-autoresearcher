#!/usr/bin/env python3
"""
engine_v2_multiseed.py — seed-bagging on the best config (M3: Magpie + raw MD
features + per-class calibrated physics, OOF fusion).

Two purposes:
  1. Quantify single-seed noise: per-seed test MAE spread across 5 seeds
     (all previous ablation deltas were single-seed; this says which were real).
  2. The actual model improvement: average the comp/bvse predictions over the
     seeds (and the OOF weight), score the averaged ensemble.

Seeds enter through fit_xgb: XGBRegressor random_state AND the early-stopping
eval split. The OOF KFold split stays fixed (weight selection has its own
variance; averaging wc across seeds handles it).
"""
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import os
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

import engine_v2_ablation as ea
import engine_v2_md_ablation as mda
import engine_v2_md_calibration as cal

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
d = lambda *p: os.path.join(BASE, 'data', *p)
SEEDS = [42, 7, 123, 2024, 31337]


def make_fit_xgb(seed):
    def fit_xgb(X, y, w, params):
        kw = dict(test_size=0.15, random_state=seed)
        if w is not None:
            Xtr, Xv, ytr, yv, wtr, _ = train_test_split(X, y, w, **kw)
        else:
            Xtr, Xv, ytr, yv = train_test_split(X, y, **kw); wtr = None
        p = dict(params); p['random_state'] = seed
        m = xgb.XGBRegressor(**p, early_stopping_rounds=ea.EARLY, verbosity=0)
        m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xv, yv)], verbose=False)
        return m
    return fit_xgb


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

    # M3 feature prep: raw MD (no QC) + calibrated physics
    md_all = mda.md_table(qc=False)
    md_qc = mda.md_table(qc=True)
    fits = cal.fit_calibration(tr[['id', 'composition', 'log_conductivity']], md_all, md_qc)
    trx = cal.apply_calibration(mda.attach_md(tr, md_all), md_all, fits)
    tex = cal.apply_calibration(mda.attach_md(te, md_all), md_all, fits)
    fc = comp_cols + defect2 + mlabels + list(mda.MD_COLS) + ['md_logsigma_cal']

    tr_ob0 = trx[trx['id'].isin(obelix_ids)].reset_index(drop=True)
    tr_ob, bcols = ea.attach_bvse(tr_ob0, bvse, li_counts)
    te_b, _ = ea.attach_bvse(tex, bvse, li_counts)
    fb = fc + bcols
    wb = tr_ob['bvse_source'].map({'real': 1.0, 'proxy': 0.5, 'guessed': 0.1}).values

    comps, bvses, wcs, per_seed = [], [], [], []
    for seed in SEEDS:
        ea.fit_xgb = make_fit_xgb(seed)          # helpers (incl. oof_weight) use this
        mc = ea.fit_xgb(trx[fc].values, trx['log_conductivity'].values, None, p_comp)
        comp_test = mc.predict(tex[fc].values)
        mb = ea.fit_xgb(tr_ob[fb].values, tr_ob['log_conductivity'].values, wb, p_bvse)
        bvse_test = mb.predict(te_b[fb].values)
        wc, oofmae = ea.oof_weight(trx, tr_ob, obelix_ids, fc, fb,
                                   p_comp, p_bvse, False, True)
        ens = wc * comp_test + (1 - wc) * bvse_test
        mae = mean_absolute_error(y_te, ens)
        per_seed.append(mae)
        comps.append(comp_test); bvses.append(bvse_test); wcs.append(wc)
        print(f"  seed {seed:>6}: ens MAE={mae:.3f}  (w={wc:.2f}, oof={oofmae:.3f})", flush=True)

    comp_avg = np.mean(comps, axis=0)
    bvse_avg = np.mean(bvses, axis=0)
    wc_avg = float(np.mean(wcs))
    ens_avg = wc_avg * comp_avg + (1 - wc_avg) * bvse_avg
    cov = te['id'].isin(md_qc['id']).values

    b = 1.531
    print("\n" + "=" * 80)
    print("  MULTI-SEED (n=%d) on M3 — OBELiX held-out test (n=%d)" % (len(SEEDS), len(te)))
    print("=" * 80)
    print("  per-seed ens MAE: mean=%.3f  std=%.3f  min=%.3f  max=%.3f"
          % (np.mean(per_seed), np.std(per_seed), np.min(per_seed), np.max(per_seed)))
    print("  SEED-AVERAGED ensemble:  all=%.3f  ng=%.3f  (%+.1f%% vs baseline)  w_avg=%.2f"
          % (mean_absolute_error(y_te, ens_avg),
             mean_absolute_error(y_te[te_keep.values], ens_avg[te_keep.values]),
             100 * (b - mean_absolute_error(y_te, ens_avg)) / b, wc_avg))
    print("  seed-averaged comp only:  %.3f" % mean_absolute_error(y_te, comp_avg))
    print("  MD-covered rows (n=%d):  %.3f" % (int(cov.sum()),
          mean_absolute_error(y_te[cov], ens_avg[cov])))
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run()
