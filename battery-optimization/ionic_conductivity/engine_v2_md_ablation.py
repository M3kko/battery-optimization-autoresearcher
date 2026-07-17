#!/usr/bin/env python3
"""
engine_v2_md_ablation.py — B1: do the MLIP-MD Ea/sigma features improve held-out MAE?

Extends the validated Tier-A best config (C3: Magpie features, no dedup, OOF
fusion — test MAE 1.074) with features from the full-run MLIP-MD campaign
(data/features/md_runs/*.json — 134 structures: 110 train / 24 test rows).

MD features per structure:
    md_Ea        activation energy from Arrhenius fit of MSD diffusivities (eV)
    md_logsigma  log10 sigma(300K) extrapolated via Nernst-Einstein (a direct
                 physics estimate of the regression target)
    md_available 1.0 where a QC-passed MD result exists, else 0.0

QC gate (pilot rule): Ea > 0 and Arrhenius R^2 > 0.9 — fails treated as missing.
Missing values stay NaN (XGBoost handles them natively).

Configs (all use OOF-optimised fusion, no dedup, Magpie on):
    M0  C3 reproduction, no MD           -> expect ~1.074
    M1  + MD features, QC-gated
    M2  + MD features, no QC gate        (sensitivity: does junk hurt?)

Also reports MAE restricted to the MD-covered test rows, where the effect
concentrates (24/120 rows), and the raw physics-only MAE of md_logsigma there.
"""
import os, glob, json, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import engine_v2_ablation as ea

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
d = lambda *p: os.path.join(BASE, 'data', *p)
MD_COLS = ['md_Ea', 'md_logsigma', 'md_available']


def md_table(qc=True):
    rows = []
    for p in glob.glob(d('features', 'md_runs', '*.json')):
        with open(p) as f:
            r = json.load(f)
        Ea, r2 = float(r['Ea']), float(r['arr_r2'])
        ok = (Ea > 0) and (r2 > 0.9)
        if qc and not ok:
            continue
        rows.append({'id': os.path.splitext(os.path.basename(p))[0],
                     'md_Ea': Ea, 'md_logsigma': float(r['logsigma'])})
    return pd.DataFrame(rows)


def attach_md(df, md):
    df = df.merge(md, on='id', how='left')
    df['md_available'] = df['md_Ea'].notna().astype(float)
    return df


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

    def eval_config(name, md):
        """One full comp+bvse+fusion evaluation; md is a md_table() frame or None."""
        trx, tex = tr, te
        mdcols = []
        if md is not None:
            trx, tex = attach_md(tr, md), attach_md(te, md)
            mdcols = MD_COLS
        fc = comp_cols + defect2 + mlabels + mdcols
        Xc, yc = trx[fc].values, trx['log_conductivity'].values
        mc = ea.fit_xgb(Xc, yc, None, p_comp)
        comp_test = mc.predict(tex[fc].values)

        tr_ob = trx[trx['id'].isin(obelix_ids)].reset_index(drop=True)
        tr_ob, bcols = ea.attach_bvse(tr_ob, bvse, li_counts)
        te_b, _ = ea.attach_bvse(tex, bvse, li_counts)
        fb = fc + bcols
        wb = tr_ob['bvse_source'].map({'real': 1.0, 'proxy': 0.5, 'guessed': 0.1}).values
        mb = ea.fit_xgb(tr_ob[fb].values, tr_ob['log_conductivity'].values, wb, p_bvse)
        bvse_test = mb.predict(te_b[fb].values)

        wc, oofmae = ea.oof_weight(trx, tr_ob, obelix_ids, fc, fb,
                                   p_comp, p_bvse, False, True)
        ens = wc * comp_test + (1 - wc) * bvse_test
        return dict(name=name,
                    comp=mean_absolute_error(y_te, comp_test),
                    comp_ng=mean_absolute_error(y_te[te_keep.values], comp_test[te_keep.values]),
                    bvse=mean_absolute_error(y_te, bvse_test),
                    bvse_ng=mean_absolute_error(y_te[te_keep.values], bvse_test[te_keep.values]),
                    ens=mean_absolute_error(y_te, ens),
                    ens_ng=mean_absolute_error(y_te[te_keep.values], ens[te_keep.values]),
                    wc=wc, oof=oofmae, ens_pred=ens, comp_pred=comp_test)

    md_qc = md_table(qc=True)
    md_all = md_table(qc=False)
    n_te_qc = te['id'].isin(md_qc['id']).sum()
    n_te_all = te['id'].isin(md_all['id']).sum()
    print(f"  MD results: {len(md_all)} total, {len(md_qc)} pass QC (Ea>0 & R2>0.9)")
    print(f"  test-row coverage: {n_te_all} raw, {n_te_qc} QC-passed of {len(te)} test rows")

    results = [eval_config("M0 C3 reproduction (no MD)", None),
               eval_config("M1 + MD features (QC-gated)", md_qc),
               eval_config("M2 + MD features (no QC)", md_all)]

    # effect on the MD-covered subset, where the new information actually lives
    cov_mask = te['id'].isin(md_qc['id']).values
    te_md = attach_md(te, md_qc)
    phys = te_md.loc[cov_mask, 'md_logsigma'].values
    y_cov = y_te[cov_mask]

    b = 1.531
    print("\n" + "=" * 88)
    print("  ENGINE v2 + MLIP-MD ABLATION — OBELiX held-out test (n=%d; %d non-overlap)"
          % (len(te), int(te_keep.sum())))
    print("=" * 88)
    print("  %-32s %13s %13s %13s" % ("config", "comp", "bvse", "ENSEMBLE"))
    print("  %-32s %13s %13s %13s" % ("", "all / ng", "all / ng", "all / ng"))
    print("-" * 88)
    for r in results:
        print("  %-32s %5.3f/%5.3f  %5.3f/%5.3f  %5.3f/%5.3f  w=%.2f oof=%.3f"
              % (r['name'], r['comp'], r['comp_ng'], r['bvse'], r['bvse_ng'],
                 r['ens'], r['ens_ng'], r['wc'], r['oof']))
    print("-" * 88)
    for r in results:
        print("  %-32s ens %+.1f%% vs OBELiX baseline (1.531)"
              % (r['name'], 100 * (b - r['ens']) / b))
    print("-" * 88)
    print("  MD-covered test rows (n=%d, QC-passed):" % int(cov_mask.sum()))
    for r in results:
        print("    %-30s ens MAE=%.3f  comp MAE=%.3f"
              % (r['name'], mean_absolute_error(y_cov, r['ens_pred'][cov_mask]),
                 mean_absolute_error(y_cov, r['comp_pred'][cov_mask])))
    print("    %-30s MAE=%.3f" % ("raw md_logsigma (physics only)",
                                  mean_absolute_error(y_cov, phys)))
    print("=" * 88 + "\n")


if __name__ == "__main__":
    run()
