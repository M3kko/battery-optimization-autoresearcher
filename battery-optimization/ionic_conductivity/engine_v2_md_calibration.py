#!/usr/bin/env python3
"""
engine_v2_md_calibration.py — L2 Stage A: per-anion-class calibration of the
MLIP-MD physics prediction, then re-ablate.

The raw Nernst-Einstein extrapolation md_logsigma has MAE 2.685 on covered test
rows — systematically miscalibrated (fp32 MD, no Haven ratio, 600->1200K fit
extrapolated to 300K), which is exactly what engine-architecture.md's Stage A
scalars are for. Here: fit  measured_logsigma ~ b1 * md_logsigma + b0  per
anion class by least squares ON TRAIN ROWS ONLY (QC-passed), apply as a fixed
transform to every MD row, and feed the calibrated prediction (md_logsigma_cal)
as an extra feature on top of the winning M2 config (all-MD, no QC gate).

Because md_logsigma is linear in Ea, the per-class (b1, b0) implicitly rescales
Ea and the prefactor together (the k_mult / k_add of the design doc). b1 far
from 1 flags a class whose physics is structurally off.

Configs:
    M2  repro: + raw MD features, no QC (best previous, 1.010)
    M3  M2 + md_logsigma_cal (per-class calibrated physics)
Also reports physics-only MAE on covered test rows: raw vs calibrated.
"""
import os, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from pymatgen.core import Composition

import engine_v2_ablation as ea
import engine_v2_md_ablation as mda

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
d = lambda *p: os.path.join(BASE, 'data', *p)

ANIONS = ['F', 'Cl', 'Br', 'I', 'S', 'Se', 'O', 'N', 'P', 'H']
CLASS_OF = {'F': 'halide', 'Cl': 'halide', 'Br': 'halide', 'I': 'halide',
            'S': 'sulfide', 'Se': 'sulfide', 'O': 'oxide',
            'N': 'other', 'P': 'other', 'H': 'other'}


def anion_class(comp_str):
    try:
        c = Composition(comp_str)
    except Exception:
        return 'other'
    amts = {a: c[a] for a in ANIONS if a in [e.symbol for e in c.elements]}
    if not amts:
        return 'other'
    return CLASS_OF[max(amts, key=amts.get)]


def fit_calibration(tr_labels, md_all, md_qc, min_n=6):
    """Least-squares (b1, b0) per anion class: measured ~ b1*md_logsigma + b0.
    Fit on QC-passed TRAIN rows only; global fit as fallback for thin classes."""
    m = md_qc.merge(tr_labels, on='id', how='inner')     # train rows w/ QC-passed MD
    m['aclass'] = m['composition'].apply(anion_class)
    b1g, b0g = np.polyfit(m['md_logsigma'], m['log_conductivity'], 1)
    fits = {'_global': (b1g, b0g, len(m))}
    for cls, g in m.groupby('aclass'):
        if len(g) >= min_n:
            b1, b0 = np.polyfit(g['md_logsigma'], g['log_conductivity'], 1)
            fits[cls] = (b1, b0, len(g))
    return fits


def apply_calibration(df, md_all, fits):
    df = df.copy()
    df = df.merge(md_all[['id', 'md_logsigma']].rename(
        columns={'md_logsigma': '_ls'}), on='id', how='left')
    cls = df['composition'].apply(anion_class)
    b1 = cls.map(lambda c: fits.get(c, fits['_global'])[0])
    b0 = cls.map(lambda c: fits.get(c, fits['_global'])[1])
    df['md_logsigma_cal'] = b1 * df['_ls'] + b0
    return df.drop(columns=['_ls'])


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
    fits = fit_calibration(tr[['id', 'composition', 'log_conductivity']], md_all, md_qc)

    print("  Stage A calibration fits (measured ~ b1*md_logsigma + b0, train QC rows):")
    for cls, (b1, b0, n) in sorted(fits.items()):
        drift = "  <-- structural drift" if cls != '_global' and abs(b1 - 1) > 0.3 else ""
        print(f"    {cls:<10} b1={b1:+.3f}  b0={b0:+.3f}  (n={n}){drift}")

    def eval_config(name, use_cal):
        trx, tex = mda.attach_md(tr, md_all), mda.attach_md(te, md_all)
        mdcols = list(mda.MD_COLS)
        if use_cal:
            trx = apply_calibration(trx, md_all, fits)
            tex = apply_calibration(tex, md_all, fits)
            mdcols.append('md_logsigma_cal')
        fc = comp_cols + defect2 + mlabels + mdcols
        mc = ea.fit_xgb(trx[fc].values, trx['log_conductivity'].values, None, p_comp)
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
                    ens=mean_absolute_error(y_te, ens),
                    ens_ng=mean_absolute_error(y_te[te_keep.values], ens[te_keep.values]),
                    wc=wc, oof=oofmae, ens_pred=ens)

    results = [eval_config("M2 repro (+MD raw, no QC)", False),
               eval_config("M3 + calibrated physics", True)]

    # physics-only check on QC-covered test rows
    te_cal = apply_calibration(mda.attach_md(te, md_qc.rename(columns=dict())), md_qc, fits)
    cov = te['id'].isin(md_qc['id']).values
    raw = mda.attach_md(te, md_qc).loc[cov, 'md_logsigma'].values
    cal = te_cal.loc[cov, 'md_logsigma_cal'].values
    y_cov = y_te[cov]

    b = 1.531
    print("\n" + "=" * 88)
    print("  L2 STAGE-A CALIBRATION ABLATION — OBELiX held-out test (n=%d)" % len(te))
    print("=" * 88)
    for r in results:
        print("  %-30s comp %5.3f/%5.3f  ens %5.3f/%5.3f  (%+.1f%% vs baseline)  w=%.2f oof=%.3f"
              % (r['name'], r['comp'], r['comp_ng'], r['ens'], r['ens_ng'],
                 100 * (b - r['ens']) / b, r['wc'], r['oof']))
    print("-" * 88)
    print("  physics-only on %d QC-covered test rows:  raw md_logsigma MAE=%.3f  ->  calibrated MAE=%.3f"
          % (int(cov.sum()), mean_absolute_error(y_cov, raw), mean_absolute_error(y_cov, cal)))
    print("  MD-covered rows ensemble MAE:  M2=%.3f  M3=%.3f"
          % (mean_absolute_error(y_cov, results[0]['ens_pred'][cov]),
             mean_absolute_error(y_cov, results[1]['ens_pred'][cov])))
    print("=" * 88 + "\n")


if __name__ == "__main__":
    run()
