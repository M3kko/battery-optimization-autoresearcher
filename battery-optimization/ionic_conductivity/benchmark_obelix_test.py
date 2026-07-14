#!/usr/bin/env python3
"""
benchmark_obelix_test.py — honest held-out evaluation of the current ensemble.

Replicates the EXACT feature construction of FINAL_ensemble.py (Model 1 =
BVSE+composition on OBELiX, Model 2 = composition-only on OBELiX+Liverpool),
trains on the train split, and evaluates on the 121-sample OBELiX *test* split
(data/splits/comp_test.csv) — the same held-out set the OBELiX leaderboard
(RF baseline MAE 1.531) is scored on.

Uses cached Optuna params (xgb_best_params.json / xgb_comp_only_best_params.json)
so the result matches the production model deterministically. No MP / bvlain
calls — BVSE features come from the precomputed table; test samples without a
precomputed barrier run in 'guessed' mode (zeros), exactly as deployment behaves
without a live BVSE calc.
"""
import os, json, glob
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from pymatgen.core import Composition, Element

BASE = os.path.dirname(os.path.abspath(__file__))
EARLY_STOPPING_ROUNDS = 30
META_COLS = ['id', 'composition', 'log_conductivity']


# ── defect proxies (verbatim from FINAL_ensemble.py) ──────────────────────────
def compute_defect_proxies(comp):
    li_actual = comp[Element('Li')] if Element('Li') in comp.elements else 0.0
    li_stoich_deviation = 0.0
    charge_compensation_proxy = 0.0
    dopant_presence = 0.0
    try:
        oxi = comp.add_charges_from_oxi_state_guesses()
        non_li_charge = sum(oxi[sp] * sp.oxi_state for sp in oxi if sp.element.symbol != 'Li')
        li_ideal = -non_li_charge
        li_stoich_deviation = abs(li_actual - li_ideal)
        for sp in oxi:
            expected = sp.element.common_oxidation_states[0] if sp.element.common_oxidation_states else 0
            charge_compensation_proxy += oxi[sp] * abs(sp.oxi_state - expected)
    except Exception:
        pass
    try:
        reduced = comp.reduced_composition
        dopant_presence = float(sum(1 for v in reduced.values() if abs(v - round(v)) > 0.05))
    except Exception:
        pass
    return {'li_stoich_deviation': li_stoich_deviation,
            'charge_compensation_proxy': charge_compensation_proxy,
            'dopant_presence': dopant_presence}


def add_defects(df):
    dv = df['composition'].apply(
        lambda f: pd.Series(compute_defect_proxies(Composition(f)) if isinstance(f, str) and f else
                  {'li_stoich_deviation': np.nan, 'charge_compensation_proxy': np.nan, 'dopant_presence': np.nan}))
    for c in ['li_stoich_deviation', 'charge_compensation_proxy', 'dopant_presence']:
        df[c] = dv[c].fillna(0.0)
    df['defect_strength'] = df['li_stoich_deviation'] + df['dopant_presence']
    return df


# ── li_site_count from CIFs (lazy, only for needed ids) ───────────────────────
def build_li_counts(needed_ids, cif_dirs):
    from pymatgen.io.cif import CifParser
    out = {}
    needed = set(needed_ids)
    for d in cif_dirs:
        for p in glob.glob(os.path.join(d, '*.cif')):
            cid = os.path.splitext(os.path.basename(p))[0]
            if cid in needed and cid not in out:
                try:
                    s = CifParser(p).get_structures(primitive=False)[0]
                    out[cid] = float(s.composition[Element('Li')])
                except Exception:
                    pass
    return out


def _dimensionality(row):
    if pd.isna(row.get('barrier_3d')):
        return np.nan
    if row['barrier_3d'] < 9.99:
        return 3.0
    if row['barrier_2d'] < 9.99:
        return 2.0
    if row['barrier_1d'] < 9.99:
        return 1.0
    return 0.0


def build_model1_features(df, bvse_df, comp_feat_cols, li_counts):
    """Attach BVSE block exactly as FINAL_ensemble.py does. df must have comp feats + defects."""
    df = df.copy()
    merge_cols = [c for c in ['cif_id', 'barrier_1d', 'barrier_2d', 'barrier_3d',
                              'bottleneck_radius', 'accessible_fraction'] if c in bvse_df.columns]
    df = df.merge(bvse_df[merge_cols].rename(columns={'cif_id': 'id'}), on='id', how='left')
    for col in ['bottleneck_radius', 'accessible_fraction']:
        if col not in df.columns:
            df[col] = np.nan
    df['dimensionality'] = df.apply(_dimensionality, axis=1)
    df['li_site_count'] = df['id'].map(li_counts)

    # bvse_source: no cif_metadata.csv -> has barrier == 'real'(1.0), else 'guessed'(0.1)
    df['bvse_source'] = np.where(df['barrier_3d'].isna(), 'guessed', 'real')

    df['bvse_energy'] = df['barrier_3d']
    df['topology_score'] = df['dimensionality'] / 3.0
    df['bvse_anisotropy'] = (df[['barrier_1d', 'barrier_2d', 'barrier_3d']].max(axis=1)
                             - df[['barrier_1d', 'barrier_2d', 'barrier_3d']].min(axis=1))
    value_map = {'bvse_energy': 'bvse_energy', 'topology_score': 'topology_score',
                 'bvse_anisotropy': 'bvse_anisotropy', 'bvse_bottleneck': 'bottleneck_radius',
                 'bvse_accessible': 'accessible_fraction', 'bvse_li_count': 'li_site_count'}
    bvse_value_cols = []
    for feat, src in value_map.items():
        raw = df[feat] if feat in df.columns else df[src]
        df[feat] = raw.fillna(0.0)
        bvse_value_cols.append(feat)
    df['bvse_available'] = (df['bvse_source'] != 'guessed').astype(float)
    df['bvse_energy_inv'] = 1.0 / (df['bvse_energy'] + 1e-6)
    df['li_mobility_capacity'] = df['bvse_accessible'] * df['bvse_li_count']

    defect_cols1 = ['li_stoich_deviation', 'dopant_presence', 'defect_strength']
    bvse_cols = bvse_value_cols + ['bvse_available', 'bvse_energy_inv', 'li_mobility_capacity']
    feat_cols1 = comp_feat_cols + defect_cols1 + bvse_cols
    return df, feat_cols1


def load_params(path):
    with open(path) as f:
        saved = json.load(f)
    return {k: v for k, v in saved.items() if k != 'cv_mae'}, saved.get('cv_mae')


def train_final(X, y, w, params):
    kw = dict(test_size=0.15, random_state=42)
    if w is not None:
        Xtr, Xv, ytr, yv, wtr, _ = train_test_split(X, y, w, **kw)
    else:
        Xtr, Xv, ytr, yv = train_test_split(X, y, **kw); wtr = None
    m = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbosity=0)
    m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xv, yv)], verbose=False)
    return m


def cv_mae(X, y, w, params):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    maes = []
    for tr, va in kf.split(X):
        kw = dict(test_size=0.15, random_state=42)
        if w is not None:
            Xit, Xiv, yit, yiv, wit, _ = train_test_split(X[tr], y[tr], w[tr], **kw)
        else:
            Xit, Xiv, yit, yiv = train_test_split(X[tr], y[tr], **kw); wit = None
        m = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY_STOPPING_ROUNDS, verbosity=0)
        m.fit(Xit, yit, sample_weight=wit, eval_set=[(Xiv, yiv)], verbose=False)
        maes.append(mean_absolute_error(y[va], m.predict(X[va])))
    return float(np.mean(maes)), float(np.std(maes))


def main():
    d = lambda *p: os.path.join(BASE, 'data', *p)
    comp_train_raw = pd.read_csv(d('splits', 'comp_train.csv'))
    obelix_ids = set(comp_train_raw.loc[comp_train_raw['source'] == 'obelix', 'id'])

    train_feat = pd.read_csv(d('features', 'comp_train_features.csv'))
    test_feat = pd.read_csv(d('features', 'comp_test_features.csv'))
    bvse_df = pd.read_csv(d('features', 'bvse_features_combined.csv'))
    comp_feat_cols = [c for c in train_feat.columns if c not in META_COLS]

    # drop rows with NaN composition features
    train_feat = train_feat[~train_feat[comp_feat_cols].isna().any(axis=1)].reset_index(drop=True)
    test_feat = test_feat[~test_feat[comp_feat_cols].isna().any(axis=1)].reset_index(drop=True)

    train_feat = add_defects(train_feat)
    test_feat = add_defects(test_feat)

    needed = set(train_feat['id']) | set(test_feat['id'])
    li_counts = build_li_counts(needed, [d('cifs', 'training'), d('cifs', 'test_candidates'),
                                         d('raw', 'test_cifs', 'test_randomized_cifs'),
                                         d('raw', 'cifs')])

    # ───────── Model 1: BVSE + composition (OBELiX only) ─────────
    tr1 = train_feat[train_feat['id'].isin(obelix_ids)].reset_index(drop=True)
    tr1, feat_cols1 = build_model1_features(tr1, bvse_df, comp_feat_cols, li_counts)
    te1, _ = build_model1_features(test_feat, bvse_df, comp_feat_cols, li_counts)

    X1, y1 = tr1[feat_cols1].values, tr1['log_conductivity'].values
    w1 = tr1['bvse_source'].map({'real': 1.0, 'proxy': 0.5, 'guessed': 0.1}).values
    Xte1, yte1 = te1[feat_cols1].values, te1['log_conductivity'].values
    p1, cached1 = load_params(os.path.join(BASE, 'xgb_best_params.json'))
    cvm1, cvs1 = cv_mae(X1, y1, w1, p1)
    m1 = train_final(X1, y1, w1, p1)
    pred1 = m1.predict(Xte1)
    test_mae1 = mean_absolute_error(yte1, pred1)

    # ───────── Model 2: composition only (OBELiX + Liverpool) ─────────
    defect_cols2 = ['li_stoich_deviation', 'dopant_presence', 'defect_strength']
    feat_cols2 = comp_feat_cols + defect_cols2
    X2, y2 = train_feat[feat_cols2].values, train_feat['log_conductivity'].values
    Xte2, yte2 = test_feat[feat_cols2].values, test_feat['log_conductivity'].values
    p2, cached2 = load_params(os.path.join(BASE, 'xgb_comp_only_best_params.json'))
    cvm2, cvs2 = cv_mae(X2, y2, None, p2)
    m2 = train_final(X2, y2, None, p2)
    pred2 = m2.predict(Xte2)
    test_mae2 = mean_absolute_error(yte2, pred2)

    # ───────── Ensemble (inverse-CV-MAE weights) ─────────
    inv1, inv2 = 1.0 / cvm1, 1.0 / cvm2
    we1, we2 = inv1 / (inv1 + inv2), inv2 / (inv1 + inv2)
    # align test rows by id for ensembling
    p1s = pd.Series(pred1, index=te1['id'].values)
    p2s = pd.Series(pred2, index=test_feat['id'].values)
    ys = pd.Series(yte2, index=test_feat['id'].values)
    common = [i for i in p2s.index if i in set(p1s.index)]
    ens = we1 * p1s.loc[common].values + we2 * p2s.loc[common].values
    ens_mae = mean_absolute_error(ys.loc[common].values, ens)

    n_bvse_test = int((~te1['barrier_3d'].isna()).sum())
    # subset MAE on the 39 test samples that actually have BVSE
    has_b = ~te1['barrier_3d'].isna()
    mae1_bvse_only = mean_absolute_error(yte1[has_b.values], pred1[has_b.values]) if has_b.any() else float('nan')

    noise_floor = 0.41
    baseline = 1.531

    print("\n" + "=" * 70)
    print("  HONEST HELD-OUT BENCHMARK  —  OBELiX test split (n=%d)" % len(test_feat))
    print("=" * 70)
    print("  %d/%d test samples have precomputed BVSE (rest run 'guessed')" % (n_bvse_test, len(te1)))
    print("-" * 70)
    print("  %-34s %8s %8s" % ("Model", "CV MAE", "TEST MAE"))
    print("  %-34s %8s %8s" % ("(cached CV in json)", "", ""))
    print("-" * 70)
    print("  %-34s %8.3f %8.3f   (cached %.3f)" % ("Model 1  BVSE+comp (OBELiX)", cvm1, test_mae1, cached1 or float('nan')))
    print("  %-34s %8s %8.3f" % ("   └ on 39 BVSE-present only", "", mae1_bvse_only))
    print("  %-34s %8.3f %8.3f   (cached %.3f)" % ("Model 2  comp-only (full)", cvm2, test_mae2, cached2 or float('nan')))
    print("  %-34s %8.3f %8.3f" % ("ENSEMBLE  (w1=%.3f w2=%.3f)" % (we1, we2), we1 * cvm1 + we2 * cvm2, ens_mae))
    print("-" * 70)
    print("  Reference: OBELiX RF baseline TEST MAE = %.3f" % baseline)
    print("  Experimental noise floor (MAD)         = %.2f" % noise_floor)
    print("-" * 70)
    print("  Ensemble vs baseline: %.1f%% better on the SAME held-out metric"
          % (100 * (baseline - ens_mae) / baseline))
    print("  Reducible error remaining (test - floor) = %.3f" % (ens_mae - noise_floor))
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
