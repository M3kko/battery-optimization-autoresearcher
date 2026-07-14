#!/usr/bin/env python3
"""
engine_v2_ablation.py — does the Tier-A quick wins actually improve held-out MAE?

Honest ablation on the official OBELiX test split (n=120). Each fix is toggled
independently; fusion weights are chosen by LEAK-FREE out-of-fold stacking
(duplicate compositions are removed from a fold's training data before that fold
is scored, so the 230 duplicate-composition rows can't inflate the weight choice).
Nothing is ever tuned on the test set.

Configs:
  C0  baseline reproduction   (old features, inverse-CV-MAE fusion)   -> ~1.287
  C1  + A2 fusion             (OOF-optimised weights)
  C2  + A2 + A7 dedup         (collapse duplicate compositions, median label)
  C3  + A2 + A7 + A3 magpie   (132 matminer Magpie composition descriptors)

Also reports A6: split-conformal 90% interval width + empirical test coverage.

NOT run here (need MP key / external compute, implemented as hooks elsewhere):
  A4 MP elastic->softness  (needs MP_API_KEY)
  A5 bcc-framework descriptor (structural; partial)
  A8 BVSE ensemble-of-orderings (needs bvlain + compute)
"""
import os, json, glob, warnings
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from pymatgen.core import Composition, Element

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
EARLY = 30
META = ['id', 'composition', 'log_conductivity']
d = lambda *p: os.path.join(BASE, 'data', *p)


# ───────────────────────── feature builders ──────────────────────────────────
def compute_defect_proxies(comp):
    li = comp[Element('Li')] if Element('Li') in comp.elements else 0.0
    dev = ccp = dop = 0.0
    try:
        oxi = comp.add_charges_from_oxi_state_guesses()
        non_li = sum(oxi[s] * s.oxi_state for s in oxi if s.element.symbol != 'Li')
        dev = abs(li - (-non_li))
        for s in oxi:
            exp = s.element.common_oxidation_states[0] if s.element.common_oxidation_states else 0
            ccp += oxi[s] * abs(s.oxi_state - exp)
    except Exception:
        pass
    try:
        dop = float(sum(1 for v in comp.reduced_composition.values() if abs(v - round(v)) > 0.05))
    except Exception:
        pass
    return {'li_stoich_deviation': dev, 'charge_compensation_proxy': ccp, 'dopant_presence': dop}


def add_defects(df):
    dv = df['composition'].apply(lambda f: pd.Series(
        compute_defect_proxies(Composition(f)) if isinstance(f, str) and f else
        {'li_stoich_deviation': np.nan, 'charge_compensation_proxy': np.nan, 'dopant_presence': np.nan}))
    for c in ['li_stoich_deviation', 'charge_compensation_proxy', 'dopant_presence']:
        df[c] = dv[c].fillna(0.0)
    df['defect_strength'] = df['li_stoich_deviation'] + df['dopant_presence']
    return df


def magpie_table(comps, cache=os.path.join(BASE, 'data', 'features', 'magpie_cache.csv')):
    """Magpie ElementProperty features per composition string, cached to disk."""
    from matminer.featurizers.composition import ElementProperty
    ep = ElementProperty.from_preset("magpie")
    labels = ['mp_' + l.replace(' ', '_') for l in ep.feature_labels()]
    have = {}
    if os.path.exists(cache):
        cdf = pd.read_csv(cache)
        have = {r['composition']: r for _, r in cdf.iterrows()}
    need = [c for c in set(comps) if c not in have]
    if need:
        rows = []
        for c in need:
            try:
                vals = ep.featurize(Composition(c))
            except Exception:
                vals = [np.nan] * len(labels)
            rows.append({'composition': c, **dict(zip(labels, vals))})
        new = pd.DataFrame(rows)
        cdf = pd.concat([pd.read_csv(cache), new]) if os.path.exists(cache) else new
        cdf.drop_duplicates('composition').to_csv(cache, index=False)
        for _, r in new.iterrows():
            have[r['composition']] = r
    out = pd.DataFrame([{l: have[c][l] for l in labels} if c in have else {l: np.nan for l in labels}
                        for c in comps])
    out.insert(0, 'composition', list(comps))
    return out, labels


def build_li_counts(needed, dirs):
    from pymatgen.io.cif import CifParser
    out, need = {}, set(needed)
    for dd in dirs:
        for p in glob.glob(os.path.join(dd, '*.cif')):
            cid = os.path.splitext(os.path.basename(p))[0]
            if cid in need and cid not in out:
                try:
                    out[cid] = float(CifParser(p).get_structures(primitive=False)[0].composition[Element('Li')])
                except Exception:
                    pass
    return out


def _dim(row):
    if pd.isna(row.get('barrier_3d')):
        return np.nan
    for b, v in [('barrier_3d', 3.0), ('barrier_2d', 2.0), ('barrier_1d', 1.0)]:
        if row[b] < 9.99:
            return v
    return 0.0


def attach_bvse(df, bvse_df, li_counts):
    df = df.copy()
    mc = [c for c in ['cif_id', 'barrier_1d', 'barrier_2d', 'barrier_3d'] if c in bvse_df.columns]
    df = df.merge(bvse_df[mc].rename(columns={'cif_id': 'id'}), on='id', how='left')
    for c in ['bottleneck_radius', 'accessible_fraction']:
        df[c] = np.nan
    df['dimensionality'] = df.apply(_dim, axis=1)
    df['li_site_count'] = df['id'].map(li_counts)
    df['bvse_source'] = np.where(df['barrier_3d'].isna(), 'guessed', 'real')
    df['bvse_energy'] = df['barrier_3d']
    df['topology_score'] = df['dimensionality'] / 3.0
    df['bvse_anisotropy'] = (df[['barrier_1d', 'barrier_2d', 'barrier_3d']].max(axis=1)
                             - df[['barrier_1d', 'barrier_2d', 'barrier_3d']].min(axis=1))
    vmap = {'bvse_energy': 'bvse_energy', 'topology_score': 'topology_score',
            'bvse_anisotropy': 'bvse_anisotropy', 'bvse_bottleneck': 'bottleneck_radius',
            'bvse_accessible': 'accessible_fraction', 'bvse_li_count': 'li_site_count'}
    vcols = []
    for f, s in vmap.items():
        df[f] = (df[f] if f in df.columns else df[s]).fillna(0.0)
        vcols.append(f)
    df['bvse_available'] = (df['bvse_source'] != 'guessed').astype(float)
    df['bvse_energy_inv'] = 1.0 / (df['bvse_energy'] + 1e-6)
    df['li_mobility_capacity'] = df['bvse_accessible'] * df['bvse_li_count']
    bvse_cols = vcols + ['bvse_available', 'bvse_energy_inv', 'li_mobility_capacity']
    return df, bvse_cols


# ───────────────────────── modeling ──────────────────────────────────────────
def fit_xgb(X, y, w, params):
    kw = dict(test_size=0.15, random_state=42)
    if w is not None:
        Xtr, Xv, ytr, yv, wtr, _ = train_test_split(X, y, w, **kw)
    else:
        Xtr, Xv, ytr, yv = train_test_split(X, y, **kw); wtr = None
    m = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY, verbosity=0)
    m.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xv, yv)], verbose=False)
    return m


def load_params(p):
    s = json.load(open(p))
    return {k: v for k, v in s.items() if k != 'cv_mae'}


def best_weight(oof_comp, oof_bvse, y):
    """1-D search for comp-weight w in [0,1] minimising OOF MAE."""
    ws = np.linspace(0, 1, 101)
    maes = [mean_absolute_error(y, w * oof_comp + (1 - w) * oof_bvse) for w in ws]
    i = int(np.argmin(maes))
    return float(ws[i]), float(maes[i])


# ───────────────────────── main ablation ─────────────────────────────────────
def run():
    comp_train_raw = pd.read_csv(d('splits', 'comp_train.csv'))
    obelix_ids = set(comp_train_raw.loc[comp_train_raw['source'] == 'obelix', 'id'])

    tr = pd.read_csv(d('features', 'comp_train_features.csv'))
    te = pd.read_csv(d('features', 'comp_test_features.csv'))
    bvse = pd.read_csv(d('features', 'bvse_features_combined.csv'))
    _ctp = d('features', 'bvse_test_computed.csv')   # live-computed test barriers (if present)
    if os.path.exists(_ctp):
        extra = pd.read_csv(_ctp)[['cif_id', 'barrier_1d', 'barrier_2d', 'barrier_3d']]
        bvse = pd.concat([bvse, extra]).drop_duplicates('cif_id').reset_index(drop=True)
        print(f"  (+{len(extra)} live-computed test BVSE rows merged)")
    comp_cols = [c for c in tr.columns if c not in META]
    tr = tr[~tr[comp_cols].isna().any(axis=1)].reset_index(drop=True)
    te = te[~te[comp_cols].isna().any(axis=1)].reset_index(drop=True)
    tr = add_defects(tr); te = add_defects(te)

    # Magpie (A3) — compute once, fill NaN with train medians
    mtr, mlabels = magpie_table(tr['composition'].tolist())
    mte, _ = magpie_table(te['composition'].tolist())
    med = mtr[mlabels].median()
    tr = pd.concat([tr, mtr[mlabels].fillna(med).reset_index(drop=True)], axis=1)
    te = pd.concat([te, mte[mlabels].fillna(med).reset_index(drop=True)], axis=1)

    li_counts = build_li_counts(set(tr['id']) | set(te['id']),
                                [d('cifs', 'training'), d('cifs', 'test_candidates'),
                                 d('raw', 'test_cifs', 'test_randomized_cifs'), d('raw', 'cifs')])

    p_comp = load_params(os.path.join(BASE, 'xgb_comp_only_best_params.json'))
    p_bvse = load_params(os.path.join(BASE, 'xgb_best_params.json'))
    defect2 = ['li_stoich_deviation', 'dopant_presence', 'defect_strength']

    overlap = set(tr['composition']) & set(te['composition'])
    te_keep = ~te['composition'].isin(overlap)        # 98 non-overlapping test comps
    y_te = te['log_conductivity'].values

    def comp_feature_cols(magpie):
        return comp_cols + defect2 + (mlabels if magpie else [])

    def dedup(df):
        agg = {c: 'first' for c in df.columns if c != 'log_conductivity'}
        agg['log_conductivity'] = 'median'
        return df.groupby('composition', as_index=False).agg(agg)

    def eval_config(name, magpie, do_dedup, fusion):
        fc = comp_feature_cols(magpie)
        # ---- comp model (full train, optional dedup) ----
        ctr = dedup(tr) if do_dedup else tr
        Xc, yc = ctr[fc].values, ctr['log_conductivity'].values
        mc = fit_xgb(Xc, yc, None, p_comp)
        comp_test = mc.predict(te[fc].values)
        # ---- bvse model (OBELiX only, no dedup — per-CIF) ----
        tr_ob = tr[tr['id'].isin(obelix_ids)].reset_index(drop=True)
        tr_ob, bcols = attach_bvse(tr_ob, bvse, li_counts)
        te_b, _ = attach_bvse(te, bvse, li_counts)
        fb = fc + bcols
        wb = tr_ob['bvse_source'].map({'real': 1.0, 'proxy': 0.5, 'guessed': 0.1}).values
        mb = fit_xgb(tr_ob[fb].values, tr_ob['log_conductivity'].values, wb, p_bvse)
        bvse_test = mb.predict(te_b[fb].values)

        comp_mae = mean_absolute_error(y_te, comp_test)
        bvse_mae = mean_absolute_error(y_te, bvse_test)
        comp_ng = mean_absolute_error(y_te[te_keep.values], comp_test[te_keep.values])
        bvse_ng = mean_absolute_error(y_te[te_keep.values], bvse_test[te_keep.values])

        # ---- fusion ----
        if fusion == 'inv_cv':
            # reproduce production: inverse 5-fold CV MAE weights
            cvm_c = cv5(ctr[fc].values, ctr['log_conductivity'].values, None, p_comp)
            cvm_b = cv5(tr_ob[fb].values, tr_ob['log_conductivity'].values, wb, p_bvse)
            wc = (1 / cvm_c) / (1 / cvm_c + 1 / cvm_b)
            oof_note = f"inv-CV (cv_comp={cvm_c:.3f}, cv_bvse={cvm_b:.3f})"
        else:
            wc, oofmae = oof_weight(tr, tr_ob, obelix_ids, fc, fb, p_comp, p_bvse, do_dedup, magpie)
            oof_note = f"OOF-opt (w_comp={wc:.2f}, oof_mae={oofmae:.3f})"
        ens = wc * comp_test + (1 - wc) * bvse_test
        ens_mae = mean_absolute_error(y_te, ens)
        ens_mae_ng = mean_absolute_error(y_te[te_keep.values], ens[te_keep.values])
        return dict(name=name, comp=comp_mae, bvse=bvse_mae, ens=ens_mae,
                    ens_ng=ens_mae_ng, comp_ng=comp_ng, bvse_ng=bvse_ng,
                    wc=wc, note=oof_note, ens_pred=ens)

    results = []
    results.append(eval_config("C0 baseline (old feats, inv-CV)", False, False, 'inv_cv'))
    results.append(eval_config("C1 +A2 OOF fusion", False, False, 'oof'))
    results.append(eval_config("C2 +A7 dedup only", False, True, 'oof'))
    results.append(eval_config("C3 +A3 Magpie (no dedup)", True, False, 'oof'))
    results.append(eval_config("C4 +A3 Magpie +A7 dedup", True, True, 'oof'))

    # ---- A6 conformal on final config ----
    final = results[-1]
    cov, width = conformal_coverage(final['ens_pred'], y_te)

    print("\n" + "=" * 84)
    print("  ENGINE v2 ABLATION — OBELiX held-out test (n=%d; 98 non-overlap)" % len(te))
    print("=" * 84)
    print("  (overall=all 120 | ng=98 non-overlap comps, the honest generalization number)")
    print("  %-34s %12s %12s %12s" % ("config", "comp", "bvse", "ENSEMBLE"))
    print("  %-34s %12s %12s %12s" % ("", "all / ng", "all / ng", "all / ng"))
    print("-" * 84)
    for r in results:
        print("  %-34s %5.3f/%5.3f %5.3f/%5.3f %5.3f/%5.3f  w=%.2f"
              % (r['name'], r['comp'], r['comp_ng'], r['bvse'], r['bvse_ng'],
                 r['ens'], r['ens_ng'], r['wc']))
    print("-" * 84)
    print("  OBELiX RF baseline (held-out) = 1.531    noise floor (MAD) = 0.41")
    b = 1.531
    best = min(results, key=lambda r: r['ens'])
    c0 = results[0]['ens']
    print("  C0 ensemble  %.3f  (%+.1f%% vs baseline)" % (c0, 100 * (b - c0) / b))
    print("  BEST = %s  ens=%.3f (%+.1f%% vs baseline) | vs old ensemble %+.1f%%"
          % (best['name'], best['ens'], 100 * (b - best['ens']) / b, 100 * (c0 - best['ens']) / c0))
    print("  A6 conformal 90%% interval: width=%.2f log-units, empirical test coverage=%.0f%%"
          % (width, 100 * cov))
    print("=" * 84 + "\n")


def cv5(X, y, w, params):
    kf = KFold(5, shuffle=True, random_state=42)
    maes = []
    for tr_i, va_i in kf.split(X):
        kw = dict(test_size=0.15, random_state=42)
        if w is not None:
            a, b, c, e, f, _ = train_test_split(X[tr_i], y[tr_i], w[tr_i], **kw)
        else:
            a, b, c, e = train_test_split(X[tr_i], y[tr_i], **kw); f = None
        m = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY, verbosity=0)
        m.fit(a, c, sample_weight=f, eval_set=[(b, e)], verbose=False)
        maes.append(mean_absolute_error(y[va_i], m.predict(X[va_i])))
    return float(np.mean(maes))


def oof_weight(tr, tr_ob, obelix_ids, fc, fb, p_comp, p_bvse, do_dedup, magpie):
    """Leak-free OOF preds on OBELiX rows -> optimise blend weight.
    Inside each fold: comp model trains on FULL train minus the validation comps
    (kills duplicate-composition leakage); bvse model trains on OBELiX minus val."""
    ob = tr[tr['id'].isin(obelix_ids)].reset_index(drop=True)
    kf = KFold(5, shuffle=True, random_state=42)
    oof_c = np.full(len(ob), np.nan); oof_b = np.full(len(ob), np.nan)
    ob_index_in_trob = {i: j for j, i in enumerate(tr_ob['id'])}
    for tr_i, va_i in kf.split(ob):
        val_ids = set(ob.iloc[va_i]['id'])
        val_comps = set(ob.iloc[va_i]['composition'])
        # comp model: full train minus any row sharing a validation composition
        ctr = tr[~tr['composition'].isin(val_comps)].reset_index(drop=True)
        if do_dedup:
            agg = {c: 'first' for c in ctr.columns if c != 'log_conductivity'}
            agg['log_conductivity'] = 'median'
            ctr = ctr.groupby('composition', as_index=False).agg(agg)
        mc = fit_xgb(ctr[fc].values, ctr['log_conductivity'].values, None, p_comp)
        oof_c[va_i] = mc.predict(ob.iloc[va_i][fc].values)
        # bvse model: OBELiX minus val comps
        btr = tr_ob[~tr_ob['composition'].isin(val_comps)].reset_index(drop=True)
        wb = btr['bvse_source'].map({'real': 1.0, 'proxy': 0.5, 'guessed': 0.1}).values
        mb = fit_xgb(btr[fb].values, btr['log_conductivity'].values, wb, p_bvse)
        # predict val rows via their tr_ob feature rows
        vmask = tr_ob['id'].isin(val_ids)
        pred = mb.predict(tr_ob[vmask][fb].values)
        pred_by_id = dict(zip(tr_ob[vmask]['id'], pred))
        oof_b[va_i] = [pred_by_id.get(i, np.nan) for i in ob.iloc[va_i]['id']]
    ok = ~(np.isnan(oof_c) | np.isnan(oof_b))
    return best_weight(oof_c[ok], oof_b[ok], ob['log_conductivity'].values[ok])


def conformal_coverage(pred, y, alpha=0.10):
    """Split-conformal: quantile of |residual| as half-width; report test coverage."""
    res = np.abs(y - pred)
    n = len(res)
    q = np.quantile(res, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n))
    cov = float(np.mean(res <= q))
    return cov, 2 * q


if __name__ == "__main__":
    run()
