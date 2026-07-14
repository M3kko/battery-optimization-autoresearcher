#!/usr/bin/env python3
"""Re-tune the composition model for the 132-feature Magpie set (cached params
were tuned for ~18 features). Tune by 5-fold CV on train only, eval on the
OBELiX test split. No test-set leakage."""
import os, json, warnings
import numpy as np, pandas as pd, xgboost as xgb, optuna
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from engine_v2_ablation import (add_defects, magpie_table, fit_xgb, BASE, d, META)

warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
EARLY = 30


def prep():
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
    over = set(tr['composition']) & set(te['composition'])
    keep = ~te['composition'].isin(over)
    return tr, te, fc, keep


def cv5(X, y, params):
    kf = KFold(5, shuffle=True, random_state=42); maes = []
    for ti, vi in kf.split(X):
        a, b, c, e = train_test_split(X[ti], y[ti], test_size=0.15, random_state=42)
        m = xgb.XGBRegressor(**params, early_stopping_rounds=EARLY, verbosity=0)
        m.fit(a, c, eval_set=[(b, e)], verbose=False)
        maes.append(mean_absolute_error(y[vi], m.predict(X[vi])))
    return float(np.mean(maes))


def main(n_trials=60):
    tr, te, fc, keep = prep()
    X, y = tr[fc].values, tr['log_conductivity'].values
    Xte, yte = te[fc].values, te['log_conductivity'].values

    def obj(t):
        p = dict(n_estimators=t.suggest_int('n_estimators', 100, 1000),
                 max_depth=t.suggest_int('max_depth', 2, 8),
                 learning_rate=t.suggest_float('learning_rate', 0.005, 0.3, log=True),
                 subsample=t.suggest_float('subsample', 0.4, 1.0),
                 colsample_bytree=t.suggest_float('colsample_bytree', 0.2, 1.0),
                 min_child_weight=t.suggest_int('min_child_weight', 1, 20),
                 reg_alpha=t.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                 reg_lambda=t.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                 gamma=t.suggest_float('gamma', 0, 5.0), random_state=42)
        return cv5(X, y, p)

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(obj, n_trials=n_trials)
    best = {**study.best_params, 'random_state': 42}
    json.dump({**best, 'cv_mae': study.best_value},
              open(os.path.join(BASE, 'xgb_comp_magpie_params.json'), 'w'), indent=2)

    m = fit_xgb(X, y, None, best)
    pred = m.predict(Xte)
    mae = mean_absolute_error(yte, pred)
    mae_ng = mean_absolute_error(yte[keep.values], pred[keep.values])
    print("\n  Re-tuned Magpie comp model")
    print("  best 5-fold CV MAE : %.3f (was 0.864 with old params/feats)" % study.best_value)
    print("  TEST MAE (all 120) : %.3f   (cached-param Magpie comp = 1.008)" % mae)
    print("  TEST MAE (98 ng)   : %.3f   (cached-param = 1.167)" % mae_ng)
    print("  params -> xgb_comp_magpie_params.json\n")


if __name__ == "__main__":
    main()
