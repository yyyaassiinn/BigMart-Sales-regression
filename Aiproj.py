import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# ============================================================
# 1. LOAD DATA
# ============================================================
TRAIN_PATH      = r"train.csv"
TEST_PATH       = r"test.csv"
SAMPLE_SUB_PATH = r"sample_submission.csv"
OUTPUT_PATH     = r"submission_final.csv"

df = pd.read_csv(TRAIN_PATH)
dz = pd.read_csv(TEST_PATH)

X = df.copy()
z = dz.copy()




# ============================================================
# 2. CLEAN X2 — TRAIN
# ============================================================
X['X2'] = pd.to_numeric(X['X2'], errors='coerce')
X['X2'] = X['X2'].fillna(X.groupby('X1')['X2'].transform('mean'))
X2_median = X['X2'].median()
X['X2'] = X['X2'].fillna(X2_median)

# Save IQR stats from TRAIN to reuse on test
Q1_X2, Q3_X2 = X['X2'].quantile(0.25), X['X2'].quantile(0.75)
IQR_X2 = Q3_X2 - Q1_X2
X['X2'] = X['X2'].clip(Q1_X2 - 1.5 * IQR_X2, Q3_X2 + 1.5 * IQR_X2)

# ============================================================
# 3. CLEAN X3 — TRAIN
# ============================================================
X3_map = {
    'low fat': 'Low Fat', 'lf': 'Low Fat', 'lowfat': 'Low Fat', 'low-fat': 'Low Fat',
    'regular': 'Regular', 'reg': 'Regular', 'r': 'Regular',
    'non fat': 'Regular', 'non-fat': 'Regular'
}
X['X3'] = X['X3'].astype(str).str.strip().str.lower().replace(X3_map)
X.loc[X['X1'].str.startswith('NC'), 'X3'] = 'Non-Edible'
X['X3'] = X['X3'].fillna('Low Fat')

# ============================================================
# 4. CLEAN X4 — TRAIN
# ============================================================
X['X4'] = pd.to_numeric(X['X4'], errors='coerce')
X.loc[X['X4'] == 0, 'X4'] = np.nan
X['X4'] = X['X4'].fillna(X.groupby('X5')['X4'].transform('mean'))
X4_median = X['X4'].median()          # ← defined here, used on test
X['X4'] = X['X4'].fillna(X4_median)

# Save IQR stats from TRAIN to reuse on test
Q1_X4, Q3_X4 = X['X4'].quantile(0.25), X['X4'].quantile(0.75)
IQR_X4 = Q3_X4 - Q1_X4
X['X4'] = X['X4'].clip(lower=Q1_X4 - 1.5 * IQR_X4, upper=Q3_X4 + 1.5 * IQR_X4)

# ============================================================
# 5. CLEAN X9 — TRAIN
# ============================================================
def map_x9(val):
    if isinstance(val, str):
        v = val.lower().strip()
        if v.startswith('m'): return 'Medium'
        if v.startswith('s'): return 'Small'
        if v.startswith('h'): return 'High'
    return np.nan

X['X9'] = X['X9'].apply(map_x9)
mode_memory = X.groupby('X11')['X9'].apply(
    lambda x: x.mode().iloc[0] if not x.mode().empty else "Small"
)
X['X9'] = X['X9'].fillna(X['X11'].map(mode_memory))
X['X9'] = X['X9'].fillna("Small")

# ============================================================
# 6. CLEAN X6 — TRAIN
# ============================================================
X['X6'] = pd.to_numeric(X['X6'], errors='coerce')
X6_median = X['X6'].median()
X['X6'] = X['X6'].fillna(X6_median)
X['X6_Log'] = np.log1p(X['X6'])

# Save bins from qcut to reuse on test with pd.cut
X['Price_Tier'], price_bins = pd.qcut(
    X['X6'], q=4, labels=['Tier1','Tier2','Tier3','Tier4'],
    retbins=True, duplicates='drop'
)

# ============================================================
# 7. CLEAN X11 — TRAIN
# ============================================================
X11_map = {
    'supermarket type1':  'Supermarket Type1',
    'supermarket type 1': 'Supermarket Type1',
    's.m. type1':         'Supermarket Type1',
    'sm type1':           'Supermarket Type1',
    'type 1':             'Supermarket Type1',
    'supermarket type2':  'Supermarket Type2',
    'type 2':             'Supermarket Type2',
    'supermarket type3':  'Supermarket Type3',
    'type 3':             'Supermarket Type3',
    'grocery store':      'Grocery Store',
    'gs':                 'Grocery Store'
}
X['X11'] = X['X11'].astype(str).str.lower().str.strip().replace(X11_map)
X11_mode = X['X11'].mode()[0]
X['X11'] = X['X11'].fillna(X11_mode)


# ============================================================
# 8. SAME CLEANING — TEST (only uses stats saved from train)
# ============================================================

# X2
z['X2'] = pd.to_numeric(z['X2'], errors='coerce')
z['X2'] = z['X2'].fillna(z.groupby('X1')['X2'].transform('mean'))
z['X2'] = z['X2'].fillna(X2_median)                          # train median
z['X2'] = z['X2'].clip(Q1_X2 - 1.5 * IQR_X2, Q3_X2 + 1.5 * IQR_X2)  # train bounds

# X3
z['X3'] = z['X3'].astype(str).str.strip().str.lower().replace(X3_map)
z.loc[z['X1'].str.startswith('NC'), 'X3'] = 'Non-Edible'
z['X3'] = z['X3'].fillna('Low Fat')

# X4
z['X4'] = pd.to_numeric(z['X4'], errors='coerce')
z.loc[z['X4'] == 0, 'X4'] = np.nan
z['X4'] = z['X4'].fillna(z.groupby('X5')['X4'].transform('mean'))
z['X4'] = z['X4'].fillna(X4_median)                          # train median
z['X4'] = z['X4'].clip(lower=Q1_X4 - 1.5 * IQR_X4,
                        upper=Q3_X4 + 1.5 * IQR_X4)          # train bounds

# X9
z['X9'] = z['X9'].apply(map_x9)
z['X9'] = z['X9'].fillna(z['X11'].map(mode_memory))          # train mode_memory
z['X9'] = z['X9'].fillna("Small")

# X6
z['X6'] = pd.to_numeric(z['X6'], errors='coerce')
z['X6'] = z['X6'].fillna(X6_median)                          # train median
z['X6_Log'] = np.log1p(z['X6'])

# Price_Tier — use pd.cut with TRAIN bins, not pd.qcut (which would make new bins)
z['Price_Tier'] = pd.cut(
    z['X6'], bins=price_bins,
    labels=['Tier1','Tier2','Tier3','Tier4'],
    include_lowest=True
)
z['Price_Tier'] = z['Price_Tier'].fillna('Tier1')             # fallback for out-of-range

# X11
z['X11'] = z['X11'].astype(str).str.lower().str.strip().replace(X11_map)
z['X11'] = z['X11'].fillna(X11_mode)                         # train mode
# ============================================================
# 9. TARGET — extract Y, drop from features
# ============================================================
Y    = pd.to_numeric(X['Y'], errors='coerce')
mask = Y.notna()
X    = X.loc[mask].copy()
Y    = Y.loc[mask].copy()
X    = X.drop(columns=['Y'])

# ============================================================
# 10. FEATURE ENGINEERING
# ============================================================
X['Age_Feature']   = 2026 - X['X8']
z['Age_Feature']   = 2026 - z['X8']

X['X6_log']        = np.log1p(X['X6'])
z['X6_log']        = np.log1p(z['X6'])

X['Weight_x_MRP']  = X['X2'] * X['X4']
z['Weight_x_MRP']  = z['X2'] * z['X4']

X['MRP_per_Weight'] = X['X4'] / (X['X2'] + 1e-5)
z['MRP_per_Weight'] = z['X4'] / (z['X2'] + 1e-5)

# ============================================================
# 11. PREPARE BOTH DATA VERSIONS
# ============================================================
CAT_COLS = ['X3', 'X9', 'X11']

# -- Version A: CatBoost (CAT_COLS stay as raw strings) ------
X_cat = X.copy()
z_cat = z.copy()
for col in CAT_COLS:
    X_cat[col] = X_cat[col].astype(str)
    z_cat[col] = z_cat[col].astype(str)

X_cat = pd.get_dummies(X_cat,
    columns=[c for c in X_cat.columns
             if X_cat[c].dtype == object and c not in CAT_COLS],
    drop_first=True)
z_cat = pd.get_dummies(z_cat,
    columns=[c for c in z_cat.columns
             if z_cat[c].dtype == object and c not in CAT_COLS],
    drop_first=True)
z_cat = z_cat.reindex(columns=X_cat.columns, fill_value=0)
cat_feature_indices = [X_cat.columns.get_loc(c)
                       for c in CAT_COLS if c in X_cat.columns]

# -- Version B: all other models (fully numeric) -------------
X_enc = pd.get_dummies(X, drop_first=True)
z_enc = pd.get_dummies(z, drop_first=True)
z_enc = z_enc.reindex(columns=X_enc.columns, fill_value=0)
for col in ['X2', 'X4', 'X6']:
    X_enc = X_enc.drop(columns=[col], errors='ignore')
    z_enc = z_enc.drop(columns=[col], errors='ignore')

X_cat_arr = X_cat.values
z_cat_arr = z_cat.values
X_enc_arr = X_enc.values.astype(np.float32)
z_enc_arr = z_enc.values.astype(np.float32)
Y_arr     = Y.values

print(f"Train rows : {len(Y_arr)}")
print(f"CatBoost features : {X_cat_arr.shape[1]}")
print(f"Other model features: {X_enc_arr.shape[1]}")

# ============================================================
# 12. 5-FOLD OOF STACKING
#     Each model trains on 4 folds, predicts the 5th → OOF.
#     Test preds are averaged across all 5 fold models.
#     Ridge meta-learner is then trained on the 5 OOF columns.
# ============================================================
from sklearn.model_selection        import KFold
from sklearn.linear_model           import Ridge
from sklearn.ensemble               import (GradientBoostingRegressor,
                                            HistGradientBoostingRegressor,
                                            StackingRegressor)
from sklearn.metrics                import mean_squared_error
from catboost                       import CatBoostRegressor
from xgboost                        import XGBRegressor
from lightgbm                       import LGBMRegressor, early_stopping, log_evaluation

FOLDS = 5
kf    = KFold(n_splits=FOLDS, shuffle=True, random_state=42)
N_TR  = len(Y_arr)
N_TE  = len(z_cat_arr)

# Storage: one column per base model
oof  = {k: np.zeros(N_TR) for k in ['cb','xgb','lgb','gbr','hgb']}
test = {k: np.zeros(N_TE) for k in ['cb','xgb','lgb','gbr','hgb']}

# ── model configs ───────────────────────────────────────────
cb_params = dict(
    iterations=4000, learning_rate=0.02, depth=7,
    l2_leaf_reg=4.0, bagging_temperature=0.3,
    random_strength=1.0, border_count=254,
    min_data_in_leaf=8, loss_function='RMSE',
    eval_metric='RMSE', random_seed=42,
    verbose=False, early_stopping_rounds=150,
    use_best_model=True,
    cat_features=cat_feature_indices,
)
xgb_params = dict(
    n_estimators=4000, learning_rate=0.02, max_depth=6,
    min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.05, reg_lambda=1.0, random_state=42,
    n_jobs=-1, verbosity=0, tree_method='hist',
    early_stopping_rounds=150,
)
lgb_params = dict(
    n_estimators=4000, learning_rate=0.02, num_leaves=63,
    min_child_samples=15, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.7, reg_alpha=0.05, reg_lambda=1.0,
    random_state=42, n_jobs=-1, verbose=-1,
)
gbr_params = dict(
    n_estimators=500, learning_rate=0.05, max_depth=5,
    min_samples_leaf=10, subsample=0.8,
    validation_fraction=0.1, n_iter_no_change=40,
    random_state=42,
)
hgb_params = dict(
    max_iter=1000, learning_rate=0.02, max_depth=6,
    min_samples_leaf=15, l2_regularization=0.1,
    early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=40, random_state=42,
)

print('\n' + '='*70)
print('  5-Fold Stacking: CatBoost | XGBoost | LightGBM | GBR | HistGBR')
print('='*70)

for fold, (tr_i, val_i) in enumerate(kf.split(X_enc_arr, Y_arr), 1):
    y_tr  = Y_arr[tr_i]
    y_val = Y_arr[val_i]

    # slices
    Xc_tr,  Xc_val  = X_cat_arr[tr_i], X_cat_arr[val_i]
    Xe_tr,  Xe_val  = X_enc_arr[tr_i], X_enc_arr[val_i]

    # ── CatBoost ─────────────────────────────────────────────
    cb = CatBoostRegressor(**cb_params)
    cb.fit(Xc_tr, y_tr, eval_set=(Xc_val, y_val), plot=False)
    oof['cb'][val_i]  = cb.predict(Xc_val)
    test['cb']       += cb.predict(z_cat_arr) / FOLDS
    r_cb = np.sqrt(mean_squared_error(y_val, oof['cb'][val_i]))

    # ── XGBoost ──────────────────────────────────────────────
    xgb_m = XGBRegressor(**xgb_params)
    xgb_m.fit(Xe_tr, y_tr,
              eval_set=[(Xe_val, y_val)], verbose=False)
    oof['xgb'][val_i]  = xgb_m.predict(Xe_val)
    test['xgb']       += xgb_m.predict(z_enc_arr) / FOLDS
    r_xgb = np.sqrt(mean_squared_error(y_val, oof['xgb'][val_i]))

    # ── LightGBM ─────────────────────────────────────────────
    lgb_m = LGBMRegressor(**lgb_params)
    lgb_m.fit(Xe_tr, y_tr,
              eval_set=[(Xe_val, y_val)],
              callbacks=[early_stopping(150, verbose=False),
                         log_evaluation(-1)])
    oof['lgb'][val_i]  = lgb_m.predict(Xe_val)
    test['lgb']       += lgb_m.predict(z_enc_arr) / FOLDS
    r_lgb = np.sqrt(mean_squared_error(y_val, oof['lgb'][val_i]))

    # ── GradientBoostingRegressor ─────────────────────────────
    gbr = GradientBoostingRegressor(**gbr_params)
    gbr.fit(Xe_tr, y_tr)
    oof['gbr'][val_i]  = gbr.predict(Xe_val)
    test['gbr']       += gbr.predict(z_enc_arr) / FOLDS
    r_gbr = np.sqrt(mean_squared_error(y_val, oof['gbr'][val_i]))

    # ── HistGradientBoostingRegressor ─────────────────────────
    hgb = HistGradientBoostingRegressor(**hgb_params)
    hgb.fit(Xe_tr, y_tr)
    oof['hgb'][val_i]  = hgb.predict(Xe_val)
    test['hgb']       += hgb.predict(z_enc_arr) / FOLDS
    r_hgb = np.sqrt(mean_squared_error(y_val, oof['hgb'][val_i]))

    print(f"Fold {fold} | CB {r_cb:.4f} | XGB {r_xgb:.4f} | "
          f"LGB {r_lgb:.4f} | GBR {r_gbr:.4f} | HGB {r_hgb:.4f}")

# ── solo OOF scores ──────────────────────────────────────────
print('\n── OOF scores (solo) ──')
for name, pred in oof.items():
    r = np.sqrt(mean_squared_error(Y_arr, pred))
    print(f"  {name.upper():<6}: {r:.5f}")

# ============================================================
# 13. RIDGE META-LEARNER
#     Input : stacked OOF predictions  (N_train × 5)
#     Output: final blended prediction (N_test)
# ============================================================
S_train = np.column_stack(list(oof.values()))   # (N_train, 5)
S_test  = np.column_stack(list(test.values()))  # (N_test,  5)

meta = Ridge(alpha=1.0)
meta.fit(S_train, Y_arr)

stacked_oof  = meta.predict(S_train)
stacked_test = meta.predict(S_test)

r_stack = np.sqrt(mean_squared_error(Y_arr, stacked_oof))

print('\n── Meta-learner weights ──')
for name, w in zip(oof.keys(), meta.coef_):
    print(f"  {name.upper():<6}: {w:.4f}")
print(f"\nOOF Stacked RMSE : {r_stack:.5f}")
print(f"Intercept        : {meta.intercept_:.4f}")

# ============================================================
# 14. SAVE SUBMISSION
# ============================================================
submission         = pd.read_csv(SAMPLE_SUB_PATH)
submission['Y']    = stacked_test
submission.to_csv(OUTPUT_PATH, index=False)
print(f'\nSaved → {OUTPUT_PATH}  ({len(submission)} rows)')
print(submission.head())

