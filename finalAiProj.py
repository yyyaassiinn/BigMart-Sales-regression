import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. LOAD DATA
# ============================================================
TRAIN_PATH      = r"train.csv"
TEST_PATH       = r"test.csv"
SAMPLE_SUB_PATH = r"sample_submission.csv"
OUTPUT_PATH     = r"submission_final.csv"

X = pd.read_csv(TRAIN_PATH)
z = pd.read_csv(TEST_PATH)

# ============================================================
# 2. CLEAN X2 — TRAIN
# ============================================================
X['X2'] = pd.to_numeric(X['X2'], errors='coerce')
X['X2'] = X['X2'].fillna(X.groupby('X1')['X2'].transform('mean'))
X2_median = X['X2'].median()
X['X2'] = X['X2'].fillna(X2_median)
Q1_X2, Q3_X2 = X['X2'].quantile(0.25), X['X2'].quantile(0.75)
IQR_X2 = Q3_X2 - Q1_X2
X['X2'] = X['X2'].clip(Q1_X2 - 1.5*IQR_X2, Q3_X2 + 1.5*IQR_X2)

# ============================================================
# 3. CLEAN X3 — TRAIN
# ============================================================
X3_map = {
    'low fat':'Low Fat','lf':'Low Fat','lowfat':'Low Fat','low-fat':'Low Fat',
    'regular':'Regular','reg':'Regular','r':'Regular',
    'non fat':'Regular','non-fat':'Regular'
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
X4_median = X['X4'].median()
X['X4'] = X['X4'].fillna(X4_median)
Q1_X4, Q3_X4 = X['X4'].quantile(0.25), X['X4'].quantile(0.75)
IQR_X4 = Q3_X4 - Q1_X4
X['X4'] = X['X4'].clip(Q1_X4 - 1.5*IQR_X4, Q3_X4 + 1.5*IQR_X4)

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
    lambda x: x.mode().iloc[0] if not x.mode().empty else 'Small')
X['X9'] = X['X9'].fillna(X['X11'].map(mode_memory)).fillna('Small')

# ============================================================
# 6. CLEAN X6 — TRAIN
# ============================================================
X['X6'] = pd.to_numeric(X['X6'], errors='coerce')
X6_median = X['X6'].median()
X['X6'] = X['X6'].fillna(X6_median)
X['X6_Log'] = np.log1p(X['X6'])
X['Price_Tier'], price_bins = pd.qcut(
    X['X6'], q=4, labels=['Tier1','Tier2','Tier3','Tier4'],
    retbins=True, duplicates='drop')

# ============================================================
# 7. CLEAN X11 — TRAIN
# ============================================================
X11_map = {
    'supermarket type1':'Supermarket Type1','supermarket type 1':'Supermarket Type1',
    's.m. type1':'Supermarket Type1','sm type1':'Supermarket Type1','type 1':'Supermarket Type1',
    'supermarket type2':'Supermarket Type2','type 2':'Supermarket Type2',
    'supermarket type3':'Supermarket Type3','type 3':'Supermarket Type3',
    'grocery store':'Grocery Store','gs':'Grocery Store'
}
X['X11'] = X['X11'].astype(str).str.lower().str.strip().replace(X11_map)
X11_mode = X['X11'].mode()[0]
X['X11'] = X['X11'].fillna(X11_mode)

# ============================================================
# 8. CLEAN TEST (train stats only — zero rows removed)
# ============================================================
z['X2'] = pd.to_numeric(z['X2'], errors='coerce')
z['X2'] = z['X2'].fillna(z.groupby('X1')['X2'].transform('mean'))
z['X2'] = z['X2'].fillna(X2_median)
z['X2'] = z['X2'].clip(Q1_X2 - 1.5*IQR_X2, Q3_X2 + 1.5*IQR_X2)

z['X3'] = z['X3'].astype(str).str.strip().str.lower().replace(X3_map)
z.loc[z['X1'].str.startswith('NC'), 'X3'] = 'Non-Edible'
z['X3'] = z['X3'].fillna('Low Fat')

z['X4'] = pd.to_numeric(z['X4'], errors='coerce')
z.loc[z['X4'] == 0, 'X4'] = np.nan
z['X4'] = z['X4'].fillna(z.groupby('X5')['X4'].transform('mean'))
z['X4'] = z['X4'].fillna(X4_median)
z['X4'] = z['X4'].clip(Q1_X4 - 1.5*IQR_X4, Q3_X4 + 1.5*IQR_X4)

z['X9'] = z['X9'].apply(map_x9)
z['X9'] = z['X9'].fillna(z['X11'].map(mode_memory)).fillna('Small')

z['X6'] = pd.to_numeric(z['X6'], errors='coerce')
z['X6'] = z['X6'].fillna(X6_median)
z['X6_Log'] = np.log1p(z['X6'])
z['Price_Tier'] = pd.cut(z['X6'], bins=price_bins,
                          labels=['Tier1','Tier2','Tier3','Tier4'],
                          include_lowest=True)
z['Price_Tier'] = z['Price_Tier'].fillna('Tier1')

z['X11'] = z['X11'].astype(str).str.lower().str.strip().replace(X11_map)
z['X11'] = z['X11'].fillna(X11_mode)

# ============================================================
# 9. EXTRACT TARGET
# ============================================================
Y    = pd.to_numeric(X['Y'], errors='coerce')
mask = Y.notna()
X    = X.loc[mask].reset_index(drop=True)
Y    = Y.loc[mask].reset_index(drop=True)
X    = X.drop(columns=['Y'])
z    = z.reset_index(drop=True)

# ============================================================
# 10. FEATURE ENGINEERING
# ============================================================
def add_features(df):
    df = df.copy()
    df['Age_Feature']    = 2026 - df['X8']
    df['X6_log']         = np.log1p(df['X6'])
    df['Weight_x_MRP']   = df['X2'] * df['X6']
    df['MRP_per_Weight'] = df['X6'] / (df['X2'] + 1e-5)
    df['Vis_x_MRP']      = df['X4'] * df['X6']
    df['log_vis']        = np.log1p(df['X4'])
    df['log_weight']     = np.log1p(df['X2'])
    return df

X = add_features(X)
z = add_features(z)

# ============================================================
# 11. PREPARE BOTH DATA VERSIONS
# ============================================================
CAT_COLS = ['X3', 'X9', 'X11']

# -- Version A: CatBoost — CAT_COLS stay as strings ----------
X_cat = X.copy()
z_cat = z.copy()
for col in CAT_COLS:
    X_cat[col] = X_cat[col].astype(str).fillna('Unknown')
    z_cat[col] = z_cat[col].astype(str).fillna('Unknown')

# dummify every other object/category column
other_obj = [c for c in X_cat.columns
             if X_cat[c].dtype == object and c not in CAT_COLS]
X_cat = pd.get_dummies(X_cat, columns=other_obj, drop_first=True)
z_cat = pd.get_dummies(z_cat, columns=other_obj, drop_first=True)
z_cat = z_cat.reindex(columns=X_cat.columns, fill_value=0)

# ensure CAT_COLS are strings after get_dummies realignment
for col in CAT_COLS:
    X_cat[col] = X_cat[col].astype(str)
    z_cat[col] = z_cat[col].astype(str)

# -- Version B: fully numeric for XGB / LGB / GBR / HGB -----
X_enc = X.copy()
z_enc = z.copy()
X_enc = pd.get_dummies(X_enc, drop_first=True)
z_enc = pd.get_dummies(z_enc, drop_first=True)
z_enc = z_enc.reindex(columns=X_enc.columns, fill_value=0)
for col in ['X2', 'X4', 'X6']:
    X_enc = X_enc.drop(columns=[col], errors='ignore')
    z_enc = z_enc.drop(columns=[col], errors='ignore')

X_enc_arr = X_enc.values.astype(np.float32)
z_enc_arr = z_enc.values.astype(np.float32)
Y_arr     = Y.values.astype(np.float32)

N_TR = len(Y_arr)
N_TE = len(z_cat)

print(f"Train rows        : {N_TR}")
print(f"Test  rows        : {N_TE}")
print(f"CatBoost features : {X_cat.shape[1]}")
print(f"Numeric features  : {X_enc_arr.shape[1]}")

# ============================================================
# 12. MODEL CONFIGS
# ============================================================
MODEL_NAMES = ['cb', 'xgb', 'lgb', 'gbr', 'hgb']
FOLDS       = 10
SEEDS       = [42, 7, 13, 21, 99, 123, 2024]

def make_cb(seed):
    return CatBoostRegressor(
        iterations=4000, learning_rate=0.02, depth=7,
        l2_leaf_reg=4.0, bagging_temperature=0.3,
        random_strength=1.0, border_count=254,
        min_data_in_leaf=8, loss_function='RMSE',
        eval_metric='RMSE', random_seed=seed,
        verbose=False, early_stopping_rounds=150,
        use_best_model=True, cat_features=CAT_COLS,
    )

def make_xgb(seed):
    return XGBRegressor(
        n_estimators=4000, learning_rate=0.02, max_depth=6,
        min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=1.0, random_state=seed,
        n_jobs=-1, verbosity=0, tree_method='hist',
        early_stopping_rounds=150,
    )

def make_lgb(seed):
    return LGBMRegressor(
        n_estimators=4000, learning_rate=0.02, num_leaves=63,
        min_child_samples=15, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7, reg_alpha=0.05, reg_lambda=1.0,
        random_state=seed, n_jobs=-1, verbose=-1,
    )

def make_gbr(seed):
    return GradientBoostingRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=5,
        min_samples_leaf=10, subsample=0.8,
        validation_fraction=0.1, n_iter_no_change=40,
        random_state=seed,
    )

def make_hgb(seed):
    return HistGradientBoostingRegressor(
        max_iter=1000, learning_rate=0.02, max_depth=6,
        min_samples_leaf=15, l2_regularization=0.1,
        early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=40, random_state=seed,
    )

# ============================================================
# 13. 7-SEED × 10-FOLD OOF STACKING
# ============================================================
# Accumulators averaged across all seeds
oof_avg  = {k: np.zeros(N_TR) for k in MODEL_NAMES}
test_avg = {k: np.zeros(N_TE) for k in MODEL_NAMES}

print('\n' + '='*75)
print(f'  {len(SEEDS)} Seeds × {FOLDS}-Fold | CB · XGB · LGB · GBR · HGB')
print('='*75)

for s_idx, seed in enumerate(SEEDS, 1):
    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=seed)

    # Per-seed accumulators
    oof_seed  = {k: np.zeros(N_TR) for k in MODEL_NAMES}
    test_seed = {k: np.zeros(N_TE) for k in MODEL_NAMES}

    fold_log = []

    for fold, (tr_i, val_i) in enumerate(kf.split(X_enc_arr, Y_arr), 1):
        y_tr  = Y_arr[tr_i]
        y_val = Y_arr[val_i]

        # CatBoost uses DataFrame slices (preserves column names + dtypes)
        Xc_tr  = X_cat.iloc[tr_i].reset_index(drop=True)
        Xc_val = X_cat.iloc[val_i].reset_index(drop=True)

        # All other models use numpy arrays
        Xe_tr, Xe_val = X_enc_arr[tr_i], X_enc_arr[val_i]

        # ── CatBoost ─────────────────────────────────────────
        cb = make_cb(seed)
        cb.fit(Xc_tr, y_tr, eval_set=(Xc_val, y_val), plot=False)
        oof_seed['cb'][val_i]  = cb.predict(Xc_val)
        test_seed['cb']       += cb.predict(z_cat) / FOLDS

        # ── XGBoost ──────────────────────────────────────────
        xgb_m = make_xgb(seed)
        xgb_m.fit(Xe_tr, y_tr, eval_set=[(Xe_val, y_val)], verbose=False)
        oof_seed['xgb'][val_i]  = xgb_m.predict(Xe_val)
        test_seed['xgb']       += xgb_m.predict(z_enc_arr) / FOLDS

        # ── LightGBM ─────────────────────────────────────────
        lgb_m = make_lgb(seed)
        lgb_m.fit(Xe_tr, y_tr,
                  eval_set=[(Xe_val, y_val)],
                  callbacks=[early_stopping(150, verbose=False),
                             log_evaluation(-1)])
        oof_seed['lgb'][val_i]  = lgb_m.predict(Xe_val)
        test_seed['lgb']       += lgb_m.predict(z_enc_arr) / FOLDS

        # ── GradientBoostingRegressor ─────────────────────────
        gbr = make_gbr(seed)
        gbr.fit(Xe_tr, y_tr)
        oof_seed['gbr'][val_i]  = gbr.predict(Xe_val)
        test_seed['gbr']       += gbr.predict(z_enc_arr) / FOLDS

        # ── HistGradientBoostingRegressor ─────────────────────
        hgb = make_hgb(seed)
        hgb.fit(Xe_tr, y_tr)
        oof_seed['hgb'][val_i]  = hgb.predict(Xe_val)
        test_seed['hgb']       += hgb.predict(z_enc_arr) / FOLDS

        fold_rmses = {k: np.sqrt(mean_squared_error(y_val, oof_seed[k][val_i]))
                      for k in MODEL_NAMES}
        fold_log.append(fold_rmses)

    # Seed-level OOF summary
    seed_rmses = {k: np.sqrt(mean_squared_error(Y_arr, oof_seed[k]))
                  for k in MODEL_NAMES}
    print(f"\nSeed {seed} ({s_idx}/{len(SEEDS)}) OOF RMSE  |  "
          + "  ".join(f"{k.upper()}: {v:.4f}" for k, v in seed_rmses.items()))

    # Accumulate into global averages
    for k in MODEL_NAMES:
        oof_avg[k]  += oof_seed[k]  / len(SEEDS)
        test_avg[k] += test_seed[k] / len(SEEDS)

# ============================================================
# 14. FINAL OOF SCORES (averaged across all seeds)
# ============================================================
print('\n' + '='*75)
print('  Final OOF RMSE — averaged across all 7 seeds')
print('='*75)
for k in MODEL_NAMES:
    r = np.sqrt(mean_squared_error(Y_arr, oof_avg[k]))
    print(f"  {k.upper():<6}: {r:.5f}")

# ============================================================
# 15. RIDGE META-LEARNER (stacking)
# ============================================================
S_train = np.column_stack([oof_avg[k]  for k in MODEL_NAMES])  # (N_TR, 5)
S_test  = np.column_stack([test_avg[k] for k in MODEL_NAMES])  # (N_TE, 5)

meta = Ridge(alpha=1.0)
meta.fit(S_train, Y_arr)

stacked_oof  = meta.predict(S_train)
stacked_test = meta.predict(S_test)

r_stack = np.sqrt(mean_squared_error(Y_arr, stacked_oof))

print('\n── Ridge meta-learner weights ──')
for k, w in zip(MODEL_NAMES, meta.coef_):
    print(f"  {k.upper():<6}: {w:.4f}")
print(f"  Intercept : {meta.intercept_:.4f}")
print(f"\n  Stacked OOF RMSE : {r_stack:.5f}")
print(f"  Target           : < 0.378")

# ============================================================
# 16. SAVE SUBMISSION
# ============================================================
submission      = pd.read_csv(SAMPLE_SUB_PATH)
submission['Y'] = stacked_test
submission.to_csv(OUTPUT_PATH, index=False)
print(f'\nSaved → {OUTPUT_PATH}  ({len(submission)} rows)')
print(submission.head())