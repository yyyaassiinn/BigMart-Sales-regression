"""
Big Mart Sales — Improved Pipeline
Key fixes: keep X1, bug-free target encoding, 3-model ensemble
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

# ── 1. LOAD ─────────────────────────────────
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")
sub   = pd.read_csv("sample_submission.csv")

y        = train["Y"].copy().reset_index(drop=True)
test_ids = sub["row_id"].copy()
train.drop(columns=["Y"], inplace=True)

n_train = len(train)
data = pd.concat([train, test], axis=0, ignore_index=True)

# ── 2. CLEAN ────────────────────────────────
fat_map = {"LF":"Low Fat","low fat":"Low Fat","Low Fat":"Low Fat",
           "Regular":"Regular","reg":"Regular"}
data["X3"] = data["X3"].map(fat_map).fillna("Low Fat")

data["X1_pfx"] = data["X1"].str[:2]
data["X2"] = data.groupby("X1")["X2"].transform(lambda x: x.fillna(x.mean()))
data["X2"] = data.groupby("X1_pfx")["X2"].transform(lambda x: x.fillna(x.mean()))
data["X2"].fillna(data["X2"].median(), inplace=True)

data["X4_zero"] = (data["X4"] == 0).astype(int)
vis_mean = data[data["X4"] > 0].groupby("X5")["X4"].mean()
data.loc[data["X4"] == 0, "X4"] = data.loc[data["X4"] == 0, "X5"].map(vis_mean)
data["X4"].fillna(data["X4"].median(), inplace=True)

sz_mode = data[data["X9"].notna()].groupby("X7")["X9"].agg(lambda x: x.mode()[0])
data.loc[data["X9"].isna(), "X9"] = data.loc[data["X9"].isna(), "X7"].map(sz_mode)
data["X9"].fillna("Small", inplace=True)

# ── 3. FEATURE ENGINEERING ──────────────────
MAX_YEAR = 2013
data["outlet_age"]       = MAX_YEAR - data["X8"]
data["log_mrp"]          = np.log1p(data["X6"])
data["log_mrp_sq"]       = data["log_mrp"] ** 2
data["log_vis"]          = np.log1p(data["X4"])
data["log_weight"]       = np.log1p(data["X2"])
data["mrp_bin"]          = pd.qcut(data["X6"], q=4,
                              labels=["budget","mid","premium","luxury"],
                              duplicates="drop")
data["vis_ratio"]        = data["X4"] / (data.groupby("X5")["X4"].transform("mean") + 1e-6)
data["vis_outlet_ratio"] = data["X4"] / (data.groupby("X7")["X4"].transform("mean") + 1e-6)
data["weight_mrp"]       = np.log1p(data["X2"] * data["X6"])
data["mrp_vs_outlet"]    = data["X6"] / (data.groupby("X11")["X6"].transform("mean") + 1e-6)
data["log_mrp_x_age"]    = data["log_mrp"] * data["outlet_age"]
data["item_cat"]         = data["X1"].str[:2].map(
                              {"FD":"Food","NC":"NonCons","DR":"Drinks"}).fillna("Other")
data["is_grocery"]       = (data["X11"] == "Grocery Store").astype(int)
data["is_non_cons"]      = data["X1"].str.startswith("NC").astype(int)
data["outlet_era"]       = pd.cut(data["X8"], bins=[1980,1990,2000,2010,2020],
                              labels=["80s","90s","00s","10s"])
data["outlet_type_cnt"]  = data.groupby(["X7","X5"])["X1"].transform("count")
data["outlet_mrp_mean"]  = data.groupby("X7")["X6"].transform("mean")
data["outlet_mrp_std"]   = data.groupby("X7")["X6"].transform("std").fillna(0)
data["outlet_item_cnt"]  = data.groupby("X7")["X1"].transform("count")
data["type_mrp_mean"]    = data.groupby("X5")["X6"].transform("mean")
data["item_id_freq"]     = data.groupby("X1")["X1"].transform("count")
data["outlet_vis_mean"]  = data.groupby("X7")["X4"].transform("mean")
data["mrp_percentile"]   = data.groupby("X7")["X6"].transform(lambda x: x.rank(pct=True))
data["size_ord"]         = data["X9"].map({"Small":1,"Medium":2,"High":3}).fillna(1)
data["mrp_x_size"]       = data["X6"] * data["size_ord"]
data["outlet_x_cat"]     = data["X11"].astype(str) + "_" + data["item_cat"].astype(str)

# Drop only the helper prefix column — KEEP X1
data.drop(columns=["X1_pfx"], inplace=True)

# ── 4. ENCODE ───────────────────────────────
cat_cols = data.select_dtypes(include=["object","category"]).columns.tolist()
for col in cat_cols:
    data[col] = data[col].astype(str).fillna("Unknown")

X_train_base = data.iloc[:n_train].reset_index(drop=True)
X_test_base  = data.iloc[n_train:].reset_index(drop=True)

print(f"Features: {X_train_base.shape[1]}  |  Cat features: {len(cat_cols)}")

# ── 5. TARGET ENCODING (bug-free, index-safe) ──
TE_COLS    = ["X1","X7","X11","X5","item_cat","outlet_x_cat","X10"]
SMOOTHING  = 25

def target_encode(X_tr, y_tr, X_val, X_te, cols, smooth):
    """Smoothed mean target encoding. All inputs reset_index'd before call."""
    X_tr  = X_tr.copy()
    X_val = X_val.copy()
    X_te  = X_te.copy()
    global_mean = float(y_tr.mean())
    for col in cols:
        # Build stats using numpy arrays to avoid any index alignment issues
        vals  = X_tr[col].values
        targs = y_tr.values
        df    = pd.DataFrame({"v": vals, "t": targs})
        stats = df.groupby("v")["t"].agg(["sum","count"])
        stats["te"] = (stats["sum"] + global_mean * smooth) / (stats["count"] + smooth)
        te_map = stats["te"].to_dict()
        nc = f"te_{col}"
        X_tr[nc]  = X_tr[col].map(te_map).fillna(global_mean)
        X_val[nc] = X_val[col].map(te_map).fillna(global_mean)
        X_te[nc]  = X_te[col].map(te_map).fillna(global_mean)
    return X_tr, X_val, X_te

# ── 6. CROSS-VALIDATION ─────────────────────
FOLDS = 5
kf    = KFold(n_splits=FOLDS, shuffle=True, random_state=42)

oof_cat  = np.zeros(len(X_train_base))
oof_lgb  = np.zeros(len(X_train_base))
oof_xgb  = np.zeros(len(X_train_base))
test_cat = np.zeros(len(X_test_base))
test_lgb = np.zeros(len(X_test_base))
test_xgb = np.zeros(len(X_test_base))

cat_params = dict(
    iterations            = 5000,
    learning_rate         = 0.02,
    depth                 = 7,
    l2_leaf_reg           = 4.0,
    bagging_temperature   = 0.3,
    random_strength       = 1.0,
    border_count          = 254,
    min_data_in_leaf      = 8,
    loss_function         = "RMSE",
    eval_metric           = "RMSE",
    random_seed           = 42,
    verbose               = False,
    early_stopping_rounds = 200,
    use_best_model        = True,
    cat_features          = cat_cols,
)

lgb_params = dict(
    n_estimators      = 5000,
    learning_rate     = 0.02,
    num_leaves        = 63,
    min_child_samples = 15,
    subsample         = 0.8,
    subsample_freq    = 1,
    colsample_bytree  = 0.7,
    reg_alpha         = 0.05,
    reg_lambda        = 1.0,
    random_state      = 42,
    n_jobs            = -1,
    verbose           = -1,
)

xgb_params = dict(
    n_estimators      = 5000,
    learning_rate     = 0.02,
    max_depth         = 6,
    min_child_weight  = 5,
    subsample         = 0.8,
    colsample_bytree  = 0.7,
    reg_alpha         = 0.05,
    reg_lambda        = 1.0,
    random_state      = 42,
    n_jobs            = -1,
    verbosity         = 0,
    tree_method       = "hist",
    early_stopping_rounds = 200,
)

print("="*65)
print(" 5-Fold CV — CatBoost + LightGBM + XGBoost")
print("="*65)

for fold, (tr_i, val_i) in enumerate(kf.split(X_train_base, y), 1):
    X_tr_raw  = X_train_base.iloc[tr_i].reset_index(drop=True)
    X_val_raw = X_train_base.iloc[val_i].reset_index(drop=True)
    y_tr      = y.iloc[tr_i].reset_index(drop=True)
    y_val     = y.iloc[val_i].reset_index(drop=True)

    X_tr, X_val, X_te = target_encode(
        X_tr_raw, y_tr, X_val_raw, X_test_base, TE_COLS, SMOOTHING)

    # ── CatBoost ──
    cb = CatBoostRegressor(**cat_params)
    cb.fit(X_tr, y_tr, eval_set=(X_val, y_val), plot=False)
    p_val = cb.predict(X_val);  p_te = cb.predict(X_te)
    oof_cat[val_i] = p_val;  test_cat += p_te / FOLDS
    r_cb = np.sqrt(mean_squared_error(y_val, p_val))

    # ── LightGBM ──
    lgb_tr  = X_tr.copy()
    lgb_val = X_val.copy()
    lgb_te  = X_te.copy()
    for c in cat_cols:
        for df in [lgb_tr, lgb_val, lgb_te]:
            df[c] = df[c].astype("category")
    lgb_m = lgb.LGBMRegressor(**lgb_params)
    lgb_m.fit(lgb_tr, y_tr, eval_set=[(lgb_val, y_val)],
              callbacks=[lgb.early_stopping(200, verbose=False),
                         lgb.log_evaluation(-1)])
    p_val = lgb_m.predict(lgb_val);  p_te = lgb_m.predict(lgb_te)
    oof_lgb[val_i] = p_val;  test_lgb += p_te / FOLDS
    r_lgb = np.sqrt(mean_squared_error(y_val, p_val))

    # ── XGBoost (needs label-encoded cats) ──
    le_map = {}
    xgb_tr  = X_tr.copy()
    xgb_val = X_val.copy()
    xgb_te  = X_te.copy()
    for c in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([xgb_tr[c], xgb_val[c], xgb_te[c]], axis=0)
        le.fit(combined.astype(str))
        xgb_tr[c]  = le.transform(xgb_tr[c].astype(str))
        xgb_val[c] = le.transform(xgb_val[c].astype(str))
        xgb_te[c]  = le.transform(xgb_te[c].astype(str))
        le_map[c]  = le
    xgb_m = xgb.XGBRegressor(**xgb_params)
    xgb_m.fit(xgb_tr, y_tr,
              eval_set=[(xgb_val, y_val)],
              verbose=False)
    p_val = xgb_m.predict(xgb_val);  p_te = xgb_m.predict(xgb_te)
    oof_xgb[val_i] = p_val;  test_xgb += p_te / FOLDS
    r_xgb = np.sqrt(mean_squared_error(y_val, p_val))

    print(f"Fold {fold} | CB: {r_cb:.5f} (i={cb.get_best_iteration()}) "
          f"| LGB: {r_lgb:.5f} (i={lgb_m.best_iteration_}) "
          f"| XGB: {r_xgb:.5f} (i={xgb_m.best_iteration})")

# ── 7. OPTIMAL BLEND ────────────────────────
r_cb  = np.sqrt(mean_squared_error(y, oof_cat))
r_lgb = np.sqrt(mean_squared_error(y, oof_lgb))
r_xgb = np.sqrt(mean_squared_error(y, oof_xgb))
print(f"\nOOF solo — CB: {r_cb:.5f}  LGB: {r_lgb:.5f}  XGB: {r_xgb:.5f}")

best_rmse, best_w1, best_w2 = 999, 0.5, 0.3
for w1 in np.arange(0.3, 0.7, 0.05):
    for w2 in np.arange(0.1, 0.5, 0.05):
        w3 = 1 - w1 - w2
        if w3 <= 0: continue
        blend = w1*oof_cat + w2*oof_lgb + w3*oof_xgb
        r = np.sqrt(mean_squared_error(y, blend))
        if r < best_rmse:
            best_rmse, best_w1, best_w2 = r, w1, w2

best_w3 = 1 - best_w1 - best_w2
print(f"OOF Blend : {best_rmse:.5f}  "
      f"(CB={best_w1:.2f} LGB={best_w2:.2f} XGB={best_w3:.2f})")
print(f"Target    : < 0.378")

# ── 8. SUBMISSION ───────────────────────────
final = best_w1*test_cat + best_w2*test_lgb + best_w3*test_xgb
pd.DataFrame({"row_id": test_ids, "Y": final}).to_csv(
    "submissionbruh.csv", index=False)
print("submissionbruh.csv saved ✓")