
import os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge, HuberRegressor, QuantileRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# 5 Seeds x 5 Folds = 25 highly stable models for Scipy to blend.
SEEDS = [42, 2024, 7, 99, 314] 
N_FOLDS = 5
BASE_YEAR = 2026



def base_clean(train, test):
    train, test = train.copy(), test.copy()

    fat_map = {"LF": "Low Fat", "low fat": "Low Fat", "reg": "Regular"}
    for df in [train, test]:
        df["X3"] = df["X3"].replace(fat_map)
        df["item_prefix"] = df["X1"].astype(str).str[:2]
        df.loc[df["item_prefix"] == "NC", "X3"] = "Non-Edible"
        df["X4_was_zero"] = (df["X4"] == 0).astype(int)

    vis_mean = train.loc[train["X4"] > 0].groupby("X1")["X4"].mean()
    gv = train.loc[train["X4"] > 0, "X4"].mean()
    for df in [train, test]:
        m = df["X4"] == 0
        df.loc[m, "X4"] = df.loc[m, "X1"].map(vis_mean)
        df["X4"] = df["X4"].fillna(gv)

    iw = train.groupby("X1")["X2"].mean()
    gw = train["X2"].mean()
    for df in [train, test]:
        df["X2"] = df["X2"].fillna(df["X1"].map(iw)).fillna(gw)

    x9_by_outlet = train.dropna(subset=["X9"]).groupby("X7")["X9"].agg(
        lambda x: x.mode().iloc[0] if len(x.mode()) else np.nan
    )
    gm = train["X9"].mode().iloc[0]
    size_map = {"Small": 0, "Medium": 1, "High": 2}
    for df in [train, test]:
        df["X9"] = df["X9"].fillna(df["X7"].map(x9_by_outlet)).fillna(gm)
        df["X9"] = df["X9"].map(size_map).fillna(-1).astype(int)
        df["outlet_age"] = BASE_YEAR - df["X8"]

    ic = train["X1"].value_counts()
    for df in [train, test]:
        df["item_count"] = df["X1"].map(ic).fillna(0)

    outlet_mrp = train.groupby("X7")["X6"].agg(["mean", "std", "median", "min", "max"]).fillna(0)
    outlet_mrp.columns = ["out_mrp_mean", "out_mrp_std", "out_mrp_median", "out_mrp_min", "out_mrp_max"]
    item_type_mrp = train.groupby("X5")["X6"].mean().rename("x5_mrp_mean")

    combined = pd.concat([train[["X7", "X6"]], test[["X7", "X6"]]], ignore_index=True)
    combined["mrp_pctile"] = combined.groupby("X7")["X6"].rank(pct=True)
    train["mrp_pctile_in_outlet"] = combined["mrp_pctile"].iloc[:len(train)].values
    test["mrp_pctile_in_outlet"] = combined["mrp_pctile"].iloc[len(train):].values

    for df in [train, test]:
        for col in outlet_mrp.columns:
            df[col] = df["X7"].map(outlet_mrp[col])
        df["mrp_vs_outlet"] = df["X6"] - df["out_mrp_mean"]
        df["x5_mrp_mean"] = df["X5"].map(item_type_mrp)
        df["mrp_vs_item_type"] = df["X6"] - df["x5_mrp_mean"]
        # Removed X6_sq and X6_sqrt (Noise reduction)
        df["vis_x_mrp"] = df["X4"] * df["X6"]

    for col in ["X3", "item_prefix"]:
        le = LabelEncoder()
        combo = pd.concat([train[col].astype(str), test[col].astype(str)])
        le.fit(combo)
        train[col] = le.transform(train[col].astype(str))
        test[col] = le.transform(test[col].astype(str))

    le11 = LabelEncoder()
    combo11 = pd.concat([train["X11"].astype(str), test["X11"].astype(str)])
    le11.fit(combo11)
    train["X11_enc"] = le11.transform(train["X11"].astype(str))
    test["X11_enc"] = le11.transform(test["X11"].astype(str))

    # Strict Clipping of outliers to prevent trees from chasing noise
    for col in ["X2", "X4", "outlet_age", "item_count"]:
        lo, hi = train[col].quantile(0.01), train[col].quantile(0.99)
        train[col] = train[col].clip(lo, hi)
        test[col] = test[col].clip(lo, hi)

    return train, test

def add_fold_features(train_fold, val_fold, test_full, full_train):
    def outlet_stats(df_src, df_apply, col, target="Y"):
        stats = df_src.groupby(col)[target].agg(["mean", "median"])
        df_apply = df_apply.copy()
        df_apply[f"{col}_y_mean"] = df_apply[col].map(stats["mean"])
        df_apply[f"{col}_y_median"] = df_apply[col].map(stats["median"])
        return df_apply

    for col in ["X7", "X11", "X10"]:
        val_fold = outlet_stats(train_fold, val_fold, col)
        test_full = outlet_stats(full_train, test_full, col)

    def mrp_ratio(df_src, df_apply, col):
        ratio = df_src.groupby(col).apply(lambda g: (g["Y"] / g["X6"].clip(lower=1)).median())
        df_apply = df_apply.copy()
        global_ratio = (df_src["Y"] / df_src["X6"].clip(lower=1)).median()
        df_apply[f"{col}_mrp_ratio"] = df_apply[col].map(ratio).fillna(global_ratio)
        df_apply[f"{col}_mrp_pred"] = df_apply["X6"] * df_apply[f"{col}_mrp_ratio"]
        return df_apply

    for col in ["X7", "X11"]:
        val_fold = mrp_ratio(train_fold, val_fold, col)
        test_full = mrp_ratio(full_train, test_full, col)

    return val_fold, test_full

def kfold_te(train_df, test_df, col, target, n_splits=N_FOLDS, smoothing=20, seed=42):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = pd.Series(np.nan, index=train_df.index)
    gm = train_df[target].mean()
    for tr_i, val_i in kf.split(train_df):
        s = train_df.iloc[tr_i].groupby(col)[target].agg(["mean", "count"])
        enc = (s["mean"] * s["count"] + gm * smoothing) / (s["count"] + smoothing)
        oof.iloc[val_i] = train_df.iloc[val_i][col].map(enc).fillna(gm)
    sf = train_df.groupby(col)[target].agg(["mean", "count"])
    te = test_df[col].map((sf["mean"] * sf["count"] + gm * smoothing) / (sf["count"] + smoothing)).fillna(gm)
    return oof.fillna(gm), te


models = {}
    
    # Tuned: Slower learning rate, more estimators, higher regularization
models["GB"] = GradientBoostingRegressor(
    loss="absolute_error", n_estimators=300, learning_rate=0.03,
    max_depth=4, subsample=0.8, min_samples_leaf=25, max_features=0.7, random_state=seed,
)
    
try:
    from xgboost import XGBRegressor
    models["XGB"] = XGBRegressor(
        objective="reg:absoluteerror", n_estimators=500, learning_rate=0.03, 
        max_depth=4, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.5, reg_lambda=3.0, min_child_weight=10, random_state=seed, n_jobs=-1, verbosity=0,
    )
except ImportError: pass

try:
    from lightgbm import LGBMRegressor
    models["LGBM"] = LGBMRegressor(
        objective="mae", n_estimators=600, learning_rate=0.025,
        max_depth=4, num_leaves=24, subsample=0.8, colsample_bytree=0.65, 
        reg_alpha=0.5, reg_lambda=3.0, min_child_samples=25, random_state=seed, n_jobs=-1, verbose=-1,
    )
except ImportError: pass

try:
    from catboost import CatBoostRegressor
    models["CAT"] = CatBoostRegressor(
        loss_function="MAE", iterations=1000, learning_rate=0.025,
        depth=4, l2_leaf_reg=10.0, random_strength=0.8, # Increased L2 to prevent OOF overfitting
        bagging_temperature=0.3, random_seed=seed, verbose=0,
    )
except ImportError: pass

models["HGBR"] = HistGradientBoostingRegressor(
    loss="absolute_error", max_iter=500, learning_rate=0.03,
    max_depth=4, min_samples_leaf=25, l2_regularization=3.0,
    max_bins=255, random_state=seed,
)



train_path = "train.csv"
test_path = "test.csv"
print(f"[INFO] Loading: {train_path}")
train = pd.read_csv(train_path)
test = pd.read_csv(test_path)

train, test = base_clean(train, test)

for col, sm in [("X1", 50), ("X5", 20), ("X7", 10), ("X10", 15), ("X11", 10)]:
    train[f"{col}_te"], test[f"{col}_te"] = kfold_te(train, test, col, "Y", smoothing=sm)

train = train.fillna(0)
test = test.fillna(0)
x11_strata = LabelEncoder().fit_transform(train["X11"].astype(str))

static_features = [
    "X2", "X4", "X6", "X3", "X9", "outlet_age", "item_count", "item_prefix",
    "X1_te", "X5_te", "X7_te", "X10_te", "X11_te",
    "out_mrp_mean", "out_mrp_std", "out_mrp_median", "out_mrp_min", "out_mrp_max",
    "mrp_vs_outlet", "mrp_pctile_in_outlet",
    "x5_mrp_mean", "mrp_vs_item_type",
    "vis_x_mrp", "X4_was_zero",
]
    
dynamic_features = [
    "X7_y_mean", "X7_y_median", "X11_y_mean", "X11_y_median", "X10_y_mean", "X10_y_median",
    "X7_mrp_ratio", "X7_mrp_pred", "X11_mrp_ratio", "X11_mrp_pred",
]
    
all_features = [f for f in static_features + dynamic_features if f in train.columns or f in dynamic_features]
y = train["Y"].values.astype(np.float64)

all_oof = {}
all_test = {}

for si, seed in enumerate(SEEDS):
    print(f"\n{'='*60}\n  SEED {seed} ({si+1}/{len(SEEDS)})\n{'='*60}")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)


for name, mdl in models.items():
        oof = np.zeros(len(train))
        tpred = np.zeros(len(test))
        maes = []

        for tr_i, val_i in skf.split(train, x11_strata):
            train_fold = train.iloc[tr_i].copy()
            val_fold = train.iloc[val_i].copy()

            val_fold, test_with_dyn = add_fold_features(train_fold, val_fold, test.copy(), train)

            feat_cols = [f for f in all_features if f in val_fold.columns]
            X_val = val_fold.reindex(columns=feat_cols, fill_value=0).values.astype(np.float32)
            X_tst = test_with_dyn.reindex(columns=feat_cols, fill_value=0).values.astype(np.float32)

            train_fold_aug, _ = add_fold_features(train_fold, train_fold, test.copy(), train)
            X_tr = train_fold_aug.reindex(columns=feat_cols, fill_value=0).values.astype(np.float32)

            y_tr, y_val = y[tr_i], y[val_i]

            mdl.fit(X_tr, y_tr)
            p_val = mdl.predict(X_val)
            p_tst = mdl.predict(X_tst)

            oof[val_i] = p_val
            tpred += p_tst / N_FOLDS
            maes.append(mean_absolute_error(y_val, p_val))

        print(f"  {name:8s} CV MAE: {np.mean(maes):.5f}")

        if name not in all_oof:
            all_oof[name] = np.zeros(len(train))
            all_test[name] = np.zeros(len(test))
        all_oof[name] += oof / len(SEEDS)
        all_test[name] += tpred / len(SEEDS)

print(f"\n{'='*60}\n  LINEAR BASE MODELS\n{'='*60}")
train_aug, test_aug = add_fold_features(train, train.copy(), test.copy(), train)
feat_cols_final = [f for f in all_features if f in train_aug.columns]
X_full = train_aug.reindex(columns=feat_cols_final, fill_value=0).values.astype(np.float32)
X_test_final = test_aug.reindex(columns=feat_cols_final, fill_value=0).values.astype(np.float32)

sc = StandardScaler()
X_sc = sc.fit_transform(X_full)
X_test_sc = sc.transform(X_test_final)

    # Added Huber to the Scipy Stack for robust outlier handling
for lname, lmdl in [("QR50", QuantileRegressor(quantile=0.5, alpha=0.1, solver="highs")), 
                    ("RIDGE", Ridge(alpha=20.0)),
                    ("HUBER", HuberRegressor(epsilon=1.35, max_iter=1000))]:
    l_oof = np.zeros(len(train))
    l_tpred = np.zeros(len(test))
    l_maes = []
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for tr_i, val_i in skf.split(train, x11_strata):
            lmdl.fit(X_sc[tr_i], y[tr_i])
            l_oof[val_i] += lmdl.predict(X_sc[val_i]) / len(SEEDS)
            l_tpred += lmdl.predict(X_test_sc) / (N_FOLDS * len(SEEDS))
            l_maes.append(mean_absolute_error(y[val_i], lmdl.predict(X_sc[val_i])))
    print(f"  {lname:8s} CV MAE: {np.mean(l_maes):.5f}")
    all_oof[lname] = l_oof
    all_test[lname] = l_tpred

names = sorted(all_oof.keys())
    
print(f"\n{'='*60}\n  SCIPY OPTIMIZE BLENDING (MATHEMATICAL MAE MINIMIZATION)\n{'='*60}")
    
def mae_objective(weights):
        blend_pred = np.zeros(len(y))
        for i, model_name in enumerate(names):
            blend_pred += weights[i] * all_oof[model_name]
        return mean_absolute_error(y, blend_pred)

    init_weights = np.ones(len(names)) / len(names)
    bounds = [(0, 1) for _ in range(len(names))]
    constraints = ({'type': 'eq', 'fun': lambda w: 1 - sum(w)})
    
    res = minimize(mae_objective, init_weights, method='SLSQP', bounds=bounds, constraints=constraints)
    
    optimal_weights = res.x
    best_mae = res.fun
    
    print("Optimal Model Weights:")
    for i, model_name in enumerate(names):
        print(f"  {model_name:8s}: {optimal_weights[i]:.4f}")
        
    print(f"\n  >>> SCIPY OPTIMIZED MAE: {best_mae:.5f}")

    final_pred = np.zeros(len(test))
    for i, model_name in enumerate(names):
        final_pred += optimal_weights[i] * all_test[model_name]

    # Post-Processing: Gentle safety bounds instead of aggressive clipping
    type_bounds = train.groupby("X5")["Y"].agg(["min", "max"])
    test["temp_X5"] = test["X5"]
    
    for idx, row in test.iterrows():
        item_type = row["temp_X5"]
        if item_type in type_bounds.index:
            min_y = type_bounds.loc[item_type, "min"]
            max_y = type_bounds.loc[item_type, "max"]
            # 10% buffer - prevent insane predictions, but don't clip true signals
            final_pred[idx] = np.clip(final_pred[idx], min_y * 0.90, max_y * 1.10)
            
    final_pred = np.clip(final_pred, y.min(), y.max())

    pd.DataFrame({"row_id": test.index, "Y": final_pred}).to_csv("submission.csv", index=False)
    print(f"[DONE] Saved submission.csv ({len(final_pred)} rows)")
