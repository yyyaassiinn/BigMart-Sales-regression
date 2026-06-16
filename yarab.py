import os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import Ridge, HuberRegressor, QuantileRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

# =============================================================================
# 1. CONFIGURATION & LOAD
# =============================================================================
SEEDS, N_FOLDS, BASE_YEAR = [42, 2024, 7, 99, 314], 5, 2026

# Load data (assuming local execution for simplicity)
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
y = train["Y"].values.astype(np.float64)

# Combine for static cleaning
train_len = len(train)
df = pd.concat([train, test], ignore_index=True)

# =============================================================================
# 2. GLOBAL CLEANING (Done on combined dataset)
# =============================================================================
df["item_prefix"] = df["X1"].astype(str).str[:2]

# Clean Numeric: X2, X4, X6
for col in ['X2', 'X4', 'X6']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
    # Fill with group mean, then fallback to global median
    grp_col = 'X1' if col == 'X2' else ('X5' if col == 'X4' else None)
    if grp_col: df[col] = df[col].fillna(df.groupby(grp_col)[col].transform('mean'))
    df[col] = df[col].fillna(train[col].median())

# Clip Outliers for X2, X4 using train's IQR
for col in ['X2', 'X4']:
    q1, q3 = train[col].quantile(0.25), train[col].quantile(0.75)
    iqr = q3 - q1
    df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

# Clean Text: X3, X11
x3_map = {'low fat':'Low Fat', 'lf':'Low Fat', 'lowfat':'Low Fat', 'low-fat':'Low Fat', 'regular':'Regular', 'reg':'Regular', 'r':'Regular', 'non fat':'Regular', 'non-fat':'Regular'}
df['X3'] = df['X3'].astype(str).str.lower().str.strip().replace(x3_map)
df.loc[df['X1'].str.startswith('NC'), 'X3'] = 'Non-Edible'

x11_map = {'supermarket type1':'Supermarket Type1', 's.m. type1':'Supermarket Type1', 'sm type1':'Supermarket Type1', 'type 1':'Supermarket Type1', 'type 2':'Supermarket Type2', 'type 3':'Supermarket Type3', 'gs':'Grocery Store'}
df['X11'] = df['X11'].astype(str).str.lower().str.strip().replace(x11_map).fillna(train['X11'].mode()[0])

# Clean X9 (Outlet Size)
size_map = {"Small": 0, "Medium": 1, "High": 2}
df['X9'] = df['X9'].astype(str).str.lower().str.strip().str[0].map({'m': 'Medium', 's': 'Small', 'h': 'High'})
mode_memory = train.groupby('X11')['X9'].apply(lambda x: x.mode().iloc[0] if not x.mode().empty else "Small")
df['X9'] = df['X9'].fillna(df['X11'].map(mode_memory)).fillna("Small").map(size_map).astype(int)

# Static Features
df['X6_Log'] = np.log1p(df['X6'])
df['Price_Tier'] = pd.qcut(df['X6'], q=4, labels=[0, 1, 2, 3]).astype(int)
df["outlet_age"] = BASE_YEAR - df["X8"]
df["item_count"] = df["X1"].map(train["X1"].value_counts()).fillna(0)

# Outlet & Item MRP features
out_mrp = train.groupby("X7")["X6"].agg(["mean", "std", "median", "min", "max"]).fillna(0)
out_mrp.columns = [f"out_mrp_{c}" for c in out_mrp.columns]
df = df.join(out_mrp, on="X7")
df["mrp_pctile_in_outlet"] = df.groupby("X7")["X6"].rank(pct=True)
df["mrp_vs_outlet"] = df["X6"] - df["out_mrp_mean"]

df["x5_mrp_mean"] = df["X5"].map(train.groupby("X5")["X6"].mean())
df["mrp_vs_item_type"] = df["X6"] - df["x5_mrp_mean"]
df["vis_x_mrp"] = df["X4"] * df["X6"]
df['X4_was_zero'] = (df["X4"] == 0).astype(int)

# Label Encoding
for col in ["X3", "item_prefix", "X11"]:
    df[col if col != "X11" else "X11_enc"] = LabelEncoder().fit_transform(df[col].astype(str))

# =============================================================================
# 3. SPLIT BACK & TARGET ENCODING
# =============================================================================
train, test = df.iloc[:train_len].copy(), df.iloc[train_len:].copy()

# Global Target Encoding
gm = train["Y"].mean()
for col, sm in [("X1", 50), ("X5", 20), ("X7", 10), ("X10", 15), ("X11", 10)]:
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof_te = np.zeros(train_len)
    for tr_i, val_i in kf.split(train):
        s = train.iloc[tr_i].groupby(col)["Y"].agg(["mean", "count"])
        oof_te[val_i] = train.iloc[val_i][col].map((s["mean"] * s["count"] + gm * sm) / (s["count"] + sm))
    
    train[f"{col}_te"] = pd.Series(oof_te).fillna(gm)
    sf = train.groupby(col)["Y"].agg(["mean", "count"])
    test[f"{col}_te"] = test[col].map((sf["mean"] * sf["count"] + gm * sm) / (sf["count"] + sm)).fillna(gm)

# =============================================================================
# 4. MODEL SETUP & CV LOOP
# =============================================================================
features = [c for c in train.columns if c not in ['X1', 'X3', 'X5', 'X7', 'X8', 'X10', 'X11', 'Y', 'row_id', 'Item_Identifier', 'Outlet_Identifier']]
x11_strata = LabelEncoder().fit_transform(train["X11"].astype(str))

all_oof, all_test = {}, {}

for seed in SEEDS:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    
    models = {
        "GB": GradientBoostingRegressor(loss="absolute_error", n_estimators=300, learning_rate=0.03, max_depth=4, random_state=seed),
        "HGBR": HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, learning_rate=0.03, random_state=seed),
        "XGB": XGBRegressor(objective="reg:absoluteerror", n_estimators=500, learning_rate=0.03, max_depth=4, random_state=seed, n_jobs=-1),
        "LGBM": LGBMRegressor(objective="mae", n_estimators=600, learning_rate=0.025, max_depth=4, random_state=seed, n_jobs=-1, verbose=-1),
        "CAT": CatBoostRegressor(loss_function="MAE", iterations=1000, learning_rate=0.025, depth=4, random_seed=seed, verbose=0)
    }

    for name, mdl in models.items():
        all_oof.setdefault(name, np.zeros(train_len))
        all_test.setdefault(name, np.zeros(len(test)))
        
        for tr_i, val_i in skf.split(train, x11_strata):
            tr, val, tst = train.iloc[tr_i].copy(), train.iloc[val_i].copy(), test.copy()

            # Dynamic Features (Compressed Loop)
            for col in ["X7", "X11", "X10"]:
                stats = tr.groupby(col)["Y"].agg(["mean", "median"])
                for d in [tr, val, tst]:
                    d[f"{col}_y_mean"], d[f"{col}_y_median"] = d[col].map(stats["mean"]), d[col].map(stats["median"])
            
            for col in ["X7", "X11"]:
                ratio = tr.groupby(col).apply(lambda g: (g["Y"] / g["X6"].clip(lower=1)).median())
                for d in [tr, val, tst]:
                    d[f"{col}_mrp_ratio"] = d[col].map(ratio).fillna((tr["Y"]/tr["X6"].clip(lower=1)).median())
                    d[f"{col}_mrp_pred"] = d["X6"] * d[f"{col}_mrp_ratio"]

            mdl.fit(tr[features].fillna(0).values, y[tr_i])
            all_oof[name][val_i] += mdl.predict(val[features].fillna(0).values) / len(SEEDS)
            all_test[name] += mdl.predict(tst[features].fillna(0).values) / (N_FOLDS * len(SEEDS))

# =============================================================================
# 5. SCIPY BLENDING & EXPORT
# =============================================================================
names = sorted(all_oof.keys())
res = minimize(
    lambda w: mean_absolute_error(y, sum(w[i] * all_oof[n] for i, n in enumerate(names))),
    np.ones(len(names)) / len(names), method='SLSQP', bounds=[(0, 1)]*len(names), constraints={'type': 'eq', 'fun': lambda w: 1 - sum(w)}
)

final_pred = sum(res.x[i] * all_test[n] for i, n in enumerate(names))
final_pred = np.clip(final_pred, test["X5"].map(train.groupby("X5")["Y"].min() * 0.90).fillna(y.min()), 
                                  test["X5"].map(train.groupby("X5")["Y"].max() * 1.10).fillna(y.max()))

pd.DataFrame({"row_id": test.index, "Y": np.clip(final_pred, y.min(), y.max())}).to_csv("submission.csv", index=False)
print(f"[DONE] Blended MAE: {res.fun:.5f}")