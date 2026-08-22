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

SEEDS = [42, 2024, 7, 99, 314] 
N_FOLDS = 5
BASE_YEAR = 2026

def find_paths():
    for tr, te in [("train.csv", "test.csv"), ("dd/train.csv", "dd/test.csv")]:
        if os.path.exists(tr): return tr, te
    for d, _, f in os.walk("/kaggle/input"):
        if "train.csv" in f: return os.path.join(d, "train.csv"), os.path.join(d, "test.csv")
    raise FileNotFoundError("Cannot find data")

def base_clean(train, test):
    train, test = train.copy(), test.copy()
    
    # -- 1. X3 & X11 Normalization (Your Logic) --
    X3_map = {
        'low fat': 'Low Fat', 'lf': 'Low Fat', 'lowfat': 'Low Fat', 'low-fat': 'Low Fat',
        'regular': 'Regular', 'reg': 'Regular', 'r': 'Regular', 'non fat': 'Regular', 'non-fat': 'Regular'
    }
    X11_map = {
        'supermarket type1': 'Supermarket Type1', 'supermarket type 1': 'Supermarket Type1',
        's.m. type1': 'Supermarket Type1', 'sm type1': 'Supermarket Type1', 'type 1': 'Supermarket Type1',
        'supermarket type2': 'Supermarket Type2', 'type 2': 'Supermarket Type2',
        'supermarket type3': 'Supermarket Type3', 'type 3': 'Supermarket Type3',
        'grocery store': 'Grocery Store', 'gs': 'Grocery Store'
    }
    #==========
    for df in [train, test]:
        df['X3'] = df['X3'].astype(str).str.strip().str.lower().replace(X3_map)
        df.loc[df['X1'].astype(str).str.startswith('NC'), 'X3'] = 'Non-Edible'
        df['X11'] = df['X11'].astype(str).str.lower().str.strip().replace(X11_map)

    # --- 2. Numeric Cleaning & IQR Clipping (Your Logic) ---
    for col in ['X2', 'X4', 'X6']:
        train[col] = pd.to_numeric(train[col], errors='coerce')
        test[col] = pd.to_numeric(test[col], errors='coerce')

    # Specific X4 logic: treat 0 as NaN
    train.loc[train['X4'] == 0, 'X4'] = np.nan
    test.loc[test['X4'] == 0, 'X4'] = np.nan

    # Imputation stats from train
    x2_median = train['X2'].median()
    x4_median = train['X4'].median()
    x6_median = train['X6'].median()
    
    # Grouped imputation
    train['X2'] = train['X2'].fillna(train.groupby('X1')['X2'].transform('mean')).fillna(x2_median)
    test['X2'] = test['X2'].fillna(test.groupby('X1')['X2'].transform('mean')).fillna(x2_median)
    
    train['X4'] = train['X4'].fillna(train.groupby('X5')['X4'].transform('mean')).fillna(x4_median)
    test['X4'] = test['X4'].fillna(test.groupby('X5')['X4'].transform('mean')).fillna(x4_median)
    
    test['X6'] = test['X6'].fillna(x6_median)

    # IQR Clipping (Strictly using train bounds)
    for col in ['X2', 'X4']:
        q1, q3 = train[col].quantile(0.25), train[col].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        train[col] = train[col].clip(lo, hi)
        test[col] = test[col].clip(lo, hi)

    # --- 3. X9 Mapping & Mode Imputation ---
    def map_x9(val):
        if not isinstance(val, str): return np.nan
        v = val.lower().strip()
        if v.startswith('m'): return 1 # Medium
        if v.startswith('s'): return 0 # Small
        if v.startswith('h'): return 2 # High
        return np.nan

    train['X9'] = train['X9'].apply(map_x9)
    test['X9'] = test['X9'].apply(map_x9)
    
    mode_memory = train.groupby('X11')['X9'].apply(lambda x: x.mode().iloc[0] if not x.mode().empty else 0)
    train['X9'] = train['X9'].fillna(train['X11'].map(mode_memory)).fillna(0).astype(int)
    test['X9'] = test['X9'].fillna(test['X11'].map(mode_memory)).fillna(0).astype(int)

    # --- 4. Feature Engineering ---
    train["outlet_age"] = BASE_YEAR - train["X8"]
    test["outlet_age"] = BASE_YEAR - test["X8"]
    
    # Price Tiers (Quantile based)
    train['Price_Tier'], price_bins = pd.qcut(train['X6'], q=4, labels=[0,1,2,3], retbins=True)
    test['Price_Tier'] = pd.cut(test['X6'], bins=price_bins, labels=[0,1,2,3], include_lowest=True).fillna(0).astype(int)

    # Label Encoding for categorical strings
    for col in ["X3", "X11", "X5"]:
        le = LabelEncoder()
        train[col] = le.fit_transform(train[col].astype(str))
        test[col] = le.transform(test[col].astype(str))

    return train, test

# [KFold Target Encoding and Model Dictionaries remain largely the same as your source]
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

def get_models(seed):
    models = {
        "GB": GradientBoostingRegressor(loss="absolute_error", n_estimators=300, learning_rate=0.03, max_depth=4, random_state=seed),
        "HGBR": HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.03, max_depth=4, l2_regularization=3.0, random_state=seed)
    }
    try:
        from xgboost import XGBRegressor
        models["XGB"] = XGBRegressor(objective="reg:absoluteerror", n_estimators=400, learning_rate=0.03, max_depth=4, random_state=seed, n_jobs=-1)
    except: pass
    return models

def main():
    tr_path, te_path = find_paths()
    train = pd.read_csv(tr_path)
    test = pd.read_csv(te_path)
    y = train["Y"].values

    train, test = base_clean(train, test)

    # Target Encoding
    for col, sm in [("X1", 50), ("X5", 20), ("X7", 10), ("X11", 10)]:
        train[f"{col}_te"], test[f"{col}_te"] = kfold_te(train, test, col, "Y", smoothing=sm)

    features = ["X2", "X4", "X6", "X3", "X9", "X11", "outlet_age", "Price_Tier", "X1_te", "X5_te", "X7_te", "X11_te"]
    
    all_oof = {}
    all_test = {}

    # Seed Averaging + Cross Validation
    for seed in SEEDS:
        skf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        models = get_models(seed)

        for name, mdl in models.items():
            oof_idx = np.zeros(len(train))
            test_preds = np.zeros(len(test))
            
            for tr_i, val_i in skf.split(train):
                mdl.fit(train.iloc[tr_i][features], y[tr_i])
                oof_idx[val_i] = mdl.predict(train.iloc[val_i][features])
                test_preds += mdl.predict(test[features]) / N_FOLDS
            
            if name not in all_oof:
                all_oof[name] = oof_idx / len(SEEDS)
                all_test[name] = test_preds / len(SEEDS)
            else:
                all_oof[name] += oof_idx / len(SEEDS)
                all_test[name] += test_preds / len(SEEDS)

    # Scipy Weighted Blending
    names = sorted(all_oof.keys())
    def objective(w):
        p = np.zeros(len(y))
        for i, n in enumerate(names): p += w[i] * all_oof[n]
        return mean_absolute_error(y, p)

    res = minimize(objective, np.ones(len(names))/len(names), bounds=[(0,1)]*len(names), constraints={'type':'eq','fun':lambda w: 1-sum(w)})
    
    final_pred = np.zeros(len(test))
    for i, n in enumerate(names):
        final_pred += res.x[i] * all_test[n]

    pd.DataFrame({"row_id": test.index, "Y": final_pred}).to_csv("submission.csv", index=False)
    print("Submission saved. Optimized MAE:", res.fun)

if __name__ == "__main__":
    main()