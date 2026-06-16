import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor

# ── PATHS ─────────────────────────────────────────────────────────────
TRAIN_PATH      = r"C:\Users\SIGMA\Desktop\ai_project\train.csv"
TEST_PATH       = r"C:\Users\SIGMA\Desktop\ai_project\test.csv"
SAMPLE_SUB_PATH = r"C:\Users\SIGMA\Desktop\ai_project\sample_submission.csv"
OUTPUT_PATH     = r"C:\Users\SIGMA\Desktop\ai_project\submission.csv"

# 1. Environment Setup
warnings.filterwarnings("ignore")

def get_data_paths():
    """Return local train/test paths. Raises FileNotFoundError with details if missing."""
    # Prefer explicit local paths (VSCode / Windows)
    if os.path.exists(TRAIN_PATH) and os.path.exists(TEST_PATH):
        return TRAIN_PATH, TEST_PATH

    # Fallback: check current working directory for files named train.csv / test.csv
    cwd_train = os.path.join(os.getcwd(), "train.csv")
    cwd_test  = os.path.join(os.getcwd(), "test.csv")
    if os.path.exists(cwd_train) and os.path.exists(cwd_test):
        return cwd_train, cwd_test

    # Last-resort: keep original Kaggle-style walk (harmless if not present)
    train_p, test_p = None, None
    for dirname, _, filenames in os.walk('/kaggle/input'):
        for filename in filenames:
            full_path = os.path.join(dirname, filename)
            if filename == 'train.csv':
                train_p = full_path
            elif filename == 'test.csv':
                test_p = full_path
    if train_p and test_p:
        return train_p, test_p

    # Helpful error message with diagnostics
    missing = []
    if not os.path.exists(TRAIN_PATH) and not os.path.exists(cwd_train):
        missing.append(f"train.csv not found at {TRAIN_PATH} or {cwd_train}")
    if not os.path.exists(TEST_PATH) and not os.path.exists(cwd_test):
        missing.append(f"test.csv not found at {TEST_PATH} or {cwd_test}")

    raise FileNotFoundError("Data files not found. " + "; ".join(missing))

def get_output_path():
    """Return appropriate output path (local OUTPUT_PATH)."""
    return OUTPUT_PATH

# 2. Global Parameters
SEEDS = [42, 2024] # You can add more seeds later for a tiny leaderboard boost
FOLDS = 5
REFERENCE_YEAR = 2026 

# 3. Robust Feature Logic
def build_features(train_df, test_df):
    train, test = train_df.copy(), test_df.copy()
    full = pd.concat([train, test], axis=0).reset_index(drop=True)
    
    # Cleaning
    fat_fix = {"LF": "Low Fat", "low fat": "Low Fat", "reg": "Regular"}
    for df in [train, test]:
        df["X3"] = df["X3"].replace(fat_fix)
        df["item_type"] = df["X1"].astype(str).str[:2]
        
        # Impute Weight (X2)
        w_map = full.groupby("X1")["X2"].mean().to_dict()
        df["X2"] = df["X2"].fillna(df["X1"].map(w_map)).fillna(full["X2"].mean())
        
        # Impute Visibility (X4)
        v_map = train[train["X4"] > 0].groupby("X1")["X4"].mean().to_dict()
        df.loc[df["X4"] == 0, "X4"] = df["X1"].map(v_map)
        df["X4"] = df["X4"].fillna(train["X4"].mean())
        
        # Simple Math Features
        df["store_age"] = REFERENCE_YEAR - df["X8"]
        df["val_ratio"] = df["X6"] / (df["X2"] + 0.1)

    # Label Encoding
    for col in ["X3", "item_type", "X9", "X10", "X11"]:
        le = LabelEncoder()
        train[col] = train[col].astype(str).fillna("NA")
        test[col] = test[col].astype(str).fillna("NA")
        le.fit(pd.concat([train[col], test[col]]))
        train[col] = le.transform(train[col])
        test[col] = le.transform(test[col])

    return train, test

# 4. Target Encoding (Leakage-Free)
def safe_target_encode(train, test, col):
    kf = KFold(n_splits=FOLDS, shuffle=True, random_state=42)
    res = np.zeros(len(train))
    for tr_idx, val_idx in kf.split(train):
        m = train.iloc[tr_idx].groupby(col)["Y"].mean()
        res[val_idx] = train.iloc[val_idx][col].map(m)
    
    global_m = train["Y"].mean()
    test_res = test[col].map(train.groupby(col)["Y"].mean())
    return pd.Series(res).fillna(global_m).values, test_res.fillna(global_m).values

# 5. Main Execution
def run_pipeline():
    print("Loading data...")
    tr_path, te_path = get_data_paths()
    print(f"Using train: {tr_path}")
    print(f"Using test : {te_path}")
    train_raw = pd.read_csv(tr_path)
    test_raw = pd.read_csv(te_path)

    print("Building features...")
    train, test = build_features(train_raw, test_raw)
    
    for c in ["X1", "X7"]:
        train[f"{c}_te"], test[f"{c}_te"] = safe_target_encode(train, test, c)

    feats = ["X2", "X3", "X4", "X6", "X9", "X10", "X11", "store_age", "val_ratio", "X1_te", "X7_te"]
    X = train[feats].fillna(0).values
    
    # Target log-transform
    y = np.log1p(train["Y"].values)
    X_test = test[feats].fillna(0).values

    oof_dict = {}
    test_dict = {}

    print(f"\nStarting Training ({len(SEEDS)} Seeds, {FOLDS} Folds)...")
    for seed in SEEDS:
        kf = KFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        
        models = {
            "GBR": GradientBoostingRegressor(loss="absolute_error", n_estimators=120, max_depth=4, random_state=seed),
            "HGBR": HistGradientBoostingRegressor(loss="absolute_error", max_iter=120, random_state=seed)
        }
        
        try:
            from xgboost import XGBRegressor
            models["XGB"] = XGBRegressor(n_estimators=120, learning_rate=0.05, max_depth=5, random_state=seed)
        except ImportError: pass
        
        for name, mdl in models.items():
            oof_fold = np.zeros(len(X))
            preds_fold = np.zeros(len(X_test))
            
            for tr_idx, val_idx in kf.split(X):
                mdl.fit(X[tr_idx], y[tr_idx])
                oof_fold[val_idx] = mdl.predict(X[val_idx])
                preds_fold += mdl.predict(X_test) / FOLDS
            
            # Print intermediate scores so you know it's working
            model_rmse = np.sqrt(mean_squared_error(np.expm1(y), np.expm1(oof_fold)))
            print(f" > Seed {seed} | Model {name:4s} | OOF RMSE: {model_rmse:.4f}")
            
            if name not in oof_dict:
                oof_dict[name], test_dict[name] = np.zeros(len(X)), np.zeros(len(X_test))
            
            oof_dict[name] += oof_fold / len(SEEDS)
            test_dict[name] += preds_fold / len(SEEDS)

    # 6. Meta-Model Stacking
    print("\nBlending models...")
    S_train = np.column_stack([oof_dict[n] for n in sorted(oof_dict.keys())])
    S_test = np.column_stack([test_dict[n] for n in sorted(test_dict.keys())])
    
    meta = HuberRegressor().fit(S_train, y)
    
    # 7. Print the RMSE!
    final_oof_preds = meta.predict(S_train)
    final_rmse = np.sqrt(mean_squared_error(np.expm1(y), np.expm1(final_oof_preds)))
    print("="*40)
    print(f" FINAL BLENDED CV RMSE: {final_rmse:.4f} ")
    print("="*40)

    # Save
    final_preds = meta.predict(S_test)
    sub = pd.DataFrame({"row_id": test_raw.index, "Y": np.expm1(final_preds)})
    out_path = get_output_path()
    sub.to_csv(out_path, index=False)
    print(f"Done! '{out_path}' is ready to submit.")

if __name__ == "__main__":
    run_pipeline()