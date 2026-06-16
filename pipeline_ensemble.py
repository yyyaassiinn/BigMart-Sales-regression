import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import mean_squared_error
from catboost import CatBoostRegressor

# ==========================================
# 1. LOAD DATA
# ==========================================
train = pd.read_csv("train.csv").drop_duplicates().reset_index(drop=True)
test = pd.read_csv("test.csv")
sample_sub = pd.read_csv("sample_submission.csv")

y = train["Y"].copy()
X = train.drop(columns=["Y"]).copy()
X_test = test.copy()

# ==========================================
# 2. ADVANCED CLEANING & FEATURE ENGINEERING
# ==========================================
def refined_pipeline(df, reference_df):
    df = df.copy()
    
    # 1. Standardize X3 (Fat Content) - Crucial for grouping
    df['X3'] = df['X3'].replace({'LF': 'Low Fat', 'low fat': 'Low Fat', 'reg': 'Regular'})
    
    # 2. Smart Imputation for X2 (Weight)
    # Use the reference_df (combined train/test) to find the weight for the same X1
    item_weight_map = reference_df.groupby('X1')['X2'].mean()
    df['X2'] = df['X2'].fillna(df['X1'].map(item_weight_map))
    df['X2'] = df['X2'].fillna(df['X2'].mean()) # Global mean fallback
    
    # 3. Correct X4 (Visibility) 
    # Items can't have 0 visibility. Fill with average visibility for that item type
    df.loc[df['X4'] == 0, 'X4'] = np.nan
    item_vis_map = reference_df[reference_df['X4'] > 0].groupby('X1')['X4'].mean()
    df['X4'] = df['X4'].fillna(df['X1'].map(item_vis_map))
    df['X4'] = df['X4'].fillna(df['X4'].mean())

    # 4. Feature Engineering
    df['Log_X6'] = np.log1p(df['X6']) # As requested
    df['Outlet_Age'] = 2026 - df['X8']
    df['Item_Type_Combined'] = df['X1'].str[:2] # FD, DR, or NC
    
    # Identify non-consumables to fix fat content logic
    df.loc[df['Item_Type_Combined'] == 'NC', 'X3'] = 'Non-Edible'
    
    # Price vs Age interaction
    df['Price_Age_Interaction'] = df['X6'] * df['Outlet_Age']
    
    # Convert all objects to string for CatBoost
    cat_cols = ['X1', 'X3', 'X5', 'X7', 'X9', 'X10', 'X11', 'Item_Type_Combined']
    for col in cat_cols:
        df[col] = df[col].astype(str).fillna("missing")
        
    return df

# Combine for reference maps
full_data = pd.concat([X, X_test], axis=0)
X_train = refined_pipeline(X, full_data)
X_test = refined_pipeline(X_test, full_data)

# ==========================================
# 3. BALANCED MODEL TRAINING
# ==========================================
cat_features = ['X1', 'X3', 'X5', 'X7', 'X9', 'X10', 'X11', 'Item_Type_Combined']

# 10-Fold with target-based stratification
y_bins = pd.qcut(y, 10, labels=False)
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

oof_preds = np.zeros(len(X_train))
test_preds = np.zeros(len(X_test))

# Balanced parameters: deeper than 5, but higher L2 than default
cat_params = {
    "iterations": 4000,
    "learning_rate": 0.015,
    "depth": 6,                # Middle ground to capture item-specific logic
    "l2_leaf_reg": 20,         # Keeps X1 in check
    "loss_function": "RMSE",
    "random_seed": 42,
    "early_stopping_rounds": 400,
    "verbose": 500,
    "bootstrap_type": "MVS"    # Better for smaller/medium datasets
}

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train, y_bins)):
    X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    
    model = CatBoostRegressor(**cat_params)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val), cat_features=cat_features, use_best_model=True)
    
    oof_preds[val_idx] = model.predict(X_val)
    test_preds += model.predict(X_test) / 10

rmse_score = np.sqrt(mean_squared_error(y, oof_preds))
print(f"OOF RMSE: {rmse_score:.6f}")

sample_sub["Y"] = test_preds
sample_sub.to_csv("submissionv10.csv", index=False)