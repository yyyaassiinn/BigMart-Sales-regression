import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import ExtraTreesRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from scipy.optimize import nnls

warnings.filterwarnings("ignore")

# =========================
# CONFIG
# =========================
TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
SAMPLE_SUB_PATH = "sample_submission.csv"
OUTPUT_PATH = "submission.csv"

N_SPLITS = 10
N_BINS = 10
RANDOM_STATE = 42

# BigMart-style data usually uses a fixed historical year.
# Change this if your dataset has a different reference year.
REFERENCE_YEAR = 2013

TARGET_COL = "Y"
ID_COL = "X1"

FAT_MAP = {
    "low fat": "Low Fat",
    "lf": "Low Fat",
    "regular": "Regular",
    "reg": "Regular",
}
OUTLET_TYPE_MAP = {
    "supermarket type1": "Supermarket Type1",
    "type 1": "Supermarket Type1",
    "supermarket type2": "Supermarket Type2",
    "type 2": "Supermarket Type2",
    "supermarket type3": "Supermarket Type3",
    "type 3": "Supermarket Type3",
    "grocery store": "Grocery Store",
    "gs": "Grocery Store",
}


# =========================
# HELPERS
# =========================
def rmsle_on_log_space(y_log_true: np.ndarray, y_log_pred: np.ndarray) -> float:
    """RMSE in log space == RMSLE when the model is trained to predict log1p(y)."""
    return float(np.sqrt(mean_squared_error(y_log_true, y_log_pred)))


def safe_mode(s: pd.Series, fallback: str = "Unknown") -> str:
    m = s.mode(dropna=True)
    return m.iat[0] if len(m) else fallback


def clean_categorical_pair(train_df, test_df, col, mapping=None, fallback="Unknown"):
    tr = train_df[col].astype("string").str.strip()
    te = test_df[col].astype("string").str.strip()

    if mapping is not None:
        tr = tr.str.lower().replace(mapping)
        te = te.str.lower().replace(mapping)

    mode_val = safe_mode(tr, fallback=fallback)
    tr = tr.fillna(mode_val)
    te = te.fillna(mode_val)
    return tr, te


def clean_numeric_pair(train_df, test_df, col, zero_as_nan=False, clip_outliers=True):
    tr = pd.to_numeric(train_df[col], errors="coerce")
    te = pd.to_numeric(test_df[col], errors="coerce")

    if zero_as_nan:
        tr = tr.mask(tr == 0)
        te = te.mask(te == 0)

    if clip_outliers:
        q1, q3 = tr.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr
        tr = tr.clip(lo, hi)
        te = te.clip(lo, hi)

    med = tr.median()
    tr = tr.fillna(med)
    te = te.fillna(med)
    return tr, te


def make_oof_target_encoding(train_col, target_log, test_col, n_splits=10, smoothing=20, random_state=42):
    """
    Smooth OOF target encoding with zero leakage.
    Returns:
      oof_train_enc, test_enc
    """
    global_mean = target_log.mean()
    oof = pd.Series(np.nan, index=train_col.index, dtype=float)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for tr_idx, val_idx in kf.split(train_col):
        tr_c = train_col.iloc[tr_idx]
        tr_y = target_log.iloc[tr_idx]

        grp_mean = tr_y.groupby(tr_c).mean()
        grp_cnt = tr_y.groupby(tr_c).count()

        smooth = (grp_mean * grp_cnt + global_mean * smoothing) / (grp_cnt + smoothing)
        oof.iloc[val_idx] = train_col.iloc[val_idx].map(smooth).fillna(global_mean)

    full_mean = target_log.groupby(train_col).mean()
    full_cnt = target_log.groupby(train_col).count()
    smooth_full = (full_mean * full_cnt + global_mean * smoothing) / (full_cnt + smoothing)
    test_enc = test_col.map(smooth_full).fillna(global_mean)

    return oof, test_enc


def safe_quartile_bins(s: pd.Series):
    qs = np.quantile(s.dropna(), [0.0, 0.25, 0.5, 0.75, 1.0])
    qs = np.unique(qs)
    if len(qs) < 5:
        qs = np.linspace(s.min(), s.max(), 5)
    qs[0] -= 1e-9
    qs[-1] += 1e-9
    return qs


def add_visibility_within_outlet(train_df, test_df):
    """
    OOF visibility percentile inside each outlet, based only on X4 and X7.
    """
    oof = pd.Series(np.nan, index=train_df.index, dtype=float)
    kf = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    for tr_idx, val_idx in kf.split(train_df):
        tr = train_df.iloc[tr_idx]
        va = train_df.iloc[val_idx]

        out_med = tr.groupby("X7")["X4"].median()
        out_std = tr.groupby("X7")["X4"].std().fillna(1.0)
        global_med = tr["X4"].median()

        mu = va["X7"].map(out_med).fillna(global_med)
        sd = va["X7"].map(out_std).fillna(1.0)

        oof.iloc[val_idx] = 1.0 / (1.0 + np.exp(-(va["X4"].values - mu.values) / sd.values))

    out_med = train_df.groupby("X7")["X4"].median()
    out_std = train_df.groupby("X7")["X4"].std().fillna(1.0)
    global_med = train_df["X4"].median()

    mu_t = test_df["X7"].map(out_med).fillna(global_med)
    sd_t = test_df["X7"].map(out_std).fillna(1.0)
    test_enc = 1.0 / (1.0 + np.exp(-(test_df["X4"].values - mu_t.values) / sd_t.values))

    return oof, pd.Series(test_enc, index=test_df.index)


def build_features(train_raw: pd.DataFrame, test_raw: pd.DataFrame):
    train = train_raw.copy()
    test = test_raw.copy()

    # Clean categorical columns.
    train["X3"], test["X3"] = clean_categorical_pair(train, test, "X3", FAT_MAP)
    train["X11"], test["X11"] = clean_categorical_pair(train, test, "X11", OUTLET_TYPE_MAP)

    # Clean other categoricals if present.
    for c in ["X5", "X7", "X9", "X10"]:
        if c in train.columns:
            train[c], test[c] = clean_categorical_pair(train, test, c)

    # Clean numerics.
    train["X2"], test["X2"] = clean_numeric_pair(train, test, "X2", zero_as_nan=False, clip_outliers=True)
    train["X4"], test["X4"] = clean_numeric_pair(train, test, "X4", zero_as_nan=True, clip_outliers=True)
    train["X6"], test["X6"] = clean_numeric_pair(train, test, "X6", zero_as_nan=False, clip_outliers=True)
    if "X8" in train.columns:
        train["X8"], test["X8"] = clean_numeric_pair(train, test, "X8", zero_as_nan=False, clip_outliers=False)

    # Target.
    y = pd.to_numeric(train[TARGET_COL], errors="coerce")
    mask = y.notna()
    train = train.loc[mask].reset_index(drop=True)
    test = test.reset_index(drop=True)
    y = y.loc[mask].reset_index(drop=True)
    y_log = np.log1p(y)

    # Use item key if present, otherwise fall back to X5.
    item_key = ID_COL if ID_COL in train.columns else "X5"

    # More sensible weight / visibility imputation key.
    # If X1 exists, it is usually the real item identifier.
    key_for_item_stats = item_key if item_key in train.columns else "X5"

    # Rebuild cleaned frames after target filtering.
    train = train.drop(columns=[TARGET_COL], errors="ignore")

    # Impute item weight using item key median.
    weight_map = train.groupby(key_for_item_stats)["X2"].median()
    train["X2"] = train["X2"].fillna(train[key_for_item_stats].map(weight_map))
    test["X2"] = test["X2"].fillna(test[key_for_item_stats].map(weight_map))
    train["X2"] = train["X2"].fillna(train["X2"].median())
    test["X2"] = test["X2"].fillna(train["X2"].median())

    # Impute visibility using item key mean, not a global median.
    vis_map = train.groupby(key_for_item_stats)["X4"].mean()
    train["X4"] = train["X4"].fillna(train[key_for_item_stats].map(vis_map))
    test["X4"] = test["X4"].fillna(test[key_for_item_stats].map(vis_map))
    train["X4"] = train["X4"].fillna(train["X4"].median())
    test["X4"] = test["X4"].fillna(train["X4"].median())

    # Additional base feature: outlet age.
    if "X8" in train.columns:
        train["outlet_age"] = REFERENCE_YEAR - train["X8"]
        test["outlet_age"] = REFERENCE_YEAR - test["X8"]

    # Target encodings on log target.
    te_cols = ["X7", "X11", "X10", "X5", "X3"]
    for c in te_cols:
        if c in train.columns:
            train[f"{c}_te"], test[f"{c}_te"] = make_oof_target_encoding(
                train[c], y_log, test[c], n_splits=N_SPLITS, smoothing=20, random_state=RANDOM_STATE
            )

    # Better pair encodings.
    if "X3" in train.columns and "X11" in train.columns:
        train["fat_outlet"] = train["X3"].astype(str) + "_" + train["X11"].astype(str)
        test["fat_outlet"] = test["X3"].astype(str) + "_" + test["X11"].astype(str)
        train["fat_outlet_te"], test["fat_outlet_te"] = make_oof_target_encoding(
            train["fat_outlet"], y_log, test["fat_outlet"], n_splits=N_SPLITS, smoothing=8, random_state=RANDOM_STATE
        )
        train = train.drop(columns=["fat_outlet"])
        test = test.drop(columns=["fat_outlet"])

    if "X5" in train.columns and "X11" in train.columns:
        train["type_outlet"] = train["X5"].astype(str) + "_" + train["X11"].astype(str)
        test["type_outlet"] = test["X5"].astype(str) + "_" + test["X11"].astype(str)
        train["type_outlet_te"], test["type_outlet_te"] = make_oof_target_encoding(
            train["type_outlet"], y_log, test["type_outlet"], n_splits=N_SPLITS, smoothing=8, random_state=RANDOM_STATE
        )
        train = train.drop(columns=["type_outlet"])
        test = test.drop(columns=["type_outlet"])

    # Only create item-outlet if a true item id column exists.
    if ID_COL in train_raw.columns:
        train["item_outlet"] = train[ID_COL].astype(str) + "_" + train["X7"].astype(str)
        test["item_outlet"] = test[ID_COL].astype(str) + "_" + test["X7"].astype(str)
        train["item_outlet_te"], test["item_outlet_te"] = make_oof_target_encoding(
            train["item_outlet"], y_log, test["item_outlet"], n_splits=N_SPLITS, smoothing=8, random_state=RANDOM_STATE
        )
        train = train.drop(columns=["item_outlet"])
        test = test.drop(columns=["item_outlet"])

    # Drop raw item id after using it.
    if ID_COL in train.columns:
        train = train.drop(columns=[ID_COL], errors="ignore")
        test = test.drop(columns=[ID_COL], errors="ignore")

    # Core engineered features.
    train["X4_log"] = np.log1p(train["X4"])
    test["X4_log"] = np.log1p(test["X4"])

    train["X6_log"] = np.log1p(train["X6"])
    test["X6_log"] = np.log1p(test["X6"])

    train["is_grocery"] = (train["X11"] == "Grocery Store").astype(int)
    test["is_grocery"] = (test["X11"] == "Grocery Store").astype(int)

    train["is_top_outlet"] = (train["X7"] == "OUT027").astype(int)
    test["is_top_outlet"] = (test["X7"] == "OUT027").astype(int)

    train["is_low_fat"] = (train["X3"] == "Low Fat").astype(int)
    test["is_low_fat"] = (test["X3"] == "Low Fat").astype(int)

    train["mrp_x_age"] = train["X6"] * train.get("outlet_age", 0)
    test["mrp_x_age"] = test["X6"] * test.get("outlet_age", 0)

    train["mrp_per_age"] = train["X6"] / (train.get("outlet_age", 0) + 1)
    test["mrp_per_age"] = test["X6"] / (test.get("outlet_age", 0) + 1)

    train["vis_x_mrp"] = train["X4_log"] * train["X6_log"]
    test["vis_x_mrp"] = test["X4_log"] * test["X6_log"]

    train["fat_x_grocery"] = train["is_low_fat"] * train["is_grocery"]
    test["fat_x_grocery"] = test["is_low_fat"] * test["is_grocery"]

    # Item visibility relative to its own normal level.
    vis_key = key_for_item_stats
    item_vis_mean_map = train.groupby(vis_key)["X4"].mean()
    train["item_vis_mean"] = train[vis_key].map(item_vis_mean_map).fillna(train["X4"].mean())
    test["item_vis_mean"] = test[vis_key].map(item_vis_mean_map).fillna(train["X4"].mean())
    train["item_vis_ratio"] = train["X4"] / (train["item_vis_mean"] + 1e-6)
    test["item_vis_ratio"] = test["X4"] / (test["item_vis_mean"] + 1e-6)

    # Quartile tier from MRP.
    mrp_bins = safe_quartile_bins(train["X6"])
    train["mrp_tier"] = pd.cut(train["X6"], bins=mrp_bins, labels=[1, 2, 3, 4], include_lowest=True).astype(float)
    test["mrp_tier"] = pd.cut(test["X6"], bins=mrp_bins, labels=[1, 2, 3, 4], include_lowest=True).astype(float)
    test["mrp_tier"] = test["mrp_tier"].fillna(2.0)

    train["vis_x_tier"] = train["X4_log"] * train["mrp_tier"]
    test["vis_x_tier"] = test["X4_log"] * test["mrp_tier"]

    # OOF visibility percentile within outlet.
    train["vis_pct_outlet"], test["vis_pct_outlet"] = add_visibility_within_outlet(train, test)

    # Optional: MRP percentile within item category/key.
    train["mrp_pct_cat"] = train.groupby(vis_key)["X6"].rank(pct=True)
    cat_med = train.groupby(vis_key)["X6"].median()
    cat_std = train.groupby(vis_key)["X6"].std().fillna(1.0)
    mu = test[vis_key].map(cat_med).fillna(train["X6"].median())
    sd = test[vis_key].map(cat_std).fillna(1.0)
    test["mrp_pct_cat"] = 1.0 / (1.0 + np.exp(-(test["X6"].values - mu.values) / sd.values))

    # Keep X2; it is often useful.
    # Drop X8 after turning it into outlet_age.
    train = train.drop(columns=["X8"], errors="ignore")
    test = test.drop(columns=["X8"], errors="ignore")

    return train, test, y, y_log


# =========================
# LOAD + FEATURE BUILDING
# =========================
train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)

train_feat, test_feat, y, y_log = build_features(train_raw, test_raw)

print(f"Train shape after features: {train_feat.shape}")
print(f"Test shape after features : {test_feat.shape}")
print(f"Target stats: mean={y.mean():.2f}, max={y.max():.2f}, skew={y.skew():.2f}")

# =========================
# MATRICES FOR MODELS
# =========================
# Raw categorical columns for CatBoost.
cat_cols = [c for c in ["X3", "X5", "X7", "X9", "X10", "X11"] if c in train_feat.columns]

# For trees and linear models, only one-hot low-cardinality categoricals.
# If X5 is high-cardinality, keep it as target-encoded only.
one_hot_cols = [c for c in ["X3", "X7", "X9", "X10", "X11"] if c in train_feat.columns]
if "X5" in train_feat.columns and train_feat["X5"].nunique() <= 25:
    one_hot_cols.append("X5")

# Drop any remaining raw categorical columns not in one_hot_cols for non-CatBoost models.
drop_for_tree = [c for c in cat_cols if c not in one_hot_cols]

tree_train = train_feat.drop(columns=drop_for_tree, errors="ignore")
tree_test = test_feat.drop(columns=drop_for_tree, errors="ignore")

X_enc = pd.get_dummies(tree_train, columns=one_hot_cols, drop_first=True)
z_enc = pd.get_dummies(tree_test, columns=one_hot_cols, drop_first=True)
z_enc = z_enc.reindex(columns=X_enc.columns, fill_value=0)

X_cat = train_feat.copy()
z_cat = test_feat.copy()
for c in cat_cols:
    X_cat[c] = X_cat[c].astype("string")
    z_cat[c] = z_cat[c].astype("string")

y_bins = pd.qcut(y_log, q=N_BINS, labels=False, duplicates="drop")
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# =========================
# MODELS
# =========================
CB_PARAMS = dict(
    iterations=2500,
    learning_rate=0.02,
    depth=8,
    l2_leaf_reg=4.0,
    subsample=0.8,
    random_seed=RANDOM_STATE,
    loss_function="RMSE",
    eval_metric="RMSE",
    verbose=0,
)

MODELS = [
    ("CatBoost", "cat", CatBoostRegressor(**CB_PARAMS)),
    ("XGBoost", "tree", XGBRegressor(
        n_estimators=5000,
        learning_rate=0.02,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=3.0,
        min_child_weight=5,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
    ("LightGBM", "tree", LGBMRegressor(
        n_estimators=5000,
        learning_rate=0.02,
        num_leaves=63,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=3.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
    ("ExtraTrees", "tree", ExtraTreesRegressor(
        n_estimators=700,
        min_samples_leaf=2,
        max_features=0.5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )),
    ("Ridge", "ridge", Ridge(alpha=30.0, random_state=RANDOM_STATE)),
]

# =========================
# CV TRAINING
# =========================
n_train = len(X_enc)
n_test = len(z_enc)

oof_log_preds = {name: np.zeros(n_train) for name, _, _ in MODELS}
test_log_preds = {name: np.zeros(n_test) for name, _, _ in MODELS}
cv_scores = {}

print("\n" + "=" * 70)
print(f"Training {len(MODELS)} models with {N_SPLITS}-fold CV on log target")
print("=" * 70)

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_enc, y_bins), 1):
    print(f"\nFold {fold}/{N_SPLITS}")

    Xtr_enc = X_enc.iloc[tr_idx]
    Xva_enc = X_enc.iloc[va_idx]
    Xte_enc = z_enc

    ytr = y_log.iloc[tr_idx]
    yva = y_log.iloc[va_idx]

    # Ridge gets scaled features.
    scaler = StandardScaler()
    Xtr_scaled = scaler.fit_transform(Xtr_enc)
    Xva_scaled = scaler.transform(Xva_enc)
    Xte_scaled = scaler.transform(Xte_enc)

    for name, kind, model in MODELS:
        if kind == "cat":
            Xtr_cat = X_cat.iloc[tr_idx]
            Xva_cat = X_cat.iloc[va_idx]

            m = CatBoostRegressor(**CB_PARAMS)
            m.fit(
                Xtr_cat,
                ytr,
                cat_features=[X_cat.columns.get_loc(c) for c in cat_cols],
                eval_set=(Xva_cat, yva),
                use_best_model=True,
                early_stopping_rounds=100,
                verbose=False,
            )
            pred_va = m.predict(Xva_cat)
            pred_te = m.predict(z_cat)

        elif kind == "tree":
            m = model.__class__(**model.get_params())
            # XGBRegressor supports early stopping.
            if name == "XGBoost":
                m.fit(
                    Xtr_enc,
                    ytr,
                    eval_set=[(Xva_enc, yva)],
                    verbose=False,
                    early_stopping_rounds=150,
                )
            elif name == "LightGBM":
                m.fit(
                    Xtr_enc,
                    ytr,
                    eval_set=[(Xva_enc, yva)],
                    eval_metric="rmse",
                )
            else:
                m.fit(Xtr_enc, ytr)

            pred_va = m.predict(Xva_enc)
            pred_te = m.predict(Xte_enc)

        else:  # Ridge
            m = model.__class__(**model.get_params())
            m.fit(Xtr_scaled, ytr)
            pred_va = m.predict(Xva_scaled)
            pred_te = m.predict(Xte_scaled)

        oof_log_preds[name][va_idx] = pred_va
        test_log_preds[name] += pred_te / N_SPLITS

    # Fold scores after all models are available.
    fold_scores = {}
    for name in oof_log_preds:
        fold_scores[name] = rmsle_on_log_space(yva.values, oof_log_preds[name][va_idx])

    print("  " + " | ".join(f"{k}: {v:.4f}" for k, v in fold_scores.items()))

# =========================
# MODEL RANKING
# =========================
print("\n" + "=" * 70)
print("OOF model scores (log-space RMSE = RMSLE target)")
print("=" * 70)

for name in oof_log_preds:
    cv_scores[name] = rmsle_on_log_space(y_log.values, oof_log_preds[name])

ranked = sorted(cv_scores.items(), key=lambda x: x[1])

for i, (name, score) in enumerate(ranked, 1):
    print(f"{i:>2}. {name:<12}  {score:.5f}")

# =========================
# LEARN BLEND WEIGHTS FROM OOF LOG PREDICTIONS
# =========================
oof_matrix = np.column_stack([oof_log_preds[name] for name, _, _ in MODELS])
test_matrix = np.column_stack([test_log_preds[name] for name, _, _ in MODELS])

blend_w, _ = nnls(oof_matrix, y_log.values)
blend_w = blend_w / blend_w.sum()

ensemble_oof_log = oof_matrix @ blend_w
ensemble_test_log = test_matrix @ blend_w

ensemble_rmsle = rmsle_on_log_space(y_log.values, ensemble_oof_log)

print("\n" + "=" * 70)
print("Blend weights")
print("=" * 70)
for (name, _, _), w in zip(MODELS, blend_w):
    print(f"{name:<12}: {w:.4f}")

print(f"\nEnsemble OOF RMSLE: {ensemble_rmsle:.5f}")

# =========================
# SAVE SUBMISSION
# =========================
submission = pd.read_csv(SAMPLE_SUB_PATH)
submission["Y"] = np.expm1(ensemble_test_log)
submission["Y"] = submission["Y"].clip(lower=0)
submission.to_csv(OUTPUT_PATH, index=False)

print(f"\nSaved: {OUTPUT_PATH}")