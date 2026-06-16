
import warnings
import copy
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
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

TARGET_COL = "Y"
ID_COL = "X1"  # dropped if present
N_SPLITS = 10
N_BINS = 10
RANDOM_STATE = 42

# BigMart-style datasets usually work well with a fixed year baseline.
# Change this only if your dataset uses another reference year.
REFERENCE_YEAR = 2013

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
def rmsle_from_log(y_log_true: np.ndarray, y_log_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_log_true, y_log_pred)))


def safe_mode(s: pd.Series, fallback: str = "Unknown") -> str:
    m = s.mode(dropna=True)
    return m.iat[0] if len(m) else fallback


def clean_cat(train_df: pd.DataFrame, test_df: pd.DataFrame, col: str, mapping=None) -> tuple[pd.Series, pd.Series]:
    tr = train_df[col].astype("string").str.strip()
    te = test_df[col].astype("string").str.strip()

    if mapping is not None:
        tr = tr.str.lower().replace(mapping)
        te = te.str.lower().replace(mapping)

    fill = safe_mode(tr, "Unknown")
    tr = tr.fillna(fill)
    te = te.fillna(fill)
    return tr, te


def clean_num(train_df: pd.DataFrame, test_df: pd.DataFrame, col: str, zero_as_nan=False, clip=True):
    tr = pd.to_numeric(train_df[col], errors="coerce")
    te = pd.to_numeric(test_df[col], errors="coerce")

    if zero_as_nan:
        tr = tr.mask(tr == 0)
        te = te.mask(te == 0)

    if clip:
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


def oof_target_encoding(train_col, target_log, test_col, n_splits=10, smoothing=20, random_state=42):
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


def make_item_feature_maps(train_df: pd.DataFrame, key_col: str):
    weight_map = train_df.groupby(key_col)["X2"].median()
    vis_map = train_df.groupby(key_col)["X4"].mean()
    return weight_map, vis_map


def outlet_visibility_feature(train_df: pd.DataFrame, test_df: pd.DataFrame):
    oof = pd.Series(np.nan, index=train_df.index, dtype=float)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    for tr_idx, val_idx in kf.split(train_df):
        tr = train_df.iloc[tr_idx]
        va = train_df.iloc[val_idx]

        med = tr.groupby("X7")["X4"].median()
        sd = tr.groupby("X7")["X4"].std().fillna(1.0)
        gmed = tr["X4"].median()

        mu = va["X7"].map(med).fillna(gmed)
        sigma = va["X7"].map(sd).fillna(1.0)
        oof.iloc[val_idx] = 1.0 / (1.0 + np.exp(-(va["X4"].values - mu.values) / sigma.values))

    med = train_df.groupby("X7")["X4"].median()
    sd = train_df.groupby("X7")["X4"].std().fillna(1.0)
    gmed = train_df["X4"].median()

    mu_t = test_df["X7"].map(med).fillna(gmed)
    sigma_t = test_df["X7"].map(sd).fillna(1.0)
    test_feat = 1.0 / (1.0 + np.exp(-(test_df["X4"].values - mu_t.values) / sigma_t.values))

    return oof, pd.Series(test_feat, index=test_df.index)


def safe_qcut_bins(s: pd.Series, q=4):
    _, bins = pd.qcut(s, q=q, retbins=True, duplicates="drop")
    bins = np.unique(bins)
    if len(bins) < 2:
        bins = np.array([s.min() - 1e-9, s.max() + 1e-9])
    else:
        bins[0] -= 1e-9
        bins[-1] += 1e-9
    return bins


# =========================
# LOAD
# =========================
train_raw = pd.read_csv(TRAIN_PATH)
test_raw = pd.read_csv(TEST_PATH)

train = train_raw.copy()
test = test_raw.copy()

# target
y = pd.to_numeric(train[TARGET_COL], errors="coerce")
mask = y.notna()
train = train.loc[mask].reset_index(drop=True)
y = y.loc[mask].reset_index(drop=True)
test = test.reset_index(drop=True)
y_log = np.log1p(y)

print(f"Train: {train.shape}  |  Test: {test.shape}")
print(f"Y mean={y.mean():.2f}  max={y.max():.2f}  skew={y.skew():.2f}")

# =========================
# CLEAN BASE COLUMNS
# =========================
train["X3"], test["X3"] = clean_cat(train, test, "X3", FAT_MAP)
train["X11"], test["X11"] = clean_cat(train, test, "X11", OUTLET_TYPE_MAP)

for c in ["X5", "X7", "X9", "X10"]:
    if c in train.columns:
        train[c], test[c] = clean_cat(train, test, c)

train["X2"], test["X2"] = clean_num(train, test, "X2", zero_as_nan=False, clip=True)
train["X4"], test["X4"] = clean_num(train, test, "X4", zero_as_nan=True, clip=True)
train["X6"], test["X6"] = clean_num(train, test, "X6", zero_as_nan=False, clip=True)
if "X8" in train.columns:
    train["X8"], test["X8"] = clean_num(train, test, "X8", zero_as_nan=False, clip=False)

# =========================
# ITEM-LEVEL IMPUTATION
# =========================
item_key = "X5"  # safer for BigMart-like data; do not rely on X1

wmap, vmap = make_item_feature_maps(train, item_key)
train["X2"] = train["X2"].fillna(train[item_key].map(wmap)).fillna(train["X2"].median())
test["X2"] = test["X2"].fillna(test[item_key].map(wmap)).fillna(train["X2"].median())

train["X4"] = train["X4"].fillna(train[item_key].map(vmap)).fillna(train["X4"].median())
test["X4"] = test["X4"].fillna(test[item_key].map(vmap)).fillna(train["X4"].median())

# =========================
# FEATURE ENGINEERING
# =========================
if "X8" in train.columns:
    train["outlet_age"] = REFERENCE_YEAR - train["X8"]
    test["outlet_age"] = REFERENCE_YEAR - test["X8"]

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

if "outlet_age" in train.columns:
    train["mrp_x_age"] = train["X6"] * train["outlet_age"]
    test["mrp_x_age"] = test["X6"] * test["outlet_age"]
    train["mrp_per_age"] = train["X6"] / (train["outlet_age"] + 1)
    test["mrp_per_age"] = test["X6"] / (test["outlet_age"] + 1)
else:
    train["mrp_x_age"] = 0.0
    test["mrp_x_age"] = 0.0
    train["mrp_per_age"] = train["X6"]
    test["mrp_per_age"] = test["X6"]

train["vis_x_mrp"] = train["X4_log"] * train["X6_log"]
test["vis_x_mrp"] = test["X4_log"] * test["X6_log"]

train["fat_x_grocery"] = train["is_low_fat"] * train["is_grocery"]
test["fat_x_grocery"] = test["is_low_fat"] * test["is_grocery"]

train["item_vis_mean"] = train[item_key].map(vmap).fillna(train["X4"].mean())
test["item_vis_mean"] = test[item_key].map(vmap).fillna(train["X4"].mean())
train["item_vis_ratio"] = train["X4"] / (train["item_vis_mean"] + 1e-6)
test["item_vis_ratio"] = test["X4"] / (test["item_vis_mean"] + 1e-6)

# simple, useful target encodings
for col, smooth in [("X7", 20), ("X11", 20), ("X10", 15), ("X5", 20), ("X3", 15)]:
    train[f"{col}_te"], test[f"{col}_te"] = oof_target_encoding(
        train[col], y_log, test[col], n_splits=N_SPLITS, smoothing=smooth, random_state=RANDOM_STATE
    )

# pair encodings that are usually helpful
train["fat_outlet"] = train["X3"].astype(str) + "_" + train["X11"].astype(str)
test["fat_outlet"] = test["X3"].astype(str) + "_" + test["X11"].astype(str)
train["fat_outlet_te"], test["fat_outlet_te"] = oof_target_encoding(
    train["fat_outlet"], y_log, test["fat_outlet"], n_splits=N_SPLITS, smoothing=8, random_state=RANDOM_STATE
)

train["type_outlet"] = train["X5"].astype(str) + "_" + train["X11"].astype(str)
test["type_outlet"] = test["X5"].astype(str) + "_" + test["X11"].astype(str)
train["type_outlet_te"], test["type_outlet_te"] = oof_target_encoding(
    train["type_outlet"], y_log, test["type_outlet"], n_splits=N_SPLITS, smoothing=8, random_state=RANDOM_STATE
)

train["vis_pct_outlet"], test["vis_pct_outlet"] = outlet_visibility_feature(train, test)

bins = safe_qcut_bins(train["X6"], q=4)
train["mrp_tier"] = pd.cut(train["X6"], bins=bins, labels=[1, 2, 3, 4], include_lowest=True).astype(float)
test["mrp_tier"] = pd.cut(test["X6"], bins=bins, labels=[1, 2, 3, 4], include_lowest=True).astype(float)
test["mrp_tier"] = test["mrp_tier"].fillna(2.0)

train["vis_x_tier"] = train["X4_log"] * train["mrp_tier"]
test["vis_x_tier"] = test["X4_log"] * test["mrp_tier"]

# drop helper pair columns
train = train.drop(columns=["fat_outlet", "type_outlet"], errors="ignore")
test = test.drop(columns=["fat_outlet", "type_outlet"], errors="ignore")

# drop raw ID if present
train = train.drop(columns=[ID_COL], errors="ignore")
test = test.drop(columns=[ID_COL], errors="ignore")

print(f"Features: {train.shape[1]}")

# =========================
# MODELS
# =========================
cat_cols = [c for c in ["X3", "X5", "X7", "X9", "X10", "X11"] if c in train.columns]

# for non-CatBoost models
one_hot_cols = [c for c in cat_cols if c in ["X3", "X7", "X9", "X10", "X11"]]
if "X5" in train.columns and train["X5"].nunique() <= 30:
    one_hot_cols.append("X5")

tree_train = pd.get_dummies(train.drop(columns=[], errors="ignore"), columns=one_hot_cols, drop_first=True)
tree_test = pd.get_dummies(test.drop(columns=[], errors="ignore"), columns=one_hot_cols, drop_first=True)
tree_test = tree_test.reindex(columns=tree_train.columns, fill_value=0)

X_enc = tree_train.copy()
z_enc = tree_test.copy()

X_cat = train.copy()
z_cat = test.copy()
for c in cat_cols:
    X_cat[c] = X_cat[c].astype("string")
    z_cat[c] = z_cat[c].astype("string")

y_bins = pd.qcut(y_log, q=N_BINS, labels=False, duplicates="drop")
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

models = [
    ("CatBoost", "cat", CatBoostRegressor(
        iterations=2500,
        learning_rate=0.02,
        depth=8,
        l2_leaf_reg=4.0,
        subsample=0.8,
        loss_function="RMSE",
        eval_metric="RMSE",
        random_seed=RANDOM_STATE,
        verbose=0,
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
    ("Ridge", "ridge", Ridge(alpha=30.0)),
]

n_train = len(X_enc)
n_test = len(z_enc)

oof_log = {name: np.zeros(n_train) for name, _, _ in models}
test_log = {name: np.zeros(n_test) for name, _, _ in models}

print("\nTraining models...")
for fold, (tr_idx, va_idx) in enumerate(skf.split(X_enc, y_bins), 1):
    print(f"Fold {fold}/{N_SPLITS}")

    Xtr = X_enc.iloc[tr_idx]
    Xva = X_enc.iloc[va_idx]
    Xte = z_enc

    ytr = y_log.iloc[tr_idx]
    yva = y_log.iloc[va_idx]

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xva_s = scaler.transform(Xva)
    Xte_s = scaler.transform(Xte)

    for name, kind, model in models:
        if kind == "cat":
            m = CatBoostRegressor(**model.get_params())
            m.fit(
                X_cat.iloc[tr_idx],
                ytr,
                cat_features=[X_cat.columns.get_loc(c) for c in cat_cols],
                eval_set=(X_cat.iloc[va_idx], yva),
                use_best_model=True,
                early_stopping_rounds=100,
                verbose=False,
            )
            pred_va = m.predict(X_cat.iloc[va_idx])
            pred_te = m.predict(z_cat)

        elif kind == "tree":
            m = copy.deepcopy(model)
            if name == "XGBoost":
                m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False, early_stopping_rounds=150)
            elif name == "LightGBM":
                m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="rmse")
            else:
                m.fit(Xtr, ytr)

            pred_va = m.predict(Xva)
            pred_te = m.predict(Xte)

        else:
            m = copy.deepcopy(model)
            m.fit(Xtr_s, ytr)
            pred_va = m.predict(Xva_s)
            pred_te = m.predict(Xte_s)

        oof_log[name][va_idx] = pred_va
        test_log[name] += pred_te / N_SPLITS

    fold_scores = {
        name: rmsle_from_log(yva.values, oof_log[name][va_idx])
        for name, _, _ in models
    }
    print("  " + " | ".join(f"{k}: {v:.4f}" for k, v in fold_scores.items()))

# =========================
# BLENDING
# =========================
oof_matrix = np.column_stack([oof_log[name] for name, _, _ in models])
test_matrix = np.column_stack([test_log[name] for name, _, _ in models])

blend_w, _ = nnls(oof_matrix, y_log.values)
blend_w = blend_w / blend_w.sum()

ensemble_oof_log = oof_matrix @ blend_w
ensemble_test_log = test_matrix @ blend_w
ensemble_rmsle = rmsle_from_log(y_log.values, ensemble_oof_log)

print("\nBlend weights:")
for (name, _, _), w in zip(models, blend_w):
    print(f"{name:<10}: {w:.4f}")

print(f"\nOOF RMSLE: {ensemble_rmsle:.5f}")

# =========================
# SAVE
# =========================
sub = pd.read_csv(SAMPLE_SUB_PATH)
sub["Y"] = np.expm1(ensemble_test_log).clip(lower=0)
sub.to_csv(OUTPUT_PATH, index=False)

print(f"Saved -> {OUTPUT_PATH}")
