import os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error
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

# Load data
train = pd.read_csv("train.csv")
test  = pd.read_csv("test.csv")

y          = train["Y"].values.astype(np.float64)
train_len  = len(train)
test_ids   = pd.read_csv("sample_submission.csv")["row_id"]   # preserve original order

# Combine for static cleaning (drop Y before concat)
df = pd.concat([train.drop(columns=["Y"], errors="ignore"), test], ignore_index=True)

# =============================================================================
# 2. GLOBAL CLEANING
# =============================================================================

# --- Item prefix ---
df["item_prefix"] = df["X1"].astype(str).str[:2]

# --- Numeric: X2, X4, X6 ---
for col in ["X2", "X4", "X6"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["X2"] = (df["X2"]
            .fillna(df.groupby("X1")["X2"].transform("mean"))
            .fillna(train["X2"].median()))

df["X4"] = (df["X4"]
            .fillna(df.groupby("X5")["X4"].transform("mean"))
            .fillna(train["X4"].median()))

df["X6"] = df["X6"].fillna(train["X6"].median())

# Clip outliers using TRAIN-only IQR (prevents test leakage)
for col in ["X2", "X4"]:
    q1, q3 = train[col].quantile(0.25), train[col].quantile(0.75)
    iqr = q3 - q1
    df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

# --- Text: X3 (Fat Content) ---
x3_map = {
    "low fat": "Low Fat", "lf": "Low Fat", "lowfat": "Low Fat", "low-fat": "Low Fat",
    "regular": "Regular",  "reg": "Regular", "r": "Regular",
    "non fat":  "Regular", "non-fat": "Regular",
}
df["X3"] = df["X3"].astype(str).str.lower().str.strip().replace(x3_map)
df.loc[df["X1"].str.startswith("NC"), "X3"] = "Non-Edible"

# --- Text: X11 (Outlet Type) ---
x11_map = {
    "supermarket type1": "Supermarket Type1",
    "s.m. type1":        "Supermarket Type1",
    "sm type1":          "Supermarket Type1",
    "type 1":            "Supermarket Type1",
    "type 2":            "Supermarket Type2",
    "type 3":            "Supermarket Type3",
    "gs":                "Grocery Store",
}
df["X11"] = (df["X11"]
             .astype(str).str.lower().str.strip()
             .replace(x11_map)
             .fillna(train["X11"].mode()[0]))

# --- Categorical: X9 (Outlet Size) — BULLETPROOF VERSION ---
size_map   = {"small": 0, "medium": 1, "high": 2}
abbrev_map = {"s": "small", "m": "medium", "h": "high"}

# Step 1 – normalise raw values to canonical strings via first-char abbreviation map
#   • Converts to str → lowercase → strip → first char → full word
#   • Anything unrecognised (incl. the string "nan") becomes NaN (real pandas NaN)
df["X9"] = (
    df["X9"]
    .astype(str)
    .str.lower()
    .str.strip()
    .str[0]
    .map(abbrev_map)        # 's'→'small', 'm'→'medium', 'h'→'high'; else NaN
)

# Step 2 – fill NaNs using per-outlet-type mode computed only from train rows
mode_memory = (
    train.groupby("X11")["X9"]
    .apply(lambda x: x.mode().iloc[0] if not x.mode().empty else "small")
)
df["X9"] = df["X9"].fillna(df["X11"].map(mode_memory))

# Step 3 – ultimate fallback: anything still missing → "small"
df["X9"] = df["X9"].fillna("small")

# Step 4 – map to int; .fillna(0) sits BETWEEN .map() and .astype(int)
#   so no NaN ever reaches the cast (this is the direct fix for IntCastingNaNError)
df["X9"] = df["X9"].map(size_map).fillna(0).astype(int)

# =============================================================================
# 3. STATIC FEATURE ENGINEERING
# =============================================================================
df["X6_Log"]     = np.log1p(df["X6"])
df["Price_Tier"]  = pd.qcut(df["X6"], q=4, labels=[0, 1, 2, 3]).astype(int)
df["outlet_age"]  = BASE_YEAR - df["X8"]
df["item_count"]  = df["X1"].map(train["X1"].value_counts()).fillna(0)

# Outlet MRP stats — computed solely from train to avoid leakage
out_mrp = (train.groupby("X7")["X6"]
           .agg(["mean", "std", "median", "min", "max"])
           .fillna(0))
out_mrp.columns = [f"out_mrp_{c}" for c in out_mrp.columns]
df = df.join(out_mrp, on="X7")

df["mrp_pctile_in_outlet"] = df.groupby("X7")["X6"].rank(pct=True)
df["mrp_vs_outlet"]        = df["X6"] - df["out_mrp_mean"]

df["x5_mrp_mean"]          = df["X5"].map(train.groupby("X5")["X6"].mean())
df["mrp_vs_item_type"]     = df["X6"] - df["x5_mrp_mean"]
df["vis_x_mrp"]            = df["X4"] * df["X6"]
df["X4_was_zero"]          = (df["X4"] == 0).astype(int)

# Label encode categorical columns
for col, out_col in [("X3", "X3"), ("item_prefix", "item_prefix"), ("X11", "X11_enc")]:
    df[out_col] = LabelEncoder().fit_transform(df[col].astype(str))

# =============================================================================
# 4. TRAIN / TEST SPLIT & TARGET ENCODING
# =============================================================================
train_df = df.iloc[:train_len].copy()
test_df  = df.iloc[train_len:].copy()
train_df["Y"] = y   # re-attach target only to train

gm = y.mean()

for col, sm in [("X1", 50), ("X5", 20), ("X7", 10), ("X10", 15), ("X11", 10)]:
    kf     = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    oof_te = np.zeros(train_len)

    for tr_i, val_i in kf.split(train_df):
        s = train_df.iloc[tr_i].groupby(col)["Y"].agg(["mean", "count"])
        oof_te[val_i] = (
            train_df.iloc[val_i][col]
            .map((s["mean"] * s["count"] + gm * sm) / (s["count"] + sm))
        )

    train_df[f"{col}_te"] = pd.Series(oof_te).fillna(gm)

    sf = train_df.groupby(col)["Y"].agg(["mean", "count"])
    test_df[f"{col}_te"] = (
        test_df[col]
        .map((sf["mean"] * sf["count"] + gm * sm) / (sf["count"] + sm))
        .fillna(gm)
    )

# =============================================================================
# 5. MODEL SETUP & CV LOOP
# =============================================================================
drop_cols = [
    "X1", "X3", "X5", "X7", "X8", "X10", "X11", "Y",
    "row_id", "Item_Identifier", "Outlet_Identifier",
]
features     = [c for c in train_df.columns if c not in drop_cols]
x11_strata   = LabelEncoder().fit_transform(train_df["X11"].astype(str))

all_oof, all_test = {}, {}

for seed in SEEDS:
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

    models = {
        "GB":   GradientBoostingRegressor(
                    loss="absolute_error", n_estimators=300,
                    learning_rate=0.03, max_depth=4, random_state=seed),
        "HGBR": HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=500,
                    learning_rate=0.03, random_state=seed),
        "XGB":  XGBRegressor(
                    objective="reg:absoluteerror", n_estimators=500,
                    learning_rate=0.03, max_depth=4,
                    random_state=seed, n_jobs=-1),
        "LGBM": LGBMRegressor(
                    objective="mae", n_estimators=600,
                    learning_rate=0.025, max_depth=4,
                    random_state=seed, n_jobs=-1, verbose=-1),
        "CAT":  CatBoostRegressor(
                    loss_function="MAE", iterations=1000,
                    learning_rate=0.025, depth=4,
                    random_seed=seed, verbose=0),
    }

    for name, mdl in models.items():
        all_oof.setdefault(name, np.zeros(train_len))
        all_test.setdefault(name, np.zeros(len(test_df)))

        for tr_i, val_i in skf.split(train_df, x11_strata):
            # Strict training isolation — work on copies
            tr  = train_df.iloc[tr_i].copy()
            val = train_df.iloc[val_i].copy()
            tst = test_df.copy()

            # Dynamic features computed ONLY on the training fold
            for col in ["X7", "X11", "X10"]:
                stats = tr.groupby(col)["Y"].agg(["mean", "median"])
                for d in [tr, val, tst]:
                    d[f"{col}_y_mean"]   = d[col].map(stats["mean"])
                    d[f"{col}_y_median"] = d[col].map(stats["median"])

            for col in ["X7", "X11"]:
                ratio = tr.groupby(col).apply(
                    lambda g: (g["Y"] / g["X6"].clip(lower=1)).median()
                )
                for d in [tr, val, tst]:
                    fallback = (tr["Y"] / tr["X6"].clip(lower=1)).median()
                    d[f"{col}_mrp_ratio"] = d[col].map(ratio).fillna(fallback)
                    d[f"{col}_mrp_pred"]  = d["X6"] * d[f"{col}_mrp_ratio"]

            # Refresh feature list inside loop (dynamic cols added above)
            loop_features = [
                c for c in tr.columns
                if c not in drop_cols and c != "Y"
            ]

            mdl.fit(tr[loop_features].fillna(0).values, y[tr_i])
            all_oof[name][val_i] += (
                mdl.predict(val[loop_features].fillna(0).values) / len(SEEDS)
            )
            all_test[name] += (
                mdl.predict(tst[loop_features].fillna(0).values)
                / (N_FOLDS * len(SEEDS))
            )

# =============================================================================
# 6. SCIPY BLENDING & EXPORT
# =============================================================================
names = sorted(all_oof.keys())

res = minimize(
    lambda w: mean_absolute_error(
        y, sum(w[i] * all_oof[n] for i, n in enumerate(names))
    ),
    x0     = np.ones(len(names)) / len(names),
    method = "SLSQP",
    bounds = [(0, 1)] * len(names),
    constraints = {"type": "eq", "fun": lambda w: 1 - sum(w)},
)

print("Optimal blend weights:")
for n, w in zip(names, res.x):
    print(f"  {n}: {w:.4f}")

final_pred = sum(res.x[i] * all_test[n] for i, n in enumerate(names))

# Clip predictions to [90 % of item-type min, 110 % of item-type max]
lower_bound = (
    test_df["X5"]
    .map(train_df.groupby("X5")["Y"].min() * 0.90)
    .fillna(y.min())
)
upper_bound = (
    test_df["X5"]
    .map(train_df.groupby("X5")["Y"].max() * 1.10)
    .fillna(y.max())
)
final_pred = np.clip(final_pred, lower_bound, upper_bound)
final_pred = np.clip(final_pred, y.min(), y.max())   # hard global floor/ceiling

pd.DataFrame({"row_id": test_ids, "Y": final_pred}).to_csv("submission.csv", index=False)
print(f"\n[DONE] Blended OOF MAE : {res.fun:.5f}")
print(f"       Submission saved : submission.csv  ({len(final_pred):,} rows)")