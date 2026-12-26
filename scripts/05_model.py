"""
STEP 5 — Train and compare machine learning models.

THE KEY IDEA: we do NOT shuffle the data randomly. Because yield depends
on weather over time, we train on PAST years and test on FUTURE years
(2016-2024). This is the honest way to test "can the model predict the
future?" — and it's what makes the paper credible.

We compare 4 models:
  1. LinearRegression   — simplest baseline
  2. Ridge              — linear + regularization
  3. RandomForest       — ensemble of decision trees (usually strong)
  4. HistGradientBoosting — modern boosting (XGBoost's sklearn cousin)

We report RMSE, MAE and R² for each, then find which features matter most.

Run:   python3 scripts/05_model.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/modeling_dataset.csv")

# --- Define inputs (X) and target (y) ---
FEATURES = [c for c in df.columns if c not in ("year", "crop", "Yield_kg_ha")]
X = df[FEATURES + ["crop"]]          # crop is text -> needs one-hot encoding
y = df["Yield_kg_ha"]

# --- TEMPORAL SPLIT: train on 1981-2015, test on 2016-2024 ---
TEST_START = 2016
train_mask = df["year"] < TEST_START
test_mask = df["year"] >= TEST_START

X_train, X_test = X[train_mask], X[test_mask]
y_train, y_test = y[train_mask], y[test_mask]
years_test = df.loc[test_mask, "year"].values
crops_test = df.loc[test_mask, "crop"].values

print(f"Train: {len(X_train)} rows (1981-{TEST_START-1})")
print(f"Test:  {len(X_test)} rows ({TEST_START}-2024)\n")

# --- Models ---
MODELS = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    "SVR": Pipeline([("sc", StandardScaler()), ("reg", SVR())]),
    "KNN (k=5)": Pipeline([("sc", StandardScaler()),
                          ("reg", KNeighborsRegressor(n_neighbors=5))]),
    "ExtraTrees": ExtraTreesRegressor(n_estimators=300, random_state=42, n_jobs=-1),
}

results = []
trained = {}

for name, model in MODELS.items():
    # Pipeline: one-hot encode 'crop', pass numbers through
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("crop_onehot", OneHotEncoder(handle_unknown="ignore"), ["crop"]),
            ("num", "passthrough", FEATURES),
        ])),
        ("model", model),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    rmse = mean_squared_error(y_test, pred) ** 0.5
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    results.append({"Model": name, "RMSE (kg/ha)": round(rmse, 1),
                    "MAE (kg/ha)": round(mae, 1), "R2": round(r2, 3)})
    trained[name] = pipe
    print(f"{name:22s}  RMSE={rmse:8.1f}  MAE={mae:8.1f}  R2={r2:.3f}")

# --- Results table ---
results_df = pd.DataFrame(results).sort_values("RMSE (kg/ha)")
print("\n" + "=" * 60)
print("RESULTS (sorted by RMSE — lower is better)")
print("=" * 60)
print(results_df.to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best_pipe = trained[best_name]
best_pred = best_pipe.predict(X_test)

# --- Chart: predicted vs actual for the best model ---
plt.figure(figsize=(7, 6))
plt.scatter(y_test, best_pred, alpha=0.6, edgecolors="k", linewidths=0.3)
lo, hi = min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())
plt.plot([lo, hi], [lo, hi], "r--", label="perfect prediction")
plt.title(f"Predicted vs Actual Yield — {best_name}\n(Test years {TEST_START}-2024)")
plt.xlabel("Actual yield (kg/ha)")
plt.ylabel("Predicted yield (kg/ha)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/predicted_vs_actual.png", dpi=150)

# --- Feature importance (permutation importance on test set) ---
# This shuffles each feature and measures how much worse predictions get —
# a model-agnostic way to say "which inputs matter most".
print(f"\nComputing feature importance for {best_name}...")
imp = permutation_importance(best_pipe, X_test, y_test, n_repeats=10,
                             random_state=42, n_jobs=-1)
imp_df = pd.DataFrame({
    "feature": FEATURES + ["crop"],
    "importance": imp.importances_mean,
}).sort_values("importance", ascending=False)
print(imp_df.to_string(index=False))
imp_df.to_csv("results/feature_importance.csv", index=False)

# Chart of top features
plt.figure(figsize=(8, 5))
top = imp_df.head(8).iloc[::-1]
plt.barh(top["feature"], top["importance"], color="steelblue")
plt.title(f"Top features driving yield predictions ({best_name})")
plt.xlabel("Permutation importance")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150)

# ============================================================
# EXPERIMENT 2 — Crop-specific models
# Question: is ONE model for all crops better, or does each
# crop need its own model? (This is the paper's key comparison.)
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 2 — Crop-specific models (one model per crop)")
print("=" * 60)

per_crop_rows = []
for crop in sorted(df["crop"].unique()):
    sub = df[df["crop"] == crop]
    tr = (sub["year"] < TEST_START).values
    Xc_train = sub.loc[tr, FEATURES]
    Xc_test = sub.loc[~tr, FEATURES]
    yc_train = sub.loc[tr, "Yield_kg_ha"]
    yc_test = sub.loc[~tr, "Yield_kg_ha"]

    best_rmse, best_model_name = np.inf, None
    for name, model in MODELS.items():
        model.fit(Xc_train, yc_train)
        pred = model.predict(Xc_test)
        rmse = mean_squared_error(yc_test, pred) ** 0.5
        if rmse < best_rmse:
            best_rmse, best_model_name = rmse, name

    per_crop_rows.append({"crop": crop, "best_model": best_model_name,
                          "RMSE_crop_specific": round(best_rmse, 1)})
    print(f"  {crop:14s} best={best_model_name:22s} RMSE={best_rmse:8.1f}")

per_crop_df = pd.DataFrame(per_crop_rows)

# Compare: unified model's RMSE per crop vs crop-specific best
test_df = df[test_mask].copy()
test_df["pred_unified"] = best_pred
test_df["sq_err"] = (test_df["Yield_kg_ha"] - test_df["pred_unified"]) ** 2
unified_rmse = ((test_df.groupby("crop")["sq_err"].mean() ** 0.5)
                .rename("RMSE_unified").reset_index())

comparison = per_crop_df.merge(unified_rmse, on="crop")
comparison["winner"] = np.where(comparison["RMSE_crop_specific"] < comparison["RMSE_unified"],
                                "crop-specific", "unified")
print("\n" + comparison.to_string(index=False))
comparison.to_csv("results/unified_vs_crop_models.csv", index=False)

# Chart: RMSE comparison per crop
x = np.arange(len(comparison))
width = 0.38
plt.figure(figsize=(10, 5))
plt.bar(x - width/2, comparison["RMSE_unified"], width, label="Unified model", color="steelblue")
plt.bar(x + width/2, comparison["RMSE_crop_specific"], width, label="Crop-specific model", color="coral")
plt.xticks(x, comparison["crop"], rotation=30, ha="right")
plt.ylabel("RMSE (kg/ha) — lower is better")
plt.title("Unified multi-crop model vs crop-specific models (test 2016-2024)")
plt.legend()
plt.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("results/unified_vs_crop_models.png", dpi=150)

# ============================================================
# EXPERIMENT 3 — Unified model with log-transformed target
# Yields range from ~700 (beans) to ~14,000 (cassava) kg/ha.
# Predicting log(yield) compresses the scale — does the unified
# model finally work?
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 3 — Unified model on log(yield)")
print("=" * 60)

y_log_train = np.log1p(y_train)
y_log_test = np.log1p(y_test)

log_results = []
for name, model in MODELS.items():
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("crop_onehot", OneHotEncoder(handle_unknown="ignore"), ["crop"]),
            ("num", "passthrough", FEATURES),
        ])),
        ("model", model),
    ])
    pipe.fit(X_train, y_log_train)
    pred_log = pipe.predict(X_test)
    pred_orig = np.expm1(pred_log)          # convert back to kg/ha

    rmse = mean_squared_error(y_test, pred_orig) ** 0.5
    r2 = r2_score(y_test, pred_orig)
    log_results.append({"Model": name, "RMSE (kg/ha)": round(rmse, 1), "R2": round(r2, 3)})
    print(f"{name:22s}  RMSE={rmse:8.1f}  R2={r2:.3f}")

log_df = pd.DataFrame(log_results).sort_values("RMSE (kg/ha)")
print("\n" + log_df.to_string(index=False))
log_df.to_csv("results/log_target_results.csv", index=False)

# ============================================================
# EXPERIMENT 4 — Naive baselines (the test reviewers expect)
# Question: does ML actually beat simple guessing?
#   Persistence = "this year's yield = last year's yield"
#   Rolling mean = average of previous 3 years
#   Linear trend = fit a straight line on past years, extrapolate
# If ML can't beat these, the paper has nothing to say — so we must check.
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 4 — Naive baselines vs ML (per crop)")
print("=" * 60)

def naive_predictions(sub, method):
    """Make predictions for test years using ONLY past data."""
    sub = sub.sort_values("year")
    preds = {}
    for _, row in sub[sub["year"] >= TEST_START].iterrows():
        past = sub[sub["year"] < row["year"]]
        if method == "persistence":
            preds[row["year"]] = past["Yield_kg_ha"].iloc[-1]
        elif method == "rolling_mean":
            preds[row["year"]] = past["Yield_kg_ha"].tail(3).mean()
        elif method == "linear_trend":
            x = past["year"].values
            yv = past["Yield_kg_ha"].values
            if len(x) >= 2:
                slope, intercept = np.polyfit(x, yv, 1)
                preds[row["year"]] = slope * row["year"] + intercept
            else:
                preds[row["year"]] = past["Yield_kg_ha"].mean()
    return preds

baseline_rows = []
for crop in sorted(df["crop"].unique()):
    sub = df[df["crop"] == crop]
    actual = sub[sub["year"] >= TEST_START].set_index("year")["Yield_kg_ha"]

    row = {"crop": crop}
    for method in ["persistence", "rolling_mean", "linear_trend"]:
        preds = naive_predictions(sub, method)
        pred_series = pd.Series(preds)
        aligned = pd.concat([actual, pred_series], axis=1, keys=["actual", "pred"]).dropna()
        row[f"{method}_RMSE"] = round(mean_squared_error(aligned["actual"], aligned["pred"]) ** 0.5, 1)
        row[f"{method}_R2"] = round(r2_score(aligned["actual"], aligned["pred"]), 3)
    baseline_rows.append(row)
    print(f"  {crop:14s} persistence_RMSE={row['persistence_RMSE']:8.1f}  "
          f"rolling_RMSE={row['rolling_mean_RMSE']:8.1f}  trend_RMSE={row['linear_trend_RMSE']:8.1f}")

baseline_df = pd.DataFrame(baseline_rows)
baseline_df.to_csv("results/naive_baselines.csv", index=False)

# Merge with the ML results: does crop-specific ML beat the best baseline?
ml_best = per_crop_df[["crop", "RMSE_crop_specific"]]
merged = baseline_df.merge(ml_best, on="crop")
merged["best_baseline_RMSE"] = merged[["persistence_RMSE", "rolling_mean_RMSE", "linear_trend_RMSE"]].min(axis=1)
merged["ML_beats_baseline"] = merged["RMSE_crop_specific"] < merged["best_baseline_RMSE"]
print("\n" + "=" * 60)
print("FINAL ANSWER — ML vs best naive baseline per crop")
print("=" * 60)
print(merged[["crop", "RMSE_crop_specific", "best_baseline_RMSE", "ML_beats_baseline"]].to_string(index=False))
merged.to_csv("results/ml_vs_baselines.csv", index=False)

# ============================================================
# EXPERIMENT 5 — Predict the CHANGE, not the level
# Classic trick: instead of predicting yield_t directly, predict
# (yield_t - yield_{t-1}) and add last year's yield back.
# Often much better because year-to-year changes are smoother.
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 5 — Predict yield CHANGE (delta target)")
print("=" * 60)

df2 = df.copy()
df2["yield_delta"] = df2["Yield_kg_ha"] - df2["yield_lag1"]

X2 = df2[FEATURES + ["crop"]]
y2 = df2["yield_delta"]
tr2 = df2["year"] < TEST_START
te2 = ~tr2

delta_results = []
for name, model in MODELS.items():
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("crop_onehot", OneHotEncoder(handle_unknown="ignore"), ["crop"]),
            ("num", "passthrough", FEATURES),
        ])),
        ("model", model),
    ])
    pipe.fit(X2[tr2], y2[tr2])
    pred_delta = pipe.predict(X2[te2])
    pred_yield = pred_delta + df2.loc[te2, "yield_lag1"].values   # add back last year
    actual = df2.loc[te2, "Yield_kg_ha"].values

    rmse = mean_squared_error(actual, pred_yield) ** 0.5
    r2 = r2_score(actual, pred_yield)
    delta_results.append({"Model": name, "RMSE (kg/ha)": round(rmse, 1), "R2": round(r2, 3)})
    print(f"{name:22s}  RMSE={rmse:8.1f}  R2={r2:.3f}")

delta_df = pd.DataFrame(delta_results).sort_values("RMSE (kg/ha)")
print("\n" + delta_df.to_string(index=False))
delta_df.to_csv("results/delta_target_results.csv", index=False)

# Per-crop RMSE for the best delta model, vs baselines
best_delta_name = delta_df.iloc[0]["Model"]
best_delta_model = dict(MODELS)[best_delta_name]
pipe_d = Pipeline([
    ("prep", ColumnTransformer([
        ("crop_onehot", OneHotEncoder(handle_unknown="ignore"), ["crop"]),
        ("num", "passthrough", FEATURES),
    ])),
    ("model", best_delta_model),
])
pipe_d.fit(X2[tr2], y2[tr2])
df2.loc[te2, "pred_delta_model"] = pipe_d.predict(X2[te2]) + df2.loc[te2, "yield_lag1"].values

delta_per_crop = []
for crop in sorted(df2["crop"].unique()):
    g = df2[(df2["crop"] == crop) & te2]
    if len(g) == 0:
        continue
    rmse = mean_squared_error(g["Yield_kg_ha"], g["pred_delta_model"]) ** 0.5
    delta_per_crop.append({"crop": crop, "RMSE_delta_model": round(rmse, 1)})

delta_per_crop_df = pd.DataFrame(delta_per_crop)
final_cmp = merged.merge(delta_per_crop_df, on="crop")
final_cmp["delta_beats_baseline"] = final_cmp["RMSE_delta_model"] < final_cmp["best_baseline_RMSE"]
print("\n" + "=" * 60)
print("FINAL COMPARISON — all approaches vs best baseline")
print("=" * 60)
print(final_cmp[["crop", "best_baseline_RMSE", "RMSE_crop_specific",
                 "RMSE_delta_model", "delta_beats_baseline"]].to_string(index=False))
final_cmp.to_csv("results/final_comparison.csv", index=False)

# ============================================================
# EXPERIMENT 6 — Random split vs temporal split (THE KEY FIGURE)
# Most published yield papers use RANDOM train/test splits.
# But yield is autocorrelated: random splits put 2016 next to 2015
# in train AND test, so the model "cheats" by memorizing neighbors.
# We show how much the reported accuracy inflates.
# ============================================================
print("\n" + "=" * 60)
print("EXPERIMENT 6 — Random split vs honest temporal split")
print("=" * 60)

from sklearn.model_selection import train_test_split

X_all = df[FEATURES + ["crop"]]
y_all = df["Yield_kg_ha"]

split_results = []
for name, model in MODELS.items():
    # --- Random 80/20 split (what most papers do) ---
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42)
    pipe_r = Pipeline([
        ("prep", ColumnTransformer([
            ("crop_onehot", OneHotEncoder(handle_unknown="ignore"), ["crop"]),
            ("num", "passthrough", FEATURES),
        ])),
        ("model", model),
    ])
    pipe_r.fit(Xr_train, yr_train)
    r2_random = r2_score(yr_test, pipe_r.predict(Xr_test))

    # --- Temporal split (what we did: train past, test future) ---
    pipe_t = Pipeline([
        ("prep", ColumnTransformer([
            ("crop_onehot", OneHotEncoder(handle_unknown="ignore"), ["crop"]),
            ("num", "passthrough", FEATURES),
        ])),
        ("model", model),
    ])
    pipe_t.fit(X_train, y_train)
    r2_temporal = r2_score(y_test, pipe_t.predict(X_test))

    split_results.append({"Model": name,
                          "R2_random_split": round(r2_random, 3),
                          "R2_temporal_split": round(r2_temporal, 3),
                          "inflation": round(r2_random - r2_temporal, 3)})
    print(f"{name:22s}  random R2={r2_random:.3f}   temporal R2={r2_temporal:.3f}   "
          f"inflation={r2_random - r2_temporal:+.3f}")

split_df = pd.DataFrame(split_results)
print("\n" + split_df.to_string(index=False))
split_df.to_csv("results/random_vs_temporal_split.csv", index=False)

# Chart: the inflation visual
plt.figure(figsize=(8, 5))
x = np.arange(len(split_df))
width = 0.38
plt.bar(x - width/2, split_df["R2_random_split"], width, label="Random split (common practice)", color="salmon")
plt.bar(x + width/2, split_df["R2_temporal_split"], width, label="Temporal split (honest)", color="seagreen")
plt.xticks(x, split_df["Model"], rotation=20, ha="right")
plt.ylabel("R² on test data")
plt.ylim(0, 1)
plt.title("How random train/test splits inflate yield-prediction accuracy")
plt.legend()
plt.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("results/random_vs_temporal_split.png", dpi=150)
print("\nSaved results/random_vs_temporal_split.png")

print("\nAll done! Results are in results/ — ready for the paper.")
