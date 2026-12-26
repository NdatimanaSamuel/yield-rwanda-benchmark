"""
STEP 6 — Extended analysis for the revision.

Adds the diagnostics and figures requested in review:
  * per-crop actual-vs-predicted panels and prediction time series
  * ML-vs-naive-baseline comparison chart (R², scale-free)
  * residual diagnostics (distribution + vs predicted)
  * lag-1 autocorrelation of yield per crop (persistence diagnostic)
  * weather-only ablation: RF trained WITHOUT lagged yield features,
    showing how much signal climate alone carries (analogous to the
    climate-only vs climate+area comparison in Muhetaer et al., 2026)

Run:   python3 scripts/06_extended_analysis.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

os.makedirs("results", exist_ok=True)

TEST_START = 2016
plt.rcParams.update({
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

df = pd.read_csv("data/modeling_dataset.csv")
df = df.sort_values(["crop", "year"]).reset_index(drop=True)
LAG_FEATURES = ["yield_lag1", "yield_lag2", "yield_roll3"]
WEATHER_FEATURES = [c for c in df.columns
                    if c not in ("year", "crop", "Yield_kg_ha") + tuple(LAG_FEATURES)]
ALL_FEATURES = WEATHER_FEATURES + LAG_FEATURES
df["yield_prev"] = df.groupby("crop")["Yield_kg_ha"].shift(1)

test_mask = df["year"] >= TEST_START
X_train = df.loc[~test_mask, ALL_FEATURES + ["crop"]]
X_test = df.loc[test_mask, ALL_FEATURES + ["crop"]]
y_train = df.loc[~test_mask, "Yield_kg_ha"]
y_test = df.loc[test_mask, "Yield_kg_ha"]


def make_pipe(features, model):
    return Pipeline([
        ("prep", ColumnTransformer([
            ("crop_onehot", OneHotEncoder(handle_unknown="ignore"), ["crop"]),
            ("num", "passthrough", features),
        ])),
        ("model", model),
    ])


# ------------------------------------------------------------------
# 1. Unified random forest (full feature set) — reproduce paper model
# ------------------------------------------------------------------
df = df.sort_values(["crop", "year"]).reset_index(drop=True)
df["yield_prev"] = df.groupby("crop")["Yield_kg_ha"].shift(1)

rf = make_pipe(ALL_FEATURES, RandomForestRegressor(
    n_estimators=300, random_state=42, n_jobs=-1))
rf.fit(X_train, y_train)
test_df = df[test_mask].copy()
test_df["pred_rf"] = rf.predict(X_test)

# weather-only ablation (no yield history)
rf_weather = make_pipe(WEATHER_FEATURES, RandomForestRegressor(
    n_estimators=300, random_state=42, n_jobs=-1))
rf_weather.fit(df.loc[~test_mask, WEATHER_FEATURES + ["crop"]], y_train)
test_df["pred_weather_only"] = rf_weather.predict(
    df.loc[test_mask, WEATHER_FEATURES + ["crop"]])

# persistence baseline on test years
test_df["pred_persistence"] = test_df["yield_prev"]

# ------------------------------------------------------------------
# 2. Per-crop metrics table
# ------------------------------------------------------------------
rows = []
for crop, g in test_df.groupby("crop"):
    yt, yp, yw, yb = (g["Yield_kg_ha"], g["pred_rf"], g["pred_weather_only"],
                      g["pred_persistence"])
    rows.append({
        "crop": crop,
        "RF_R2": round(r2_score(yt, yp), 3),
        "RF_RMSE": round(mean_squared_error(yt, yp) ** 0.5, 1),
        "WeatherOnly_R2": round(r2_score(yt, yw), 3),
        "Persistence_R2": round(r2_score(yt, yb), 3),
    })
metrics = pd.DataFrame(rows)
metrics.to_csv("results/per_crop_diagnostics.csv", index=False)
print(metrics.to_string(index=False))

# lag-1 autocorrelation computed properly on full series per crop
ac_rows = []
for crop, g in df.groupby("crop"):
    s = g.sort_values("year")["Yield_kg_ha"]
    ac_rows.append({"crop": crop,
                    "lag1_autocorr": round(s.autocorr(1), 3),
                    "interannual_CV": round(s.std() / s.mean(), 3)})
ac_df = pd.DataFrame(ac_rows)
ac_df.to_csv("results/yield_diagnostics.csv", index=False)
print("\n" + ac_df.to_string(index=False))

test_df.to_csv("results/test_predictions.csv", index=False)

# ------------------------------------------------------------------
# FIGURES
# ------------------------------------------------------------------
CROPS = sorted(df["crop"].unique())
CROP_LABEL = {"sweet_potato": "Sweet potato"}

# --- Fig A: yield trends, small multiples ---
fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.6), sharex=True)
for ax, crop in zip(axes.flat, CROPS):
    g = df[df["crop"] == crop].sort_values("year")
    ax.plot(g["year"], g["Yield_kg_ha"] / 1000, color="steelblue", lw=1.4)
    ax.axvline(TEST_START, color="grey", ls="--", lw=0.8)
    ax.set_title(CROP_LABEL.get(crop, crop.capitalize()), fontsize=9)
    ax.set_ylabel("Yield (t/ha)", fontsize=8)
    ax.tick_params(labelsize=7)
for ax in axes.flat[3:]:
    ax.set_xlabel("Year", fontsize=8)
fig.suptitle("Rwandan crop yields, 1983-2024 (FAOSTAT); dashed line = train/test split",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("results/fig_yield_trends.png", bbox_inches="tight")
plt.close(fig)

# --- Fig B: ML vs persistence, per crop, R² ---
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x = np.arange(len(CROPS))
w = 0.38
ax.bar(x - w / 2, metrics["Persistence_R2"], w, label="Persistence baseline",
       color="#d95f02")
ax.bar(x + w / 2, metrics["RF_R2"], w, label="Random forest (unified)",
       color="steelblue")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels([CROP_LABEL.get(c, c) for c in CROPS], rotation=30, ha="right")
ax.set_ylabel("R² on 2016-2024 test period")
ax.set_title("Predictability of Rwandan yields: persistence vs machine learning")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("results/fig_ml_vs_persistence.png", bbox_inches="tight")
plt.close(fig)

# --- Fig C: per-crop predicted vs actual panels (RF) ---
fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.8))
for ax, crop in zip(axes.flat, CROPS):
    g = test_df[test_df["crop"] == crop].sort_values("year")
    ax.plot(g["year"], g["Yield_kg_ha"] / 1000, "o-", color="k", ms=4,
            lw=1.2, label="Observed")
    ax.plot(g["year"], g["pred_rf"] / 1000, "s--", color="steelblue", ms=4,
            lw=1.2, label="RF prediction")
    ax.plot(g["year"], g["pred_persistence"] / 1000, "^:", color="#d95f02",
            ms=4, lw=1.2, label="Persistence")
    r2 = r2_score(g["Yield_kg_ha"], g["pred_rf"])
    ax.set_title(f"{CROP_LABEL.get(crop, crop.capitalize())}  (R²={r2:.2f})",
                 fontsize=9)
    ax.tick_params(labelsize=7)
    if crop == CROPS[0]:
        ax.legend(fontsize=6.5, frameon=False)
for ax in axes.flat[3:]:
    ax.set_xlabel("Year", fontsize=8)
for ax in axes.flat:
    ax.set_ylabel("Yield (t/ha)", fontsize=8)
fig.suptitle("Observed vs predicted yields on the held-out period 2016-2024",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("results/fig_pred_vs_actual_panels.png", bbox_inches="tight")
plt.close(fig)

# --- Fig D: residual diagnostics ---
resid = test_df["Yield_kg_ha"] - test_df["pred_rf"]
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
axes[0].hist(resid / 1000, bins=18, color="steelblue", edgecolor="white")
axes[0].axvline(0, color="k", lw=0.8)
axes[0].set_xlabel("Residual (t/ha)")
axes[0].set_ylabel("Count")
axes[0].set_title("(a) Residual distribution")
axes[1].scatter(test_df["pred_rf"] / 1000, resid / 1000, s=18, alpha=0.7,
                color="steelblue", edgecolors="k", linewidths=0.2)
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_xlabel("Predicted yield (t/ha)")
axes[1].set_ylabel("Residual (t/ha)")
axes[1].set_title("(b) Residuals vs predictions")
fig.suptitle("Random forest residuals on the 2016-2024 test period",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig("results/fig_residuals.png", bbox_inches="tight")
plt.close(fig)

# --- Fig E: lag-1 autocorrelation + interannual variability ---
fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
labels = [CROP_LABEL.get(c, c) for c in ac_df["crop"]]
axes[0].bar(labels, ac_df["lag1_autocorr"], color="steelblue")
axes[0].axhline(0, color="k", lw=0.6)
axes[0].set_ylabel("Lag-1 autocorrelation")
axes[0].set_title("(a) Yield persistence by crop")
axes[0].tick_params(axis="x", rotation=30)
axes[1].bar(labels, ac_df["interannual_CV"], color="#d95f02")
axes[1].set_ylabel("Coefficient of variation")
axes[1].set_title("(b) Interannual yield variability")
axes[1].tick_params(axis="x", rotation=30)
fig.suptitle("Why persistence is hard to beat: yield series diagnostics",
             fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig("results/fig_yield_diagnostics.png", bbox_inches="tight")
plt.close(fig)

# --- Fig F: weather-only vs full model (feature ablation) ---
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x = np.arange(len(CROPS))
ax.bar(x - w / 2, metrics["WeatherOnly_R2"], w, label="Weather features only",
       color="#999999")
ax.bar(x + w / 2, metrics["RF_R2"], w, label="Weather + yield history",
       color="steelblue")
ax.axhline(0, color="k", lw=0.6)
ax.set_xticks(x)
ax.set_xticklabels([CROP_LABEL.get(c, c) for c in CROPS], rotation=30, ha="right")
ax.set_ylabel("R² on 2016-2024 test period")
ax.set_title("Ablation: climate alone vs climate plus yield history")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("results/fig_feature_ablation.png", bbox_inches="tight")
plt.close(fig)

print("\nFigures written to results/:")
for f in sorted(os.listdir("results")):
    if f.endswith(".png"):
        print(" ", f)
