"""
STEP 4 — Explore the data (EDA = Exploratory Data Analysis).

This step doesn't build any model. It just LOOKS at the data and makes
pictures so we understand it — exactly what a real data scientist does
before modeling. Saves charts to the results/ folder.

Run:   python3 scripts/04_eda.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/modeling_dataset.csv")

print("=" * 55)
print("1. FIRST LOOK AT THE DATA")
print("=" * 55)
print(df.head(8).to_string(index=False))
print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nMissing values per column:")
missing = df.isna().sum()
missing = missing[missing > 0]
if len(missing) == 0:
    print("  none — clean data!")
else:
    print(missing)

print("\n" + "=" * 55)
print("2. YIELD PER CROP (kg/ha) — mean, min, max")
print("=" * 55)
summary = df.groupby("crop")["Yield_kg_ha"].agg(["mean", "min", "max", "count"])
print(summary.round(1).to_string())

# ---- CHART 1: yield trends over time, one line per crop ----
plt.figure(figsize=(10, 5))
for crop, g in df.groupby("crop"):
    plt.plot(g["year"], g["Yield_kg_ha"], marker="o", markersize=3, label=crop)
plt.title("Crop Yield in Rwanda, 1981-2024 (FAOSTAT)")
plt.xlabel("Year")
plt.ylabel("Yield (kg/ha)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/yield_trends.png", dpi=150)
print("\nSaved results/yield_trends.png")

# ---- CHART 2: correlation between weather and yield ----
weather_cols = [c for c in df.columns if c not in ("year", "crop", "Yield_kg_ha")]
corr = df[["Yield_kg_ha"] + weather_cols].corr()["Yield_kg_ha"].drop("Yield_kg_ha").sort_values()

plt.figure(figsize=(8, 5))
colors = ["tomato" if v < 0 else "seagreen" for v in corr.values]
plt.barh(corr.index, corr.values, color=colors)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Correlation: weather features vs yield (all crops pooled)")
plt.xlabel("Correlation coefficient")
plt.tight_layout()
plt.savefig("results/weather_yield_correlation.png", dpi=150)
print("Saved results/weather_yield_correlation.png")

print("\nDone! Look at the two PNG files in the results/ folder.")
print("Next step: python3 scripts/05_model.py")
