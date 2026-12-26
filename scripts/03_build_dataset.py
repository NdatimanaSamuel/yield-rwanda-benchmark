"""
STEP 3 — Build the modeling dataset.

This is the heart of the project. We take:
  - crop yields (kg/ha) for 6 crops, 1981-2024   (from step 1)
  - daily weather                                 (from step 2)

and turn the daily weather into useful YEARLY features, such as:
  - total annual rainfall
  - mean / hottest / coldest temperature
  - rainfall in Rwanda's two rainy seasons
    (March-May = "long rains", October-December = "short rains")
  - growing-degree days (heat available for crop growth)

Then we merge everything into ONE table: one row = one crop in one year.

Run:   python3 scripts/03_build_dataset.py
"""

import pandas as pd

# Rwanda has two rainy seasons — this is real local knowledge the paper uses
LONG_RAINS_MONTHS = [3, 4, 5]        # March, April, May
SHORT_RAINS_MONTHS = [10, 11, 12]    # October, November, December


def yearly_features(daily):
    """Turn daily weather into one row of features per year."""
    df = daily.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Growing degree days: how much "useful heat" the crop got.
    # Base temperature 10C is standard for tropical cereals.
    df["gdd"] = (df["T2M"] - 10).clip(lower=0)

    rows = []
    for year, g in df.groupby("year"):
        long_rains = g[g["month"].isin(LONG_RAINS_MONTHS)]
        short_rains = g[g["month"].isin(SHORT_RAINS_MONTHS)]

        rows.append({
            "year": year,
            # --- rainfall features ---
            "rain_total_mm": g["PRECTOTCORR"].sum(),
            "rain_long_season_mm": long_rains["PRECTOTCORR"].sum(),
            "rain_short_season_mm": short_rains["PRECTOTCORR"].sum(),
            "rain_dry_season_mm": g[~g["month"].isin(LONG_RAINS_MONTHS + SHORT_RAINS_MONTHS)]["PRECTOTCORR"].sum(),
            "rainy_days": int((g["PRECTOTCORR"] >= 1.0).sum()),
            # --- temperature features ---
            "temp_mean_c": g["T2M"].mean(),
            "temp_max_c": g["T2M_MAX"].mean(),
            "temp_min_c": g["T2M_MIN"].mean(),
            "gdd_total": g["gdd"].sum(),
            # --- other ---
            "humidity_mean_pct": g["RH2M"].mean(),
        })
    return pd.DataFrame(rows)


def main():
    print("Loading data...")
    yields = pd.read_csv("data/yields_tidy.csv")
    weather = pd.read_csv("data/weather_daily.csv", parse_dates=["date"])

    print("Building yearly weather features...")
    weather_yearly = yearly_features(weather)

    # Keep only years where BOTH yield and weather exist (1981-2024)
    yields = yields[(yields["Year"] >= weather_yearly["year"].min())]
    yields = yields.rename(columns={"Year": "year"})

    # Merge: each crop-year row gets that year's weather features
    dataset = yields.merge(weather_yearly, on="year", how="inner")
    dataset = dataset.sort_values(["crop", "year"]).reset_index(drop=True)

    # --- LAG FEATURES: past yields help predict the future ---
    # IMPORTANT: we use .shift() so each row only sees PAST years —
    # no cheating (this is called "no data leakage").
    g = dataset.groupby("crop")["Yield_kg_ha"]
    dataset["yield_lag1"] = g.shift(1)                       # last year's yield
    dataset["yield_lag2"] = g.shift(2)                       # yield 2 years ago
    dataset["yield_roll3"] = g.transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()  # mean of past 3 years
    )

    # First 2 years per crop have no lag history -> drop them
    dataset = dataset.dropna(subset=["yield_lag1", "yield_lag2"]).reset_index(drop=True)

    dataset.to_csv("data/modeling_dataset.csv", index=False)

    print(f"\nDone! data/modeling_dataset.csv")
    print(f"  {len(dataset)} rows = {dataset['crop'].nunique()} crops x {dataset['year'].nunique()} years")
    print(f"  columns: {list(dataset.columns)}")
    print("\nNext step: python3 scripts/04_eda.py")


if __name__ == "__main__":
    main()
