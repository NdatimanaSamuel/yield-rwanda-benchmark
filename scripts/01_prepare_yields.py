"""
STEP 1 — Prepare the crop yield data.

Reads the big FAOSTAT file we already downloaded (520 MB), keeps only
Rwanda rows, and saves a small tidy file with yield (kg/ha) for our
6 crops. You only need to run this ONCE — after that, steps 2+ are fast.

Run:   python3 scripts/01_prepare_yields.py
"""

import pandas as pd

# The file we downloaded from FAOSTAT (all countries, all crops — huge!)
BIG_FILE = "data/Production_Crops_Livestock_E_All_Data_(Normalized).csv"

# Our 6 crops (names must match FAOSTAT exactly)
CROPS = [
    "Cassava, fresh",
    "Maize (corn)",
    "Bananas",
    "Potatoes",
    "Sweet potatoes",
    "Beans, dry",
]

# Friendly short names for later use
CROP_NAMES = {
    "Cassava, fresh": "cassava",
    "Maize (corn)": "maize",
    "Bananas": "banana",
    "Potatoes": "potato",
    "Sweet potatoes": "sweet_potato",
    "Beans, dry": "beans",
}


def main():
    print("Reading the big FAOSTAT file (this takes 1-2 minutes)...")

    # We read the file in chunks (pieces) so the computer doesn't run out
    # of memory. We only keep rows where Area == "Rwanda".
    rwanda_chunks = []
    for chunk in pd.read_csv(BIG_FILE, chunksize=500_000, dtype=str):
        keep = chunk[chunk["Area"] == "Rwanda"]
        if len(keep) > 0:
            rwanda_chunks.append(keep)

    raw = pd.concat(rwanda_chunks, ignore_index=True)
    print(f"Found {len(raw)} Rwanda rows in total.")

    # Keep only the "Yield" element (kg/ha) for our crops
    yields = raw[(raw["Element"] == "Yield") & (raw["Item"].isin(CROPS))].copy()

    # Clean up: convert numbers, rename columns
    yields["Year"] = yields["Year"].astype(int)
    yields["Yield_kg_ha"] = pd.to_numeric(yields["Value"], errors="coerce")
    yields["crop"] = yields["Item"].map(CROP_NAMES)

    # Keep only the columns we need and sort nicely
    out = yields[["Year", "crop", "Yield_kg_ha"]].sort_values(["crop", "Year"])
    out.to_csv("data/yields_tidy.csv", index=False)

    print("\nDone! Saved data/yields_tidy.csv")
    print(out.groupby("crop")["Year"].agg(["min", "max", "count"]))


if __name__ == "__main__":
    main()
