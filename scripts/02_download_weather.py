"""
STEP 2 — Download daily weather data for Rwanda from NASA POWER.

NASA POWER is a FREE public database of satellite weather data.
No account or API key needed. We download daily temperature, rainfall,
humidity and solar radiation for one representative location in Rwanda
(Kigali area), covering 1981-2024.

The result is saved as data/weather_daily.csv — one row per day.

Run:   python3 scripts/02_download_weather.py
"""

import time
import requests
import pandas as pd

# NASA POWER API address
API_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

# Weather variables we want (NASA codes):
#   T2M   = average temperature (C)
#   T2M_MAX / T2M_MIN = hottest / coldest temperature (C)
#   PRECTOTCORR = rainfall (mm/day)
#   RH2M  = relative humidity (%)
# (Note: solar radiation is not available before 1984 in this API,
#  so we leave it out to keep all years complete.)
PARAMS = "T2M,T2M_MAX,T2M_MIN,PRECTOTCORR,RH2M"

# Kigali, Rwanda — representative location (approx. centre of the country)
LATITUDE = -1.94
LONGITUDE = 30.06

# The API only has data from 1981 onwards
START_YEAR = 1981
END_YEAR = 2024

# NASA uses -999 to mark "missing data" — we turn those into empty (NaN)
MISSING = -999.0


def fetch_year(year):
    """Download one year of daily weather and return a DataFrame."""
    params = {
        "parameters": PARAMS,
        "community": "AG",          # 'AG' = agroclimatology (agriculture!)
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start": f"{year}0101",
        "end": f"{year}1231",
        "format": "JSON",
    }
    response = requests.get(API_URL, params=params, timeout=60)
    response.raise_for_status()     # crash loudly if something went wrong
    data = response.json()

    daily = data["properties"]["parameter"]

    # Build one row per date
    records = []
    for date_key in daily["T2M"]:
        row = {"date": pd.to_datetime(date_key, format="%Y%m%d")}
        for var in ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M"]:
            value = daily[var].get(date_key)
            row[var] = None if value is None or value == MISSING else value
        records.append(row)

    return pd.DataFrame(records)


def main():
    print(f"Downloading daily weather for Rwanda {START_YEAR}-{END_YEAR}...")
    print("(one request per year, about 44 requests — takes ~1 minute)\n")

    all_years = []
    for year in range(START_YEAR, END_YEAR + 1):
        df = fetch_year(year)
        all_years.append(df)
        print(f"  {year}: {len(df)} days downloaded")
        time.sleep(0.3)   # be polite to the free server

    weather = pd.concat(all_years, ignore_index=True)
    weather.to_csv("data/weather_daily.csv", index=False)

    print(f"\nDone! Saved data/weather_daily.csv — {len(weather)} daily rows.")
    print("Next step: python3 scripts/03_build_dataset.py")


if __name__ == "__main__":
    main()
