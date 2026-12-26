# Multi-Crop Yield Prediction Benchmark — Rwanda (1983–2024)

Reproducibility package for the study:

> **"Does Machine Learning Beat Persistence? A Public-Data Benchmark of
> Multi-Crop Yield Forecasting in Rwanda"**
> Samuel Ndatimana, Penine Munyana, Felix Urimubenshi

## What this repository contains

| Folder | Contents |
|---|---|
| `data/` | Processed datasets used by the models (`modeling_dataset.csv` = final modelling table), raw weather (`weather_daily.csv`), tidy yields (`yields_tidy.csv`), FAOSTAT Rwanda extract (`rwanda_faostat_raw.csv`) and FAOSTAT code lists |
| `scripts/` | The full pipeline, numbered in run order (see below) |
| `results/` | Every CSV table and figure reported in the paper |

The 520 MB raw FAOSTAT bulk file is **not** included (GitHub size limit) —
it is publicly downloadable from FAOSTAT; the Rwanda extract is already in `data/`.

## Data sources (all public, no key required)

- **FAOSTAT** — crop yield statistics, https://www.fao.org/faostat
- **NASA POWER** — daily agroclimatology (temp, rainfall, humidity, solar),
  https://power.larc.nasa.gov

## Reproduce the pipeline

```bash
pip install -r requirements.txt

python3 scripts/01_prepare_yields.py     # FAOSTAT -> Rwanda yields (6 crops)
python3 scripts/02_download_weather.py   # NASA POWER -> daily weather
python3 scripts/03_build_dataset.py      # weather -> yearly features + merge
python3 scripts/04_eda.py                # exploratory figures
python3 scripts/05_model.py              # model comparison + baselines
python3 scripts/06_extended_analysis.py  # diagnostics: persistence, per-crop, splits
```

## Headline results

- Best unified model (Random Forest): **R² = 0.950** on the temporal hold-out (2016–2024)
- But **persistence baseline scores R² = 0.960** pooled — ML beats the best
  naive baseline for only **1 of 6 crops** at per-crop level
- **95.8%** of test-period yield variance is *between* crops, not year-to-year
- Conclusion: at national annual scale, yields are largely self-predictable;
  pooled accuracy figures can substantially overstate genuine forecasting skill.

## License

Code: MIT. Data: derived from FAOSTAT and NASA POWER (public domain sources).
