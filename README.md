# COMP333 — Chicago Crime Arrest Prediction

An LLM-assisted pipeline for predicting whether a reported Chicago crime leads to an arrest. Target column: Arrest. Proposed metric: binary F1 with arrest as the positive class.

## Team
Daniel Ayass, Maria-Christine Catiche, Jana El Madhoun, Mohammed Janoudi, Nayla Nocera, Gabriel Shufelt.

## Download the datasets
[Download the original team Archive.zip from Google Drive](https://drive.google.com/file/d/1Aj2YWnAGI2NgoN7QDq5xiOtm4CyVGCpo/view?usp=sharing).

Extract the archive and copy its data folder into the repository root. The cleaning notebook needs data/crimes_integrated.csv. The integrated export has 1,618,004 rows and 32 columns.

## Data sources
- Chicago crimes: [Crimes - 2001 to Present](https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2), City of Chicago data portal, exported 2026-11-05 (`Crimes_-_2001_to_Present_20261105.csv`), filtered to 2020 onward.
- Community data: CMAP Community Data Snapshots, 2026 release (`cmap_community_snapshots_2026.csv`), plus the community area lookup (`community_areas.csv`).
- Police stations: City of Chicago Police Stations (`police_stations.csv`).
- Weather: [NOAA Local Climatological Data v2](https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data), O'Hare station USW00094846, bulk station-year files in `data/weather/` ([documentation](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/doc/lcdv2_DOCUMENTATION.pdf)).

## Integration
Run from the repository root or from `notebooks/`; both find the root `data/` folder.
1. `notebooks/data_integration.ipynb` builds `data/crimes_integrated.csv` from the raw files above.
2. `notebooks/integration_validation.ipynb` re-runs the joins and checks row counts, labels, join coverage and distances.
3. `python results/integration/community_crosswalk_check.py` and `python results/integration/weather_timing_audit.py` reproduce the crosswalk and weather timing evidence.

Prompts and LLM responses are in `prompts/<stage>/<llm>/`, and each stage's evidence is in `results/<stage>/`.

## Final project
Team confirmation of LLM versions, the Colab link, presenters and model evaluation results is pending. Save prompts and responses organized by stage and model. Use the same held-out test records and F1 definition across comparisons.

## Transformation stage (Person 3)
Categorical, numerical and time features, built on top of the cleaning stage: time features from Date, codes as categories, cross-fitted target and frequency encoding of IUCR, Description, Block and Beat, and a few derived features. Two extra runs check common LLM advice (log + scaling, sin/cos time).

Run from the repository root (needs data/crimes_integrated.csv):

```bash
python -B src/run_transformation.py
```

This writes results/transformation/transformation_results.md and results/transformation/features.txt and adds a Transformation row to results/improvement_table.csv. Write-up and two-LLM comparison: results/transformation/README.md. The LLMs' other suggestions are tested on a validation split with `python -B src/transformation_llm_checks.py`. Prompts and responses: prompts/transformation/. Colab: notebooks/transformation.ipynb. Unit tests: `python -m pytest -q tests`.
