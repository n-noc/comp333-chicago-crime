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
Final Colab (view access): https://colab.research.google.com/github/n-noc/comp333-chicago-crime/blob/main/notebooks/final_colab.ipynb

[View the final presentation (PDF)](slides.pdf).

## Transformation stage (Person 3)
Time features from Date, cross-fitted target + frequency encoding of IUCR, Description, Block and Beat, and IUCR as a top-254 category in place of its target encoding (suggested by both LLMs), on top of the cleaning stage. Four groups were tested; the two that did not beat the cleaned data by more than model-seed noise on a validation split (codes as categories, derived features) were left out.

Run from the repository root (needs data/crimes_integrated.csv), in this order:

```bash
python -B src/transformation_llm_checks.py
```

```bash
python -B src/run_transformation.py
```

The first makes every decision on a validation split of the training rows (our groups, two checks of common LLM advice, and every LLM suggestion that differs from ours) and writes results/transformation/llm_checks.md. The second scores baseline, cleaned and the final transformation on the test set, runs the leakage checks, writes results/transformation/transformation_results.md and features.txt, and adds a Transformation row to results/improvement_table.csv. Write-up and two-LLM comparison: results/transformation/README.md. Prompts and responses: prompts/transformation/. Colab: notebooks/transformation.ipynb. Unit tests: `python -m pytest -q tests`.

## Feature selection and final verification (Person 4)
Feature selection keeps 38 of the 40 transformation features (test F1 0.6380). The statistical procedure removed nothing (an 11-feature set came within model-seed noise on one validation split but not on a second); the two weather columns were then removed because they can't be shown to be available when a report is entered. The test set was scored twice, first with all 40 features (0.6381), and both scores are reported. The final verification checks data, labels, leakage, weather, Year, IUCR, results over time and reproducibility; all 16 checks pass. Decisions: results/verification/task4_decisions.md.

Data files used for every result (SHA-256 with line endings normalised to LF, checked by `src/verification.py`):
- `data/crimes_integrated.csv`: `a602e1a3258d5b19710d7214499288039fd1cc5fa461e554f3f7afd4e35114ca`
- `data/test_ids.csv`: `9142fdd7b53a8943c85f701305286213450107b4ae380ec4f31ff7ba06c43380`

Run from the repository root (needs data/crimes_integrated.csv), in this order:

```bash
python -B src/feature_selection.py
```

```bash
python -B src/feature_selection.py --final
```

```bash
python -B src/verification.py
```

The first makes every selection decision on validation splits and writes results/feature_selection/selection.md and selected_features.txt. The second scores the frozen selection on the test set once and adds a Feature selection row to results/improvement_table.csv. The third runs the final checks and writes results/verification/verification_results.md. The two-LLM comparison (`python -u -B src/gpt_feature_selection.py`, then `python -B src/compare_selections.py`) and the write-up are in results/feature_selection/README.md; the verification findings are in results/verification/README.md. Prompts and responses: prompts/feature_selection/ and prompts/verification/.

## Modeling stage and final Colab (Person 5)
One script rebuilds every stage from the shared split (baseline, cleaning, transformation, and feature selection from `results/feature_selection/selected_features.txt`) and scores each with the shared `evaluate()`, so every row of `results/improvement_table.csv` comes from the same run. It then chooses the model and decision threshold on a validation split of the training rows (threshold on one half, F1 on the other, the team's model-seed-noise rule), refits the chosen model on all training rows with the selected features, and scores the test set once. Result: the final model (HistGradientBoosting with 127 leaves, decision threshold 0.353 chosen on validation, the 38 selected features) reaches test F1 **0.6560**, +0.0944 over the baseline and +0.0181 over the feature selection stage with the default model (model seeds 0-2: 0.6556-0.6565). The earlier stage rows differ from the stage owners' Windows runs in the fourth decimal (Transformation 0.6379 vs 0.6381, Feature selection 0.6378 vs 0.6380): same data file and pinned libraries, different platform; see `results/modeling/modeling_results.md`.

Run from the repository root (needs data/crimes_integrated.csv):

```bash
python -B -W ignore src/run_modeling.py
```

Outputs: `results/modeling/modeling_results.md` (stage table, validation comparison, final metrics, checks), `results/modeling/validation_results.csv`, `results/modeling/test_predictions.csv` (one row per test record: id, arrest, baseline_pred, final_proba, final_pred), `models/baseline_model.joblib` and `models/final_model.joblib` (a `modeling.ArrestModel` with its features, train categories and threshold; it scores frames from `modeling.prepare(...)`). Prompts: `prompts/modeling/`. Unit tests: `python -m pytest -q tests`.

LLMs: Claude Code (Claude Opus 5.5) built the stage; GPT-6.2 critiqued it in a new chat. GPT's suggestions were tested on the same validation halves (`python -B -W ignore src/modeling_llm_checks.py`, needs the optional `pip install lightgbm catboost`; writes `results/modeling/llm_checks.md`). CatBoost scored +0.0044 on validation but was not adopted: the whole pipeline uses scikit-learn's HistGradientBoosting, and CatBoost needs about 8 minutes per fit. Two-LLM comparison: `results/modeling/llm_comparison.md`.

Final Colab: `notebooks/final_colab.ipynb` ([open in Colab](https://colab.research.google.com/github/n-noc/comp333-chicago-crime/blob/main/notebooks/final_colab.ipynb)) clones the repository, downloads the archive, runs the tests and every stage in order (baseline, cleaning, transformation, feature selection test score, verification), then the modeling stage, and shows the improvement table, a chart, the saved model and the predictions. The saved outputs are from a full run with the pinned versions. On Colab the modeling stage picks `hgb_larger_slow` (test F1 0.6583), which is almost tied with `hgb_larger` on validation; the reported results stay the committed ones above. Transformation and feature selection also differ by 0.0002 on Colab (0.6381 and 0.6380); see `results/modeling/modeling_results.md`.

## Direct LLM prediction (Person 6)
Claude Sonnet 5.5 and GPT-6.2 (both at Medium effort, tools off) each got 200 labelled training examples and predicted the same 1,000 test rows, in 10 batches of 100. The baseline and final model are scored on those same rows with the same F1 (Arrest = True).

| System | F1 | vs baseline |
|---|---|---|
| Baseline | 0.514 | — |
| GPT-6.2 | 0.554 | +0.039 |
| Claude Sonnet 5.5 | 0.563 | +0.048 |
| Final model | 0.608 | +0.093 |

The final model is slightly ahead, but the gap is borderline: 0.045 over Claude (95% interval -0.007 to 0.097) and 0.054 over GPT (0.002 to 0.107). It scores 0.608 on this sample and 0.656 on the full test set.

Run from the repository root:

```bash
python -B src/score_direct_llm.py
```

Outputs: `results/direct_llm/`. Prompts, responses, settings and how they were checked: `prompts/direct_llm/README.md`. Explanation of the differences: the "Direct LLM prediction" section of `notebooks/final_colab.ipynb`. Claude Code was used to write the scripts and draft the text; see `prompts/direct_llm/claude-code/`.
