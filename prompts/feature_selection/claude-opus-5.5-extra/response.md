# Feature selection stage: Claude Opus 5.5

Model (exact name shown in the app): Claude Opus 5.5, Extra thinking effort
Date: 2026-12-14
New chat, no earlier project context: yes

Prompt: `prompts/feature_selection/prompts.md`, sent unchanged. The code from this answer is saved
unedited in `feature_selection.py` next to this file.

## Response (pasted unedited)

I'll read the repository first, then write up the recommendation.

**Files I opened** (from a clone of the repo):
- All the files you listed: `README.md`, `src/split_and_score.py`, `src/cleaning.py`, `src/transformation.py`, `results/transformation/features.txt`, `results/transformation/README.md`, `results/transformation/llm_checks.md` and `results/improvement_table.csv`.
- Also: `src/transformation_llm_checks.py`, `src/run_transformation.py`, `results/transformation/transformation_results.md`, `results/cleaning/noise_check.md`, `prompts/transformation/prompts.md` and `tests/synthetic.py`.
- Parts only: `results/cleaning/audit.md` (sections 1–3, 4c–4d and the weather section), `results/cleaning/cleaning_summary.md` and `tests/test_transformation.py`.
- Not opened: the notebooks, `results/integration/*` and the other prompt files. `data/crimes_integrated.csv` isn't in the repo.

**Bottom line:** drop whole groups of related features, refit the real model with `evaluate()` on the validation split, and average over 3 seeds. Then confirm the result on a second validation split. Expect about the same F1 (≈0.632) with roughly 10–15 fewer features, not a big gain.

## 1. Method

**Use: leave one group out, then remove groups one at a time.** Group the 40 features so that copies sit together. For each group, refit without it and measure how much F1 drops. Then remove the groups that don't help, one by one, re-checking the whole remaining set each time.

Why this suits your setup:
- **It tests exactly what you score.** Same model, same native categoricals, same F1 at 0.5. Nothing like "Beat read as a number" is lost in translation.
- **Grouping handles correlated features.** Dropping `Station Name` alone costs nothing, because `District` still holds the same information. That only shows it's *redundant*. Dropping a whole group shows whether the *idea* is useful.
- **The encoded columns are safe to drop one by one.** `TargetEncoder` encodes each column separately, so you transform once and just pass shorter feature lists to `evaluate()`.
- **It's affordable.** About 100 fits at roughly 15 s each is 30–40 minutes.

**Methods that won't work well here:**

| Method | Problem here |
|---|---|
| Built-in tree importance, `RFE`, `SelectFromModel` | `HistGradientBoostingClassifier` has no `feature_importances_` (I checked), so these don't run as-is. Split-gain importance would also favour high-cardinality columns like `te_Block`. |
| Univariate filters (mutual information, chi², ANOVA, correlation with Arrest) | They ignore interactions and read codes as numbers. sklearn's mutual information rejects NaN. They also *keep* redundant pairs, because each copy scores well alone. `te_` columns always look strong, since they are themselves target averages. |
| Dropping one of any two features with \|r\| > 0.9 | Pearson correlation means nothing for codes like Beat or Ward. It can't compare `Station Name` (text) with `District` (number). And for trees, correlated is not the same as redundant. |
| Forward/backward `SequentialFeatureSelector` with CV | About 820 candidates × 5 folds × 15 s ≈ 17 hours. It changes one feature at a time, so twins hide each other. Hundreds of noisy comparisons will fit the validation split. |
| Lasso or L1 logistic regression, PCA | They select for a linear model, need one-hot encoding and scaling, and PCA destroys the categoricals. |
| Permutation importance or SHAP | Fine for explaining the model, but both spread credit across twins and don't report the change in F1. Permutation importance also needs the fitted model, which `evaluate()` doesn't return. |
| Boruta | It deliberately keeps *all* relevant features, twins included, and it's slow on 1.3M rows. |

## 2. Features I expect to be redundant, useless or risky

| Columns | Evidence in the repo | Expectation |
|---|---|---|
| `Station Name`, `Station Address` | Each is the station of the row's District, and both are missing on the same 2,266 rows | Exact copies of `District`. Loss ≈ 0 |
| `Community Area`, `TOT_POP`, `MEDINC`, `INCPERCAP`, `UNEMP_RATE` (plus `Community Name`) | 77 values each, one per community, all missing on the same 2,341 rows | One variable written six times. Keep at most one |
| `District` | Beat's leading digits, except for 147 training rows | Redundant with `Beat`. Beat also appears three times (`Beat`, `te_Beat`, `freq_Beat`) |
| `is_weekend` | Exactly `day_of_week >= 5` | A tree gets it in one split. Loss ≈ 0 |
| `freq_IUCR`, `freq_Description`, `freq_Block`, `freq_Beat` | Removing all four already cost only −0.0008 (README §6). `freq_IUCR` ≈ `freq_Description` (77,406 for both in your example rows) | Within noise |
| `te_Description` | At most 3 Descriptions per IUCR code. Dropping its encodings scored +0.0010 | Within noise |
| `Primary Type`, `FBI Code` | Coarser groupings of IUCR, now that `IUCR_cat` is a 255-level category | Small or no loss |
| `nearest_station_district`, `dist_own_station_km`, `dist_nearest_station_km` | Derived from location. T4 (station mismatch, distance difference) scored −0.0005 | Likely useless |
| `temp_c`, `precip_mm`, `month`, `day_of_month`, `Ward` | Weak links to arrest, or another area code | Likely useless |

**Risky (a validity question, not just F1):**
- **`Year`, and month within 2026.** You exclude `Updated On` because records change after an arrest. If arrests are added to records later, the most recent rows show fewer arrests just because they're newer. The data was exported 2026-11-05 and 2026 is a partial year. `Year` would then measure the record's age, not the crime. The script checks this on the fitting rows by comparing each month's arrest rate with the rate its IUCR mix predicts.
- **`precip_mm`.** It's missing for 1.4% of rows before September 2025 and 81.5% after (audit, weather section). Its missing values therefore act as a "recent record" flag, so it can carry the same age effect even if you drop `Year`.
- **`te_Block`.** It covers about 37k blocks, mostly with few rows. It's legitimate (out-of-fold, and your checks pass), but it's the feature most likely to lose value in Person 4's check that trains on earlier dates and tests on later ones. Drop it only if it fails the rule, not on suspicion.

**Expected to be core:** `IUCR_cat`, `Domestic`, `Location Description`, `hour`, the placeholder-time flags, `Beat` and `te_Block`.

## 3. Avoiding leakage and overfitting

- **Test set:** use the same steps as your other scripts: `load_split` → `cleaning.clean`, then delete the test frames. Step 6 of cleaning reads only test Case Numbers, never labels. The test set is scored only with `--final`, once, after `selected_features.txt` is frozen.
- **Fit encoders on the fitting part only:** call `transform(fit_c, val_c, base)`. Never transform all of train and split afterwards. Otherwise `freq_Block` would count validation rows, and the `te_` values of fitting rows would use validation labels.
- **Measure on validation rows only.** `te_` values on training rows are out-of-fold by design, so they behave differently from validation and test rows.
- **Label-based checks** (like the age check above) use fitting rows only.
- **Not overfitting the validation split:**
  - Declare the groups and their order before running anything, so there are about 23 decisions, not a search over subsets.
  - Average the paired losses over seeds.
  - Cap the total loss for all removals together.
  - Confirm on a second split.
  - If you change the groups after seeing results, say so in the write-up and confirm again.

## 4. Decision rule

1. **Loss** = F1(all 40) − F1(without the group), paired by seed and averaged over seeds 42, 0 and 1.
2. **Loss > 0.0014:** keep the group, because it helps.
3. **Loss ≤ 0.0014:** the group is a candidate. In the declared order, remove it only if the reduced set as a whole stays within 0.0014 of all 40 features.
   - *Example:* five removals that each cost 0.0004 would cost 0.002 together. The removal that pushes the total past 0.0014 is undone.
4. **Confirm on a second split.** The reduced set must also be within 0.0014 there; otherwise keep all 40.
5. **Claiming an improvement:** only if the reduced set beats all 40 by more than 0.0014 on both splits. Otherwise report "same F1, N fewer features."
6. **`Year`:** if the age check shows a clear drop in the last months, drop it (and look at `precip_mm`) even if F1 favours keeping it. Write down why.

Why 0.0014 holds up: one fit varies by about 0.0007, so the difference between two fits varies by about 0.001. Averaging 3 paired seeds brings that to about 0.0006, which makes 0.0014 roughly two standard errors.

## 5. Code

`feature_selection.py` goes in `src/`. Its setup uses only your functions:

```python
_, _, train_c, _, base = prepare(args.data, args.test_ids)  # load_integrated, load_split, select_features, cleaning.clean
fit_c, val_c = make_validation_split(train_c)
fit_t, val_t, features, _ = T.transform(fit_c, val_c, base)  # encoders see the fitting rows only
loss = full - np.array([evaluate(fit_t, val_t, without(features, cols), seed=s) for s in seeds])
# second split: make_validation_split(train_c.sample(frac=1.0, random_state=1))
```

- `python -B src/feature_selection.py` makes all decisions on validation splits. It takes about 30–40 minutes; `--seeds 42` gives a quicker first look.
- It writes `results/feature_selection/selection.md` (all the tables, plus the age check for `Year`) and `selected_features.txt`.
- `python -B src/feature_selection.py --final` scores all 40 features and the selection on the test set with seeds 42, 0, 1 and 2. It also adds a "Feature selection" row to `improvement_table.csv`.
- On the real data it stops if `transform()` doesn't produce exactly the 40 features in `features.txt`.

I couldn't run it on the real data. I ran both modes end to end on your synthetic table from `tests/synthetic.py`, using sklearn 1.9.1 and pandas 3.0.5 rather than your pinned 1.8.0 and 3.0.1. The scores there are meaningless; the run only shows the code works.