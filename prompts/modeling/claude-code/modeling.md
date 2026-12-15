Tool: Claude Code (Claude Opus 5.5)
Date: 2026-12-14 (modeling stage), 2026-12-15 (feature selection added)

# 3. Modeling stage and final Colab

### Prompt

Task 5, Modeling and Colab. Establish the shared split, train the baseline, run every
preparation-stage comparison consistently, and assemble the final Colab. Deliverables: models,
predictions, F1 improvement table, saved modeling prompts/responses, and a runnable Colab shared
with the instructor and TAs. Check that everything is there and list anything that is missing.
Work on a separate branch and open a PR only after I review. Do not commit the Archive folder.

### Response

The shared split (`data/test_ids.csv`) and the baseline were already on main (sections 1 and 2
of `baseline.md`), so they were reused, not regenerated. What was added:

- `src/modeling.py`: rebuilds every stage from the shared split (`prepare(train, test, stage)`):
  baseline, cleaning, transformation, and feature selection once
  `results/feature_selection/features.txt` exists. Also defines the candidate models and
  `ArrestModel` (estimator + features + train categories + threshold), which is what is saved.
- `src/run_modeling.py`:
  - A. scores every stage with the shared `evaluate()` in one run and rewrites
    `results/improvement_table.csv` from that run;
  - B. chooses the model and decision threshold on a validation split of the training rows
    (threshold on half A, F1 on half B, the team's model-seed-noise rule);
  - C. refits the chosen model on all training rows and scores the test set once.
- `models/baseline_model.joblib`, `models/final_model.joblib`,
  `results/modeling/test_predictions.csv`, `results/modeling/validation_results.csv`,
  `results/modeling/modeling_results.md`.
- `tests/test_modeling.py` (synthetic data).
- `notebooks/final_colab.ipynb`: clones the repo, downloads the archive, runs the tests and every
  stage in order, then the modeling stage, and shows the improvement table, a chart, the saved
  model and the predictions.

### Follow-up prompt (2026-12-15)

Task 4 is merged into main. Complete the whole work now, update the row and the model, and tell me
what is done and what is still to be done.

### Response

Merged main into the branch. Task 4 freezes its selection in
`results/feature_selection/selected_features.txt` (38 of the 40 transformation features; the two
weather columns are excluded because they cannot be shown to be available when a report is
entered), so `modeling.py` reads that file. The modeling run now has a Feature selection row, and
the model choice and the final model use the 38 selected features. The Colab also runs
`feature_selection.py --final` and `verification.py` (16/16 checks pass on this machine).

| Step | Test F1 | vs baseline |
|---|---|---|
| Baseline | 0.5615 | +0.0000 |
| Cleaning | 0.5619 | +0.0003 |
| Transformation | 0.6379 | +0.0764 |
| Feature selection | 0.6378 | +0.0763 |
| Modeling (`hgb_larger`, threshold 0.353) | 0.6560 | +0.0944 |

Chosen on validation half B: `hgb_larger` (127 leaves, min 50 rows per leaf, early stopping) with
the threshold tuned on half A, +0.0180 over the default model at 0.5 (noise threshold 0.0010).
Final model with model seeds 0-2: 0.6556-0.6565. Transformation and Feature selection differ from
the stage owners' Windows runs in the fourth decimal (0.6381, 0.6380); same data file (SHA-256)
and pinned libraries, so the difference is the platform. Details:
`results/modeling/modeling_results.md`.

The prompt in section 4 was then sent to GPT-6.2 for a critique (`prompts/modeling/gpt-6.2/response.md`).
Its suggestions were tested in `src/modeling_llm_checks.py` (`results/modeling/llm_checks.md`) and
compared in `results/modeling/llm_comparison.md`. CatBoost, one of its suggestions, scored +0.0044
on validation; the team kept `hgb_larger` (scikit-learn only, like every other stage).

# 4. Review prompt for a second LLM

Sent to GPT-6.2 in a new chat. Its answer is saved in `prompts/modeling/gpt-6.2/response.md`.

```
I'm on a university data science team (COMP 333) predicting whether a reported Chicago crime leads to an arrest. Please review the modeling stage below as a critical second opinion.

Data and setup (fixed by earlier stages, not up for change):
- Chicago crimes 2020 onward, joined with community census data and police station locations: 1,618,004 rows, about 14% arrests.
- Shared stratified 80/20 train/test split (seed 42), saved once and reused by every stage. 1,294,403 train rows, 323,601 test rows.
- Metric: binary F1 with Arrest = True as the positive class.
- Preparation: cleaning, then time features from the date, cross-fitted target and frequency encoding of IUCR / Description / Block / Beat, and IUCR as a top-254 category. Feature selection then kept 38 of the 40 features (the two weather columns were removed because they are not known when a report is entered).
- Every earlier stage is scored with sklearn HistGradientBoostingClassifier (default settings, random_state=42, native categorical support, threshold 0.5).

Test F1 after each stage (same split, same default model):
Baseline 0.5615 | Cleaning 0.5619 | Transformation 0.6379 | Feature selection 0.6378

Modeling procedure:
1. The training rows were split into a fitting part (1,035,417 rows) and a validation part (stratified, seed 42). Every encoder was refitted on the fitting part only.
2. The validation part was cut into two halves. The decision threshold that maximises F1 was chosen on half A (129,432 rows); every F1 below is measured on half B (129,433 rows).
3. A candidate replaces the default model at 0.5 only if it beats it on half B by more than model-seed noise: max(2 x seed SD, 0.001). Seed SD over seeds 42, 0, 1, 2 was 0.0003, so the bar was 0.0010.
4. The chosen model is refitted on all training rows and scored on the test set once.

Validation results (half B):
model            threshold        F1      precision  recall
hgb_default      0.5              0.6334  0.8784     0.4952
hgb_default      0.316 (tuned)    0.6469  0.7516     0.5679
hgb_balanced     0.5              0.5540  0.4245     0.7974
hgb_balanced     0.764 (tuned)    0.6455  0.7859     0.5477
hgb_larger       0.5              0.6398  0.8776     0.5034
hgb_larger       0.353 (tuned)    0.6513  0.7867     0.5557
hgb_larger_slow  0.5              0.6409  0.8776     0.5048
hgb_larger_slow  0.336 (tuned)    0.6511  0.7672     0.5656
logistic         0.5              0.6065  0.8767     0.4636
logistic         0.322 (tuned)    0.6313  0.7458     0.5474

Candidates:
- hgb_default: sklearn defaults (stopped at 100 trees, the max_iter limit)
- hgb_balanced: class_weight="balanced"
- hgb_larger: max_leaf_nodes=127, min_samples_leaf=50, max_iter=1000, early stopping (stopped at 115 trees)
- hgb_larger_slow: learning_rate=0.05, max_leaf_nodes=255, min_samples_leaf=100, l2_regularization=1.0, max_iter=2000, early stopping (stopped at 180 trees)
- logistic: LogisticRegression (max_iter=300) on one-hot categories (min_frequency=20) plus median-imputed, standardised numbers

Chosen: hgb_larger with threshold 0.353 (+0.0180 over the default at 0.5 on half B; seeds 0, 1, 2 give 0.6513, 0.6499, 0.6504 vs 0.6332, 0.6328, 0.6334 for the default).

Final test result (scored once):
model                              F1      precision  recall  ROC AUC  PR AUC
Baseline (raw data, default, 0.5)  0.5615  0.8170     0.4278  0.8757   0.6693
Feature selection (default, 0.5)   0.6378  0.8815     0.4997  0.9047   0.7391
Final (hgb_larger, 0.353)          0.6560  0.7901     0.5608  0.9058   0.7423
Final model with seeds 0, 1, 2: 0.6560, 0.6556, 0.6565.

Please answer each point briefly and concretely:
1. Is the selection procedure sound? Point out any leakage, optimism or flaw, and say how serious it is.
2. Is tuning the decision threshold for F1 legitimate here, and is choosing it on one validation half and measuring on the other the right way? Is it a problem that the threshold was chosen with the model fitted on the fitting part, and then applied to the model refitted on all training rows?
3. Which models or settings would you try next, and why do you expect them to beat hgb_larger? Give exact settings (library and parameters) so we can test them on the same validation halves.
4. Several candidates stopped early at around 100-180 trees. Does anything about early stopping or the settings look wrong to you?
5. Besides F1, what should we report about the final model (for example calibration, errors by offence type or over time), and why?
6. Anything in our results that looks suspicious or that you disagree with?
```
