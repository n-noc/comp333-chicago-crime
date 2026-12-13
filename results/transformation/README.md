# Transformation stage (Person 3)

| File | What it is |
|---|---|
| `src/transformation.py` | The transformations (`transform(train, test, base_features, groups)`) |
| `src/run_transformation.py` | Runs every F1 comparison and the checks, writes the files below |
| `tests/test_transformation.py` | Unit tests on a synthetic table (`python -m pytest -q tests`) |
| `results/transformation/transformation_results.md` | F1 table, seed noise, examples, verification (generated) |
| `results/transformation/features.txt` | Final feature list, the input to feature selection (generated) |
| `prompts/transformation/` | The prompts and both LLMs' unedited responses |
| `notebooks/transformation.ipynb` | Colab version |

Run order: baseline → cleaning → **transformation** → feature selection. The transformation code
starts from the output of `cleaning.clean()` and scores with the shared `evaluate()` from
`split_and_score.py` (same model, same saved 323,601 test rows, binary F1 with Arrest=True).

## 1. What we asked the LLMs

The same prompt went to both LLMs in a new chat (`prompts/transformation/prompts.md`, prompt 1):
the 32 columns and their types, the model (HistGradientBoosting with native categories, at most
255 per feature), the baseline and cleaned F1, and a request for categorical, numerical and time
transformations with reasons, leakage risks, a way to check each one, and what would **not** help.
Prompt 2 asked each LLM to review our code and the F1 results.

## 2. What they recommended, and what we decided

Tick each column from the saved responses (✓ = recommended, ✗ = advised against, – = not mentioned).

| Recommendation | Claude Sonnet 5.5 | GPT-6.2 | Our decision | Evidence |
|---|---|---|---|---|
| Time features from Date (hour, weekday, month, weekend) | | | **Kept (T1)** | Date is dropped by the baseline; T1 alone: +0.0090 F1 over cleaned |
| Flags for placeholder times (exact 00:00 / 12:00, round minutes) | | | **Kept (T1)** | Cleaning audit: 4.9% / 2.9% arrest rate vs 13.9% |
| sin/cos (cyclical) encoding of hour / month | | | **Not used** | On top of T1-T4: −0.0002 F1; trees can split an integer hour anywhere |
| District, Ward, Community Area as categories, not numbers | | | **Kept (T2)** | Codes are labels; T2 alone: +0.0023 |
| One-hot encoding | | | **Not used** | Native categorical support does the same without hundreds of columns |
| Target encoding of IUCR / Description / Block / Beat | | | **Kept (T3), cross-fitted** | T3 alone: +0.0736, the largest gain; out-of-fold and shuffled-test-label checks pass |
| Frequency (count) encoding | | | **Kept (T3)** | Train counts only; unseen values = 0 |
| Grouping rare categories into "OTHER" | | | **Not used** | Target encoding smoothing already shrinks rare values towards the mean |
| Derived: station mismatch, distance difference, rotated coordinates | | | **Kept (T4)** | T4 alone: +0.0012 (small) |
| Log transform of skewed columns | | | **Not used** | F1 change +0.000000 on the real data; unit test: identical predictions |
| StandardScaler / normalization | | | **Not used** | Same: no effect on a histogram-based tree |
| Missing-value indicator columns | | | **Not used** | The model has a native NaN bin; cleaning already flags precip |
| Use hour_lst | | | **Not used** | Same hour as Date |
| _anything else either LLM suggested_ | | | | |

## 3. How we validated

Automated, in `run_transformation.py` (the run stops and writes nothing if any check fails):

1. Test set unchanged: same 323,601 rows, the same IDs as `data/test_ids.csv`, same order and labels.
2. No never-feature (Arrest, ID, Case Number, Updated On) among the features; every text feature
   has at most 255 categories.
3. Time features agree with an independent `datetime.strptime` parse of 2,000 test rows.
4. Codes converted to categories map back to the same numbers.
5. Target encoding is out-of-fold on train: each train row is encoded without its own label.
6. Test features are identical when the test labels are shuffled, so test labels are never read.
7. The transformation is deterministic: a second run gives identical train and test features.
8. Frequency counts come from train only.

Experiments:

- F1 with each group alone and all groups together, all on top of the cleaned data, compared with
  the baseline and with cleaning only.
- The cleaned and the transformed runs refitted with three more model seeds, to separate the
  improvement from model noise (cleaning showed changes of ±0.001 from noise alone).
- Two checks of common LLM advice: log + StandardScaler, and sin/cos time features.

Unit tests (`tests/test_transformation.py`, 11 tests on synthetic data) cover known date values,
strict date parsing, code conversion, label leakage, out-of-fold encoding, unseen categories,
determinism, and that log + scaling gives **identical predictions**.

## 4. What we changed from the LLM output

_Fill in after reading both responses: for example, LLM code that called `fit` on the full table
(test included), or one-hot encoding that would not fit in memory, and what we did instead._

## 5. Result

From `transformation_results.md` (real data, saved test split, model seed 42):

| Step | Baseline F1 | New F1 | Difference |
|---|---|---|---|
| Transformation (cleaned + T1-T4) | 0.5593 | 0.6365 | **+0.0772** |

| Run (all on top of the cleaned data) | F1 | vs cleaned |
|---|---|---|
| Cleaned only | 0.5599 | |
| + T1 time features | 0.5690 | +0.0090 |
| + T2 codes as categories | 0.5622 | +0.0023 |
| + T3 target + frequency encoding | 0.6335 | +0.0736 |
| + T4 derived features | 0.5612 | +0.0012 |
| + T1-T4 (Transformation) | 0.6365 | +0.0766 |
| T1-T4 + log1p and StandardScaler (check) | 0.6365 | +0.0766 (identical to T1-T4) |
| T1-T4 + sin/cos time (check) | 0.6363 | +0.0763 |

With model seeds 0, 1 and 2 the gain over cleaned data is +0.0727, +0.0752 and +0.0757 (mean
+0.0746, standard deviation 0.0016), so the improvement is far larger than model-seed noise
(cleaning moved F1 by about ±0.001). All 11 verification checks passed. `results/improvement_table.csv`
has the same Transformation row.

Notes:
- Almost all of the gain comes from T3. The baseline drops IUCR and Description, which say
  exactly which offence it was (for example "POSSESS - HEROIN (WHITE)" is 99% arrests and theft
  "$500 AND UNDER" 2%). Primary Type alone is too coarse to tell these apart.
- Because the gain is large, we checked T3 for leakage beyond the automatic checks: no Description
  value mentions an arrest in its wording (the only one is "AIDING ARRESTEE ESCAPE", 3 rows).
  The descriptions with arrest rates above 95% are police-initiated offences (drug possession,
  soliciting, gun-offender registration), where finding the crime means arresting someone. The
  offence type is known when the crime is recorded, so it is a fair feature, not leakage.
- This run's baseline (0.5593) is the same as the Baseline row in the improvement table. Its
  cleaned-only score (0.5599) differs from the cleaning stage's run (0.5617) because that run was on
  another machine with different library versions; within one run, every row uses the same
  environment, so the differences above are comparable.

Did using two LLMs help? _Fill in: where they agreed, where they disagreed, and whether the
disagreement led to a check that changed a decision._
