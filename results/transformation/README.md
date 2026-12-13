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
| Time features from Date (hour, weekday, month, weekend) | | | **Kept (T1)** | Date is dropped by the baseline; see F1 table, "only T1" |
| Flags for placeholder times (exact 00:00 / 12:00, round minutes) | | | **Kept (T1)** | Cleaning audit: 4.9% / 2.9% arrest rate vs 13.9% |
| sin/cos (cyclical) encoding of hour / month | | | **Not used** | Trees can split an integer hour anywhere; check run on top of T1-T4 |
| District, Ward, Community Area as categories, not numbers | | | **Kept (T2)** | Codes are labels; "only T2" row |
| One-hot encoding | | | **Not used** | Native categorical support does the same without hundreds of columns |
| Target encoding of IUCR / Description / Block / Beat | | | **Kept (T3), cross-fitted** | Out-of-fold check and shuffled-test-label check pass |
| Frequency (count) encoding | | | **Kept (T3)** | Train counts only; unseen values = 0 |
| Grouping rare categories into "OTHER" | | | **Not used** | Target encoding smoothing already shrinks rare values towards the mean |
| Derived: station mismatch, distance difference, rotated coordinates | | | **Kept (T4)** | "only T4" row |
| Log transform of skewed columns | | | **Not used** | F1 identical (check row); unit test: identical predictions |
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

Copy the numbers from `transformation_results.md` after the run on the real data:

| Step | Baseline F1 | New F1 | Difference |
|---|---|---|---|
| Transformation (cleaned + T1-T4) | | | |

`results/improvement_table.csv` gets the same row automatically.

Did using two LLMs help? _Fill in: where they agreed, where they disagreed, and whether the
disagreement led to a check that changed a decision._
