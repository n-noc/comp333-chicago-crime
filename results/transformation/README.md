# Transformation stage (Person 3)

| File | What it is |
|---|---|
| `src/transformation.py` | The transformations (`transform(train, test, base_features, groups)`) |
| `src/run_transformation.py` | Runs every F1 comparison and the checks, writes the files below |
| `tests/test_transformation.py` | Unit tests on a synthetic table (`python -m pytest -q tests`) |
| `results/transformation/transformation_results.md` | F1 table, seed noise, examples, verification (generated) |
| `results/transformation/features.txt` | Final feature list, the input to feature selection (generated) |
| `src/transformation_llm_checks.py` | Tests each LLM suggestion that differs from ours, on a validation split |
| `results/transformation/llm_checks.md` | Its results (generated) |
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

✓ = recommended, ✗ = advised against, – = not mentioned. Full answers: `prompts/transformation/*/response.md`.

"Val Δ" is the F1 change against our final T1-T4 set when only that one thing changes, on a
validation split of the training rows (`llm_checks.md`; the test set was not used). Refitting our
own set with other model seeds moves F1 by about ±0.001, so we adopt a change only above +0.0021.

**Where both LLMs agree with what we did**

| Recommendation | Claude | GPT | Our decision | Evidence |
|---|---|---|---|---|
| Time features from Date (hour, weekday, month) | ✓ | ✓ | **Kept (T1)** | Date is dropped by the baseline; T1 alone: +0.0090 test F1 |
| Flags for exact 00:00 / 12:00 times | ✓ | ✓ | **Kept (T1)** | Cleaning audit: 4.9% / 2.9% arrest rate vs 13.9% |
| District, Ward, Community Area, nearest station as categories | ✓ | ✓ | **Kept (T2)** | T2 alone: +0.0023 test F1 |
| Use IUCR / Description / Block instead of dropping them | ✓ | ✓ | **Kept (T3)** | T3 alone: +0.0736 test F1, the largest gain |
| Station-distance difference, own-vs-nearest station, rotated coordinates | ✓ | – | **Kept (T4)** | T4 alone: +0.0012 test F1 |
| No StandardScaler / normalization | ✗ | ✗ | **Not used** | Check run: F1 change +0.000000; unit test: identical predictions |
| No log transforms | ✗ | ✗ (not by default) | **Not used** | Same check as above |
| No imputation (the model handles NaN) | ✗ | ✗ | **Not used** | |
| No one-hot encoding | ✗ | ✗ | **Not used** | Native categories do the same without hundreds of columns |
| Drop hour_lst (weather join key) | ✓ | ✓ | **Not used** | Same hour as Date |
| sin/cos time | ✗ | – | **Not used** | Check run: −0.0002 test F1 |

**Where they disagree with us or with each other: tested, not adopted**

| Suggestion | Claude | GPT | Val Δ | Decision |
|---|---|---|---|---|
| Target encoding for the high-cardinality columns | ✓ (Block, street, grid cell) | ✗ ("leakage risk") | | **Kept, cross-fitted**: leakage checks pass, and GPT's alternative below is worse |
| Replace target/frequency encoding with top-254 categories for IUCR, Description, Block, Beat | – | ✓ | −0.0024 | Rejected (worse than ours) |
| IUCR as a top-254 category instead of target encoding | ✓ | ✓ | +0.0019 | Not adopted (below the noise threshold) |
| Description as a top-254 category instead of target encoding | – | ✓ | +0.0017 | Not adopted (below the threshold) |
| Drop Description (redundant with IUCR) | ✓ | – | −0.0010 | Not adopted; only partly true: 125 of 368 IUCR codes have 2-3 Descriptions |
| Block as a top-254 category | – | ✓ | −0.0011 | Not adopted |
| Beat as a top-254 category instead of a number | ✓ | ✓ | −0.0013 | Not adopted |
| Hour = NaN at the placeholder times (flags kept) | ✓ | ✓ | −0.0008 | Not adopted: the flags already tell the model these hours are suspect |
| Minute (NaN at placeholder times) | ✓ | – | +0.0002 | Not adopted |
| Days since 2020-01-01 | ✓ | – | −0.0011 | Not adopted |
| Day of year instead of month | ✓ | – | −0.0016 | Not adopted |
| Hour as a category | – | ✓ | −0.0012 | Not adopted |
| Street: target + count encoding | ✓ | – | −0.0006 | Not adopted |
| Street as a category + address band | – | ✓ | +0.0009 | Not adopted |
| Distance and bearing from the Loop | ✓ | – | −0.0003 | Not adopted |
| ~300 m grid cell, target + count encoding | ✓ | – | −0.0010 | Not adopted |
| precip_any (rain yes/no) | – | ✓ (optional) | +0.0000 | Not adopted |
| Location Description: values with < 100 rows → OTHER | ✓ | – | −0.0016 | Not adopted |
| Domestic as a category | – | ✓ | +0.0000 | Not adopted |
| Missing-value indicator columns | ✗ | optional, low priority | | Not used: the model has a native NaN bin |

**Advice about process and later stages**

| Advice | Claude | GPT | What we did |
|---|---|---|---|
| Make decisions on a validation split from train, not on the test set | ✓ | ✓ | **Adopted**: `transformation_llm_checks.py` tests every suggestion on a split of the training rows |
| Change one thing at a time | ✓ | ✓ | Done: every group and every suggestion is scored alone |
| Check with a chronological (forward-in-time) split | ✓ | ✓ | Handed to final verification (Person 4) |
| Tune the decision threshold instead of 0.5 | ✓ | – | Modeling stage (Person 5); not a transformation |
| Police-initiated offences: IUCR partly encodes the outcome | ✓ | – | Matches our leakage review in section 5: fair at record-creation time |
| Weather may not be known at prediction time | – | ✓ | Noted for final verification (Person 4) |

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
- Every suggestion from the two LLMs that differs from our pipeline (18 of them), each scored alone
  on a validation split of the training rows, so these decisions never look at the test set
  (`src/transformation_llm_checks.py`, `llm_checks.md`).

Unit tests (`tests/test_transformation.py`, 11 tests on synthetic data) cover known date values,
strict date parsing, code conversion, label leakage, out-of-fold encoding, unseen categories,
determinism, and that log + scaling gives **identical predictions**.

## 4. What we changed from the LLM output

We did not copy either LLM's pipeline. We checked each suggestion and changed or rejected it where needed:

- **GPT's code does not run as we received it.** It refers to `TOP_K`, `MAX_CATEGORIES` and
  `FIXED_CATEGORIES`, which it never defines, and several functions stop halfway. It also parses
  Date with `errors="coerce"`, which would silently turn any badly formatted date into NaN. Our
  `parse_dates` uses the exact format and raises an error instead.
- **GPT advised against target encoding** because of leakage, and against frequency encoding.
  We kept both: the target encoding is cross-fitted on train only, the leakage checks pass
  (section 3), and GPT's alternative scored −0.0024 on the validation split.
- **GPT said Domestic should be a category** so the model would not read the boolean as a number.
  A two-value column splits the same way either way, and the check gave +0.0000.
- **Claude said Description is almost a function of IUCR.** The data shows that's only partly
  true (125 of 368 codes have more than one Description). Dropping it made no measurable difference,
  so we kept it.
- **Both LLMs said to blank the hour at the placeholder times.** We tested it (−0.0008, within
  noise) and kept the plain hour, because the two flags already mark those rows.
- **Claude's evaluation** used its own 5-fold CV, PR-AUC and a tuned threshold. We kept the team's
  shared `evaluate()`, F1 at 0.5 and test split, so all stages stay comparable. We did adopt its
  advice, shared by GPT, to make decisions on a validation split instead of the test set.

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

Did using two LLMs help? **Yes for confidence and checking, no for the score.**

- Where both LLMs agreed (time features, placeholder flags, codes as categories, recovering the
  high-cardinality columns, no scaling, imputation or one-hot), they matched our own plan. That
  agreement made those choices easier to defend.
- Where they disagreed, the disagreement told us what to test. The clearest case is target
  encoding: GPT said to avoid it and Claude recommended it. Testing showed it is both safe and better.
- Between them they gave 18 suggestions that differed from our pipeline. We tested all of them
  on a validation split, and none improved F1 by more than model noise, so the final pipeline and
  its test F1 (0.6365) did not change.
- The most useful advice was about process, not features: both said not to tune on the test set,
  which led to the validation-split check. Both also suggested a forward-in-time check for final
  verification.
