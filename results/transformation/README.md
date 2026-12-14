# Transformation stage (Person 3)

| File | What it is |
|---|---|
| `src/transformation.py` | The transformations (`transform(train, test, base_features, groups)`) |
| `src/transformation_llm_checks.py` | Makes every decision on a validation split: our groups, two checks, each LLM suggestion |
| `results/transformation/llm_checks.md` | Its results (generated) |
| `src/run_transformation.py` | Scores baseline, cleaned and the final transformation on the test set; leakage checks |
| `results/transformation/transformation_results.md` | Test F1, seed noise, examples, verification (generated) |
| `results/transformation/features.txt` | Final feature list, the input to feature selection (generated) |
| `tests/test_transformation.py` | Unit tests on a synthetic table (`python -m pytest -q tests`) |
| `prompts/transformation/` | The prompts and both LLMs' unedited responses |
| `notebooks/transformation.ipynb` | Colab version, with the outputs of a full run |

Run order: baseline → cleaning → **transformation** → feature selection. The transformation code
starts from the output of `cleaning.clean()` and scores with the shared `evaluate()` from
`split_and_score.py` (same model, same saved 323,601 test rows, binary F1 with Arrest=True).

**Every decision below was made on a validation split** of the training rows
(`make_validation_split()`: stratified 80/20, seed 42). The test set is scored only three times:
baseline, cleaned, and the final transformation.

## 1. What we asked the LLMs

The same prompt went to both LLMs, each in a new chat (`prompts/transformation/prompts.md`,
prompt 1): Claude Sonnet 5.5 and GPT-6.2. It gave the 32 columns and their types, the model
(HistGradientBoosting with native categories, at most 255 per feature), the baseline and cleaned
F1, and asked for categorical, numerical and time transformations with reasons, leakage risks, a
way to check each one, and what would **not** help. Prompt 2 then gave each LLM our code, the
validation decisions and the test F1, and asked for a review (section 6). Claude got it in the
same chat; GPT-6.2 in a new chat that starts with its own first answer (that chat was lost).

GPT-6.2's answer lost the line breaks in its code blocks when it was copied out of the app, and
three blocks are cut off part-way; the chat is no longer available. We use only what its text and
the visible code say, and do not judge whether its full code runs.

## 2. What they recommended, and what we decided

✓ = recommended, ✗ = advised against, – = not mentioned. Full answers: `prompts/transformation/*/response.md`.

All "Val Δ" numbers are F1 changes on the validation split (`llm_checks.md`); the test set was not
used for any decision. Our groups are compared with the cleaned data (validation F1 0.5583);
the LLM suggestions with our kept groups T1 + T3 (validation F1 0.6303), changing one thing at a
time. Refitting with other model seeds moves F1 by a few thousandths, so a change counts only above
**0.0014** (twice the larger seed standard deviation).

**Our four groups (each alone on top of the cleaned data)**

| Group | Claude | GPT | Val Δ | Decision |
|---|---|---|---|---|
| T1. Time features from Date (hour, weekday, month, placeholder-time flags) | ✓ | ✓ | +0.0077 | **Kept** |
| T2. District, Ward, Community Area, nearest station as categories | ✓ | ✓ | +0.0003 | Dropped: within noise |
| T3. Cross-fitted target + frequency encoding of IUCR, Description, Block, Beat | ✓ (Block, street, grid cell) | ✗ ("leakage risk") | +0.0697 | **Kept**: by far the largest gain; leakage checks pass |
| T4. Derived: own-vs-nearest station, distance difference, rotated coordinates | ✓ | – | −0.0005 | Dropped: within noise |

Both LLMs recommended T2, and it is a sound idea (a number like Ward 10 is not "between" 9 and 11),
but on this data the trees already find the useful code ranges, so it adds nothing measurable. Leaving
it out keeps the pipeline smaller.

**Where both LLMs agree with what we did (or did not do)**

| Recommendation | Claude | GPT | Our decision | Evidence |
|---|---|---|---|---|
| No StandardScaler / normalization, no log transforms | ✗ | ✗ | **Not used** | Val Δ +0.0000 (identical predictions; unit test too) |
| sin/cos time | ✗ | – | **Not used** | Val Δ +0.0002 |
| No imputation (the model handles NaN) | ✗ | ✗ | **Not used** | |
| No one-hot encoding | ✗ | ✗ | **Not used** | Native categories do the same without hundreds of columns |
| Drop hour_lst (weather join key) | ✓ | ✓ | **Not used** | Same hour as Date |

**Their other suggestions, each on top of T1 + T3**

| Suggestion | Claude | GPT | Val Δ | Decision |
|---|---|---|---|---|
| **IUCR as a top-254 category instead of target encoding** | ✓ | ✓ | **+0.0020** | **Adopted** (step L1) |
| Description as a top-254 category | – | ✓ | +0.0008 | Not adopted (within noise) |
| Drop Description (redundant with IUCR) | ✓ | – | +0.0010 | Not adopted; only partly true: 125 of 368 IUCR codes have 2-3 Descriptions |
| Block as a top-254 category | – | ✓ | −0.0013 | Not adopted |
| Beat as a top-254 category | ✓ | ✓ | +0.0005 | Not adopted |
| Replace all target/frequency encoding with top-254 categories | – | ✓ | −0.0010 | Not adopted (lower than ours) |
| Hour = NaN at the placeholder times (flags kept) | ✓ | ✓ | −0.0001 | Not adopted: the flags already mark those rows |
| Minute (NaN at placeholder times) | ✓ | – | +0.0005 | Not adopted |
| Days since 2020-01-01 | ✓ | – | +0.0006 | Not adopted |
| Day of year instead of month | ✓ | – | +0.0003 | Not adopted |
| Hour as a category | – | ✓ | −0.0004 | Not adopted |
| Street: target + count encoding | ✓ | – | −0.0003 | Not adopted |
| Street as a category + address band | – | ✓ | +0.0011 | Not adopted (within noise) |
| Distance and bearing from the Loop | ✓ | – | +0.0002 | Not adopted |
| ~300 m grid cell, target + count encoding | ✓ | – | +0.0000 | Not adopted |
| precip_any (rain yes/no) | – | ✓ (optional) | +0.0000 | Not adopted |
| Location Description: values with < 100 rows → OTHER | ✓ | – | −0.0006 | Not adopted |
| Domestic as a category | – | ✓ | +0.0000 | Not adopted |
| Missing-value indicator columns | ✗ | optional, low priority | | Not used: the model has a native NaN bin |

With L1 the final groups are T1 + T3 + L1: validation F1 0.6323 (+0.0020 over T1 + T3).

**Advice about process and later stages**

| Advice | Claude | GPT | What we did |
|---|---|---|---|
| Make decisions on a validation split from train, not on the test set | ✓ | ✓ | **Adopted**: every decision above is made in `transformation_llm_checks.py` on a split of the training rows |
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
4. Target encoding is out-of-fold on train: each train row is encoded without its own label.
5. Test features are identical when the test labels are shuffled, so test labels are never read.
6. The transformation is deterministic: a second run gives identical train and test features.
7. Frequency counts and the IUCR categories come from train only.

Experiments, all on the validation split (`transformation_llm_checks.py`):

- Each of our four groups alone on top of the cleaned data, and each left out of all four.
- The cleaned data and all four groups refitted with three more model seeds, and the kept set
  refitted the same way, to measure model-seed noise.
- Two checks of common LLM advice: log + StandardScaler, and sin/cos time features.
- Every suggestion from the two LLMs that differs from our pipeline (18), each scored alone.

Unit tests (`tests/test_transformation.py`, 12 tests on synthetic data) cover known date values,
strict date parsing, code conversion, label leakage, out-of-fold encoding, unseen categories,
the IUCR top-254 categories, determinism, and that log + scaling gives **identical predictions**.

## 4. What we changed from the LLM output

We did not copy either LLM's pipeline. We checked each suggestion and changed or rejected it where needed:

- **Both LLMs said to make IUCR a capped category** (top 254 + OTHER). We had target-encoded it.
  On the validation split theirs was better (+0.0020), so we adopted it.
- **GPT advised against target encoding** because of leakage, and against frequency encoding.
  We kept both for Description, Block and Beat: the encoding is cross-fitted on train only, the
  leakage checks pass (section 3), and GPT's all-categories alternative scored −0.0010.
- **GPT parses Date with `errors="coerce"`**, which would silently turn any badly formatted date
  into NaN. Our `parse_dates` uses the exact format and raises an error instead.
- **GPT said Domestic should be a category** so the model would not read the boolean as a number.
  A two-value column splits the same way either way, and the check gave +0.0000.
- **Claude said Description is almost a function of IUCR.** The data shows that's only partly
  true (125 of 368 IUCR codes have 2-3 Descriptions). Dropping it made no difference beyond noise, so we kept it.
- **Both LLMs said to blank the hour at the placeholder times.** We tested it (−0.0001) and
  kept the plain hour, because the two flags already mark those rows.
- **Both LLMs recommended codes as categories (our T2)**, and Claude the derived geometry (T4). We
  had built both, but on the validation split neither beat the cleaned data by more than noise, so
  we left them out.
- **Claude's evaluation** used its own 5-fold CV, PR-AUC and a tuned threshold. We kept the team's
  shared `evaluate()` and F1 at 0.5, so all stages stay comparable, but took its advice (shared by
  GPT) to decide on a validation split instead of the test set.

## 5. Result

From `transformation_results.md` (real data, saved test split, model seed 42):

| Step | Baseline F1 | New F1 | Difference |
|---|---|---|---|
| Transformation (cleaned + T1, T3, L1) | 0.5615 | 0.6381 | **+0.0766** |

| Run (test set) | F1 | vs baseline | vs cleaned |
|---|---|---|---|
| Baseline | 0.5615 | | |
| Cleaned only (input to this stage) | 0.5619 | +0.0003 | |
| Cleaned + T1, T3, L1 (Transformation) | 0.6381 | +0.0766 | +0.0762 |

With model seeds 0, 1 and 2 the gain over the cleaned data is +0.0760, +0.0751 and +0.0759 (mean +0.0757, standard deviation 0.0005), so the improvement is far larger than model-seed noise. Seed 42 (the team's default, used for the table) happens to be the highest of
the four transformed runs; over seeds 42, 0, 1 and 2 the mean test F1 is 0.6371 and the mean gain
over cleaned +0.0758. All verification checks passed. `results/improvement_table.csv` has the same
Transformation row, after the Baseline and Cleaning rows.

Notes:
- Almost all of the gain comes from T3 and L1. The baseline drops IUCR and Description, which say
  exactly which offence it was (for example "POSSESS - HEROIN (WHITE)" is 99% arrests and theft
  "$500 AND UNDER" 2%). Primary Type alone is too coarse to tell these apart.
- Because the gain is large, we checked it for leakage beyond the automatic checks: no Description
  value mentions an arrest in its wording (the only one is "AIDING ARRESTEE ESCAPE", 3 rows).
  The descriptions with arrest rates above 95% are police-initiated offences (drug possession,
  soliciting, gun-offender registration), where finding the crime means arresting someone. The
  offence type is known when the crime is recorded, so it is a fair feature, not leakage.

Did using two LLMs help? **Yes, for the checks and for one real improvement.**

- Where both LLMs agreed (time features, placeholder flags, recovering the high-cardinality
  columns, no scaling, imputation or one-hot), they matched our own plan, which made those choices
  easier to defend.
- Their agreement was not always right for this data: both recommended codes as categories (T2),
  which made no measurable difference, so agreement alone was not enough to keep something.
- Where they disagreed, the disagreement told us what to test. GPT said to avoid target encoding
  and Claude recommended it; testing showed it is safe and better than GPT's alternative.
- Of their 18 other suggestions, one beat our pipeline by more than noise: IUCR as a capped
  category, which **both** recommended. We adopted it.
- The most useful advice was about process: both said not to decide on the test set, which is why
  every decision here is made on a validation split.

## 6. What the LLMs said about our code (prompt 2)

Both found no path from the target or the test labels into the features. Their other points, and
what we did (checks run on the validation split, never the test set):

| Point | From | What we found / did |
|---|---|---|
| `IUCR_cat` is an object column, so `from_dtype` may not treat it as a category | both (both said they could not see `split_and_score.py`) | Already handled: `evaluate()` turns every text column into a pandas `Categorical` with the categories from train, applied unchanged to test. Comment in `top_categories` corrected to say so |
| Add an explicit deny-list (ID, Case Number, Updated On, Arrest, Date, hour_lst) | both | **Added** to `transform()` and its final check. `evaluate()` already rejected the first four |
| Rows of the same case split across folds or train/test | Claude | Checked: 210 duplicate Case Number rows in 1.6M. 67 test rows shared a Case Number with train before cleaning; cleaning step 6 drops those train rows, so none are left. Inside train (CV folds, validation split) the duplicates are too few to matter |
| Target encoding may add nothing beyond the frequency columns | Claude | Tested: removing all `te_` columns costs **−0.0057** (seeds −0.0054 to −0.0059), so it stays. Removing the `freq_` columns costs −0.0008 (within noise): left to feature selection |
| Train frequency counts include the row itself (off by one vs test) | Claude | Not changed: a count of 1 vs 0 only matters for values seen once, and the frequency columns as a whole are within noise (row above) |
| The headline test F1 is the best of four seeds | both | Correct; section 5 now also gives the four-seed mean (0.6371, gain +0.0758) |
| Random splits measure interpolation; check forward in time; IUCR is partly outcome-defined for police-initiated offences | both | Agreed; handed to final verification (Person 4) together with the weather-timing point |
| `first_of_month_midnight`, `minute_is_zero` may be data-entry artifacts | GPT | Label-free, so no leakage; their value is left to feature selection |

