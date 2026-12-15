# Task 4 decisions (feature selection and final verification)

Decisions made by Gabriel Shufelt on 2026-12-14. Decisions 1–16 were recorded before any
feature-selection run; 17–18 after the selection results; 19–22 after the LLM review of the
verification. They were committed together with the results, so git alone does not prove the
order. Each one was a judgement call; anything that departs from them is noted in the write-up.

## Setup

| # | Decision | Choice | Why |
|---|---|---|---|
| 1 | Which models answered | Claude Opus 5.5 (Extra thinking effort) and GPT-6.2 (normal effort), each in a new chat on 2026-12-14, with the same prompt (`prompts/feature_selection/prompts.md`) | Records the exact models. The other stages used Claude Sonnet 5.5, so this stage's Claude is a different model, and the write-up says so |
| 2 | Where the LLM code lives | Each LLM's code stays unedited at `prompts/feature_selection/<llm>/feature_selection.py`. The team's adopted version is `src/feature_selection.py`, with every change listed | Keeps what the LLM produced separate from what the team changed |
| 3 | Environment | Fresh `.venv` with the pinned numpy 2.4.3, pandas 3.0.1, scikit-learn 1.8.0. Data from the team's `Archive.zip` (README link) | The numbers must match the improvement table |

## Feature selection

| # | Decision | Choice | Why |
|---|---|---|---|
| 4 | Method that decides | Claude's: leave one group out, then a removal pass in a declared order that keeps the whole reduced set within the threshold of all 40 features, then confirmation on a second validation split. Seeds 42, 0, 1 | It caps the total loss, fixes the order before seeing results, and checks for overfitting on a second split |
| 5 | How GPT's method is compared | Run as written, with only its `"\\n"` typo fixed. Grouped ablation on its 4 seeds; greedy backward elimination on seed 42 (its own runtime suggestion). Compare the selected sets, validation F1 and total loss | Task 4 asks to compare both LLMs' methods. Its greedy loop allows up to 0.0014 loss *per step* against the current set, so losses can add up. The run measures how much |
| 6 | Threshold | 0.0014 F1 (2 × model-seed SD), the same as the transformation stage | One rule across stages |
| 7 | Within-noise removals | A group whose removal costs ≤ 0.0014 is dropped, as long as the whole set stays within 0.0014 on both splits. "Same F1, fewer features" is a valid result, and the test F1 is reported as is, even if slightly lower | Simpler model at the same F1 |
| 8 | Data used | Decisions on `make_validation_split()` and a second split only. The test set is scored once, after `selected_features.txt` is frozen | No tuning on the test set |

## When the prediction is made

| # | Decision | Choice | Why |
|---|---|---|---|
| 9 | Prediction time | When the report is entered, using only the fields recorded at that time. Other inputs, weather included, are not assumed to be always available or necessary | Defines which features are legitimate |
| 10 | Weather (`temp_c`, `precip_mm`) | Has to earn its place through the selection rule like any group. Verification also blanks weather on validation rows and reports the F1 cost. If weather is kept and blanking it costs > 0.0014, the model is flagged as depending on weather | Measures whether weather is needed instead of assuming it |
| 11 | `Year` and under-recorded recent arrests | Claude's label-lag check (arrest rate ÷ rate expected from the IUCR mix, per month, fitting rows only). If the last 3 months fall more than 10% below the earlier ratio, `Year` is dropped whatever its F1, and the write-up says why. `precip_mm` missing values are checked as a possible "recent record" signal | Record age doesn't exist at report time, so validity wins over F1 |
| 12 | IUCR partly defined by the outcome | IUCR is allowed under decision 9. Verification reports F1 without the IUCR-derived columns, and arrest rate and recall for offences police mostly find themselves. This is reported only, not used to change the pipeline | It's a caveat to show, not a reason to drop the strongest feature |

## Verification

| # | Decision | Choice | Why |
|---|---|---|---|
| 13 | Results over time | After selection is frozen: train on training rows dated before 2025-01-01, validate on training rows from 2025-2026, for the baseline, cleaned, transformed and selected sets. The official test rows are not used. Reported next to the official results; it doesn't change the pipeline | A random split only tests the model on dates it has already seen |
| 14 | Reproducibility | Rerun `run_baseline.py`, `run_cleaning.py` and `run_transformation.py` from scratch in the pinned venv and compare with the committed table. A teammate does the Colab run | We can't run Colab from here |
| 15 | Testing prompts | Push the branch with the results, then send a verification-review prompt linking to it to both LLMs in new chats. Save their answers, act on what's valid, then open the PR | Delivers the "testing prompts/responses" with the code online |
| 16 | Scope | Task 4 delivers `results/feature_selection/selected_features.txt` and the "Feature selection" row. `run_transformation.py`, the transformation notebook and the final Colab are left to their owners | The final Colab is someone else's piece |

## Decisions after seeing the selection results

| # | Decision | Choice | Why |
|---|---|---|---|
| 17 | Reduced set not confirmed | The 11-feature set lost 0.0010 on split 1 but 0.0015 on split 2 (threshold 0.0014). Following decision 4, **all 40 features are kept**. The near-miss and the 4 groups that clearly help are reported, but no smaller set is adopted after the fact | Changing the rule after a narrow failure is the validation overfitting this procedure exists to prevent |
| 18 | `Year` and the October 2026 dip | The pooled 3-month ratio (1.013 vs 0.999 earlier) did not trigger decision 11, so `Year` stays (it helps F1 by 0.0029 on every seed). October 2026 alone is 0.938, about 13% below the months before it; reported as a caveat that the newest month's labels are probably a little low | Follow the rule as set; report what it didn't catch |

## Decisions after the LLM review of the verification

Both LLMs reviewed the verification (`prompts/verification/`). These calls came out of it.

| # | Decision | Choice | Why |
|---|---|---|---|
| 19 | Weather | **Removed from the final model** as an availability rule applied after the selection procedure: only features that can be shown to be available when a report is entered are eligible. The test set is scored a second time with the resulting 38 features, and both scores are reported | GPT-6.2: weather averages readings from later in the crime's hour and there is no report-entry time, so availability can't be shown. Validation shows the model loses nothing measurable without it |
| 20 | Splitting by Case Number group | Not adopted. The split in `data/test_ids.csv` stays; cleaning step 6 (79 training rows dropped because their Case Number is in test, no labels used) is reported as a limitation | Every stage shares the split; changing it would invalidate the whole improvement table |
| 21 | Data hashes | SHA-256 of `crimes_integrated.csv` and `test_ids.csv` (line endings normalised) recorded in the README and checked in `verification.py` only, not in the shared `load_integrated()` | A check in shared code would break other teammates' runs on a differently obtained copy |
| 22 | Cleaning losing 0.004 on the split by date | Claude's hypothesis (step 5 confounding missing weather with placeholder times) is not tested; the finding is reported to the cleaning owner | Out of task 4's scope |

## Open items for teammates

- Run the final Colab top to bottom with the pinned versions (decision 14).
- Rerun `feature_selection.py` and `verification.py` on a second machine.
