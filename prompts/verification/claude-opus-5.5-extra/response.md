# Final verification review: Claude Opus 5.5

Model (exact name shown in the app): Claude Opus 5.5, Extra thinking effort
Date: 2026-12-14
New chat, no earlier project context: yes

Prompt: `prompts/verification/prompts.md`, sent unchanged, linking to the `task4-feature-selection`
branch at commit ed5f5f0. What we did about each point: `results/verification/README.md`.

## Response (pasted unedited)

I'll pull the branch and read the files you listed before reviewing.

I cloned the `task4-feature-selection` branch (commit `ed5f5f0`) and read it. I couldn't run your pipeline, since the data isn't in the repo. I did run two small checks: your F1 positive-class test in scikit-learn, and a recomputation of numbers from your own tables.

**Files I opened**
- **All nine you listed:** `task4_decisions.md`, `verification_results.md`, `src/verification.py`, `selection.md`, `src/feature_selection.py`, `src/split_and_score.py`, `src/cleaning.py`, `src/transformation.py`, `improvement_table.csv`.
- **Also:** `README.md`, `results/verification/README.md`, `results/feature_selection/README.md`, `prompts/verification/prompts.md`, `requirements.txt`, `.gitignore`.
- **Logs:** the six in `results/verification/logs/` (verification, feature_selection, feature_selection_final, run_baseline, run_transformation, rerun_diff).
- **Cleaning and integration:** `cleaning_summary.md`, the top of `cleaning_results.md`, `results/integration/validation_output.txt` and `validation_findings.txt`, the label cells of both integration notebooks, and the branch's git history.
- **Not opened:** the other LLM responses and prompts, the remaining notebooks, `tests/`.

**Short version:** I found no code path from labels or test rows into the features, and your checks show that well. What they can't show is leakage inside the data itself. Before submitting, fix three things: one check is broken, one is weak, and the Year rule compares against the wrong baseline.

## 1. Leakage

**What your checks prove:**
- **Shuffled test labels give identical test features.** This shows `transform()` never reads test labels. Solid.
- **Deny-list and "every feature is a transform output".** Solid, but only for column names.
- **Case Number overlap = 0.** This is true by construction, because cleaning step 6 dropped those 79 rows. It confirms step 6 ran, nothing more.

**Paths that remain:**
1. **The data holds snapshot values, not report-time values.** This is the main one. Every column is its value on 2026-11-05. CPD warns that offence classifications are preliminary and can be revised after further investigation. So for some rows, IUCR, Description or Location Description may reflect what happened after the report, possibly including the arrest. No code check can detect this. State it as a limitation.
2. **A random split lets the model use future rows.** `te_Block`, `freq_*` and the model all learn from crimes dated after the row being predicted. Your split by date measures this cost: about −0.03 for every set.
   - Good news: the gap is the same for the baseline (no day or hour features) and the transformed set (Year, month, day, hour, `te_Block`). So the new features aren't memorising same-day groups, such as one police sweep on one block.
3. **Test rows shaped training (minor).** Step 6 used the test set's Case Numbers to drop 79 training rows. No labels were used and the effect is negligible, but mention it.
4. **Weather from later in the hour.** Not a leak under your framing, because the hour is usually over by the time a report is entered.

**One check is too weak: the model trained on shuffled labels.** F1 of exactly 0.0000 almost certainly means it predicted no arrests at all. Any model trained on noise with 14% positives does that, and so would a pipeline with a partial leak. Compute ROC AUC from `predict_proba` instead; it should be about 0.50.

## 2. Labels

**What's covered:** labels are unchanged from integration onward. Every test row and every remaining training row keeps its integrated label. The raw export to integrated file step is covered too, in `integration_validation.ipynb`: it compares labels row by row, and its assertion that no value is missing after mapping the raw true/false text proves every raw value parsed. Cite that notebook in the verification. Right now the verification only hard-codes the counts, and matching counts or arrest rates are consistency checks, not correctness checks.

**What's not covered:**
- **The positive-class check is broken.** With y = [T, F, F] and predictions [T, T, F], F1 is 2/3 whether True or False is the positive class. I ran it in scikit-learn and both give 0.667. Your scores are still right, because the default positive label is True; the check just can't prove it. Use y = [T, F, F, F] with predictions [T, T, F, F] instead: that gives 0.667 with True as positive and 0.8 with False.
- **"Correct" can't be shown.** The labels are the arrests recorded by 2026-11-05, so recent rows had less time to get one (your October 2026 dip). That's a question of label maturity, which you can only report.

## 3. Reproducibility

**What's strong:** pinned library versions, a byte-identical improvement table on three operating systems, fixed seeds, the committed test IDs, and the logs.

**What's missing:**
1. **Proof of which data file was used.** `Archive.zip` sits on Google Drive with no checksum. The portal is refreshed every day and leaves out the latest seven days, so nobody can download your 2026-11-05 export again. Put the SHA-256 of `crimes_integrated.csv` in the README and check it in `load_integrated()`.
2. **Feature selection and verification ran once, on one machine.** The whole outcome rests on 0.0015 vs 0.0014, so rerun `feature_selection.py` on a second machine.
3. **The Python version and the indirect dependencies (scipy, joblib, threadpoolctl) aren't pinned.** Commit a `pip freeze`.
4. **Git can't show the decisions came first.** `task4_decisions.md` was committed with the same timestamp as the selection results (commits `2602f64` and `9fc90e8`). Write "recorded before the runs, committed with them" rather than implying git proves the order.

## 4. Judgement calls

- **Keeping all 40 features: agree.** Split 1's 0.0010 is biased low, because the removal pass kept whichever removals looked cheapest on that split. A higher loss on split 2 is what you'd expect. One wording fix: the verification README says weather was "kept by selection". It wasn't. It was removed in the reduced set and is back only because that whole set was rejected.
- **Keeping Year: agree, but the rule's baseline is wrong.** "All earlier months" (0.999) includes 2020–24, when the ratio was lower. The 12 months just before the last three average about 1.08.
  - Against that, the last three months (1.013) are about 6% lower, and October alone is about 13% lower.
  - That's still under your 10% rule, so the decision stands. Just report it this way, not as "+1.4%".
- **Keeping weather: agree.** Keeping all 40 was the pre-set rule, and blanking weather costs only 0.0001. In the write-up, say that it adds nothing and that `precip_mm` is mostly missing from September 2025 on.
- **Keeping IUCR: agree, with stronger wording.**
  - The "without IUCR_cat, freq_IUCR" row (−0.0021) tests little, because Description, Primary Type and FBI Code carry the same information. The −0.35 row is the meaningful one.
  - The snapshot point in section 1 applies most to IUCR.

## 5. Results

**The IUCR finding is correct, but comparing with row share flatters it.** Recomputed from your table, police-found offences are 6.8% of rows but about 38% of all arrests, and 75.1% of correctly predicted arrests. So the 75% comes from two things together:
- these offences hold a large share of arrests, and
- the model finds 98% of their arrests, against 20% elsewhere.

That works out to F1 of about 0.96 on these offences and 0.31 on everything else, with overall recall of only about 0.50. Your README already has the 0.31; put it in the headline.

**The split by date:**
- **Every set is about 0.03 lower than on a random split.** So the realistic estimate for new reports is about 0.60, not 0.638. Report it next to the test F1.
- **Cleaning flips sign:** +0.0013 on the random split, but −0.0040 by date, which is about 3× your threshold. So the cleaning row's +0.0003 is noise, and by date cleaning hurts.
  - A likely cause, not yet tested: step 5 makes missing weather mean "placeholder time", which has a 3–5% arrest rate. That is the only time-of-day signal the 23-feature model has.
  - In 2025–26, `precip_mm` is missing for 80–95% of rows for an unrelated reason, so the model may read many recent rows as placeholder rows. To test this, rerun the cleaned set by date with step 5 turned off.

## 6. One more check

**Score the baseline and the final model separately on police-found offences and on all other offences, on both the validation split and the split by date.**

The +0.077 gain is your main result. The baseline couldn't use IUCR or Description (more than 255 values each). Those columns are what let the model split arrests inside an offence type: within weapons violations (64% arrest rate), your model reaches 0.92 precision and 0.98 recall. If most of the gain comes from police-found offences, the transformation mainly got better at recognising crimes that are recorded because of an arrest, and the write-up should say so. It needs one extra `predict()` per set, and section 4 of `verification.py` already has the code.