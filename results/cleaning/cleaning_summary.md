# Cleaning stage summary

## A. What we asked

We gave two LLMs the same data-quality audit of the integrated crime table (missing values, duplicates, invalid values, outliers) and asked what to do about each problem, whether each step must be fitted on training data only, and how it could affect F1. We then compared their advice and kept what held up.

- [Claude Sonnet 5.5 Medium](../../prompts/cleaning/claude-sonnet-5.5/cleaning_advice.md)
- [GPT-6.2 (Light)](../../prompts/cleaning/gpt-6/cleaning_advice.md)

The audit itself is in [audit.md](audit.md).

## B. Two-LLM comparison

**Where they agreed**

- Keep missing values as NaN (the model handles them).
- Don't drop rows by Case Number.
- Missouri coordinates: set to NaN, keep the rows.
- Leave Beat/District alone.
- Normalize Location Description, but keep OTHER and OTHER (SPECIFY) separate.
- No outlier clipping.

**Where they disagreed**

| Issue | Sonnet 5.5 | GPT-6.2 | What I chose and why |
|---|---|---|---|
| 38 exact-copy homicide rows | Drop from train and test | Keep | **GPT (keep).** Identical incident fields don't prove a duplicate victim, and dropping test rows breaks the baseline comparison. |
| 65 Case Numbers in both train and test | Drop the train copies | Grouped split | **Sonnet (drop train copies).** A new split would invalidate `data/test_ids.csv` and everyone's baseline. |
| Ward 0 | Set to NaN | Keep and flag | **NaN.** Consistent with Community Area 0, already set to NaN in integration. |
| Placeholder times (00:00, 12:00) | Add a flag (called it the biggest gain) | Flag, and set weather to NaN | **Weather NaN only.** Hour isn't a baseline feature, so Sonnet's reasoning didn't apply. Flags are new features, so they go to the transformation stage. |

**Rejected from both**

- Missingness flags: the model already treats NaN as its own bin.
- Threshold tuning: that belongs to the modeling stage, and doing it here would mix changes.

**Did using both help?** Yes. Each caught something the other got wrong.

## C. Final six steps

Defined in [src/cleaning.py](../../src/cleaning.py); row counts from [cleaning_results.md](cleaning_results.md).

| # | Step | Train rows changed | Test rows changed |
|---|---|---|---|
| 1 | Rename CRIM SEXUAL ASSAULT to CRIMINAL SEXUAL ASSAULT | 59 | 18 |
| 2 | Normalize Location Description (spacing around `/` and `-`, plus 11 hand-mapped same-place pairs) | 178,612 | 44,497 |
| 3 | Set bad coordinates (and their station distances) to NaN | 3 | 0 |
| 4 | Ward 0 to NaN | 1,749 | 455 |
| 5 | Set weather to NaN at exactly 00:00 and 12:00 | 80,450 | 20,097 |
| 6 | Drop train rows whose Case Number also appears in test | 79 dropped | 0 |

Nothing is fitted. Steps 1-5 apply identically to train and test. Step 6 only drops train rows, and no step reads Arrest.

## D. Validation

- **Independent spot check of the audit.** Claude Opus 5.5 re-checked the audit on the raw crime file (script: [src/audit_spot_check.py](../../src/audit_spot_check.py), output: [audit_spot_check.txt](audit_spot_check.txt)). The numbers matched closely:
  - Location Description missing: 9,119 (0.24% arrest)
  - Coordinates missing: 25,816
  - 184 repeated Case Numbers, all homicide
  - 00:00 = 60,803 (4.9%); 12:00 = 40,215 (2.9%)
  - CRIM SEXUAL ASSAULT: 77 rows
  - The same 2 Missouri IDs

  The small gaps are expected: the raw file has 682 fewer rows than the integrated table.
- **Test set unchanged.** 323,601 rows, same IDs, same order. Features unchanged (23). The IUCR codes were checked before the rename: all 7 codes of the old name also appear under the new name, with the same FBI code.
- **Supporting evidence.** Part C's NOAA documentation check says blank precipitation means missing, which backs keeping it as NaN. Source: `results/integration/validation_findings.txt` on the `task1-integration` branch (PR #1).
- **Earlier work agrees.** Phase 1's [notebooks/D1_D2.ipynb](../../notebooks/D1_D2.ipynb) already cleared the 2 Missouri rows (IDs 12852880 and 12848210: Latitude, Longitude and the station-distance columns set to missing, rows kept). Step 3 extends that to 3 rows (adding the one 35 km from its station).

## E. Effect on F1

| Run | Baseline F1 | Cleaned F1 | Delta |
|---|---|---|---|
| Seed 42 (`results/improvement_table.csv`) | 0.5615 | 0.5619 | +0.0003 |
| 5 seeds, mean (`noise_check.md`) | 0.5605 | 0.5614 | +0.0009 |

Both deltas are within seed noise (baseline std about ±0.0012; the 5-seed mean delta is +0.00085 with a standard error of 0.00071, better than baseline in 3 of 5 seeds). The seed-42 delta (+0.0003) is smaller than the 5-seed mean and equally unconvincing. See [noise_check.md](noise_check.md).

**Conclusion:** cleaning fixed correctness and a leak, not accuracy. Both LLMs predicted a modest effect.

## F. Open issues

- The Baseline row in `results/improvement_table.csv` used to say 0.5593; it is now rewritten from this run (0.5615). The difference probably comes from the scikit-learn version, but that was not checked, so rerun in Colab.
- 2026 is a partial year.

## Review fixes

- **Audit rates are train-only.** `src/cleaning_audit.py` now computes every arrest-rate statistic on the train split only (including the type-mix baseline and the count of Case Numbers that disagree on Arrest). The LLM prompts used the full-table rates, so the models saw test labels in those numbers. Rates in the prompt vs train-only now: precip_mm missing 15.5% vs 15.44%; coordinates missing 13.8% vs 13.78% (type-mix 16.6% vs 16.59%); Location Description missing 0.24% vs 0.19% (type-mix 3.1% vs 3.10%); exactly 00:00 4.9% vs 4.98%; exactly 12:00 2.9% vs 2.84%; the 3 disagreeing Case Numbers are unchanged. **The only rate that moved by more than 0.5 points is Ward missing** (26.47% to 33.33%, from 34 rows to 27 train rows), which no prompt quoted and no step depends on. No conclusion changed.
- **More Location Description mappings.** Step 2 now also removes spaces around `-`, and merges 11 same-place pairs from audit.md section 4f (`cleaning.LOCATION_PAIRS`): NURSING HOME/RETIREMENT HOME, POLICE FACILITY/VEH PARKING LOT, OTHER RAILROAD PROP/TRAIN DEPOT, RESIDENCE PORCH/HALLWAY, four SCHOOL, PUBLIC/PRIVATE spellings and two COLLEGE/UNIVERSITY spellings, and the two ride-share spellings (E.G., UBER, LYFT onto LYFT, UBER, ETC.). OTHER and OTHER (SPECIFY) stay separate. The full list of 60 changed values is in [cleaning_results.md](cleaning_results.md). Distinct values go from 183 to 156. This is why step 2 alone changed from 0.5609 to 0.5618 (seed 42).
- **Validation split helper.** `make_validation_split(train_df, frac=0.2)` in `src/split_and_score.py` (stratified on Arrest, seed 42). Later stages should choose steps and features on validation and report the test F1 once. `select_features()` also moved there, so the baseline, cleaning and noise scripts share one copy.
- **Improvement table.** `run_cleaning.py` now rewrites both the Baseline and Cleaning rows from the same run.
- **LLM prompts used full-table rates.** The audit numbers pasted into both LLM prompts were computed on the full table (train and test together), not train only. The advice is still usable, since no recommendation depended on a rate that moved.
