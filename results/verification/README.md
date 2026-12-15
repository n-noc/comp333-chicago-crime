# Final verification (Person 4)

An independent check of the assembled pipeline (integration → cleaning → transformation → feature
selection) for leakage, correct labels and reproducibility. The judgement calls are in
[`task4_decisions.md`](task4_decisions.md), and the full output is in
[`verification_results.md`](verification_results.md), from `python -B src/verification.py`.
All 16 automated checks pass. Both LLMs reviewed the verification
([`prompts/verification/`](../../prompts/verification/)); section 4 says what we did about each point.

## 1. Findings

| Area | Result |
|---|---|
| Data | `crimes_integrated.csv` and `test_ids.csv` are checked by SHA-256 (see the root README) |
| Labels | 225,583 True / 1,392,421 False, as at integration. Every train and test row keeps its integrated label through cleaning and transformation (rows dropped by cleaning aside). F1 counts Arrest=True as positive, checked on a case where the two answers differ (0.667 vs 0.8). From the raw export to the integrated file, labels are compared row by row in `notebooks/integration_validation.ipynb` |
| Leakage | No never-feature is used. Test features are identical when the test labels are shuffled. Trained on shuffled labels, the pipeline ranks validation rows no better than chance (ROC AUC 0.484, against 0.904 with real labels). No Case Number is in both train and test after cleaning; this holds by construction, since cleaning step 6 drops those 79 training rows |
| Reproducibility | A fresh rerun with the pinned versions gives a byte-identical improvement table, matching on macOS / Python 3.12, Linux / 3.13 and Windows / 3.14. `feature_selection.py` run twice gives identical tables. The transformation and `evaluate()` are deterministic. Full package list: [`environment.txt`](environment.txt) |
| Weather | Removed from the final model (decision 19). Adding it back changes validation F1 by −0.0003 |
| `Year` | Against the 12 months before them, the last 3 months' arrest ratio is 6.3% lower and October 2026 alone is 13.3% lower: the newest labels are probably a little low. Under the 10% rule, so `Year` stays; split by date it still helps (+0.0012) |
| Over time | Fit on 2020–24 training rows, validate on 2025–26 training rows: every set loses about 0.03 F1 against a random split, so about **0.60** is the realistic estimate for new reports, not 0.638. The transformation gain holds (+0.0767 by date) |
| Cleaning | +0.0013 on the random split but −0.0040 by date, so the cleaning row's +0.0003 is noise. Reported to the cleaning owner (decision 22) |

## 2. The main caveat: offences police find themselves

Offences mostly found by police (narcotics, weapons, interference with an officer and similar) are
6.8% of validation rows, **37.7% of all arrests** and **74.9% of correctly predicted arrests**. Narcotics
have a 97.6% arrest rate: these incidents are usually recorded because someone was arrested. The final
model's F1 is **0.96 on these offences and 0.31 on all others**, with overall recall 0.50. Without the
offence-type columns (IUCR, Primary Type, FBI Code, Description encodings), F1 drops from 0.633 to 0.279.

The transformation's gain, though, is **not** mainly on these offences:

| Split | Offences | Baseline F1 | Final F1 | Gain |
|---|---|---|---|---|
| Random | police-found | 0.898 | 0.962 | +0.063 |
| Random | all other | 0.178 | 0.314 | **+0.136** |
| By date | police-found | 0.921 | 0.961 | +0.040 |
| By date | all other | 0.150 | 0.285 | **+0.135** |

So the headline F1 leans on offences that end in an arrest almost by definition, but what the
transformation added is mostly better prediction for crimes victims report, and that holds on later dates.

## 3. Is each feature available when a report is entered?

We predict at report entry (decision 9). The export is a snapshot from 2026-11-05 with no report-entry
time and no history of field values, so availability can be argued but not proven.

| Features | Available at report entry? | Evidence |
|---|---|---|
| IUCR, Primary Type, Description, FBI Code | Assumed, not proven | Set when the report is classified, but the City warns classifications are preliminary and may be revised after investigation; the snapshot holds the latest value |
| Location Description, Domestic, Block, Beat, District, Ward, Community Area, coordinates | Assumed, not proven | Recorded with the report; may also be corrected later |
| Time features (from `Date`) | Yes, with a caveat | `Date` is when the incident happened (sometimes a best estimate), known when it is reported |
| `Year` | Yes | Same source as `Date` |
| Census, police-station features | Yes | Fixed lookups by community area and district |
| Target and frequency encodings | Yes | Computed from earlier training data, not from the row's own outcome |
| Weather | **No, removed** | The hour's average includes readings from later than the crime (93.8% of crimes are before minute 51) |
| `Arrest` (target) | n/a | An arrest may already have happened when the report is entered, so the task partly reconstructs an outcome that has occurred |

## 4. What we did with the LLM review

| Point | From | What we did |
|---|---|---|
| The positive-class check couldn't tell True from False | Claude | Confirmed and fixed |
| F1 0.0000 on shuffled labels proves little | Claude | Added a ROC AUC check (0.484) |
| The `Year` rule compared against the wrong baseline | Claude | Reported against the previous 12 months (−6.3%, October −13.3%); decision unchanged |
| "Weather kept by selection" was wrong | Claude | Fixed; weather is now removed (decision 19) |
| Weather can't be shown to be available at report entry | GPT | **Weather removed**, test set scored a second time (decision 19) |
| Put the 75% IUCR share in context; find where the gain comes from | Claude | Added share of all arrests, F1 by group, recall, and the gain table above |
| Check `Year` on the split by date | GPT | Added: it still helps by date |
| Snapshot values, report-time vs occurrence date, arrests before the report | both | Section 3 |
| Test Case Numbers decide which training rows are dropped; split by group instead | both | Reported as a limitation; split unchanged (decision 20) |
| Record data hashes | both | Checked in `verification.py` (decision 21) |
| Pin the full environment | Claude | `environment.txt` |
| Rerun feature selection and verification on another machine | both | Ran `feature_selection.py` twice here (identical); a second machine is an open item |
| Git doesn't prove the decisions came first | Claude | Stated in `task4_decisions.md` |
| Test cleaning step 5 on the split by date | Claude | Not tested (decision 22) |
| "Feature selection +0.0765" is cumulative from the baseline | GPT | Stated in the feature-selection write-up |

## 5. Still open

- A teammate runs the final Colab notebook top to bottom with the pinned versions.
- A second machine reruns `feature_selection.py` and `verification.py`.
