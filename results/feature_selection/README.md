# Feature selection stage (Person 4)

**Result: 38 features, test F1 0.6380 (+0.0765 over the baseline).** The statistical procedure
removed nothing: a reduced set of 11 features came within the noise threshold on the first
validation split but not on the second, so under the rule fixed before any run, all 40 stayed. After
the LLM review of the verification, the two weather columns were removed because they can't be
shown to be available when a report is entered (decision 19).

**The test set was scored twice, and both scores are reported:** first with all 40 features (0.6381),
then, after decision 19, with the final 38 (0.6380). The +0.0765 is measured from the raw baseline,
as the improvement table requires; against the transformation stage, feature selection changes test
F1 by −0.0001.

Every judgement call is in [`../verification/task4_decisions.md`](../verification/task4_decisions.md),
and each was made before seeing the results it governs.

## 1. What we asked the LLMs

The same prompt ([`prompts/feature_selection/prompts.md`](../../prompts/feature_selection/prompts.md))
went to Claude Opus 5.5 (Extra thinking effort) and GPT-6.2 (normal effort), each in a new chat on
2026-12-14, with only a link to the repository. It asked for a method, the features they expected to be
redundant or risky, how to avoid leakage and overfitting the validation split, a decision rule, and
code that reuses our functions. Both answers and their code are saved unedited next to each other.

Note: the other stages used Claude Sonnet 5.5. This stage's Claude answer is from Opus 5.5.

## 2. What they recommended

| | Claude Opus 5.5 | GPT-6.2 |
|---|---|---|
| Main method | Leave one group out, then remove groups in an order declared before running, keeping the whole reduced set within the threshold of all 40 features, then confirm on a second validation split | Grouped ablation, then greedy backward elimination of single features, with grouped permutation importance as a diagnostic |
| Seeds | 42, 0, 1, losses paired by seed | 42, 0, 1, 2 (seed 42 alone for the greedy loop, to save time) |
| Rule | Remove only if the whole set stays within 0.0014 of all 40, on both splits | Remove a feature if it costs less than 0.0014 against the *current* set |
| Methods to avoid | Built-in importances, RFE, univariate filters, correlation pruning, sequential selection with CV, Lasso/PCA, permutation/SHAP for selection, Boruta | Correlation, VIF, chi-squared, mutual information, Lasso, random-forest importance, raw importances, one-shot RFE |
| Validity flags | `Year` may measure record age if arrests are recorded late; `precip_mm` missing values may mark recent records | Weather may not be available at prediction time; IUCR may partly encode police-initiated offences |

Both agreed on the main point: judge features with the exact model and metric, on a validation split,
in groups so that a feature can't hide behind its copy.

## 3. What we changed and why

- **Claude's procedure decides** (decision 4). It caps the *total* loss and checks a second split.
  GPT's greedy loop compares each step with the set before it, so small losses can add up with no
  limit, and it would take hours with 4 seeds.
- **Year rule added first** (decision 11). Claude's label-lag check runs before any F1 comparison.
  If the last 3 months had fallen more than 10% below the earlier ratio, `Year` would have been
  removed whatever its F1. It didn't fire: 1.013 against 0.999. October 2026 alone is 0.938, which is
  reported as a caveat (decision 18).
- **Weather removed after the procedure** (decision 19), as an availability rule: only features that can
  be shown to be available at report entry are eligible.
- **GPT's code fixed only where needed to run** (decision 5): `"\\n"` typos and an output file name.
  See [`src/gpt_feature_selection.py`](../../src/gpt_feature_selection.py).

## 4. Results (validation splits only)

Full tables: [`selection.md`](selection.md). All 40 features: F1 0.6324 (seeds 42, 0, 1).

**Groups that clearly help** (removing them costs more than 0.0014 on average, and on every seed):

| Group | Loss when removed |
|---|---|
| `te_Block` | +0.0060 |
| `Location Description` | +0.0052 |
| `Year` | +0.0029 |
| `IUCR_cat` | +0.0022 |

All other groups, removed one at a time, cost between −0.0008 and +0.0011, which is within the noise.

**Removal pass:** 14 groups came out in the declared order, leaving 11 features. On split 1 they lost
0.0010. **On split 2 they lost 0.0015**, just over 0.0014, so the reduced set was not confirmed and all
40 features are kept (decision 17).

**Weather removed (decision 19).** Weather averages readings from the crime's whole clock hour, and
the data has no report-entry time, so it can't be shown to be available at report entry. On
validation, the 38 features are slightly better than all 40 (+0.0003 on split 1, +0.0004 on split 2).

**Test set:** first scored with all 40 features (F1 0.6381, seed 42), then a second time after
decision 19 with the final 38: **0.6380** (seeds 42, 0, 1, 2: 0.6380, 0.6370, 0.6380, 0.6369).

## 5. Comparing the two LLMs' methods

Both reduced sets scored the same way: same seeds, both splits
([`llm_method_comparison.md`](llm_method_comparison.md)):

| Set | Features | Loss on split 1 | Loss on split 2 | Within 0.0014 on both |
|---|---|---|---|---|
| Final: all 40 minus weather | 38 | −0.0003 | −0.0004 | yes |
| Claude's procedure | 11 | 0.0010 | 0.0015 | no |
| GPT's greedy elimination | 8 | 0.0012 | 0.0018 | no |

GPT's loop dropped 32 features one at a time. Because it chose each removal by seed 42 alone, its
running F1 rose to 0.6343, above all 40 features. That rise is noise: on 3 seeds and a second split,
its set loses more than Claude's. Neither LLM's reduced set passes, which supports keeping all 40.
Both still show the same thing: 8 to 11 features carry almost all of the signal.

**Their predictions against what we measured:**

| Claim | From | Measured |
|---|---|---|
| Station Name / Address repeat District | both | loss 0.0000 ✓ |
| `is_weekend` repeats `day_of_week` | both | loss 0.0000 ✓ |
| The census columns are one variable | Claude | loss −0.0002 ✓ |
| The `freq_` columns add little | both | +0.0009, within noise ✓ |
| `te_Description` repeats IUCR | Claude (GPT wanted to protect it) | −0.0001 ✓ Claude |
| Primary Type and FBI Code add little next to `IUCR_cat` | Claude (GPT wanted to protect them) | −0.0004 ✓ Claude |
| `Domestic` is a core feature | both | −0.0004 ✗ both |
| `Beat` is a core feature | Claude | −0.0001 ✗ |
| `Year` is risky because of late-recorded arrests | Claude | lag check clean when pooled; `Year` is the 3rd most useful group. Partly ✗ |
| `precip_mm` missing values mark recent records | Claude | ✓ 72–94% missing since Q4 2025 (verification) |
| Weather may not be available at report time | GPT | ✓ it averages readings from later in the hour; removed (decision 19), with no loss in F1 |
| About the same F1 with 10–15 fewer features | Claude | 11 features, close but not confirmed. Partly ✓ |
| HistGB has no `feature_importances_` | Claude | ✓ (checked in scikit-learn 1.8.0) |

**What using both helped with:** each LLM raised a validity question the other missed: record age
for Claude, availability at report time for GPT. Both turned into verification checks. On redundancy,
Claude's predictions were closer. GPT's method was the riskier one, and running it showed why: a greedy
loop judged on one seed drifts with noise.

## 6. Run

```bash
python -B src/feature_selection.py          # decisions on validation splits (about 15 min)
python -B src/feature_selection.py --final  # test set, once, after selected_features.txt is frozen
python -u -B src/gpt_feature_selection.py   # GPT's procedure, for the comparison (about 80 min)
python -B src/compare_selections.py         # both reduced sets on the same seeds and splits
```

Outputs: `selected_features.txt` (the 38 final features, in the order `transform()` returns them),
`selection.md`, `gpt_selected_features.txt`, `llm_method_comparison.md`, and the "Feature selection" row
of `results/improvement_table.csv`. Logs are in `results/verification/logs/`.
