# Modeling stage: two-LLM comparison

**LLMs:** Claude Code (Claude Opus 5.5) built the modeling stage. GPT-6.2, in a new chat, critiqued
it. Prompts and unedited responses: `prompts/modeling/claude-code/modeling.md` and
`prompts/modeling/gpt-6.2/response.md`.

**How we checked GPT's points:** `src/modeling_llm_checks.py` tests each suggestion on the same
fitting part and validation halves as `src/run_modeling.py` (threshold chosen on half A, F1
measured on half B). The test set was not used for any decision. Full numbers are in
`results/modeling/llm_checks.md`.

## What each LLM recommended, and what we did

| Topic | Claude Code (built the stage) | GPT-6.2 (critique) | What we checked | Decision |
|---|---|---|---|---|
| Selection procedure | Encoders refitted on the fitting part; threshold chosen on half A, F1 on half B; adopt only if > model-seed noise (0.0010) | Sound. Half B is reused for selection, so the winner's score is slightly optimistic. Seed sd is not statistical uncertainty: use a paired bootstrap | Paired bootstrap, 1,000 resamples of half B | **Added.** The final model beats the default at 0.5 by +0.0180 on validation (95% interval +0.0146 to +0.0215) and by +0.0181 on test (+0.0161 to +0.0202) |
| Leakage from target encoding | Train target encodings are cross-fitted (checked by `run_transformation.py`) | Check that the fitting part's encodings are out-of-fold | Already a verification check in the transformation stage | No change |
| Decision threshold | Tune it for F1 on half A, not 0.5 | Legitimate. Reusing it after refitting on all rows is standard but adds uncertainty; check for a plateau | F1 on half A over thresholds 0.20–0.55 | **Kept.** F1 is within 0.002 of the best from 0.325 to 0.350, so 0.353 sits on a plateau |
| Where the gain comes from | Reported the chosen model + threshold as one gain (+0.0180) | Threshold tuning gives +0.0135; the larger model adds +0.0044; `hgb_larger` vs `hgb_larger_slow` is a tie | Bootstrap: current vs tuned default +0.0044 (interval +0.0020 to +0.0069); vs `hgb_larger_slow` +0.0002 (includes 0) | **Agree with GPT;** the attribution is reported this way |
| Early stopping | sklearn defaults (patience 10) | Not wrong, but check the loss curves; try patience 30 | Lowest-loss iteration vs stopping iteration; GPT's HGB with `n_iter_no_change=30` | **No change.** The lowest loss is within 10 trees of the stop; patience 30 scores −0.0005 (tie) |
| Other models | 4 HistGradientBoosting settings + logistic regression | Try LightGBM and CatBoost with its exact settings | Both on the same halves (stopped on a 10% holdout of the fitting part) | **Tested, not adopted** (see below) |
| What to report | F1, precision, recall, ROC AUC, PR AUC, confusion counts | Add calibration, breakdowns by offence/year/area, threshold sensitivity, a clear label definition | Brier score, log loss, reliability bins, breakdowns, test threshold curve | **Added** to `llm_checks.md` (reporting only) |
| Prediction-time validity | Weather removed in feature selection | Offence classification can change after investigation; a random split doesn't show performance on future reports | Already covered by the verification stage (IUCR and results-over-time checks) | Reported as a limitation |

## GPT's other models: tested, not adopted

| Model | F1 half B (tuned) | vs `hgb_larger` | 95% bootstrap interval of the gain |
|---|---|---|---|
| `hgb_larger` (final) | 0.6513 | — | — |
| HGB, patience 30 | 0.6508 | −0.0005 | −0.0016 to +0.0005 |
| LightGBM 4.7.0 | 0.6526 | +0.0013 | −0.0010 to +0.0037 |
| CatBoost 1.2.10 | 0.6557 | +0.0044 | +0.0019 to +0.0069 |

CatBoost's gain is clear, and LightGBM's is not. By the noise rule both would have been adopted.
**The team kept `hgb_larger`** because:
- every stage and the shared `evaluate()` use scikit-learn's HistGradientBoosting, and the final
  Colab must be the pipeline the team agreed on;
- CatBoost and LightGBM would add outside libraries;
- CatBoost takes about 8 minutes per fit instead of about 15 seconds.

This is a deliberate override of our own rule, reported here instead of hidden. CatBoost is the
clearest next step if the team wants more F1.

## Did working with both LLMs help?

Yes, in three ways, though the final test F1 is unchanged (0.6560):
- **It made the evidence stronger.** The bootstrap intervals show the gain is statistically clear,
  not just larger than seed noise.
- **It corrected our interpretation.** Most of the modeling gain comes from the threshold (+0.0135),
  not from the larger model (+0.0044).
- **It found a better model.** CatBoost scores +0.0044 on validation; we chose not to adopt it.

It also added the error analysis the stage was missing. The model works well on narcotics (F1
0.99) and weapons violations (0.95). It is weak on motor vehicle theft, robbery and burglary
(F1 below 0.07), where arrests are rare. It is well calibrated (Brier score 0.063). By year, F1 ranges from 0.635
(2024) to 0.688 (2020).
