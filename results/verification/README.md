# Final verification (Person 4)

An independent check of the assembled pipeline (integration → cleaning → transformation → feature
selection) for leakage, correct labels and reproducibility. The judgement calls are in
[`task4_decisions.md`](task4_decisions.md); the full output is in
[`verification_results.md`](verification_results.md), from `python -B src/verification.py`.
All 14 automated checks pass.

## Findings

| Area | Result |
|---|---|
| Labels | 225,583 True / 1,392,421 False, as at integration. Every train and test row keeps its raw label through cleaning and transformation. F1 counts Arrest=True as positive. Train and test arrest rates are both 13.94% |
| Leakage | No never-feature is used. No Case Number is in both train and test after cleaning. Test features are identical when test labels are shuffled. Trained on shuffled labels, the pipeline scores F1 0.0000 (0.6323 with real labels), so the labels reach the model only through training |
| Reproducibility | A fresh rerun with the pinned versions gives a byte-identical improvement table. It now matches on macOS / Python 3.12, Linux / 3.13 and Windows / 3.14. The transformation and `evaluate()` are deterministic. A final Colab run is still open |
| Weather | Kept by selection, but blanking it on validation rows costs 0.0001: the model does not depend on it. It is the average of the crime's clock hour, so 93.8% of crimes get a reading from later in the same hour; `precip_mm` is missing for 80–95% of rows since Q3 2025 |
| `Year` | Late-recorded arrests don't show up in the pooled last 3 months (1.013 vs 0.999), but October 2026 alone is 0.938, so the newest month's labels are probably a little low |
| Over time | Fit on 2020–24 training rows, validate on 2025–26 training rows: every set loses about 0.03 F1 compared with a random split, but the transformation gain holds (+0.0766 by date). Cleaning comes out 0.004 below the baseline by date |

## The main caveat: offences police find themselves

Offences mostly found by police (narcotics, weapons, interference with an officer and similar)
are **6.8% of validation rows but 75.1% of correctly predicted arrests**. Narcotics have a 97.6%
arrest rate: these incidents are usually recorded because someone was arrested. Without the
offence-type columns (IUCR, Primary Type, FBI Code, Description encodings), F1 drops from 0.632 to
0.281, and on all other offences the model's F1 is about 0.31 (precision 0.73, recall 0.20).

Under our framing (predict when the report is entered, decision 9), the offence code is known at
that point, so this is not leakage. It does mean the headline F1 mostly measures how well the model
recognises offences that end in an arrest by definition, and much less how well it predicts arrests
for crimes that victims report. Following decision 12, this is reported and the pipeline is unchanged.

## Still open

- A teammate runs the final Colab notebook top to bottom with the pinned versions.
- Testing prompt: [`prompts/verification/prompts.md`](../../prompts/verification/prompts.md), to send
  to both LLMs once this branch is pushed.
