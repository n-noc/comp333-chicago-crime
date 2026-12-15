# Final verification: testing prompt

Send **the same text** to both LLMs (Claude Opus 5.5 at Extra thinking effort, and GPT-6.2 at normal
effort), each in a **new chat** with no earlier project context. Paste each full answer, unedited,
into `claude-opus-5.5-extra/response.md` and `gpt-6.2/response.md`, with the date and the exact
model name shown in the app.

The prompt links to the `task4-feature-selection` branch, which holds the code and results
being reviewed.

---

```
Repository branch: https://github.com/n-noc/comp333-chicago-crime/tree/task4-feature-selection

We are a student team predicting whether a reported Chicago crime leads to an arrest
(binary classification, ~14% positive, metric: F1 with Arrest=True as the positive class,
sklearn HistGradientBoostingClassifier). The pipeline is integration -> cleaning ->
transformation -> feature selection, and we have just finished verifying the assembled
pipeline. We want an independent review of that verification before we submit. Please read
the branch before answering, in particular:
- results/verification/task4_decisions.md: the judgement calls we made, and when
- results/verification/verification_results.md and src/verification.py: the final checks
- results/feature_selection/selection.md and src/feature_selection.py: feature selection
- src/split_and_score.py, src/cleaning.py, src/transformation.py: the pipeline
- results/improvement_table.csv

The data file is not in the repository, so you cannot run the code. Key facts in case a file
does not load: test F1 is 0.5615 for the baseline, 0.5619 after cleaning, 0.6381 after
transformation, and 0.6381 after feature selection (all 40 features kept, because the reduced
set was not confirmed on a second validation split). We predict at the time a report is
entered, using only fields recorded then.

Please review:
1. Leakage: is there any remaining path from the target, the test rows, or information that
   only exists after the report is entered, into the features or the model? Are our checks
   (shuffled test labels, a model trained on shuffled labels, Case Number overlap, deny-list)
   enough to show there is none?
2. Labels: do our checks show that the Arrest labels are correct and unchanged at every stage?
3. Reproducibility: is what we did enough to call the results reproducible? What is missing?
4. Our judgement calls in task4_decisions.md (keeping all 40 features after a narrow miss,
   keeping Year, keeping weather, keeping IUCR): do you agree with each? If not, why?
5. The results: is anything suspicious or misread, especially the IUCR finding (offences
   police mostly find themselves are 6.8% of rows but 75% of correctly predicted arrests)
   and the split by date?
6. If you could add one more check before we submit, what would it be, and why?

At the start of your answer, list the repository files you were actually able to open. If you
could not open one, say so instead of guessing what it contains.
```
