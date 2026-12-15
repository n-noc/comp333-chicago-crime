Repository: https://github.com/n-noc/comp333-chicago-crime

We are a student team predicting whether a reported Chicago crime leads to an arrest
(binary classification, ~14% positive, metric: F1 with Arrest=True as the positive class).
The pipeline so far is integration -> cleaning -> transformation, and the next stage is
FEATURE SELECTION. Please read the repository before answering, in particular:
- README.md
- src/split_and_score.py: the fixed 80/20 stratified split (data/test_ids.csv), evaluate()
  (sklearn HistGradientBoostingClassifier, categorical_features="from_dtype", at most 255
  categories per feature, model seed 42), select_features(), make_validation_split()
- src/cleaning.py and src/transformation.py: the stages that produce our current features
- results/transformation/features.txt: the 40 features the model uses now
- results/transformation/README.md and results/transformation/llm_checks.md: how we made
  decisions so far
- results/improvement_table.csv

The data file (data/crimes_integrated.csv, 1.6M rows) is not in the repository, so you cannot
run the code. Key facts in case a file does not load: 1,294,403 train / 323,601 test rows;
test F1 is 0.5615 for the baseline, 0.5619 after cleaning, 0.6381 after transformation. On our
validation split (make_validation_split() on the cleaned training rows) the current 40 features
score F1 0.6323, and model-seed noise is about +/-0.0007, so we only count a change if it is
larger than 0.0014. One fit of evaluate() on the full training rows takes about 15-20 seconds.

Task: recommend how to do feature selection for this model and data.
1. Which method or methods would you use, and why do they suit a histogram gradient-boosting
   model with native categoricals, correlated features, and target/frequency-encoded columns?
   Also say which common methods would NOT work well here, and why.
2. Going by the feature list and the code, which features do you expect to be redundant,
   useless or risky, and why? Point to the specific columns.
3. How do we make sure feature selection does not leak the target or the test set, and does
   not overfit the validation split? Our test set must stay untouched until the final score.
4. What rule should decide whether a feature is dropped, given the noise level above?
5. Give Python code for your recommended procedure that uses the repository's own functions
   (load_integrated, load_split, cleaning.clean, transformation.transform, make_validation_split,
   evaluate) rather than rewriting them.

At the start of your answer, list the repository files you were actually able to open. If you
could not open one, say so instead of guessing what it contains.