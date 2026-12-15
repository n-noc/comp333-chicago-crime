# Feature selection stage: GPT-6.2

Model (exact name shown in the app): GPT-6.2, normal thinking effort
Date: 2026-12-14
New chat, no earlier project context: yes

Prompt: `prompts/feature_selection/prompts.md`, sent unchanged. The code from this answer is saved
unedited in `feature_selection.py` next to this file.

## Response (pasted unedited)

# Feature selection recommendation

## 1. Repository files successfully opened

I was able to open all eight requested files:

  File                                     Status
  ---------------------------------------- --------
  `README.md`                              Opened
  `src/split_and_score.py`                 Opened
  `src/cleaning.py`                        Opened
  `src/transformation.py`                  Opened
  `results/transformation/features.txt`    Opened
  `results/transformation/README.md`       Opened
  `results/transformation/llm_checks.md`   Opened
  `results/improvement_table.csv`          Opened

I could not access `data/crimes_integrated.csv`, as expected.
Consequently, I have not run the pipeline or independently verified
feature-level statistics.

I also inspected the repository's implementation rather than relying
exclusively on its documentation.

## 2. Recommended feature selection methods

My recommendation is to combine **grouped ablation testing, sequential
backward elimination, and stability testing across validation splits**.

I would not start with a generic statistical feature-selection
algorithm. Your objective is to improve the actual F1 of a particular
HistGradientBoostingClassifier, not to identify features that are
statistically associated with the target.

### Method A --- Grouped ablation (start here)

Remove logically related features together, retrain the model, and
measure the change in validation F1.

For example:

  -----------------------------------------------------------------------
  Feature group                       Columns
  ----------------------------------- -----------------------------------
  Time                                `hour`, `day_of_week`, `month`,
                                      `day_of_month`, `is_weekend`

  Time anomalies                      `time_exact_midnight`,
                                      `time_exact_noon`,
                                      `minute_is_zero`,
                                      `first_of_month_midnight`

  Description encoding                `te_Description`,
                                      `freq_Description`

  Block encoding                      `te_Block`, `freq_Block`

  Beat encoding                       `te_Beat`, `freq_Beat`

  IUCR encoding                       `freq_IUCR`, `IUCR_cat`

  Weather                             `temp_c`, `precip_mm`

  Geography                           `Latitude`, `Longitude`,
                                      `dist_own_station_km`,
                                      `dist_nearest_station_km`

  Socioeconomic                       `TOT_POP`, `MEDINC`, `INCPERCAP`,
                                      `UNEMP_RATE`

  Police station                      `Station Name`, `Station Address`,
                                      `nearest_station_district`
  -----------------------------------------------------------------------

For each group:

1.  Train with all 40 features.
2.  Remove the entire group.
3.  Retrain using the same validation split.
4.  Compare F1.

This tells you whether a group contributes useful information beyond
what the remaining features already capture.

**Why this suits your model:** Gradient-boosted trees naturally learn
nonlinear relationships and interactions. A feature's usefulness is
conditional on the other available features. Grouped ablation measures
that usefulness directly.

It also handles correlated features better than evaluating each feature
independently.

### Method B --- Sequential backward elimination

After grouped ablation, examine individual features.

Start with the surviving feature set and iteratively remove one feature
at a time.

For example:

-   Remove `freq_Description`, measure F1.
-   Restore it.
-   Remove `te_Description`, measure F1.
-   Restore it.
-   Continue until every remaining feature has been evaluated.

If removing a feature improves F1, investigate dropping it permanently.

However, do not blindly remove every feature whose removal produces a
small improvement. A feature might be useful in combination with another
feature.

I would therefore repeat the process after each accepted removal.

### Method C --- Permutation importance (secondary diagnostic)

Permutation importance can help identify suspicious features.

For each feature:

1.  Shuffle its validation values.
2.  Evaluate the model.
3.  Measure the reduction in F1.

A large reduction suggests that the model relies on that feature.

However, there is an important caveat: **permutation importance is
unreliable when features are strongly correlated.**

For example, `te_Description` and `freq_Description` may encode
overlapping information. Shuffling one might have little effect because
the other compensates.

You can address this using grouped permutation importance, where you
shuffle related features together.

I would use this as a diagnostic, not as the primary selection
algorithm.

## 3. Which features I would investigate

Your current 40 features are:

-   Original features: 23
-   Time features: 9
-   Target/frequency encodings: 7
-   IUCR category: 1

I would prioritize the following investigations.

### Priority 1 --- Frequency encodings

  Feature              My assessment
  -------------------- ---------------------------------------------
  `freq_IUCR`          Potentially redundant with `IUCR_cat`
  `freq_Description`   Potentially redundant with `te_Description`
  `freq_Block`         Potentially redundant with `te_Block`
  `freq_Beat`          Potentially redundant with `te_Beat`

There is already an interesting finding in your transformation README:

Removing all `freq_` columns reduced F1 by only 0.0008, within noise.
This is a strong reason to investigate removing them.

Frequency encoding tells the model how common a particular value is.
Target encoding tells it how often that value results in an arrest.

They are different signals, but they can overlap considerably.

My experiment would be:

1.  Remove all four frequency features.
2.  Measure F1.
3.  Restore them.
4.  Remove them individually.
5.  Test whether `freq_IUCR` is still useful alongside `IUCR_cat`.

I would not automatically remove all of them. In particular, frequency
can provide useful information about rare offences and rare locations.

### Priority 2 --- Description and IUCR redundancy

  Feature              My assessment
  -------------------- ----------------------------------------
  `te_Description`     Potentially redundant with `IUCR_cat`
  `freq_Description`   Potentially redundant with `freq_IUCR`

Your previous experiments found that dropping the Description encodings
produced +0.0010 F1.

That is below your noise threshold, so you correctly retained them.

However, there is an important distinction: Description and IUCR are not
interchangeable. Your README reports that 125 of 368 IUCR codes have
multiple descriptions.

I would test these combinations:

-   Both Description encodings retained.
-   Both removed.
-   Only `te_Description` retained.
-   Only `freq_Description` retained.

This is particularly interesting because the target-encoded Description
may capture information that the categorical IUCR feature cannot.

### Priority 3 --- Correlated geographical and socioeconomic features

These deserve grouped ablation.

  -----------------------------------------------------------------------
  Columns                             Concern
  ----------------------------------- -----------------------------------
  `Latitude`, `Longitude`             Spatial correlation and possible
                                      overlap with neighbourhood features

  `TOT_POP`, `MEDINC`, `INCPERCAP`,   Socioeconomic variables are likely
  `UNEMP_RATE`                        correlated

  `Station Name`, `Station Address`   Likely redundant descriptions of
                                      the same station

  `Latitude`, `Longitude`,            Potentially overlapping
  `Community Name`                    geographical information
  -----------------------------------------------------------------------

I would not assume these are useless.

For example, income and unemployment might each contribute different
information even if correlated. HistGradientBoosting can choose between
correlated variables, but that doesn't mean both are necessary.

Test the socioeconomic group as a whole first, then individual columns.

For `Station Name` and `Station Address`, I would test removing one at a
time.

### Priority 4 --- Time features

  Feature                     Concern
  --------------------------- -----------------------------------------
  `is_weekend`                Derivable from `day_of_week`
  `time_exact_midnight`       Potential overlap with `minute_is_zero`
  `time_exact_noon`           Potential overlap with `minute_is_zero`
  `first_of_month_midnight`   Combination of other time features

`is_weekend` is mathematically redundant because the model can learn
weekend days from `day_of_week`.

However, it gives the tree a convenient split instead of requiring
multiple splits. It might therefore still improve performance.

I would test it rather than remove it automatically.

Likewise, `first_of_month_midnight` is a subset of
`time_exact_midnight`, but that doesn't make it useless: it can identify
a distinct data-entry pattern.

### Priority 5 --- Other individual candidates

  -----------------------------------------------------------------------
  Column                              Reason to investigate
  ----------------------------------- -----------------------------------
  `Beat`                              Already represented by `te_Beat`
                                      and `freq_Beat`

  `Year`                              Overlaps partially with temporal
                                      trends

  `day_of_month`                      May contribute little compared with
                                      weekday/month

  `temp_c`                            Weather may have little predictive
                                      value, depending on availability at
                                      prediction time

  `precip_mm`                         Same concern as temperature

  `Station Address`                   Potentially redundant with
                                      `Station Name`

  `Community Name`                    Potentially overlaps with community
                                      socioeconomic information
  -----------------------------------------------------------------------

One particularly important consideration: `Beat` is a numerical
police-beat identifier. Its numeric ordering does not necessarily have
geographical meaning. Nevertheless, the model may find useful patterns
in its numerical splits, so don't remove it just because `te_Beat`
exists.

### Features I would protect initially

I would initially leave these alone:

-   `Primary Type`
-   `Location Description`
-   `Domestic`
-   `FBI Code`
-   `te_Description`
-   `te_Block`
-   `te_Beat`
-   `IUCR_cat`

These contain potentially important offence, context, location or
arrest-rate information.

In particular, I would be cautious about removing target-encoded
columns. Your README explicitly reports that removing all `te_` columns
costs approximately 0.0057 F1.

### A separate concern: prediction-time leakage

There are two features I would investigate from a deployment
perspective, independently of their predictive value:

-   `temp_c`
-   `precip_mm`

If your prediction is made immediately when a crime is reported, weather
observations may not yet be available for the corresponding hour.

Similarly, your README correctly identifies that IUCR can partly encode
police-initiated offences. This is not necessarily leakage if the
offence code is known at prediction time, but you should establish
exactly when your prediction is supposed to occur.

A feature that improves F1 but isn't available at inference time isn't a
useful feature.

## 4. Methods I would avoid

  -----------------------------------------------------------------------
  Method                              Why I wouldn't use it
  ----------------------------------- -----------------------------------
  Pearson correlation                 Only measures linear relationships;
                                      misses nonlinear predictive
                                      usefulness

  VIF                                 Designed primarily for
                                      multicollinearity in regression,
                                      not boosted trees

  Chi-squared tests                   Doesn't capture interactions or
                                      conditional predictive usefulness

  Mutual information                  Can identify associations but
                                      doesn't tell you whether the model
                                      benefits from the feature

  L1/Lasso selection                  Not naturally suited to your mixed
                                      categorical/numeric boosted-tree
                                      model

  Random Forest importance            Different model, potentially
                                      different feature interactions and
                                      importance

  Raw feature importance              Can distribute importance
                                      arbitrarily among correlated
                                      features

  One-shot RFE                        Computationally expensive and can
                                      eliminate useful correlated
                                      features based on arbitrary
                                      ordering
  -----------------------------------------------------------------------

There is nothing inherently wrong with these methods as exploratory
diagnostics. I just wouldn't use them to make your final selection
decisions.

**The most important principle:** Evaluate features using the exact
model and metric you intend to submit.

## 5. Preventing leakage and validation overfitting

Your existing architecture already gets several things right.

I would preserve these rules:

1.  Never use `test_df` to select features.
2.  Never use test labels to fit target encoders or calculate
    frequencies.
3.  Fit transformations on the fitting portion of training data only.
4.  Evaluate all feature candidates on validation data.
5.  Keep `data/test_ids.csv` unchanged.
6.  Only calculate the final test F1 after feature selection and all
    other decisions are frozen.

There is one particularly important detail in your transformation
implementation.

`HighCardinalityEncoder.fit_transform()` performs five-fold
cross-fitting on its training input. When doing feature selection, you
must call `transform()` separately for the validation data, rather than
fitting the encoder on the combined fitting and validation data.

Your existing `transformation.transform(fit_df, val_df, ...)` already
handles this correctly.

### Avoid overfitting the validation split

Your existing validation split is approximately 1.04 million fitting
rows and 259,000 validation rows. That's substantial, but repeatedly
testing dozens of features on the same validation rows can still lead to
selection bias.

I recommend:

-   Use grouped ablation to narrow down candidates.
-   Use backward elimination on the survivors.
-   Repeat promising comparisons with model seeds 0, 1 and 2.
-   Once you have a shortlist, confirm the decisions on a second
    stratified validation split with a different seed.
-   Freeze the final feature list before touching the test set.

For even stronger evidence, use multiple validation splits or repeated
stratified cross-validation, grouping duplicate `Case Number` records
together where practical.

The second validation split is particularly valuable because it tests
whether your decisions generalize to different records, rather than
simply fitting peculiarities of your first validation sample.

## 6. Decision threshold: when should a feature be dropped?

Your existing noise estimate gives you a very useful rule:

**Noise threshold: 0.0014 F1**

  F1 change after removal       Decision
  ----------------------------- -----------------------------------------
  Greater than +0.0014          Drop: removal improves performance
  Between −0.0014 and +0.0014   No measurable difference
  Less than −0.0014             Keep: feature provides measurable value

I would refine this slightly:

-   If removing a feature improves F1 significantly, drop it.
-   If removing it changes F1 by less than 0.0014, consider dropping it
    for simplicity, but verify on another split.
-   If removing it hurts F1 by more than 0.0014, retain it.

**Use the mean of several model seeds**, not just seed 42, for the final
decision.

Also, distinguish between statistical uncertainty and practical
importance. A feature might have a tiny positive effect that is real but
not worth the additional complexity.

## 7. Recommended Python implementation

The following procedure uses your existing pipeline functions and does
not modify their implementation.

It performs:

1.  Loading and applying your existing split.
2.  Cleaning.
3.  Creating the existing validation split.
4.  Transformation with training-only encoders.
5.  Grouped ablation.
6.  Individual backward elimination.
7.  Evaluation using multiple model seeds.

It never evaluates candidates on the test set.

### `src/feature_selection.py`

``` python
from split_and_score import (
    load_integrated,
    load_split,
    select_features,
    make_validation_split,
    evaluate,
)

import cleaning
import transformation

import numpy as np


NOISE_THRESHOLD = 0.0014
MODEL_SEEDS = (42, 0, 1, 2)


# ---------------------------------------------------------
# 1. Load and prepare data
# ---------------------------------------------------------

df = load_integrated()

train_df, test_df = load_split(df)

# Preserve the repository's existing cleaning procedure.
train_clean, test_clean, masks = cleaning.clean(
    train_df, test_df
)

# Split cleaned training rows only.
fit_df, val_df = make_validation_split(train_clean)


# ---------------------------------------------------------
# 2. Build features
# ---------------------------------------------------------

# Category counts are learned from fitting rows only.
base_features, too_many = select_features(
    fit_df, fit_df.columns
)

print("Excluded high-cardinality features:", too_many)

# Target encodings and frequency counts are fitted on fit_df.
fit_t, val_t, features, info = transformation.transform(
    fit_df,
    val_df,
    base_features
)

print("Initial feature count:", len(features))


# ---------------------------------------------------------
# 3. Evaluation helper
# ---------------------------------------------------------

def score(feature_list, seeds=MODEL_SEEDS):
    scores = [
        evaluate(
            fit_t,
            val_t,
            feature_list,
            seed=seed
        )
        for seed in seeds
    ]

    return np.mean(scores), np.std(scores)


baseline_f1, baseline_std = score(features)

print(f"\\nBaseline F1: {baseline_f1:.5f}")
print(f"Seed std:    {baseline_std:.5f}")


# ---------------------------------------------------------
# 4. Grouped ablation
# ---------------------------------------------------------

groups = {
    "frequency_encodings": [
        "freq_IUCR",
        "freq_Description",
        "freq_Block",
        "freq_Beat",
    ],

    "description_encodings": [
        "te_Description",
        "freq_Description",
    ],

    "block_encodings": [
        "te_Block",
        "freq_Block",
    ],

    "beat_encodings": [
        "te_Beat",
        "freq_Beat",
    ],

    "geography": [
        "Latitude",
        "Longitude",
        "dist_own_station_km",
        "dist_nearest_station_km",
    ],

    "socioeconomic": [
        "TOT_POP",
        "MEDINC",
        "INCPERCAP",
        "UNEMP_RATE",
    ],

    "station": [
        "Station Name",
        "Station Address",
    ],

    "time_redundancy": [
        "is_weekend",
        "first_of_month_midnight",
    ],
}


def ablation_report(current_features, groups):
    results = []

    for name, columns in groups.items():

        removed = set(columns) & set(current_features)

        if not removed:
            continue

        candidate = [
            f for f in current_features
            if f not in removed
        ]

        candidate_f1, candidate_std = score(candidate)

        delta = candidate_f1 - baseline_f1

        results.append({
            "group": name,
            "removed": sorted(removed),
            "f1": candidate_f1,
            "delta": delta,
            "std": candidate_std,
        })

        print(
            f"{name:25s} "
            f"F1={candidate_f1:.5f} "
            f"delta={delta:+.5f}"
        )

    return results


print("\\n--- GROUPED ABLATION ---")

group_results = ablation_report(features, groups)


# ---------------------------------------------------------
# 5. Individual backward elimination
# ---------------------------------------------------------

selected = list(features)

# Evaluate individual removal candidates.
# Candidates are re-evaluated after each accepted removal.

changed = True

while changed:

    changed = False
    current_f1, _ = score(selected)

    best_candidate = None
    best_f1 = -np.inf

    for column in selected:

        candidate = [
            f for f in selected
            if f != column
        ]

        candidate_f1, _ = score(candidate)

        delta = candidate_f1 - current_f1

        print(
            f"Remove {column:30s} "
            f"delta={delta:+.5f}"
        )

        # Remove only when performance is not
        # meaningfully worse than the current model.
        if (
            delta >= -NOISE_THRESHOLD
            and candidate_f1 > best_f1
        ):
            best_candidate = column
            best_f1 = candidate_f1

    if best_candidate is not None:

        print(
            f"\\nDropping {best_candidate}: "
            f"new F1={best_f1:.5f}"
        )

        selected.remove(best_candidate)
        changed = True


# ---------------------------------------------------------
# 6. Final validation result
# ---------------------------------------------------------

final_f1, final_std = score(selected)

print("\\n--- FINAL FEATURE SET ---")

print("Features:", len(selected))

for feature in selected:
    print(feature)

print(f"\\nOriginal F1: {baseline_f1:.5f}")
print(f"Final F1:    {final_f1:.5f}")
print(f"Difference:  {final_f1 - baseline_f1:+.5f}")
print(f"Seed std:    {final_std:.5f}")


# Save the selected feature names for review.
with open(
    "results/feature_selection/features.txt",
    "w"
) as f:
    f.write("\\n".join(selected))
```

### Important implementation notes

**1. The grouped experiments are independent.**

Each group is removed from the original feature set. This is
intentional: it lets you identify potentially redundant groups before
doing sequential elimination.

**2. The backward elimination is greedy.**

It chooses the removal that produces the highest validation F1, provided
it doesn't sacrifice more than 0.0014. It then repeats.

This is a practical heuristic, not a guarantee of finding the globally
optimal feature subset.

**3. The code is deliberately conservative about the test set.**

Although `test_clean` is produced by your existing cleaning function, it
is never passed to transformation or evaluation.

One nuance: your existing `clean()` uses test-side `Case Number` values
to remove matching training incidents. That is an existing
duplicate-incident safeguard, not target-based selection. Preserve it
for comparability, but document it separately from feature selection.

**4. Runtime**

At 15--20 seconds per fit, evaluating 40 individual features across four
seeds costs approximately 40--55 minutes for one elimination pass.
Subsequent passes cost less as features are removed.

You can initially run grouped ablation with seed 42, then repeat
promising candidates with all four seeds. That substantially reduces
experimentation time.
