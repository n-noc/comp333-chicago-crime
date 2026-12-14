"""GPT-6.2's feature-selection code, run for the two-LLM comparison (task4_decisions.md, decision 5).

Copied from prompts/feature_selection/gpt-6.2/feature_selection.py with only these changes:
  - "\\n" -> "\n" in the prints and the file write (a copy typo: the file came out as one line);
  - the greedy backward elimination scores with seed 42 only, as GPT's own runtime note suggests
    (the grouped ablation keeps its 4 seeds);
  - the selected list is written to results/feature_selection/gpt_selected_features.txt
    instead of features.txt, so it cannot be mistaken for the team's selection.
Not the team's selection: that is src/feature_selection.py. Run: python -u -B src/gpt_feature_selection.py
"""
import numpy as np

import cleaning
import transformation
from split_and_score import (
    evaluate,
    load_integrated,
    load_split,
    make_validation_split,
    select_features,
)

NOISE_THRESHOLD = 0.0014
MODEL_SEEDS = (42, 0, 1, 2)


# ---------------------------------------------------------
# 1. Load and prepare data
# ---------------------------------------------------------

df = load_integrated()

train_df, test_df = load_split(df)

# Preserve the repository's existing cleaning procedure.
train_clean, test_clean, masks = cleaning.clean(train_df, test_df)

# Split cleaned training rows only.
fit_df, val_df = make_validation_split(train_clean)


# ---------------------------------------------------------
# 2. Build features
# ---------------------------------------------------------

# Category counts are learned from fitting rows only.
base_features, too_many = select_features(fit_df, fit_df.columns)

print("Excluded high-cardinality features:", too_many)

# Target encodings and frequency counts are fitted on fit_df.
fit_t, val_t, features, info = transformation.transform(fit_df, val_df, base_features)

print("Initial feature count:", len(features))


# ---------------------------------------------------------
# 3. Evaluation helper
# ---------------------------------------------------------


def score(feature_list, seeds=MODEL_SEEDS):
    scores = [evaluate(fit_t, val_t, feature_list, seed=seed) for seed in seeds]

    return np.mean(scores), np.std(scores)


baseline_f1, baseline_std = score(features)

print(f"\nBaseline F1: {baseline_f1:.5f}")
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

        candidate = [f for f in current_features if f not in removed]

        candidate_f1, candidate_std = score(candidate)

        delta = candidate_f1 - baseline_f1

        results.append(
            {
                "group": name,
                "removed": sorted(removed),
                "f1": candidate_f1,
                "delta": delta,
                "std": candidate_std,
            }
        )

        print(f"{name:25s} " f"F1={candidate_f1:.5f} " f"delta={delta:+.5f}")

    return results


print("\n--- GROUPED ABLATION ---")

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
    current_f1, _ = score(selected, seeds=(42,))

    best_candidate = None
    best_f1 = -np.inf

    for column in selected:

        candidate = [f for f in selected if f != column]

        candidate_f1, _ = score(candidate, seeds=(42,))

        delta = candidate_f1 - current_f1

        print(f"Remove {column:30s} " f"delta={delta:+.5f}")

        # Remove only when performance is not
        # meaningfully worse than the current model.
        if delta >= -NOISE_THRESHOLD and candidate_f1 > best_f1:
            best_candidate = column
            best_f1 = candidate_f1

    if best_candidate is not None:

        print(f"\nDropping {best_candidate}: " f"new F1={best_f1:.5f}")

        selected.remove(best_candidate)
        changed = True


# ---------------------------------------------------------
# 6. Final validation result
# ---------------------------------------------------------

final_f1, final_std = score(selected)

print("\n--- FINAL FEATURE SET ---")

print("Features:", len(selected))

for feature in selected:
    print(feature)

print(f"\nOriginal F1: {baseline_f1:.5f}")
print(f"Final F1:    {final_f1:.5f}")
print(f"Difference:  {final_f1 - baseline_f1:+.5f}")
print(f"Seed std:    {final_std:.5f}")


# Save the selected feature names for review.
with open("results/feature_selection/gpt_selected_features.txt", "w") as f:
    f.write("\n".join(selected))
