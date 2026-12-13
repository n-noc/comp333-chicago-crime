"""Baseline F1 on Part C's integrated table, before any cleaning/transformation/selection.

Run from the repo root:  python src/run_baseline.py
"""
from pathlib import Path

import pandas as pd
from split_and_score import (
    MAX_CATEGORIES, NEVER_FEATURES, ROOT, TARGET, TEST_IDS_CSV,
    evaluate, load_integrated, load_split, make_split, select_features,
)

RESULTS_CSV = ROOT / "results" / "improvement_table.csv"

df = load_integrated()
train_df, test_df = load_split(df) if TEST_IDS_CSV.exists() else make_split(df)

# Text columns with too many categories can't use native categorical support,
# so the model can't run with them as-is. Decided on train only.
features, too_many = select_features(train_df, df.columns)

f1 = evaluate(train_df, test_df, features)

table = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame(
    columns=["step", "baseline_f1", "new_f1", "delta"])
table = table[table["step"] != "Baseline"]
baseline_row = pd.DataFrame([{"step": "Baseline", "baseline_f1": f1, "new_f1": f1, "delta": 0.0}])
table = pd.concat([baseline_row, table], ignore_index=True)
RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(RESULTS_CSV, index=False)

print(f"Train rows: {len(train_df):,}   arrest rate: {train_df[TARGET].mean():.4%}")
print(f"Test rows:  {len(test_df):,}   arrest rate: {test_df[TARGET].mean():.4%}")
print(f"Excluded (never features): {NEVER_FEATURES}")
print(f"Excluded (> {MAX_CATEGORIES} categories, can't run natively): {too_many}")
print(f"Features used ({len(features)}): {features}")
print(f"Baseline F1 (Arrest=True): {f1:.4f}")
print(f"Saved {RESULTS_CSV.relative_to(ROOT)}")
