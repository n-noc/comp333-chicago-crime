"""Baseline F1 on Part C's integrated table, before any cleaning/transformation/selection.

Run from the repo root:  python src/run_baseline.py
"""
from pathlib import Path

import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from split_and_score import (
    MAX_CATEGORIES, NEVER_FEATURES, ROOT, TARGET, TEST_IDS_CSV,
    evaluate, load_integrated, load_split, make_split,
)

RESULTS_CSV = ROOT / "results" / "improvement_table.csv"

df = load_integrated()
train_df, test_df = load_split(df) if TEST_IDS_CSV.exists() else make_split(df)

# Text columns with too many categories can't use native categorical support,
# so the model can't run with them as-is. Decided on train only.
candidates = [c for c in df.columns if c not in NEVER_FEATURES]
too_many = {
    c: train_df[c].nunique()
    for c in candidates
    if (is_object_dtype(df[c]) or is_string_dtype(df[c])) and train_df[c].nunique() > MAX_CATEGORIES
}
features = [c for c in candidates if c not in too_many]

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
