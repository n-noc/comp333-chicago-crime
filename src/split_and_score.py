"""Shared train/test split and scoring for every COMP 333 comparison.

Everyone uses the same held-out rows (data/test_ids.csv) and the same F1
definition, so results from different stages and teammates are comparable.

    from split_and_score import load_split, evaluate
    train_df, test_df = load_split(df)
    f1 = evaluate(train_df, test_df, features)

Column names follow Part C's integrated table (data/crimes_integrated.csv),
which keeps the Chicago data portal's original names: "Arrest", "ID",
"Case Number", "Updated On".
"""
from pathlib import Path

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_object_dtype, is_string_dtype
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.2

ROOT = Path(__file__).resolve().parents[1]
INTEGRATED_CSV = ROOT / "data" / "crimes_integrated.csv"
TEST_IDS_CSV = ROOT / "data" / "test_ids.csv"

TARGET = "Arrest"
ID_COL = "ID"
# Never features: the target, row identifiers, and "Updated On" (it can change
# after an arrest is made, so it leaks the answer).
NEVER_FEATURES = [TARGET, ID_COL, "Case Number", "Updated On"]

# HistGradientBoosting's native categorical support allows at most this many
# categories per feature (max_bins can't exceed 255).
MAX_CATEGORIES = 255


def load_integrated(path=INTEGRATED_CSV):
    """Read Part C's integrated table with pandas defaults (no cleaning)."""
    return pd.read_csv(path, low_memory=False)


def make_split(df, path=TEST_IDS_CSV, overwrite=False):
    """Stratified 80/20 split on Arrest; saves the test IDs to data/test_ids.csv.

    Run once for the whole team. Refuses to overwrite an existing split unless
    overwrite=True, so the held-out set never changes by accident.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; use load_split(df) instead of re-splitting.")
    if not df[ID_COL].is_unique:
        raise ValueError(f"{ID_COL} is not unique; it can't identify test rows.")
    _, test_ids = train_test_split(
        df[ID_COL], test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": test_ids.sort_values().to_numpy()}).to_csv(path, index=False)
    return load_split(df, path)


def load_split(df, path=TEST_IDS_CSV):
    """Return (train_df, test_df) using the saved test IDs. Never re-splits."""
    test_ids = pd.read_csv(path)["id"].astype(str)
    is_test = df[ID_COL].astype(str).isin(set(test_ids))
    if is_test.sum() != len(test_ids):
        raise ValueError(
            f"{len(test_ids):,} test IDs in {path} but {is_test.sum():,} matching rows in df. "
            "Rows may have been dropped/duplicated, or this isn't the integrated table."
        )
    return df.loc[~is_test].copy(), df.loc[is_test].copy()


def _to_model_frame(train_df, test_df, features):
    """Cast text columns to category (categories learned from train only)."""
    X_train, X_test = train_df[features].copy(), test_df[features].copy()
    too_many = {}
    for col in features:
        s = X_train[col]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cats = s.cat.categories
        elif is_bool_dtype(s) or is_numeric_dtype(s):
            continue
        elif is_object_dtype(s) or is_string_dtype(s):
            cats = pd.Index(s.dropna().unique())
        else:
            raise TypeError(f"{col!r} has dtype {s.dtype}; convert it to numeric or category first.")
        if len(cats) > MAX_CATEGORIES:
            too_many[col] = len(cats)
            continue
        # Test values not seen in train become NaN (the model's missing bin).
        X_train[col] = pd.Categorical(X_train[col], categories=cats)
        X_test[col] = pd.Categorical(X_test[col].where(X_test[col].isin(cats)), categories=cats)
    if too_many:
        raise ValueError(
            f"Native categorical support allows <= {MAX_CATEGORIES} categories; "
            f"these features have more (in train): {too_many}. Drop or encode them first."
        )
    return X_train, X_test


def evaluate(train_df, test_df, features, seed=SEED):
    """Fit HistGradientBoostingClassifier on train, return binary F1 (Arrest=True) on test.

    `seed` is the model's random_state only (default SEED = 42); it never changes the
    train/test split, which always comes from data/test_ids.csv.
    """
    features = list(features)
    leaked = [c for c in features if c in NEVER_FEATURES]
    if leaked:
        raise ValueError(f"These columns must never be features: {leaked}")
    X_train, X_test = _to_model_frame(train_df, test_df, features)
    model = HistGradientBoostingClassifier(random_state=seed, categorical_features="from_dtype")
    model.fit(X_train, train_df[TARGET])
    return f1_score(test_df[TARGET], model.predict(X_test))
