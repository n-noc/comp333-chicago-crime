"""Modeling stage (Person 5): stage frames, candidate models, decision threshold, saved model.

Every stage is rebuilt the same way from the shared split (data/test_ids.csv):

    baseline           integrated table, no preparation (the baseline's 23 features)
    cleaning           + the six cleaning steps (src/cleaning.py)
    transformation     + transformation.FINAL_GROUPS (src/transformation.py)
    feature_selection  the transformation frames restricted to the list in
                       results/feature_selection/selected_features.txt (one feature per line),
                       only if that file exists (written by the feature selection stage)

    from modeling import prepare
    train, test, features = prepare(train_df, test_df, "transformation")

The candidate models all read the same frames. Text columns become pandas categories exactly
as in split_and_score.evaluate() (categories learned from train, unseen test values -> missing),
so "hgb_default" at threshold 0.5 reproduces evaluate() bit for bit.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import cleaning
import transformation as T
from split_and_score import NEVER_FEATURES, ROOT, SEED, TARGET, _to_model_frame, select_features

STAGES = ["baseline", "cleaning", "transformation", "feature_selection"]
STAGE_LABELS = {"baseline": "Baseline", "cleaning": "Cleaning", "transformation": "Transformation",
                "feature_selection": "Feature selection"}
FEATURE_SELECTION_FILE = ROOT / "results" / "feature_selection" / "selected_features.txt"


def available_stages(path=FEATURE_SELECTION_FILE):
    """Stages that can be run now; feature_selection only once its feature list exists."""
    return STAGES if Path(path).exists() else STAGES[:-1]


def selected_features(path=FEATURE_SELECTION_FILE):
    return [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def prepare(train_df, test_df, stage, path=FEATURE_SELECTION_FILE):
    """Return (train, test, features) for one stage. Inputs are never modified."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {STAGES}")
    base, _ = select_features(train_df, train_df.columns)
    if stage == "baseline":
        return train_df, test_df, base
    train_c, test_c, _ = cleaning.clean(train_df, test_df)
    if stage == "cleaning":
        return train_c, test_c, base
    train_t, test_t, features, _ = T.transform(train_c, test_c, base)
    if stage == "transformation":
        return train_t, test_t, features
    chosen = selected_features(path)
    unknown = [c for c in chosen if c not in features]
    if unknown:
        raise ValueError(f"{path} lists columns the transformation does not produce: {unknown}")
    return train_t, test_t, chosen


# ---------------------------------------------------------------- candidate models
def _hgb(**kw):
    def make(seed):
        return HistGradientBoostingClassifier(random_state=seed, categorical_features="from_dtype", **kw)
    return make


def _logistic(seed):
    """Different model family for comparison: one-hot categories + scaled, imputed numbers."""
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20),
         make_column_selector(dtype_include="category")),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         make_column_selector(dtype_exclude="category")),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=300, random_state=seed))


# name -> (description, factory(seed))
CANDIDATES = {
    "hgb_default": ("HistGradientBoosting, sklearn defaults (the shared evaluate() model)", _hgb()),
    "hgb_balanced": ("HistGradientBoosting, class_weight='balanced'", _hgb(class_weight="balanced")),
    "hgb_larger": ("HistGradientBoosting, 127 leaves, min 50 rows/leaf, up to 1000 trees, early stopping",
                   _hgb(max_leaf_nodes=127, min_samples_leaf=50, max_iter=1000)),
    "hgb_larger_slow": ("HistGradientBoosting, learning rate 0.05, 255 leaves, min 100 rows/leaf, "
                        "L2 1.0, up to 2000 trees, early stopping",
                        _hgb(learning_rate=0.05, max_leaf_nodes=255, min_samples_leaf=100,
                             l2_regularization=1.0, max_iter=2000)),
    "logistic": ("Logistic regression on one-hot categories + scaled numbers", _logistic),
}


class ArrestModel:
    """A fitted candidate plus everything needed to score new rows of the same stage frame:
    the feature list, the categories learned from train, and the decision threshold."""

    def __init__(self, name, features, threshold=0.5, seed=SEED):
        if name not in CANDIDATES:
            raise ValueError(f"Unknown model {name!r}; choose from {list(CANDIDATES)}")
        leaked = [c for c in features if c in NEVER_FEATURES]
        if leaked:
            raise ValueError(f"These columns must never be features: {leaked}")
        self.name, self.features, self.threshold, self.seed = name, list(features), threshold, seed

    def fit(self, train):
        X, _ = _to_model_frame(train, train.iloc[:0], self.features)
        self.categories_ = {c: X[c].cat.categories for c in X.columns
                            if isinstance(X[c].dtype, pd.CategoricalDtype)}
        self.estimator_ = CANDIDATES[self.name][1](self.seed).fit(X, train[TARGET])
        return self

    def frame(self, df):
        """Same conversion as split_and_score._to_model_frame, with the stored train categories."""
        X = df[self.features].copy()
        for c, cats in self.categories_.items():
            X[c] = pd.Categorical(X[c].where(X[c].isin(cats)), categories=cats)
        return X

    def predict_proba(self, df):
        return self.estimator_.predict_proba(self.frame(df))[:, 1]

    def predict(self, df, threshold=None):
        return self.predict_proba(df) >= (self.threshold if threshold is None else threshold)


def best_threshold(y, proba):
    """Threshold on the predicted arrest probability that maximises F1 on (y, proba)."""
    y = np.asarray(y, dtype=bool)
    order = np.argsort(-proba, kind="stable")
    p, yy = proba[order], y[order]
    tp = np.cumsum(yy)
    k = np.arange(1, len(yy) + 1)                 # predict the top k as arrests
    f1 = 2 * tp / (k + yy.sum())
    last = np.r_[p[1:] != p[:-1], True]           # only cut between distinct probabilities
    i = np.flatnonzero(last)[np.argmax(f1[last])]
    return float(p[i]), float(f1[i])


def f1_at(y, proba, threshold):
    return f1_score(np.asarray(y, dtype=bool), proba >= threshold)
