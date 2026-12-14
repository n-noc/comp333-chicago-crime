"""Tests for src/transformation.py on a synthetic table. Run:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import transformation as T  # noqa: E402
from split_and_score import _to_model_frame, evaluate  # noqa: E402
from synthetic import make_synthetic  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

BASE = ["Primary Type", "Location Description", "Domestic", "Beat", "District", "Ward",
        "Community Area", "FBI Code", "Year", "Latitude", "Longitude", "Community Name", "TOT_POP",
        "MEDINC", "INCPERCAP", "UNEMP_RATE", "Station Name", "Station Address", "temp_c",
        "precip_mm", "dist_own_station_km", "dist_nearest_station_km", "nearest_station_district"]


@pytest.fixture(scope="module")
def split():
    df = make_synthetic(8_000, seed=1)
    df["IUCR"] = df["IUCR"].astype(str)
    test = df.sample(frac=0.2, random_state=0)
    return df.drop(test.index), test


def test_inputs_untouched_and_rows_kept(split):
    train, test = split
    before_tr, before_te = train.copy(), test.copy()
    tr, te, feats, _ = T.transform(train, test, BASE, groups=T.ALL_GROUPS)
    pd.testing.assert_frame_equal(train, before_tr)
    pd.testing.assert_frame_equal(test, before_te)
    assert tr.index.equals(train.index) and te.index.equals(test.index)
    assert te["Arrest"].equals(test["Arrest"])
    assert "Arrest" not in feats and len(feats) == len(set(feats))


def test_time_features_known_values():
    df = pd.DataFrame({"Date": ["2024-03-02 00:00:00", "2024-03-04 12:00:00", "2026-01-01 00:00:00",
                                "2025-07-15 23:59:00"]})
    t = T.time_features(df)
    assert t["hour"].tolist() == [0, 12, 0, 23]
    assert t["day_of_week"].tolist() == [5, 0, 3, 1]          # Sat, Mon, Thu, Tue
    assert t["is_weekend"].tolist() == [1, 0, 0, 0]
    assert t["time_exact_midnight"].tolist() == [1, 0, 1, 0]
    assert t["time_exact_noon"].tolist() == [0, 1, 0, 0]
    assert t["minute_is_zero"].tolist() == [1, 1, 1, 0]
    assert t["first_of_month_midnight"].tolist() == [0, 0, 1, 0]


def test_bad_date_format_raises():
    with pytest.raises(ValueError):
        T.time_features(pd.DataFrame({"Date": ["03/02/2024 01:00:00 PM"]}))


def test_codes_as_categories_keeps_values_and_missing():
    df = pd.DataFrame({"District": [1, 61, 10], "Ward": [10.0, np.nan, 3.0],
                       "Community Area": [np.nan, 77.0, 8.0], "nearest_station_district": [1.0, 2.0, np.nan]})
    out = T.codes_as_categories(df)
    assert out["District"].tolist() == ["1", "61", "10"]
    assert out["Ward"].iloc[0] == "10" and pd.isna(out["Ward"].iloc[1])


def test_target_encoding_never_reads_test_labels(split):
    train, test = split
    shuffled = test.copy()
    shuffled["Arrest"] = ~shuffled["Arrest"]
    _, te1, feats, _ = T.transform(train, test, BASE)
    _, te2, _, _ = T.transform(train, shuffled, BASE)
    pd.testing.assert_frame_equal(te1[feats], te2[feats])


def test_target_encoding_is_out_of_fold_on_train(split):
    train, _ = split
    enc = T.HighCardinalityEncoder()
    oof = enc.fit_transform(train)["te_Block"].to_numpy()
    in_sample = enc.encoder_.transform(T._as_labels(train, enc.columns))[:, enc.columns.index("Block")]
    assert (~np.isclose(oof, in_sample)).mean() > 0.5


def test_unseen_values_get_zero_frequency(split):
    train, test = split
    test = test.copy()
    test.loc[test.index[:3], "Block"] = "999XX NEVER SEEN ST"
    _, te, _, _ = T.transform(train, test, BASE, groups=["high_cardinality_encoding"])
    assert (te.loc[test.index[:3], "freq_Block"] == 0).all()
    assert te["te_Block"].notna().all()


def test_deterministic(split):
    train, test = split
    a = T.transform(train, test, BASE, groups=T.ALL_GROUPS)
    b = T.transform(train, test, BASE, groups=T.ALL_GROUPS)
    pd.testing.assert_frame_equal(a[0][a[2]], b[0][b[2]])
    pd.testing.assert_frame_equal(a[1][a[2]], b[1][b[2]])


def test_log_and_scale_gives_identical_predictions(split):
    """Monotonic transforms keep every value in the same histogram bin."""
    train, test = split
    preds = []
    for groups in (T.GROUPS, T.GROUPS + ["log_and_scale"]):
        tr, te, feats, _ = T.transform(train, test, BASE, groups=groups)
        X_tr, X_te = _to_model_frame(tr, te, feats)
        model = HistGradientBoostingClassifier(random_state=42, categorical_features="from_dtype")
        preds.append(model.fit(X_tr, tr["Arrest"]).predict_proba(X_te)[:, 1])
    np.testing.assert_allclose(preds[0], preds[1], rtol=0, atol=1e-12)


def test_runs_through_shared_evaluate(split):
    train, test = split
    tr, te, feats, _ = T.transform(train, test, BASE, groups=T.ALL_GROUPS)
    assert 0 <= evaluate(tr, te, feats) <= 1


def test_unknown_group_rejected(split):
    train, test = split
    with pytest.raises(ValueError):
        T.transform(train, test, BASE, groups=["scale_everything"])


def test_iucr_category_top_k_from_train_only(split):
    train, test = split
    test = test.copy()
    test.loc[test.index[:3], "IUCR"] = "NEVER_SEEN"
    tr, te, feats, _ = T.transform(train, test, BASE,
                                   groups=["high_cardinality_encoding", "iucr_category"])
    assert "IUCR_cat" in feats and "te_IUCR" not in feats and "freq_IUCR" in feats
    assert tr["IUCR_cat"].nunique() <= T.MAX_CATEGORIES
    assert (te.loc[test.index[:3], "IUCR_cat"] == T.OTHER).all()
    a, b = T.top_categories(pd.Series(["a", "a", "b", None]), pd.Series(["b", "c", None]), k=1)
    assert a.tolist()[:3] == ["a", "a", T.OTHER] and pd.isna(a.iloc[3])
    assert b.tolist()[:2] == [T.OTHER, T.OTHER] and pd.isna(b.iloc[2])
