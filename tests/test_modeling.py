"""Unit tests for src/modeling.py on synthetic data (the F1 values mean nothing)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import modeling as M  # noqa: E402
from split_and_score import evaluate  # noqa: E402
from synthetic import make_synthetic  # noqa: E402


@pytest.fixture(scope="module")
def split():
    df = make_synthetic(8_000, seed=1)
    df["IUCR"] = df["IUCR"].astype(str)
    test = df.sample(frac=0.2, random_state=0)
    return df.drop(test.index), test


def test_stages_keep_test_rows_and_labels(split, tmp_path):
    train, test = split
    for stage in M.available_stages(tmp_path / "missing.txt"):
        tr, te, feats = M.prepare(train, test, stage, tmp_path / "missing.txt")
        assert te.index.equals(test.index) and te["Arrest"].equals(test["Arrest"])
        assert not set(feats) & {"Arrest", "ID", "Case Number", "Updated On"}


def test_feature_selection_stage_reads_the_list(split, tmp_path):
    train, test = split
    path = tmp_path / "features.txt"
    assert M.available_stages(path) == M.STAGES[:-1]
    path.write_text("hour\nIUCR_cat\nDomestic\n")
    assert M.available_stages(path) == M.STAGES
    _, _, feats = M.prepare(train, test, "feature_selection", path)
    assert feats == ["hour", "IUCR_cat", "Domestic"]
    path.write_text("hour\nnot_a_column\n")
    with pytest.raises(ValueError, match="not_a_column"):
        M.prepare(train, test, "feature_selection", path)


def test_default_model_reproduces_shared_evaluate(split):
    train, test = split
    tr, te, feats = M.prepare(train, test, "transformation")
    m = M.ArrestModel("hgb_default", feats).fit(tr)
    assert f1_score(te["Arrest"], m.predict(te)) == evaluate(tr, te, feats)


def test_never_features_rejected():
    with pytest.raises(ValueError, match="never"):
        M.ArrestModel("hgb_default", ["Domestic", "Arrest"])
    with pytest.raises(ValueError, match="Unknown model"):
        M.ArrestModel("svm", ["Domestic"])


def test_unseen_test_categories_become_missing(split):
    train, test = split
    tr, te, feats = M.prepare(train, test, "cleaning")
    m = M.ArrestModel("hgb_default", feats).fit(tr)
    te = te.copy()
    te["Primary Type"] = "NEVER SEEN"
    assert m.frame(te)["Primary Type"].isna().all()
    assert np.isfinite(m.predict_proba(te)).all()


def test_best_threshold_maximises_f1():
    rng = np.random.default_rng(0)
    y = rng.random(2_000) < 0.2
    p = np.clip(y * 0.3 + rng.random(2_000) * 0.7, 0, 1)
    thr, f1 = M.best_threshold(y, p)
    assert f1 == pytest.approx(f1_score(y, p >= thr))
    grid = max(f1_score(y, p >= t) for t in np.unique(p))
    assert f1 == pytest.approx(grid)


@pytest.mark.parametrize("name", list(M.CANDIDATES))
def test_every_candidate_fits_and_pickles(split, name):
    train, test = split
    tr, te, feats = M.prepare(train, test, "transformation")
    m = M.ArrestModel(name, feats, threshold=0.3).fit(tr)
    again = pickle.loads(pickle.dumps(m))
    assert np.array_equal(again.predict(te), m.predict(te))
    assert ((m.predict_proba(te) >= 0.3) == m.predict(te)).all()
