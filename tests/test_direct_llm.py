"""Unit tests for the direct LLM prediction scripts, on synthetic data (no real data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import direct_llm_sample as S          # noqa: E402
import score_direct_llm as D           # noqa: E402


def test_parse_accepts_fences_blank_lines_and_header():
    text = "```csv\nrow,prediction,probability\n1,0,0.12\n\n2,1,.85\n```\n"
    assert D.parse_response(text) == {1: (0, 0.12), 2: (1, 0.85)}


@pytest.mark.parametrize("bad", ["1,2,0.5", "1,1,1.5", "one,1,0.5", "1,1", "1,1,0.5\n1,0,0.2",
                                 "1,1,0.5 because it is a narcotics report"])
def test_parse_rejects_bad_replies(bad):
    with pytest.raises(ValueError):
        D.parse_response(bad)


def test_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(0)
    y, p = rng.random(500) < 0.2, rng.random(500) < 0.3
    assert D.metrics(y, p)["F1"] == pytest.approx(f1_score(y, p))
    tp, fp, fn, _ = D.counts(y, p)
    assert D.f1_from(tp, fp, fn) == pytest.approx(f1_score(y, p))


def test_all_negative_prediction_has_zero_f1():
    y = np.array([True, False, True, False])
    assert D.metrics(y, np.zeros(4, bool))["F1"] == 0.0


def test_bootstrap_is_paired_and_reproducible():
    rng = np.random.default_rng(1)
    y = rng.random(300) < 0.2
    p = y.copy()
    a, b = D.bootstrap_f1(y, [p, p]), D.bootstrap_f1(y, [p, p])
    assert np.array_equal(a, b) and np.array_equal(a[:, 0], a[:, 1])
    assert a.min() > 0.99          # a perfect predictor is perfect on every resample


def _fake_integrated(n=4000):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "ID": np.arange(n), "Case Number": [f"C{i}" for i in range(n)],
        "Date": "2024-05-01 10:30:00", "Block": "001XX N STATE ST", "IUCR": "0486",
        "Primary Type": "BATTERY", "Description": "SIMPLE", "Location Description": "STREET",
        "Arrest": rng.random(n) < 0.14, "Domestic": False, "Beat": 123, "District": 1,
        "Ward": 2.0, "Community Name": "LOOP", "FBI Code": "08B", "Latitude": 41.88123456,
        "Longitude": -87.62345678, "TOT_POP": 100000.0, "MEDINC": 60000.0, "INCPERCAP": 40000.0,
        "UNEMP_RATE": 0.08123, "dist_own_station_km": 1.23456})
    return df


def test_sampler_keeps_arrest_rate_hides_labels_and_separates_examples(tmp_path, monkeypatch):
    df = _fake_integrated()
    test_ids = df["ID"].iloc[::5]
    monkeypatch.setattr(S, "load_split", lambda d: (d[~d["ID"].isin(test_ids)].copy(),
                                                     d[d["ID"].isin(test_ids)].copy()))
    key, examples = S.build(df, tmp_path / "p", tmp_path / "r", n_test=200, n_examples=50, batch=100, seed=1)
    assert len(key) == 200 and key["batch"].nunique() == 2 and key["id"].is_unique
    assert abs(key["arrest"].mean() - df[df["ID"].isin(test_ids)]["Arrest"].mean()) < 0.01
    assert set(key["id"]) <= set(test_ids) and set(examples["ID"]).isdisjoint(set(test_ids))
    text = (tmp_path / "p" / "batch_01.txt").read_text(encoding="utf-8")
    part2 = text.split("PART 2: reports to predict")[1]
    assert "Arrest" not in part2.split("\n", 3)[3].splitlines()[0]     # no label column in PART 2
    for forbidden in ("Case Number", "Updated On", "hour_lst", "temp_c", "precip_mm"):
        assert forbidden not in text
    assert "0486" in text and "0123" in text                           # leading zeros kept
    assert "41.8812" in text and "41.88123456" not in text             # rounded coordinates
