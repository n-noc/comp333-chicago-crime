"""Feature-selection stage: which of the transformation stage's 40 features to keep.

Adopted from Claude Opus 5.5's answer (prompts/feature_selection/claude-opus-5.5-extra/). Team change,
following results/verification/task4_decisions.md (decision 11): the Year label-lag check runs
FIRST, and if the last 3 months fall more than 10% below the earlier ratio, Year is removed before
any F1 comparison, whatever its F1. Decision 19: weather (temp_c, precip_mm) is removed from the
selection afterwards, as an availability rule outside the statistical procedure, because it cannot be
shown to be available when a report is entered (it averages readings from later in the same hour).

Every decision is made on VALIDATION splits of the cleaned training rows. The test set is scored
only with --final, once, after selected_features.txt is frozen.

    python -B src/feature_selection.py            # decide (roughly 30-40 min with 3 seeds)
    python -B src/feature_selection.py --final    # score the frozen selection on the test set once

Procedure
  Data: load_integrated -> load_split -> cleaning.clean (all six steps, as in run_transformation.py),
  then the test frame is deleted. make_validation_split() splits the cleaned training rows, and
  transformation.transform() is fitted on the FITTING part only, so the target encoder, the
  frequency counts and the IUCR categories never see validation rows or labels.

  1. Leave-one-group-out. The 40 features are split into the disjoint GROUPS below (duplicate or
     strongly related columns share a group, so a feature cannot hide behind its twin). For each
     group: loss = F1(all 40) - F1(without the group), paired by model seed, averaged over SEEDS.
  2. Removal pass, in the declared order of GROUPS (fixed before seeing any result). A group whose
     loss is > THRESHOLD stays. Otherwise it is removed on trial, and the removal stands only if
     the reduced set as a whole is still within THRESHOLD of the full set (mean over seeds), so
     small losses cannot add up.
  3. Confirmation on a second, different validation split (transform refitted on it). The reduced
     set must again be within THRESHOLD of the full set; if not, all 40 features are kept.

Writes results/feature_selection/selection.md and selected_features.txt
(--final also adds a "Feature selection" row to results/improvement_table.csv).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import cleaning
import transformation as T
from split_and_score import (INTEGRATED_CSV, ROOT, TARGET, TEST_IDS_CSV, evaluate, load_integrated,
                             load_split, make_validation_split, select_features)

LAG_MONTHS, LAG_DROP = 3, 0.10   # decision 11: last 3 months > 10% below the earlier ratio -> drop Year
# Decision 19: not provably available at report entry, so never selected (applied after the procedure).
UNAVAILABLE_AT_REPORT = ["temp_c", "precip_mm"]
# The test set was first scored with all 40 features, before decision 19; recorded in every report.
FIRST_TEST_SCORE = ("Test-set history: the test set was first scored on 2026-12-14 with all 40 features "
                    "(F1 0.6381, seed 42). After the LLM review of the verification, weather was removed "
                    "(decision 19) and the test set was scored a second time, with the features below.")
THRESHOLD = 0.0014          # 2 x model-seed SD (0.0007): the transformation stage's rule
SEEDS = [42, 0, 1]
CONFIRM_SHUFFLE = 1         # rows are reordered before make_validation_split -> a different 80/20 split
EXPECTED_TEST_ROWS = 323_601

# Disjoint groups covering the 40 features. Order = the order of the removal pass:
# exact or near copies first, then probably weak, then expected strong. Fixed before any run.
GROUPS = {
    "station_name_address": ["Station Name", "Station Address"],    # the station OF the row's District
    "is_weekend": ["is_weekend"],                                   # = day_of_week >= 5
    "census": ["Community Area", "TOT_POP", "MEDINC", "INCPERCAP", "UNEMP_RATE"],  # 77 values each = Community Name
    "district": ["District"],                                       # = leading digits of Beat (147 train rows differ)
    "freq_encodings": ["freq_IUCR", "freq_Description", "freq_Block", "freq_Beat"],
    "te_Description": ["te_Description"],                           # Description is almost a function of IUCR
    "offence_groupings": ["Primary Type", "FBI Code"],              # coarser groupings of IUCR
    "te_Beat": ["te_Beat"],                                         # Beat itself is also a feature
    "weather": ["temp_c", "precip_mm"],
    "station_geometry": ["nearest_station_district", "dist_own_station_km", "dist_nearest_station_km"],
    "ward": ["Ward"],
    "calendar": ["month", "day_of_month"],
    "coordinates": ["Latitude", "Longitude"],
    "community_name": ["Community Name"],
    "year": ["Year"],                                               # also needs the label-lag check below
    "day_of_week": ["day_of_week"],
    "placeholder_flags": ["time_exact_midnight", "time_exact_noon", "minute_is_zero",
                          "first_of_month_midnight"],
    "hour": ["hour"],
    "beat": ["Beat"],
    "te_Block": ["te_Block"],
    "location_description": ["Location Description"],
    "domestic": ["Domestic"],
    "iucr": ["IUCR_cat"],
}
_all = [c for cols in GROUPS.values() for c in cols]
assert len(_all) == len(set(_all)), "a column is in two groups"


def log(msg):
    print(msg, flush=True)


def prepare(data, test_ids):
    """Raw train/test, cleaned train/test and the 23 base features, as in run_transformation.py."""
    df = load_integrated(data)
    train_df, test_df = load_split(df, test_ids)
    base, _ = select_features(train_df, df.columns)
    train_c, test_c, _ = cleaning.clean(train_df, test_df)
    return train_df, test_df, train_c, test_c, base


def check_features(features, real):
    """On the real data the transformed features must be exactly features.txt (the 40)."""
    if real:
        expected = (ROOT / "results" / "transformation" / "features.txt").read_text().split("\n")
        expected = [c for c in expected if c]
        if features != expected:
            raise SystemExit(f"transform() features differ from features.txt:\n{features}")
        missing = [c for c in features if c not in _all]
        if missing:
            raise SystemExit(f"features in no group: {missing}")


class Scorer:
    """evaluate() on one fitting/validation pair for every model seed, cached by feature set."""

    def __init__(self, fit, val, seeds):
        self.fit, self.val, self.seeds, self.cache = fit, val, seeds, {}

    def __call__(self, feats):
        key = tuple(feats)
        if key not in self.cache:
            t0 = time.time()
            self.cache[key] = np.array([evaluate(self.fit, self.val, feats, seed=s) for s in self.seeds])
            log(f"    {len(feats)} features: mean F1 {self.cache[key].mean():.4f}  ({time.time() - t0:.0f}s)")
        return self.cache[key]


def label_lag_check(fit_c):
    """Fitting rows only: arrest rate per month vs the rate that month's IUCR mix predicts.
    A ratio that falls in the last months suggests arrests are added to records later (label lag),
    so Year would partly measure the record's age rather than the crime."""
    month = T.parse_dates(fit_c).dt.to_period("M")
    iucr_rate = fit_c.groupby("IUCR", dropna=False)[TARGET].transform("mean")
    out = pd.DataFrame({"rows": fit_c.groupby(month).size(),
                        "arrest_rate": fit_c[TARGET].astype(float).groupby(month).mean(),
                        "expected_from_IUCR_mix": iucr_rate.groupby(month).mean()})
    out["ratio"] = out["arrest_rate"] / out["expected_from_IUCR_mix"]
    out["precip_missing"] = fit_c["precip_mm"].isna().groupby(month).mean()
    return out


def year_rule(lag):
    """Row-weighted ratio of the last LAG_MONTHS months vs all earlier months."""
    def pooled(t):
        return (t["arrest_rate"] * t["rows"]).sum() / (t["expected_from_IUCR_mix"] * t["rows"]).sum()
    last, earlier = pooled(lag.tail(LAG_MONTHS)), pooled(lag.iloc[:-LAG_MONTHS])
    return last, earlier, last < (1 - LAG_DROP) * earlier


def without(features, cols):
    return [c for c in features if c not in cols]


def block(text):
    return "```\n" + text + "\n```"


def decide(args, real):
    thr, seeds = args.threshold, args.seeds
    _, _, train_c, _, base = prepare(args.data, args.test_ids)    # the test frames are dropped here
    fit_c, val_c = make_validation_split(train_c)
    fit_t, val_t, features, _ = T.transform(fit_c, val_c, base)    # fitted on the fitting part only
    check_features(features, real)
    lag = label_lag_check(fit_c)
    lag_last, lag_earlier, drop_year = year_rule(lag)
    log(f"Year label-lag check: last {LAG_MONTHS} months ratio {lag_last:.3f} vs earlier {lag_earlier:.3f}"
        f" -> {'drop Year' if drop_year else 'Year stays in the selection'}")
    if drop_year:
        features = without(features, GROUPS["year"])
    groups = {g: [c for c in cols if c in features] for g, cols in GROUPS.items()}
    groups = {g: cols for g, cols in groups.items() if cols}
    ungrouped = [c for c in features if c not in _all]             # never removed (synthetic data only)
    log(f"Fitting {len(fit_t):,} rows, validation {len(val_t):,} rows, {len(features)} features, "
        f"seeds {seeds}, threshold {thr}")

    score = Scorer(fit_t, val_t, seeds)
    full = score(features)

    # 1. leave-one-group-out ------------------------------------------------------------------
    log("1. Leave-one-group-out")
    rows = []
    for g, cols in groups.items():
        loss = full - score(without(features, cols))
        verdict = ("keep (helps)" if loss.mean() > thr
                   else "candidate (removal helps)" if loss.mean() < -thr else "candidate")
        rows.append({"group": g, "columns": ", ".join(cols), "loss": loss.mean(),
                     "per_seed": " ".join(f"{x:+.4f}" for x in loss),
                     "seeds_hurt": f"{(loss > 0).sum()}/{len(loss)}", "pass_1": verdict})
        log(f"  {g}: loss {loss.mean():+.4f}  {verdict}")
    pass1 = pd.DataFrame(rows)
    loss1 = dict(zip(pass1["group"], pass1["loss"]))

    # 2. removal pass in the declared order ----------------------------------------------------
    log("2. Removal pass")
    current, steps = list(features), []
    for g, cols in groups.items():
        if loss1[g] > thr:
            continue
        trial = without(current, cols)
        loss = full - score(trial)
        ok = loss.mean() <= thr
        steps.append({"group": g, "features_left": len(trial), "F1": score(trial).mean(),
                      "loss_vs_all": loss.mean(), "per_seed": " ".join(f"{x:+.4f}" for x in loss),
                      "decision": "removed" if ok else "kept (set would lose too much)"})
        log(f"  {g}: {len(trial)} features, loss vs all {loss.mean():+.4f} -> {steps[-1]['decision']}")
        if ok:
            current = trial
    steps = pd.DataFrame(steps)

    # 3. confirmation on a second validation split -----------------------------------------------
    loss_a = (full - score(current)).mean()
    loss_b, full_b, cur_b = np.nan, np.full(len(seeds), np.nan), np.full(len(seeds), np.nan)
    if current != features:
        log("3. Confirmation split")
        fit2_c, val2_c = make_validation_split(train_c.sample(frac=1.0, random_state=CONFIRM_SHUFFLE))
        fit2_t, val2_t, features2, _ = T.transform(fit2_c, val2_c, base)
        assert without(features2, GROUPS["year"]) == without(features, GROUPS["year"])
        features2 = [c for c in features2 if c in features]
        score2 = Scorer(fit2_t, val2_t, seeds)
        full_b, cur_b = score2(features), score2(current)
        loss_b = (full_b - cur_b).mean()
        overlap = val2_c.index.isin(val_c.index).mean()
        log(f"  split 2 ({overlap:.0%} of its validation rows were in split 1's): loss {loss_b:+.4f}")
    confirmed = current == features or loss_b <= thr
    statistical = current if confirmed else list(features)
    selected = without(statistical, UNAVAILABLE_AT_REPORT)
    better = confirmed and current != features and -loss_a > thr and -loss_b > thr

    # report -------------------------------------------------------------------------------------------
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "selected_features.txt").write_text("\n".join(selected) + "\n", encoding="utf-8")
    fmt = {"loss": "{:+.4f}".format, "loss_vs_all": "{:+.4f}".format, "F1": "{:.4f}".format}
    removed = [c for c in features if c not in selected]
    out = [
        "# Feature selection on the validation split", "",
        "Generated by `python -B src/feature_selection.py`. Every number is F1 (Arrest=True) on a "
        f"validation split of the cleaned training rows ({len(fit_t):,} fitting, {len(val_t):,} "
        "validation rows). The test set is not used. Transform fitted on the fitting part only. "
        f"Model seeds {seeds}; every loss is paired by seed and averaged. Threshold {thr}.", "",
        f"All {len(features)} features: F1 {full.mean():.4f} (per seed "
        f"{', '.join(f'{x:.4f}' for x in full)}).", "",
        "## 1. Leave one group out (loss = F1 all - F1 without the group; > 0 means the group helps)", "",
        block(pass1.to_string(index=False, formatters=fmt)), "",
        "## 2. Removal pass (declared order; a removal stands if the set stays within the threshold "
        "of all features)", "",
        block(steps.to_string(index=False, formatters=fmt)) if len(steps) else "No candidates.", "",
        "## 3. Result", "",
        f"Loss of the reduced set vs all features: split 1 {loss_a:+.4f}"
        + (f", split 2 {loss_b:+.4f} (all {full_b.mean():.4f}, reduced {cur_b.mean():.4f})"
           if current != features else "") + ".", "",
        ("Better than all features by more than the threshold on both splits." if better else
         "Same F1 as all features within seed noise." if confirmed else
         "Not confirmed on split 2, so all features are kept."), "",
        f"The procedure keeps {len(statistical)} features. Then decision 19 removes the features that cannot be "
        f"shown to be available at report entry: {', '.join(c for c in UNAVAILABLE_AT_REPORT if c in statistical) or 'none'}.", "",
        f"Selected {len(selected)} features; removed {len(removed)}: {', '.join(removed) or 'none'}.", "",
    ]
    if ungrouped:
        out += [f"Not in any group (kept): {', '.join(ungrouped)}.", ""]
    out += ["## Year: label-lag check (fitting rows only, run before any F1 comparison)", "",
            "ratio = arrest rate / rate expected from that month's IUCR mix. A drop in the last months "
            "means recent records have had less time to get an arrest recorded.", "",
            f"Last {LAG_MONTHS} months, row-weighted: {lag_last:.3f}; all earlier months: {lag_earlier:.3f} "
            f"({lag_last / lag_earlier - 1:+.1%}). Rule (decision 11): drop Year if more than "
            f"{LAG_DROP:.0%} below. Result: **{'Year removed before selection' if drop_year else 'Year kept in the selection'}**.", "",
            block(lag.tail(18).to_string(float_format=lambda v: f"{v:.3f}")), ""]
    (args.out_dir / "selection.md").write_text("\n".join(out), encoding="utf-8")
    log(f"Selected {len(selected)} features. Wrote {args.out_dir / 'selection.md'}")


def final(args, real):
    """Run ONCE, after selected_features.txt is frozen: test F1 of all 40 vs the selection."""
    selected = [c for c in (args.out_dir / "selected_features.txt").read_text().split("\n") if c]
    train_df, test_df, train_c, test_c, base = prepare(args.data, args.test_ids)
    if real and len(test_df) != EXPECTED_TEST_ROWS:
        raise SystemExit(f"Expected {EXPECTED_TEST_ROWS:,} test rows, got {len(test_df):,}")
    train_t, test_t, features, _ = T.transform(train_c, test_c, base)    # fitted on all training rows
    check_features(features, real)
    if not set(selected) <= set(features):
        raise SystemExit(f"not transformed features: {sorted(set(selected) - set(features))}")
    baseline = evaluate(train_df, test_df, base)
    seeds = [42] + [s for s in (0, 1, 2) if s != 42]
    res = pd.DataFrame({"seed": seeds,
                        "all_features": [evaluate(train_t, test_t, features, seed=s) for s in seeds],
                        "selected": [evaluate(train_t, test_t, selected, seed=s) for s in seeds]})
    res["delta"] = res["selected"] - res["all_features"]
    log(res.to_string(index=False))
    new = float(res.loc[0, "selected"])
    lines = args.table.read_text(encoding="utf-8").splitlines() if args.table.exists() else []
    lines = [ln for ln in lines if ln and not ln.startswith("Feature selection,")] \
        or ["step,baseline_f1,new_f1,delta"]
    lines.append(f"Feature selection,{baseline!r},{new!r},{new - baseline!r}")
    args.table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = args.out_dir / "selection.md"
    text = report.read_text(encoding="utf-8") if report.exists() else ""
    text += ("\n## Test set (scored after the selection was frozen)\n\n" + FIRST_TEST_SCORE + "\n\n"
             f"Baseline {baseline:.4f}. {len(features)} features vs {len(selected)} selected:\n\n"
             + block(res.to_string(index=False, float_format=lambda v: f"{v:.4f}")) + "\n")
    report.write_text(text, encoding="utf-8")
    log(f"Updated {args.table} and {report}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=INTEGRATED_CSV)
    ap.add_argument("--test-ids", type=Path, default=TEST_IDS_CSV)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "feature_selection")
    ap.add_argument("--table", type=Path, default=ROOT / "results" / "improvement_table.csv")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=SEEDS)
    ap.add_argument("--threshold", type=float, default=THRESHOLD)
    ap.add_argument("--final", action="store_true", help="score the frozen selection on the test set once")
    args = ap.parse_args()
    real = args.data.resolve() == INTEGRATED_CSV.resolve()
    final(args, real) if args.final else decide(args, real)
