"""Final verification of the assembled pipeline: labels, leakage, weather, IUCR, results over time.

Run from the repo root, after src/feature_selection.py has written selected_features.txt:

    python -B src/verification.py

Follows results/verification/task4_decisions.md. Every model comparison uses training rows only
(the validation split, or a split by date inside the training rows). The test set is read only to
check that its labels and rows are unchanged and that its features never depend on its labels;
no model is scored on it here. Writes results/verification/verification_results.md.
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

import cleaning
import transformation as T
from split_and_score import (ID_COL, NEVER_FEATURES, ROOT, TARGET, _to_model_frame, evaluate,
                             load_integrated, load_split, make_validation_split, select_features)

OUT = ROOT / "results" / "verification" / "verification_results.md"
SELECTED = ROOT / "results" / "feature_selection" / "selected_features.txt"
SEEDS = [42, 0, 1]
THRESHOLD = 0.0014
TIME_CUT = "2025-01-01"
EXPECTED_LABELS = {True: 225_583, False: 1_392_421}
WEATHER = ["temp_c", "precip_mm"]
OFFENCE_COLS = ["IUCR_cat", "freq_IUCR", "Primary Type", "FBI Code", "te_Description", "freq_Description"]
# Offences that are mostly found by police rather than reported by a victim.
POLICE_FOUND = ["NARCOTICS", "OTHER NARCOTIC VIOLATION", "WEAPONS VIOLATION",
                "CONCEALED CARRY LICENSE VIOLATION", "INTERFERENCE WITH PUBLIC OFFICER",
                "PUBLIC PEACE VIOLATION", "LIQUOR LAW VIOLATION", "GAMBLING", "PROSTITUTION",
                "PUBLIC INDECENCY", "OBSCENITY"]

checks, out = [], []


def log(msg):
    print(msg, flush=True)


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    log(f"  [{'OK' if ok else 'FAIL'}] {name} {detail}")


def block(x):
    return "```\n" + (x if isinstance(x, str) else x.to_string()) + "\n```"


def f1_seeds(tr, va, feats, seeds=SEEDS):
    return np.array([evaluate(tr, va, feats, seed=s) for s in seeds])


def predict(tr, va, feats, seed=42):
    """The same model as evaluate(), returning the predictions."""
    X_tr, X_va = _to_model_frame(tr, va, feats)
    model = HistGradientBoostingClassifier(random_state=seed, categorical_features="from_dtype")
    return model.fit(X_tr, tr[TARGET]).predict(X_va)


t_start = time.time()
selected = [c for c in SELECTED.read_text(encoding="utf-8").split("\n") if c]
log("Loading data ...")
df = load_integrated()
train_df, test_df = load_split(df)
base, _ = select_features(train_df, df.columns)
train_c, test_c, _ = cleaning.clean(train_df, test_df)
log(f"{len(selected)} selected features")

# ======================================================================== 1. labels
log("1. Labels")
counts = df[TARGET].value_counts().to_dict()
check("Arrest is boolean with no missing values", df[TARGET].dtype == bool and df[TARGET].notna().all())
check("label counts match the integration stage (225,583 True / 1,392,421 False)", counts == EXPECTED_LABELS,
      f"({counts})")
raw = df.set_index(ID_COL)[TARGET]
train_t, test_t, features, _ = T.transform(train_c, test_c, base)
check("every test row keeps its raw label after cleaning and transformation (323,601 rows)",
      len(test_t) == 323_601 and test_t[TARGET].equals(raw.loc[test_t[ID_COL]].set_axis(test_t.index)))
check("every remaining train row keeps its raw label after cleaning and transformation",
      train_t[TARGET].equals(raw.loc[train_t[ID_COL]].set_axis(train_t.index)))
check("F1 counts Arrest=True as the positive class",
      f1_score(pd.Series([True, False, False]), np.array([True, True, False])) == 2 / 3)
rates = pd.Series({"train": train_df[TARGET].mean(), "test": test_df[TARGET].mean()})
check("train and test arrest rates match (stratified split)", abs(rates["train"] - rates["test"]) < 0.001,
      f"({rates['train']:.4f} vs {rates['test']:.4f})")

# ======================================================================== 2. leakage
log("2. Leakage")
check("no never-feature or replaced raw column is selected",
      not set(selected) & (set(NEVER_FEATURES) | T.FORBIDDEN_FEATURES))
check("every selected feature is a transformation output", set(selected) <= set(features))
overlap = train_c["Case Number"].isin(set(test_c["Case Number"].dropna())).sum()
check("no Case Number is in both cleaned train and test", overlap == 0, f"({overlap} rows)")
shuffled = test_c.copy()
shuffled[TARGET] = np.random.default_rng(0).permutation(shuffled[TARGET].to_numpy())
_, test_shuf, _, _ = T.transform(train_c, shuffled, base)
check("test features are identical when test labels are shuffled",
      test_shuf[selected].equals(test_t[selected]))
del test_shuf, shuffled

fit_c, val_c = make_validation_split(train_c)
fit_t, val_t, _, _ = T.transform(fit_c, val_c, base)
f1_sel = f1_seeds(fit_t, val_t, selected)
check("predict() reproduces evaluate()",
      np.isclose(f1_score(val_t[TARGET], predict(fit_t, val_t, selected)), f1_sel[0]))
fit_shuf = fit_c.copy()
fit_shuf[TARGET] = np.random.default_rng(1).permutation(fit_shuf[TARGET].to_numpy())
fs_t, vs_t, _, _ = T.transform(fit_shuf, val_c, base)
f1_shuf = evaluate(fs_t, vs_t, selected)
check("trained on shuffled labels, the pipeline scores near zero (no label path besides training)",
      f1_shuf < 0.05, f"(F1 {f1_shuf:.4f} vs {f1_sel[0]:.4f} with real labels)")
del fit_shuf, fs_t, vs_t

out += ["# Final verification", "",
        "Generated by `python -B src/verification.py` (decisions: `task4_decisions.md`). Model comparisons "
        "use training rows only: the validation split from `make_validation_split()`, or a split by date "
        "inside the training rows. The test set is only checked for unchanged rows and labels and for "
        "features that do not depend on its labels.", "",
        f"Selected features ({len(selected)}): {', '.join(selected)}.", "",
        f"Validation F1 of the selected set (seeds {SEEDS}): {', '.join(f'{x:.4f}' for x in f1_sel)} "
        f"(mean {f1_sel.mean():.4f}).", ""]

# ======================================================================== 3. weather
log("3. Weather")
weather_kept = [c for c in WEATHER if c in selected]
minute = T.parse_dates(train_c).dt.minute
month = T.parse_dates(train_c).dt.to_period("Q")
precip_missing = train_c["precip_mm"].isna().groupby(month).mean()
out += ["## Weather (decisions 9 and 10)", ""]
if weather_kept:
    val_blank = val_t.copy()
    val_blank[weather_kept] = np.nan
    f1_blank = f1_seeds(fit_t, val_blank, selected)
    cost = (f1_sel - f1_blank).mean()
    out += [f"Weather kept by selection: {', '.join(weather_kept)}. With weather blanked on the "
            f"validation rows (not available at report time), F1 is {f1_blank.mean():.4f}, a cost of "
            f"{cost:+.4f}. " + ("**More than the threshold: the model depends on weather.**"
                                 if cost > THRESHOLD else "Within the threshold: the model does not depend on weather."), ""]
else:
    out += ["Selection removed both weather columns, so the model does not depend on weather.", ""]
out += [f"Timing: each crime gets the average of every weather report in its clock hour (LST). "
        f"{(minute < 51).mean():.1%} of training crimes happen before minute 51, when the hour's routine "
        "report is taken, so their weather includes a reading from later in the same hour.", "",
        "Share of training rows with missing `precip_mm`, by quarter:", "",
        block(precip_missing.map("{:.1%}".format).to_string()), ""]

# ======================================================================== 4. IUCR
log("4. IUCR")
offence_sel = [c for c in OFFENCE_COLS if c in selected]
iucr_only = [c for c in ["IUCR_cat", "freq_IUCR"] if c in selected]
rows = []
for label, drop in [("selected set", []), ("without " + ", ".join(iucr_only), iucr_only),
                    ("without every offence-type column", offence_sel)]:
    f = f1_seeds(fit_t, val_t, [c for c in selected if c not in drop]) if drop else f1_sel
    rows.append({"features": label, "n": len(selected) - len(drop), "F1": f.mean(),
                 "vs selected": f.mean() - f1_sel.mean()})
iucr_table = pd.DataFrame(rows)
pred = pd.Series(predict(fit_t, val_t, selected), index=val_t.index)
grp = val_t["Primary Type"].where(val_t["Primary Type"].isin(POLICE_FOUND), "all other offences")
tp_total = (pred & val_t[TARGET]).sum()
per = []
for g, idx in val_t.groupby(grp).groups.items():
    y, p = val_t.loc[idx, TARGET], pred.loc[idx]
    per.append({"offence": g, "rows": len(idx), "arrest_rate": y.mean(),
                "precision": precision_score(y, p, zero_division=0), "recall": recall_score(y, p, zero_division=0),
                "share_of_true_positives": (p & y).sum() / tp_total})
per = pd.DataFrame(per).sort_values("rows", ascending=False)
police = per[per["offence"] != "all other offences"]
out += ["## IUCR as a possibly outcome-defined feature (decision 12, reported only)", "",
        block(iucr_table.to_string(index=False, formatters={"F1": "{:.4f}".format, "vs selected": "{:+.4f}".format})), "",
        "Offences mostly found by police, validation rows, selected set, seed 42:", "",
        block(per.to_string(index=False, formatters={c: "{:.3f}".format for c in
                                                     ["arrest_rate", "precision", "recall", "share_of_true_positives"]})), "",
        f"These offences are {police['rows'].sum() / len(val_t):.1%} of validation rows but "
        f"{police['share_of_true_positives'].sum():.1%} of correctly predicted arrests.", ""]

# ======================================================================== 5. over time
log("5. Results over time")
when = T.parse_dates(train_df) < pd.Timestamp(TIME_CUT)
when_c = T.parse_dates(train_c) < pd.Timestamp(TIME_CUT)
early_raw, late_raw = train_df[when], train_df[~when]
early_c, late_c = train_c[when_c], train_c[~when_c]
early_t, late_t, _, _ = T.transform(early_c, late_c, base)
fr, vr = make_validation_split(train_df)
time_rows = []
for name, (rnd, tim) in {
        "baseline (raw, 23 features)": ((fr, vr, base), (early_raw, late_raw, base)),
        "cleaned (23 features)": ((fit_c, val_c, base), (early_c, late_c, base)),
        f"transformed ({len(features)} features)": ((fit_t, val_t, features), (early_t, late_t, features)),
        f"selected ({len(selected)} features)": ((fit_t, val_t, selected), (early_t, late_t, selected))}.items():
    a = f1_sel if name.startswith("selected") else f1_seeds(*rnd)
    b = f1_seeds(*tim)
    time_rows.append({"set": name, "random split": a.mean(), "by date": b.mean(), "gap": b.mean() - a.mean()})
    log(f"  {name}: random {a.mean():.4f}, by date {b.mean():.4f}")
time_table = pd.DataFrame(time_rows)
time_table["gain over baseline, by date"] = time_table["by date"] - time_table["by date"].iloc[0]
out += ["## Results over time (decision 13)", "",
        f"Random split = `make_validation_split()`. By date = fit on training rows before {TIME_CUT} "
        f"({len(early_c):,} cleaned rows), validate on training rows from {TIME_CUT} on ({len(late_c):,}). "
        f"Mean over seeds {SEEDS}. Encoders are refitted on the fitting rows of each split.", "",
        block(time_table.to_string(index=False, float_format=lambda v: f"{v:+.4f}" if abs(v) < 0.1 else f"{v:.4f}")), ""]

# ======================================================================== 6. reproducibility
log("6. Reproducibility")
fit_t2, val_t2, _, _ = T.transform(fit_c, val_c, base)
check("transformation is deterministic on the validation split",
      fit_t2[selected].equals(fit_t[selected]) and val_t2[selected].equals(val_t[selected]))
check("evaluate() is deterministic for a fixed seed", evaluate(fit_t2, val_t2, selected) == f1_sel[0])
out += ["## Reproducibility (decision 14)", "",
        "`run_baseline.py`, `run_cleaning.py` and `run_transformation.py` were rerun from scratch in a fresh "
        "virtual environment with the pinned versions (numpy 2.4.3, pandas 3.0.1, scikit-learn 1.8.0; "
        "Python 3.14.3 on Windows 11). `results/improvement_table.csv` came out byte-identical, and the only "
        "lines that changed in the regenerated reports were the Python version and platform "
        "(`logs/rerun_diff.txt`). The table now matches on three machines: macOS with Python 3.12 (cleaning), "
        "Linux with Python 3.13 (transformation) and Windows with Python 3.14 (this rerun). "
        "Still open: a full run of the final Colab notebook.", ""]

# ======================================================================== write
out += ["## Checks", "", block("\n".join(f"[{'OK' if ok else 'FAIL'}] {n} {d}".rstrip() for n, ok, d in checks)), "",
        f"Run time: {(time.time() - t_start) / 60:.0f} minutes.", ""]
OUT.write_text("\n".join(out), encoding="utf-8")
log(f"Wrote {OUT}")
if not all(ok for _, ok, _ in checks):
    raise SystemExit("VERIFICATION FAILED")
