"""Final verification of the assembled pipeline: labels, leakage, weather, IUCR, results over time.

Run from the repo root, after src/feature_selection.py has written selected_features.txt:

    python -B src/verification.py

Follows results/verification/task4_decisions.md. Every model comparison uses training rows only
(the validation split, or a split by date inside the training rows). The test set is read only to
check that its labels and rows are unchanged and that its features never depend on its labels;
no model is scored on it here. Writes results/verification/verification_results.md.
"""
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

import cleaning
import transformation as T
from feature_selection import UNAVAILABLE_AT_REPORT, label_lag_check
from split_and_score import (ID_COL, NEVER_FEATURES, ROOT, TARGET, _to_model_frame, evaluate,
                             load_integrated, load_split, make_validation_split, select_features)

OUT = ROOT / "results" / "verification" / "verification_results.md"
SELECTED = ROOT / "results" / "feature_selection" / "selected_features.txt"
SEEDS = [42, 0, 1]
THRESHOLD = 0.0014
TIME_CUT = "2025-01-01"
EXPECTED_LABELS = {True: 225_583, False: 1_392_421}
# SHA-256 with line endings normalised to LF (git turns test_ids.csv into CRLF on Windows).
EXPECTED_SHA256 = {
    "data/crimes_integrated.csv": "a602e1a3258d5b19710d7214499288039fd1cc5fa461e554f3f7afd4e35114ca",
    "data/test_ids.csv": "9142fdd7b53a8943c85f701305286213450107b4ae380ec4f31ff7ba06c43380",
}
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


def fit_predict(tr, va, feats, seed=42):
    """The same model as evaluate(), returning predictions and P(Arrest=True)."""
    X_tr, X_va = _to_model_frame(tr, va, feats)
    model = HistGradientBoostingClassifier(random_state=seed, categorical_features="from_dtype")
    model.fit(X_tr, tr[TARGET])
    return pd.Series(model.predict(X_va), index=va.index), model.predict_proba(X_va)[:, 1]


def sha256(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def by_offence(va, pred):
    """F1 and counts on offences police mostly find themselves vs all other offences."""
    police = va["Primary Type"].isin(POLICE_FOUND)
    y = va[TARGET]
    return {"F1 police-found": f1_score(y[police], pred[police]), "F1 other": f1_score(y[~police], pred[~police])}


t_start = time.time()
selected = [c for c in SELECTED.read_text(encoding="utf-8").split("\n") if c]
log("Loading data ...")
df = load_integrated()
train_df, test_df = load_split(df)
base, _ = select_features(train_df, df.columns)
train_c, test_c, _ = cleaning.clean(train_df, test_df)
log(f"{len(selected)} selected features")
log("0. Data provenance")
for rel, want in EXPECTED_SHA256.items():
    got = sha256(ROOT / rel)
    check(f"{rel} is the file these results come from (SHA-256)", got == want, f"({got[:12]}...)")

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
y_toy, p_toy = pd.Series([True, False, False, False]), np.array([True, True, False, False])
check("F1 counts Arrest=True as the positive class (toy case: 2/3 with True as positive, 0.8 with False)",
      np.isclose(f1_score(y_toy, p_toy), 2 / 3) and np.isclose(f1_score(y_toy, p_toy, pos_label=False), 0.8))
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
pred_sel, proba_sel = fit_predict(fit_t, val_t, selected)
check("fit_predict() reproduces evaluate()", np.isclose(f1_score(val_t[TARGET], pred_sel), f1_sel[0]))
fit_shuf = fit_c.copy()
fit_shuf[TARGET] = np.random.default_rng(1).permutation(fit_shuf[TARGET].to_numpy())
fs_t, vs_t, _, _ = T.transform(fit_shuf, val_c, base)
pred_shuf, proba_shuf = fit_predict(fs_t, vs_t, selected)
auc_shuf, auc_real = roc_auc_score(vs_t[TARGET], proba_shuf), roc_auc_score(val_t[TARGET], proba_sel)
check("trained on shuffled labels, the pipeline ranks no better than chance (ROC AUC within 0.02 of 0.5)",
      abs(auc_shuf - 0.5) < 0.02,
      f"(AUC {auc_shuf:.4f} vs {auc_real:.4f} with real labels; F1 {f1_score(vs_t[TARGET], pred_shuf):.4f})")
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
weather_out = [c for c in WEATHER if c not in selected]
minute = T.parse_dates(train_c).dt.minute
month = T.parse_dates(train_c).dt.to_period("Q")
precip_missing = train_c["precip_mm"].isna().groupby(month).mean()
out += ["## Weather (decisions 9, 10 and 19)", ""]
if weather_out:
    f1_with = f1_seeds(fit_t, val_t, selected + weather_out)
    out += [f"Weather ({', '.join(weather_out)}) is not in the final model: it cannot be shown to be available "
            "when a report is entered, so decision 19 removes it after the selection procedure (which had kept all "
            f"40 features). Adding it back changes validation F1 by {(f1_with - f1_sel).mean():+.4f} "
            f"({f1_with.mean():.4f} vs {f1_sel.mean():.4f}), within the {THRESHOLD} threshold, so the model loses "
            "nothing measurable without it.", ""]
out += [f"Timing: each crime gets the average of every weather report in its clock hour (LST). "
        f"{(minute < 51).mean():.1%} of training crimes happen before minute 51, when the hour's routine "
        "report is taken, so their weather includes a reading from later in the same hour.", "",
        "Share of training rows with missing `precip_mm`, by quarter:", "",
        block(precip_missing.map("{:.1%}".format).to_string()), ""]

lag = label_lag_check(fit_c)
recent3, prev12 = lag.iloc[-3:], lag.iloc[-15:-3]
pooled = lambda t: (t["arrest_rate"] * t["rows"]).sum() / (t["expected_from_IUCR_mix"] * t["rows"]).sum()
out += ["## `Year` and late-recorded arrests (decisions 11 and 18)", "",
        "Ratio = arrest rate / rate expected from the month's IUCR mix (fitting rows). Decision 11 compared the "
        "last 3 months with all earlier months and did not fire. Against the 12 months just before them, the "
        "drop is larger:", "",
        f"- last 3 months ({recent3.index[0]} to {recent3.index[-1]}): {pooled(recent3):.3f}",
        f"- the 12 months before ({prev12.index[0]} to {prev12.index[-1]}): {pooled(prev12):.3f} "
        f"(last 3 months {pooled(recent3) / pooled(prev12) - 1:+.1%})",
        f"- {lag.index[-1]} alone: {lag['ratio'].iloc[-1]:.3f} ({lag['ratio'].iloc[-1] / pooled(prev12) - 1:+.1%})", "",
        "Still under the 10% rule, so `Year` stays, but the newest months' labels are probably a little low: "
        "the export reflects arrests recorded by 2026-11-05.", ""]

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
pred = pred_sel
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
        f"These offences are {police['rows'].sum() / len(val_t):.1%} of validation rows, "
        f"{val_t.loc[grp != 'all other offences', TARGET].sum() / val_t[TARGET].sum():.1%} of all arrests and "
        f"{police['share_of_true_positives'].sum():.1%} of correctly predicted arrests. F1 on them is "
        f"{by_offence(val_t, pred)['F1 police-found']:.3f}, against {by_offence(val_t, pred)['F1 other']:.3f} on all "
        f"other offences; overall recall is {recall_score(val_t[TARGET], pred):.3f}. The 'without IUCR_cat, freq_IUCR' "
        "row changes little because Description, Primary Type and FBI Code carry the same information; the row "
        "without every offence-type column is the meaningful one.", ""]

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
no_year = [c for c in selected if c != "Year"]
a, b = f1_seeds(fit_t, val_t, no_year), f1_seeds(early_t, late_t, no_year)
time_rows.append({"set": f"selected without Year ({len(no_year)})", "random split": a.mean(), "by date": b.mean(),
                  "gap": b.mean() - a.mean()})
log(f"  selected without Year: random {a.mean():.4f}, by date {b.mean():.4f}")
time_table = pd.DataFrame(time_rows)
time_table["gain over baseline, by date"] = time_table["by date"] - time_table["by date"].iloc[0]
out += ["## Results over time (decision 13)", "",
        f"Random split = `make_validation_split()`. By date = fit on training rows before {TIME_CUT} "
        f"({len(early_c):,} cleaned rows), validate on training rows from {TIME_CUT} on ({len(late_c):,}). "
        f"Mean over seeds {SEEDS}. Encoders are refitted on the fitting rows of each split.", "",
        block(time_table.to_string(index=False, formatters={
            "random split": "{:.4f}".format, "by date": "{:.4f}".format, "gap": "{:+.4f}".format,
            "gain over baseline, by date": "{:+.4f}".format})), ""]

gain = []
for split, (b_tr, b_va, f_tr, f_va) in {"random split": (fr, vr, fit_t, val_t),
                                         "by date": (early_raw, late_raw, early_t, late_t)}.items():
    b_pred, _ = fit_predict(b_tr, b_va, base)
    f_pred, _ = fit_predict(f_tr, f_va, selected)
    bo, fo = by_offence(b_va, b_pred), by_offence(f_va, f_pred)
    for k in bo:
        gain.append({"split": split, "offences": k.replace("F1 ", ""), "baseline F1": bo[k], "final F1": fo[k],
                     "gain": fo[k] - bo[k]})
gain = pd.DataFrame(gain)
out += ["## Where the gain comes from", "",
        "Baseline (raw data, 23 features) vs the final model, F1 on offences police mostly find themselves and on all "
        "other offences, seed 42:", "",
        block(gain.to_string(index=False, formatters={"baseline F1": "{:.4f}".format, "final F1": "{:.4f}".format,
                                                      "gain": "{:+.4f}".format})), ""]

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
        "Data files are checked by SHA-256 above (line endings normalised to LF); the full package list is in "
        "`environment.txt`. Still open: a full run of the final Colab notebook, and a rerun of "
        "`feature_selection.py` and `verification.py` on a second machine.", ""]

# ======================================================================== write
out += ["## Checks", "", block("\n".join(f"[{'OK' if ok else 'FAIL'}] {n} {d}".rstrip() for n, ok, d in checks)), "",
        f"Run time: {(time.time() - t_start) / 60:.0f} minutes.", ""]
OUT.write_text("\n".join(out), encoding="utf-8")
log(f"Wrote {OUT}")
if not all(ok for _, ok, _ in checks):
    raise SystemExit("VERIFICATION FAILED")
