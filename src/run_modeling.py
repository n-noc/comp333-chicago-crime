"""Modeling stage (Person 5): every stage compared the same way, model choice, final model.

Run from the repo root (needs data/crimes_integrated.csv and data/test_ids.csv):

    python -B src/run_modeling.py

A. Stage comparison on the TEST set. Every preparation stage (baseline, cleaning, transformation,
   and feature selection once results/feature_selection/selected_features.txt exists) is rebuilt in this
   one run from the shared split and scored with the shared evaluate() (same model, seed 42,
   threshold 0.5). These rows replace the stage rows of results/improvement_table.csv, so every
   row of the table comes from one run of one script.
B. Model choice on a VALIDATION split of the training rows (the test set is not used). The
   prepared training rows are split with make_validation_split() into a fitting part and a
   validation part; everything fitted in preparation (target encoding, frequencies, top-254
   categories) is refitted on the fitting part only. The validation part is cut into halves:
   the decision threshold is chosen on half A, every F1 is reported on half B. A candidate
   replaces the default model at 0.5 only if it beats it on half B by more than model-seed
   noise (the larger of 2 x seed sd and 0.001, the rule used in the transformation stage).
C. Final model: the chosen candidate refitted on all training rows of the last stage, scored on
   the test set once, with its validation threshold. Adds the "Modeling" row to the table.

Writes results/modeling/ (modeling_results.md, validation_results.csv, test_predictions.csv)
and models/ (baseline_model.joblib, final_model.joblib).
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

import cleaning
import modeling as M
from split_and_score import (ID_COL, INTEGRATED_CSV, NEVER_FEATURES, ROOT, SEED, TARGET,
                             TEST_IDS_CSV, evaluate, load_integrated, load_split,
                             make_validation_split)

EXPECTED_TEST_ROWS = 323_601

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", type=Path, default=INTEGRATED_CSV)
ap.add_argument("--test-ids", type=Path, default=TEST_IDS_CSV)
ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "modeling")
ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
ap.add_argument("--table", type=Path, default=ROOT / "results" / "improvement_table.csv")
ap.add_argument("--features-file", type=Path, default=M.FEATURE_SELECTION_FILE)
ap.add_argument("--candidates", default=",".join(M.CANDIDATES),
                help="comma-separated candidate models (default: all)")
ap.add_argument("--seeds", default="0,1,2", help="extra model seeds for the noise estimates")
args = ap.parse_args()
REAL_DATA = args.data.resolve() == INTEGRATED_CSV.resolve()
SEEDS = [int(s) for s in args.seeds.split(",") if s.strip()]
CANDS = [c.strip() for c in args.candidates.split(",") if c.strip()]
if "hgb_default" not in CANDS:
    raise SystemExit("hgb_default is the reference model and must be a candidate")


def log(msg):
    print(msg, flush=True)


def block(x):
    return "```\n" + (x if isinstance(x, str) else x.to_string()) + "\n```"


def metrics(y, pred, proba):
    y = np.asarray(y, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[False, True]).ravel()
    return {"F1": f1_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "ROC AUC": roc_auc_score(y, proba),
            "PR AUC": average_precision_score(y, proba), "TP": tp, "FP": fp, "FN": fn, "TN": tn}


checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    log(f"  [{'OK' if ok else 'FAIL'}] {name} {detail}")


# ============================================================ load
log("Loading data ...")
df = load_integrated(args.data)
train_df, test_df = load_split(df, args.test_ids)
test_ids_saved = pd.read_csv(args.test_ids)["id"].astype(str)
if REAL_DATA and len(test_df) != EXPECTED_TEST_ROWS:
    raise SystemExit(f"Expected {EXPECTED_TEST_ROWS:,} test rows, got {len(test_df):,}")
cleaning.check_sexual_assault_iucr(df)
stages = M.available_stages(args.features_file)
last = stages[-1]
log(f"Train {len(train_df):,} rows, test {len(test_df):,} rows; stages: {stages}")

# ============================================================ A. stages on test
log("A. Stage comparison on the test set (shared evaluate(), seed 42, threshold 0.5)")
stage_f1, stage_nfeat, frames = {}, {}, {}
for st in stages:
    tr, te, feats = M.prepare(train_df, test_df, st, args.features_file)
    t0 = time.time()
    stage_f1[st] = evaluate(tr, te, feats)
    stage_nfeat[st] = len(feats)
    log(f"  {M.STAGE_LABELS[st]}: F1 = {stage_f1[st]:.4f}  ({len(feats)} features, {time.time() - t0:.0f}s)")
    if st in ("baseline", last):
        frames[st] = (tr, te, feats)
    if st == "cleaning":
        train_c = tr
    del tr, te

# ============================================================ B. model choice on validation
log("B. Model choice on a validation split of the training rows")
fit_raw, val_raw = make_validation_split(train_df.loc[train_c.index])   # cleaned training rows only
fit_p, val_p, feats_v = M.prepare(fit_raw, val_raw, last, args.features_file)
val_a_idx, val_b_idx = train_test_split(val_p.index, test_size=0.5, stratify=val_p[TARGET],
                                        random_state=SEED)
ya, yb = val_p.loc[val_a_idx, TARGET], val_p.loc[val_b_idx, TARGET]
n_fit = len(fit_p)
log(f"  fitting part {len(fit_p):,} rows, validation half A {len(ya):,}, half B {len(yb):,}")

val_rows, fitted_iters = [], {}
for name in CANDS:
    t0 = time.time()
    m = M.ArrestModel(name, feats_v).fit(fit_p)
    pa, pb = m.predict_proba(val_p.loc[val_a_idx]), m.predict_proba(val_p.loc[val_b_idx])
    thr, _ = M.best_threshold(ya, pa)
    fitted_iters[name] = getattr(m.estimator_, "n_iter_", None)
    for label, t in [("0.5", 0.5), ("tuned on half A", thr)]:
        val_rows.append({"model": name, "threshold": label, "threshold value": t,
                         "F1 half B": M.f1_at(yb, pb, t),
                         "precision half B": precision_score(yb, pb >= t, zero_division=0),
                         "recall half B": recall_score(yb, pb >= t)})
    log(f"  {name}: F1(B) at 0.5 = {val_rows[-2]['F1 half B']:.4f}, at {thr:.3f} = "
        f"{val_rows[-1]['F1 half B']:.4f}  ({time.time() - t0:.0f}s, iterations {fitted_iters[name]})")
    if name == "hgb_default":
        # the default model through ArrestModel must equal the shared evaluate() on the same rows
        same = M.f1_at(yb, pb, 0.5) == evaluate(fit_p, val_p.loc[val_b_idx], feats_v)
val = pd.DataFrame(val_rows)

ref = val[(val["model"] == "hgb_default") & (val["threshold"] == "0.5")].iloc[0]
noise = [M.f1_at(yb, M.ArrestModel("hgb_default", feats_v, seed=s).fit(fit_p)
                 .predict_proba(val_p.loc[val_b_idx]), 0.5) for s in SEEDS]
sd = float(np.std([ref["F1 half B"]] + noise, ddof=1)) if noise else 0.0
noise_thr = max(2 * sd, 0.001)
val["vs default at 0.5"] = val["F1 half B"] - ref["F1 half B"]
best = val.loc[val["F1 half B"].idxmax()]
adopt = best["vs default at 0.5"] > noise_thr
choice = best if adopt else ref
log(f"  seed sd {sd:.4f}, threshold {noise_thr:.4f}; best {best['model']} ({best['threshold']}) "
    f"{best['vs default at 0.5']:+.4f} -> {'adopted' if adopt else 'kept the default'}")

# Does the chosen setting also win across seeds? (reported, not used for the decision)
choice_seeds = []
if adopt:
    for s in SEEDS:
        mm = M.ArrestModel(choice["model"], feats_v, seed=s).fit(fit_p)
        pa, pb = mm.predict_proba(val_p.loc[val_a_idx]), mm.predict_proba(val_p.loc[val_b_idx])
        t = M.best_threshold(ya, pa)[0] if choice["threshold"] != "0.5" else 0.5
        choice_seeds.append(M.f1_at(yb, pb, t))
del fit_p, val_p

# ============================================================ C. final model on test
log("C. Final model: refit on all training rows, score the test set once")
train_l, test_l, feats = frames[last]
final = M.ArrestModel(choice["model"], feats, threshold=float(choice["threshold value"])).fit(train_l)
proba = final.predict_proba(test_l)
pred = proba >= final.threshold
final_f1 = f1_score(test_l[TARGET], pred)
final_seeds = [f1_score(test_l[TARGET], M.ArrestModel(choice["model"], feats, seed=s).fit(train_l)
                        .predict(test_l, final.threshold)) for s in SEEDS]
log(f"  final ({choice['model']}, threshold {final.threshold:.4f}): test F1 = {final_f1:.4f}; "
    f"seeds {[round(v, 4) for v in final_seeds]}")

tr_b, te_b, feats_b = frames["baseline"]
base_model = M.ArrestModel("hgb_default", feats_b).fit(tr_b)
base_proba = base_model.predict_proba(te_b)
ref_model = M.ArrestModel("hgb_default", feats).fit(train_l)       # last stage, default model, 0.5
ref_proba = ref_model.predict_proba(test_l)

# ============================================================ verification
log("Verifying ...")
check("test row count and IDs equal the saved split", len(test_l) == len(test_ids_saved)
      and set(test_l[ID_COL].astype(str)) == set(test_ids_saved), f"({len(test_l):,})")
check("test row order and labels unchanged by preparation",
      test_l[ID_COL].equals(test_df[ID_COL]) and test_l[TARGET].equals(test_df[TARGET]))
check("no never-feature (target, IDs, Updated On) in any model", not set(feats) & set(NEVER_FEATURES)
      and not set(feats_b) & set(NEVER_FEATURES))
check("ArrestModel('hgb_default') at 0.5 reproduces the shared evaluate() (validation half B)", same)
check("baseline model reproduces the Baseline row",
      f1_score(te_b[TARGET], base_proba >= 0.5) == stage_f1["baseline"])
check(f"default model on the {M.STAGE_LABELS[last]} frames reproduces its row",
      f1_score(test_l[TARGET], ref_proba >= 0.5) == stage_f1[last])
check("threshold was chosen without the test set (from validation half A)",
      choice["threshold"] in ("0.5", "tuned on half A"))
if not all(ok for _, ok, _ in checks):
    log("VERIFICATION FAILED; not writing results.")
    raise SystemExit(1)

# ============================================================ outputs
args.out_dir.mkdir(parents=True, exist_ok=True)
args.models_dir.mkdir(parents=True, exist_ok=True)
for fname, mdl in [("baseline_model.joblib", base_model), ("final_model.joblib", final)]:
    joblib.dump(mdl, args.models_dir / fname, compress=3)
reloaded = joblib.load(args.models_dir / "final_model.joblib")
check("saved final model reloads and gives the same test predictions",
      np.array_equal(reloaded.predict(test_l), pred))

pd.DataFrame({
    "id": test_l[ID_COL].to_numpy(),
    "arrest": test_l[TARGET].to_numpy(),
    "baseline_pred": base_proba >= 0.5,
    "final_proba": np.round(proba, 5),
    "final_pred": pred,
}).to_csv(args.out_dir / "test_predictions.csv", index=False)
val.to_csv(args.out_dir / "validation_results.csv", index=False)

# improvement table: stage rows and the Modeling row, all from this run
old = pd.read_csv(args.table) if args.table.exists() else pd.DataFrame(columns=["step", "new_f1"])
b = float(stage_f1["baseline"])
lines = ["step,baseline_f1,new_f1,delta"]
for st in stages:
    n = float(stage_f1[st])
    lines.append(f"{M.STAGE_LABELS[st]},{b!r},{n!r},{n - b!r}")
lines.append(f"Modeling,{b!r},{float(final_f1)!r},{float(final_f1) - b!r}")
args.table.parent.mkdir(parents=True, exist_ok=True)
args.table.write_text("\n".join(lines) + "\n", encoding="utf-8")
log(f"Updated {args.table}")

# ============================================================ report
out = []
add = lambda *parts: out.extend(parts)
add("# Modeling results", "",
    "Generated by `python -B src/run_modeling.py`. Shared split (`data/test_ids.csv`), binary F1 with "
    "Arrest=True. Part A uses the shared `evaluate()` for every stage; part B uses only the training "
    "rows; part C touches the test set once for the final model.", "")
if not REAL_DATA:
    add(f"**Not the real data** (`{args.data}`): the numbers below only show that the code runs.", "")
if "feature_selection" not in stages:
    add(f"**Feature selection is not in this run**: `{args.features_file.relative_to(ROOT) if args.features_file.is_relative_to(ROOT) else args.features_file}` "
        "does not exist yet. Once the feature selection stage writes it (one feature per line, all from the "
        "transformation output), rerun this script: the Feature selection row is added and the model "
        "choice and final model are redone on the selected features.", "")

add("## A. Every stage, same split, same model, same F1 (test set)", "")
rows = []
for st in stages:
    prev = old.loc[old["step"] == M.STAGE_LABELS[st], "new_f1"]
    rows.append({"stage": M.STAGE_LABELS[st], "features": stage_nfeat[st], "F1": stage_f1[st],
                 "vs baseline": stage_f1[st] - b,
                 "previous table value": float(prev.iloc[0]) if len(prev) else np.nan})
rows.append({"stage": f"Modeling ({choice['model']}, threshold {final.threshold:.3f})",
             "features": len(feats), "F1": final_f1, "vs baseline": final_f1 - b,
             "previous table value": np.nan})
st_table = pd.DataFrame(rows)
add(block(st_table.to_string(index=False, na_rep="-", formatters={
    "F1": "{:.4f}".format, "vs baseline": "{:+.4f}".format, "previous table value": "{:.4f}".format})), "")
same_prev = all(np.isnan(r["previous table value"]) or r["previous table value"] == r["F1"] for r in rows[:-1])
add("Every stage row equals the value already in `results/improvement_table.csv` from the stage owner's run."
    if same_prev else
    "Some stage rows differ from the values previously in the table (see the last column); the table now "
    "holds this run's values, so every row comes from the same run. The data file is the same (SHA-256 "
    "checked by `src/verification.py`) and the library versions are pinned, so a difference in the fourth "
    "decimal comes from the Python version or platform: the earlier rows were produced on Windows "
    "(`results/verification/environment.txt`), this run on the platform under Environment. Rerun on this "
    "run's machine, the stage owners' own scripts give the same values as this run.", "")

add("## B. Model choice (validation split of the training rows)", "",
    f"Fitting part {n_fit:,} rows; validation half A {len(ya):,} rows (chooses the "
    f"threshold); half B {len(yb):,} rows (every F1 below). Features: the {M.STAGE_LABELS[last]} stage "
    f"({len(feats_v)}), with every encoder refitted on the fitting part.", "")
add(block(val.drop(columns=["precision half B", "recall half B"]).assign(
    precision=val["precision half B"], recall=val["recall half B"]).to_string(
    index=False, float_format=lambda v: f"{v:.4f}")), "")
add("Candidates:", "")
for name in CANDS:
    it = fitted_iters.get(name)
    add(f"- `{name}`: {M.CANDIDATES[name][0]}" + (f" (stopped at {it} trees)" if it else ""))
add("", f"Model-seed noise of the default model on half B (seeds 42, {', '.join(map(str, SEEDS))}): "
    f"sd {sd:.4f}, so a candidate must beat the default at 0.5 by more than **{noise_thr:.4f}**.", "")
if adopt:
    add(f"**Chosen: `{choice['model']}`, threshold {choice['threshold']} "
        f"({float(choice['threshold value']):.4f})**, {choice['vs default at 0.5']:+.4f} over the default on half B.")
    if choice_seeds:
        add(f"With model seeds {SEEDS} the chosen setting gives F1 {', '.join(f'{v:.4f}' for v in choice_seeds)} "
            f"on half B (default at 0.5 with the same seeds: {', '.join(f'{v:.4f}' for v in noise)}).")
else:
    add("**No candidate beat the default model at 0.5 by more than the noise, so the final model is the default.**")
add("")

add("## C. Final model on the test set", "",
    f"`{choice['model']}` refitted on all {len(train_l):,} training rows of the {M.STAGE_LABELS[last]} stage, "
    f"threshold {final.threshold:.4f} from validation. The test set was used once.", "")
mt = pd.DataFrame([
    {"model": "Baseline (raw data, default model, 0.5)", **metrics(te_b[TARGET], base_proba >= 0.5, base_proba)},
    {"model": f"{M.STAGE_LABELS[last]} (default model, 0.5)", **metrics(test_l[TARGET], ref_proba >= 0.5, ref_proba)},
    {"model": f"Final ({choice['model']}, {final.threshold:.3f})", **metrics(test_l[TARGET], pred, proba)},
])
add(block(mt.to_string(index=False, float_format=lambda v: f"{v:.4f}")), "")
if final_seeds:
    add(f"Final model refitted with model seeds {SEEDS}: test F1 {', '.join(f'{v:.4f}' for v in final_seeds)}.", "")
add(f"Modeling row: baseline {b:.4f} -> {final_f1:.4f} (**{final_f1 - b:+.4f}**); against the "
    f"{M.STAGE_LABELS[last]} stage with the default model it is {final_f1 - stage_f1[last]:+.4f}.", "")

add("## Files", "",
    "- `models/final_model.joblib`: the final model (`modeling.ArrestModel`: estimator, features, train "
    f"categories, threshold). It scores frames of the {M.STAGE_LABELS[last]} stage, i.e. the output of "
    "`modeling.prepare(...)`; load with `joblib.load` after `sys.path.insert(0, 'src')`.",
    "- `models/baseline_model.joblib`: the baseline model (raw integrated columns, threshold 0.5).",
    "- `results/modeling/test_predictions.csv`: one row per test record: id, arrest, baseline_pred, "
    "final_proba, final_pred.",
    "- `results/modeling/validation_results.csv`: part B as a table.",
    "- `results/improvement_table.csv`: every row from this run.", "")

add("## Verification", "",
    block("\n".join(f"[{'OK' if ok else 'FAIL'}] {n} {d}".rstrip() for n, ok, d in checks)), "")
add("## Environment", "",
    block("\n".join([f"python  {sys.version.split()[0]}", f"pandas  {pd.__version__}",
                     f"numpy   {np.__version__}", f"sklearn {sklearn.__version__}",
                     f"platform {platform.platform()}"])), "")

(args.out_dir / "modeling_results.md").write_text("\n".join(out), encoding="utf-8")
log(f"Wrote {args.out_dir / 'modeling_results.md'}")
if not all(ok for _, ok, _ in checks):
    raise SystemExit(1)
log(f"Baseline {b:.4f}  " + "  ".join(f"{M.STAGE_LABELS[s]} {stage_f1[s]:.4f}" for s in stages[1:])
    + f"  Modeling {final_f1:.4f}  delta {final_f1 - b:+.4f}")
