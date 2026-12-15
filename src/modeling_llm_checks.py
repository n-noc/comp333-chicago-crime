"""The second LLM's (GPT-6.2) modeling review, tested.

Run from the repo root after src/run_modeling.py (needs data/crimes_integrated.csv; LightGBM and
CatBoost are optional extras, `pip install lightgbm catboost`; parts that need a missing library
are skipped and say so):

    python -B -W ignore src/modeling_llm_checks.py

V. Decisions, on the SAME validation halves as run_modeling.py (fitting part, half A chooses the
   threshold, half B measures F1; the test set is not used):
   1. GPT's three candidates (HGB with patience 30, LightGBM, CatBoost) against the current choice.
      LightGBM and CatBoost stop on a 10% stratified holdout of the fitting part, like HGB's
      internal early stopping. A candidate replaces the current choice only if it beats it on half
      B by more than the noise threshold of run_modeling.py (max(2 x seed sd, 0.001)).
   2. Paired bootstrap of F1 differences on half B (GPT: seed sd is not statistical uncertainty).
   3. Threshold plateau on half A around the chosen threshold.
   4. Early stopping: iteration with the lowest internal validation loss vs the stopping iteration.
T. Reporting only, on the test set with the final model that run_modeling.py already scored once
   (nothing is chosen here): calibration, threshold sensitivity, breakdowns by offence type,
   year and district, and a paired bootstrap of the final vs the default model.

Writes results/modeling/llm_checks.md.
"""
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import train_test_split

import cleaning
import modeling as M
from split_and_score import ROOT, SEED, TARGET, _to_model_frame, load_integrated, load_split, make_validation_split

OUT = ROOT / "results" / "modeling" / "llm_checks.md"
NOISE_SEEDS = [0, 1, 2]
N_BOOT = 1000


def log(msg):
    print(msg, flush=True)


def block(x):
    return "```\n" + (x if isinstance(x, str) else x.to_string()) + "\n```"


def paired_bootstrap(y, pred_a, pred_b, n=N_BOOT, seed=SEED):
    """95% interval of F1(a) - F1(b) over row resamples of the same rows."""
    y, pred_a, pred_b = (np.asarray(v, dtype=bool) for v in (y, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        diffs[i] = f1_score(y[idx], pred_a[idx]) - f1_score(y[idx], pred_b[idx])
    return f1_score(y, pred_a) - f1_score(y, pred_b), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


# ============================================================ same data and halves as run_modeling.py
log("Loading data ...")
df = load_integrated()
train_df, test_df = load_split(df)
stages = M.available_stages()
last = stages[-1]
train_c, _, _ = cleaning.clean(train_df, test_df)
fit_raw, val_raw = make_validation_split(train_df.loc[train_c.index])
fit_p, val_p, feats = M.prepare(fit_raw, val_raw, last)
a_idx, b_idx = train_test_split(val_p.index, test_size=0.5, stratify=val_p[TARGET], random_state=SEED)
ya, yb = val_p.loc[a_idx, TARGET].to_numpy(), val_p.loc[b_idx, TARGET].to_numpy()
final = joblib.load(ROOT / "models" / "final_model.joblib")
current = final.name
log(f"{M.STAGE_LABELS[last]} stage, {len(feats)} features; current choice: {current}")

X_fit, X_val = _to_model_frame(fit_p, val_p, feats)
y_fit = fit_p[TARGET].to_numpy()
X_a, X_b = X_val.loc[a_idx], X_val.loc[b_idx]
cat_cols = [c for c in X_fit.columns if isinstance(X_fit[c].dtype, pd.CategoricalDtype)]
# stopping holdout for LightGBM / CatBoost, inside the fitting part (half A and B stay untouched)
in_idx, stop_idx = train_test_split(X_fit.index, test_size=0.1, stratify=y_fit, random_state=SEED)

results, probs, notes = [], {}, {}


def score(name, desc, pa, pb, extra=""):
    thr, _ = M.best_threshold(ya, pa)
    probs[name] = (pa, pb, thr)
    results.append({"model": name, "F1 B at 0.5": M.f1_at(yb, pb, 0.5), "threshold (A)": thr,
                    "F1 B tuned": M.f1_at(yb, pb, thr)})
    notes[name] = desc + (f" ({extra})" if extra else "")
    log(f"  {name}: F1(B) 0.5 {results[-1]['F1 B at 0.5']:.4f}, tuned {thr:.3f} {results[-1]['F1 B tuned']:.4f}  {extra}")


# ============================================================ V1. candidates
log("V1. Candidates on the validation halves")
refs = {}
for name in dict.fromkeys(["hgb_default", current, "hgb_larger_slow"]):
    t0 = time.time()
    m = M.ArrestModel(name, feats).fit(fit_p)
    refs[name] = m
    score(name, M.CANDIDATES[name][0], m.predict_proba(val_p.loc[a_idx]), m.predict_proba(val_p.loc[b_idx]),
          f"{getattr(m.estimator_, 'n_iter_', '?')} trees, {time.time() - t0:.0f}s")

t0 = time.time()
patience = HistGradientBoostingClassifier(
    learning_rate=0.1, max_leaf_nodes=127, min_samples_leaf=50, max_iter=1000, early_stopping=True,
    scoring="loss", validation_fraction=0.1, n_iter_no_change=30, tol=1e-7,
    categorical_features="from_dtype", random_state=SEED).fit(X_fit, y_fit)
score("gpt_hgb_patience30", "GPT 1: hgb_larger with n_iter_no_change=30, tol=1e-7",
      patience.predict_proba(X_a)[:, 1], patience.predict_proba(X_b)[:, 1],
      f"{patience.n_iter_} trees, {time.time() - t0:.0f}s")

skipped = []
try:
    import lightgbm as lgb
    t0 = time.time()
    lgbm = lgb.LGBMClassifier(objective="binary", n_estimators=3000, learning_rate=0.03, num_leaves=127,
                              min_child_samples=100, colsample_bytree=0.9, subsample=0.8, subsample_freq=1,
                              reg_lambda=1.0, class_weight=None, random_state=SEED, n_jobs=-1, verbosity=-1)
    lgbm.fit(X_fit.loc[in_idx], y_fit[X_fit.index.get_indexer(in_idx)],
             eval_set=[(X_fit.loc[stop_idx], y_fit[X_fit.index.get_indexer(stop_idx)])],
             eval_metric="binary_logloss", categorical_feature=cat_cols,
             callbacks=[lgb.early_stopping(100, verbose=False)])
    score("gpt_lightgbm", f"GPT 2: LightGBM {lgb.__version__}, GPT's settings, native categories",
          lgbm.predict_proba(X_a)[:, 1], lgbm.predict_proba(X_b)[:, 1],
          f"best iteration {lgbm.best_iteration_}, {time.time() - t0:.0f}s")
except ImportError:
    skipped.append("LightGBM (not installed)")

try:
    import catboost as cb

    def cb_frame(X):
        X = X.copy()
        for c in cat_cols:
            X[c] = X[c].astype("string").fillna("__MISSING__").astype(object)   # CatBoost wants no NaN
        return X
    t0 = time.time()
    cbm = cb.CatBoostClassifier(iterations=3000, learning_rate=0.05, depth=8, l2_leaf_reg=5.0,
                                loss_function="Logloss", eval_metric="Logloss", random_seed=SEED,
                                early_stopping_rounds=100, use_best_model=True, allow_writing_files=False,
                                verbose=False, thread_count=-1)
    Xc_fit = cb_frame(X_fit)
    cbm.fit(Xc_fit.loc[in_idx], y_fit[X_fit.index.get_indexer(in_idx)], cat_features=cat_cols,
            eval_set=(Xc_fit.loc[stop_idx], y_fit[X_fit.index.get_indexer(stop_idx)]))
    score("gpt_catboost", f"GPT 3: CatBoost {cb.__version__}, GPT's settings, categories declared",
          cbm.predict_proba(cb_frame(X_a))[:, 1], cbm.predict_proba(cb_frame(X_b))[:, 1],
          f"best iteration {cbm.get_best_iteration()}, {time.time() - t0:.0f}s")
except ImportError:
    skipped.append("CatBoost (not installed)")

res = pd.DataFrame(results)
cur_f1 = res.loc[res["model"] == current, "F1 B tuned"].iloc[0]
noise = [M.f1_at(yb, M.ArrestModel("hgb_default", feats, seed=s).fit(fit_p).predict_proba(val_p.loc[b_idx]), 0.5)
         for s in NOISE_SEEDS]
ref0 = res.loc[res["model"] == "hgb_default", "F1 B at 0.5"].iloc[0]
noise_thr = max(2 * float(np.std([ref0] + noise, ddof=1)), 0.001)
res["vs current (tuned)"] = res["F1 B tuned"] - cur_f1
gpt = res[res["model"].str.startswith("gpt_")]
res["verdict"] = ["current choice" if m == current else "reference" if not m.startswith("gpt_")
                  else ("beats current" if d > noise_thr else "worse" if d < -noise_thr else "no clear difference")
                  for m, d in zip(res["model"], res["vs current (tuned)"])]
winners = res[res["verdict"] == "beats current"]
log(f"  noise threshold {noise_thr:.4f}; winners: {list(winners['model']) or 'none'}")

# ============================================================ V2. paired bootstrap on half B
log("V2. Paired bootstrap on half B")
pb_cur, thr_cur = probs[current][1], probs[current][2]
pred_cur = pb_cur >= thr_cur
boot_rows = []
for other, label, t in [("hgb_default", "default at 0.5", 0.5), ("hgb_default", "default, tuned threshold", None),
                        ("hgb_larger_slow", "hgb_larger_slow, tuned threshold", None)] + \
        [(g, f"{g}, tuned threshold", None) for g in gpt["model"]]:
    if other == current:
        continue
    pb_o, thr_o = probs[other][1], probs[other][2]
    d, lo, hi = paired_bootstrap(yb, pred_cur, pb_o >= (thr_o if t is None else t))
    boot_rows.append({"current minus": label, "F1 difference": d, "95% low": lo, "95% high": hi,
                      "excludes 0": lo > 0 or hi < 0})
boot = pd.DataFrame(boot_rows)
case_counts = val_p.loc[b_idx, "Case Number"].value_counts()
share_single = float((val_p.loc[b_idx, "Case Number"].map(case_counts) == 1).mean())

# ============================================================ V3. threshold plateau on half A
pa_cur = probs[current][0]
grid = np.round(np.arange(0.20, 0.551, 0.025), 3)
plateau = pd.DataFrame({"threshold": grid, "F1 half A": [M.f1_at(ya, pa_cur, t) for t in grid],
                        "F1 half B": [M.f1_at(yb, pb_cur, t) for t in grid]})
best_a = M.f1_at(ya, pa_cur, thr_cur)
within = plateau.loc[plateau["F1 half A"] >= best_a - 0.002, "threshold"]

# ============================================================ V4. early stopping curves
stop_rows = []
for name, est in [(n, refs[n].estimator_) for n in refs] + [("gpt_hgb_patience30", patience)]:
    vl = -np.asarray(est.validation_score_)        # sklearn stores the negative loss
    stop_rows.append({"model": name, "stopping iteration": est.n_iter_, "lowest-loss iteration": int(np.argmin(vl)),
                      "loss at stop": vl[-1], "lowest loss": vl.min()})
stops = pd.DataFrame(stop_rows)
del fit_p, val_p, X_fit, X_val

# ============================================================ T. reporting on the test set
log("T. Test-set reporting (final model, already scored once by run_modeling.py)")
preds = pd.read_csv(ROOT / "results" / "modeling" / "test_predictions.csv")
train_l, test_l, feats_l = M.prepare(train_df, test_df, last)
assert (test_l["ID"].to_numpy() == preds["id"].to_numpy()).all()
y, p, pred = preds["arrest"].to_numpy(), preds["final_proba"].to_numpy(), preds["final_pred"].to_numpy()
default_pred = M.ArrestModel("hgb_default", feats_l).fit(train_l).predict(test_l, 0.5)
t_boot = paired_bootstrap(y, pred, default_pred)

calib = pd.DataFrame({"bin": pd.cut(p, np.linspace(0, 1, 11), include_lowest=True), "p": p, "y": y}) \
    .groupby("bin", observed=True).agg(rows=("y", "size"), mean_predicted=("p", "mean"), arrest_rate=("y", "mean"))
sens = pd.DataFrame({"threshold": grid, "test F1": [f1_score(y, p >= t) for t in grid]})


def breakdown(col, top=None):
    g = pd.DataFrame({"group": test_l[col].astype(str).to_numpy(), "y": y, "pred": pred, "p": p})
    rows = []
    for k, d in g.groupby("group"):
        rows.append({col: k, "rows": len(d), "arrest rate": d["y"].mean(), "mean predicted": d["p"].mean(),
                     "precision": precision_score(d["y"], d["pred"], zero_division=0),
                     "recall": recall_score(d["y"], d["pred"], zero_division=0),
                     "F1": f1_score(d["y"], d["pred"], zero_division=0)})
    out = pd.DataFrame(rows).sort_values("rows", ascending=False)
    return out.head(top) if top else out


by_type, by_year, by_district = breakdown("Primary Type", 12), breakdown("Year").sort_values("Year"), \
    breakdown("District").sort_values("rows", ascending=False)

# ============================================================ report
fmt = lambda v: f"{v:.4f}"
out = ["# GPT-6.2's modeling review, tested", "",
       "Generated by `python -B -W ignore src/modeling_llm_checks.py`. Part V uses the same fitting part and "
       "validation halves as `run_modeling.py` (threshold chosen on half A, F1 on half B); the test set is not "
       "used for any decision. Part T only describes the final model that `run_modeling.py` already scored on the "
       "test set once. Review: `prompts/modeling/gpt-6.2/response.md`.", ""]
out += ["## V1. GPT's candidates (validation)", "",
        block(res.to_string(index=False, float_format=fmt)), ""]
for name in res["model"]:
    out.append(f"- `{name}`: {notes[name]}")
if skipped:
    out += ["", f"Skipped: {', '.join(skipped)}."]
out += ["", f"Noise threshold (as in `run_modeling.py`): {noise_thr:.4f}. "
        + (f"**{', '.join(winners['model'])} beat the current choice by more than the noise.** "
           f"**Team decision: not adopted; the final model stays `{current}`.** The whole pipeline (every stage "
           "and the shared `evaluate()`) uses scikit-learn's HistGradientBoosting, and the final Colab must be the "
           "pipeline the team agreed on; LightGBM and CatBoost would add outside libraries, and CatBoost needs "
           "about 8 minutes per fit instead of about 15 seconds. This overrides the noise rule on purpose; the "
           "result is reported as a possible improvement (see V2 for whether each gain is clear)." if len(winners)
           else f"**No GPT candidate beats the current choice (`{current}`) by more than the noise, so the final model is unchanged.**"),
        "", "LightGBM and CatBoost stop on a 10% stratified holdout of the fitting part (log loss), as GPT asked; "
        "half A and half B are not used for stopping. As GPT notes, the cross-fitted target encodings of the "
        "fitting part are computed before that holdout is cut, so the stopping holdout is not fully independent "
        "(the same holds for HGB's internal early stopping); half A and B are.", ""]
out += ["## V2. Paired bootstrap of F1 differences (half B)", "",
        f"{N_BOOT} resamples of the half-B rows, both models' predictions on the same rows. "
        f"{share_single:.1%} of half-B rows have a Case Number no other half-B row shares, so resampling rows "
        "is close to resampling incidents.", "",
        block(boot.to_string(index=False, float_format=fmt)), ""]
out += ["## V3. Threshold plateau (current choice)", "",
        f"Threshold chosen on half A: {thr_cur:.4f} (F1 {best_a:.4f}). Thresholds within 0.002 F1 of that on "
        f"half A: {within.min():.3f} to {within.max():.3f}.", "",
        block(plateau.to_string(index=False, float_format=fmt)), ""]
out += ["## V4. Early stopping", "",
        "Stopping iteration (`n_iter_`) vs the iteration with the lowest internal validation loss "
        "(`validation_score_`, sklearn stores the negative loss):", "",
        block(stops.to_string(index=False, float_format=lambda v: f"{v:.5f}")), ""]
out += ["## T. Final model on the test set (reporting only)", "",
        f"Predicted arrest rate {pred.mean():.2%} (true {y.mean():.2%}). Misses {1 - recall_score(y, pred):.1%} of "
        f"arrests; {1 - precision_score(y, pred):.1%} of predicted arrests are false positives.", "",
        f"Paired bootstrap, final minus default model at 0.5 (same 38 features): {t_boot[0]:+.4f} "
        f"(95% interval {t_boot[1]:+.4f} to {t_boot[2]:+.4f}).", "",
        f"Calibration: Brier score {brier_score_loss(y, p):.4f}, log loss {log_loss(y, p):.4f}. "
        "`PR AUC` in `modeling_results.md` is average precision (`sklearn.metrics.average_precision_score`).", "",
        "Reliability (10 equal-width probability bins):", "", block(calib.to_string(float_format=fmt)), "",
        "Threshold sensitivity on the test set (description only; the threshold was fixed on validation):", "",
        block(sens.to_string(index=False, float_format=fmt)), "",
        "By offence type (12 most common):", "", block(by_type.to_string(index=False, float_format=fmt)), "",
        "By year (2026 is partial; the newest reports have had less time to lead to an arrest, so the label is "
        "arrest status at extraction, 2026-11-05):", "", block(by_year.to_string(index=False, float_format=fmt)), "",
        "By police district:", "", block(by_district.to_string(index=False, float_format=fmt)), ""]
OUT.write_text("\n".join(out), encoding="utf-8")
log(f"Wrote {OUT.relative_to(ROOT)}")
