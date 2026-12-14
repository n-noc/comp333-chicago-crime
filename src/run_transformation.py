"""Transformation stage: test F1 for baseline, cleaned, and cleaned + transformed.

Run from the repo root (needs data/crimes_integrated.csv and data/test_ids.csv):

    python -B src/run_transformation.py

Writes results/transformation/transformation_results.md and results/transformation/features.txt,
and adds a "Transformation" row to results/improvement_table.csv
(baseline_f1 = the untouched baseline computed in THIS run, new_f1 = cleaned + transformed).

Every F1 uses evaluate() from split_and_score.py (same model, same saved test rows, binary
F1 with Arrest=True). Transformations run on the output of the cleaning stage (all six steps).

Only three runs touch the test set: baseline, cleaned, and cleaned + transformation.FINAL_GROUPS.
Which groups are in FINAL_GROUPS was decided on a validation split of the training rows by
src/transformation_llm_checks.py, which also scores each group alone and the check groups.
"""
import argparse
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from pandas.api.types import is_object_dtype, is_string_dtype

import cleaning
import transformation as T
from split_and_score import (
    ID_COL, INTEGRATED_CSV, MAX_CATEGORIES, NEVER_FEATURES, ROOT, TARGET, TEST_IDS_CSV,
    evaluate, load_integrated, load_split, select_features,
)

EXPECTED_TEST_ROWS = 323_601
EXPECTED_BASE_FEATURES = 23

LABEL = T.GROUP_LABELS

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", type=Path, default=INTEGRATED_CSV)
ap.add_argument("--test-ids", type=Path, default=TEST_IDS_CSV)
ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "transformation")
ap.add_argument("--table", type=Path, default=ROOT / "results" / "improvement_table.csv")
ap.add_argument("--seeds", default="0,1,2",
                help="extra model seeds for the noise check, comma-separated; '' to skip")
args = ap.parse_args()
REAL_DATA = args.data.resolve() == INTEGRATED_CSV.resolve()
SEEDS = [int(s) for s in args.seeds.split(",") if s.strip()]


def log(msg):
    print(msg, flush=True)


def timed_f1(label, train_df, test_df, features, seed=42):
    t0 = time.time()
    f1 = evaluate(train_df, test_df, features, seed=seed)
    log(f"  {label} (seed {seed}): F1 = {f1:.4f}  ({time.time() - t0:.0f}s, {len(features)} features)")
    return f1


def block(x):
    return "```\n" + (x if isinstance(x, str) else x.to_string()) + "\n```"


# ============================================================ load, split, clean
log("Loading data ...")
df = load_integrated(args.data)
train_df, test_df = load_split(df, args.test_ids)
base_features, too_many = select_features(train_df, df.columns)
test_ids_saved = pd.read_csv(args.test_ids)["id"].astype(str)
if REAL_DATA:
    if len(base_features) != EXPECTED_BASE_FEATURES:
        raise SystemExit(f"Expected {EXPECTED_BASE_FEATURES} baseline features, got {base_features}")
    if len(test_df) != EXPECTED_TEST_ROWS:
        raise SystemExit(f"Expected {EXPECTED_TEST_ROWS:,} test rows, got {len(test_df):,}")
log(f"Train {len(train_df):,} rows, test {len(test_df):,} rows, {len(base_features)} baseline features")

cleaning.check_sexual_assault_iucr(df)
train_c, test_c, _ = cleaning.clean(train_df, test_df)
log(f"Cleaned: train {len(train_c):,} rows, test {len(test_c):,} rows")

# ============================================================ F1 runs
configs = {"baseline": None, "cleaned": [], "all": list(T.FINAL_GROUPS)}
log(f"Final groups (chosen on validation): {T.FINAL_GROUPS}")

f1, n_features, final = {}, {}, None
for name, groups in configs.items():
    log(f"Run: {name}")
    if groups is None:
        tr, te, feats = train_df, test_df, base_features
    elif not groups:
        tr, te, feats = train_c, test_c, base_features
    else:
        tr, te, feats, info = T.transform(train_c, test_c, base_features, groups=groups)
    f1[name] = timed_f1(name, tr, te, feats)
    n_features[name] = len(feats)
    if name == "all":
        final = (tr, te, feats, info)
    del tr, te

train_t, test_t, features, info = final
noise = {"cleaned": [], "all": []}
for seed in SEEDS:
    noise["cleaned"].append(timed_f1("cleaned", train_c, test_c, base_features, seed))
    noise["all"].append(timed_f1("all", train_t, test_t, features, seed))

# ============================================================ verification
log("Verifying ...")
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    log(f"  [{'OK' if ok else 'FAIL'}] {name} {detail}")


check("test row count unchanged by transformation", len(test_t) == len(test_c) == len(test_ids_saved),
      f"({len(test_t):,})")
check("test IDs identical to the saved split", set(test_t[ID_COL].astype(str)) == set(test_ids_saved))
check("test row order and labels unchanged",
      test_t[ID_COL].equals(test_df[ID_COL]) and test_t[TARGET].equals(test_df[TARGET]))
check("no never-feature (target, IDs, Updated On) used", not set(features) & set(NEVER_FEATURES))
check(f"every text feature has <= {MAX_CATEGORIES} categories in train",
      all(train_t[c].nunique() <= MAX_CATEGORIES for c in features
          if is_object_dtype(train_t[c]) or is_string_dtype(train_t[c])))

FG = T.FINAL_GROUPS
# Time features vs an independent parse with the standard library.
sample = test_c.sample(min(2000, len(test_c)), random_state=0).index
parsed = [datetime.strptime(s, T.DATE_FORMAT) for s in test_c.loc[sample, "Date"]]
expected = pd.DataFrame({
    "hour": [d.hour for d in parsed], "day_of_week": [d.weekday() for d in parsed],
    "month": [d.month for d in parsed], "day_of_month": [d.day for d in parsed],
    "is_weekend": [int(d.weekday() >= 5) for d in parsed],
    "time_exact_midnight": [int((d.hour, d.minute, d.second) == (0, 0, 0)) for d in parsed],
    "time_exact_noon": [int((d.hour, d.minute, d.second) == (12, 0, 0)) for d in parsed],
}, index=sample)
if "time_features" in FG:
    check("time features match an independent datetime.strptime parse (2,000 test rows)",
          (test_t.loc[sample, expected.columns].astype(int) == expected).all().all())

orig = pd.to_numeric(test_c["District"])
if "codes_as_categories" in FG:
    check("codes_as_categories keeps every code (District '10' <-> 10)",
          (test_t["District"].astype(float) == orig).fillna(orig.isna()).all())

enc = info.get("high_cardinality_encoder")
if enc is not None:
    full_fit = enc.encoder_.transform(T._as_labels(train_c, enc.columns))
    oof = train_t[[T.TE_PREFIX + c for c in enc.columns]].to_numpy()
    share_diff = float((~np.isclose(oof, full_fit)).mean())
    check("train target encodings are out-of-fold (differ from the full-train fit)", share_diff > 0.5,
          f"({share_diff:.1%} of train values differ)")

shuffled = test_c.copy()
shuffled[TARGET] = np.random.default_rng(0).permutation(shuffled[TARGET].to_numpy())
_, test_shuf, _, _ = T.transform(train_c, shuffled, base_features, groups=FG)
check("test features are identical when test labels are shuffled (test labels never read)",
      test_shuf[features].equals(test_t[features]))
_train2, _test2, _, _ = T.transform(train_c, test_c, base_features, groups=FG)
check("transformation is deterministic (second run gives identical train and test features)",
      _train2[features].equals(train_t[features]) and _test2[features].equals(test_t[features]))
del _train2, _test2, test_shuf, shuffled

if enc is not None:
    counts = train_c["Block"].astype("string").fillna(T.MISSING).value_counts()
    check("frequency counts come from train only",
          (test_t["freq_Block"] == test_c["Block"].astype("string").fillna(T.MISSING).map(counts)
           .fillna(0).astype("int64")).all())

if "iucr_category" in FG:
    top = set(train_c["IUCR"].astype("string").value_counts().head(T.TOP_K).index)
    want = test_c["IUCR"].astype("string").map(lambda v: v if v in top else T.OTHER, na_action="ignore")
    check("IUCR categories come from train only (254 most frequent training codes, rest OTHER)",
          test_t["IUCR_cat"].astype("string").equals(want.astype("string"))
          and train_t["IUCR_cat"].nunique() <= MAX_CATEGORIES)

if not all(ok for _, ok, _ in checks):
    log("VERIFICATION FAILED; not writing results.")
    raise SystemExit(1)

# ============================================================ outputs
args.out_dir.mkdir(parents=True, exist_ok=True)
(args.out_dir / "features.txt").write_text("\n".join(features) + "\n", encoding="utf-8")

# Edit the CSV as text so other stages' rows keep their exact digits.
lines = args.table.read_text(encoding="utf-8").splitlines() if args.table.exists() else []
lines = [ln for ln in lines if ln and not ln.startswith("Transformation,")] or ["step,baseline_f1,new_f1,delta"]
b, n = float(f1['baseline']), float(f1['all'])
lines.append(f"Transformation,{b!r},{n!r},{n - b!r}")
args.table.parent.mkdir(parents=True, exist_ok=True)
args.table.write_text("\n".join(lines) + "\n", encoding="utf-8")
log(f"Updated {args.table}")

out = []
add = lambda *parts: out.extend(parts)
add("# Transformation results: before vs after", "",
    "Generated by `python -B src/run_transformation.py`. Model and scoring are the baseline's "
    "(`evaluate()` in `split_and_score.py`, saved test split `data/test_ids.csv`, binary F1 with "
    "Arrest=True). Every transformed run starts from the cleaned data (all six cleaning steps). "
    "Anything fitted (target encoding, frequency counts, scaler) is fitted on the training rows only.", "")
if not REAL_DATA:
    add(f"**Not the real data** (`{args.data}`): the numbers below only show that the code runs.", "")

add("## F1 (Arrest=True, test set)", "",
    "Which groups to keep, each group alone, the check groups and the LLMs' suggestions were all "
    "decided on a validation split of the training rows (`llm_checks.md`). The test set is used only "
    "for these three runs.", "")
final_label = "Cleaned + " + ", ".join(LABEL[g].split(".")[0] for g in T.FINAL_GROUPS) + " (Transformation)"
rows = [("Baseline (raw data, no preparation)", "baseline"), ("Cleaned only (input to this stage)", "cleaned"),
        (final_label, "all")]
f1_table = pd.DataFrame([{"run": label, "features": n_features[k], "F1": f1[k],
                          "vs baseline": f1[k] - f1["baseline"], "vs cleaned": f1[k] - f1["cleaned"]}
                         for label, k in rows])
add(block(f1_table.to_string(index=False, formatters={
    "F1": "{:.4f}".format, "vs baseline": "{:+.4f}".format, "vs cleaned": "{:+.4f}".format})), "")
add(f"Transformation: baseline F1 {f1['baseline']:.4f} -> {f1['all']:.4f} "
    f"(**{f1['all'] - f1['baseline']:+.4f}**); against the cleaned data it is "
    f"{f1['all'] - f1['cleaned']:+.4f}.", "")

if SEEDS:
    add("## Model-seed noise", "",
        f"The same two runs refitted with model seeds {SEEDS} (the split never changes):", "")
    nz = pd.DataFrame({"seed": SEEDS, "cleaned": noise["cleaned"], "transformed": noise["all"]})
    nz["delta"] = nz["transformed"] - nz["cleaned"]
    add(block(nz.to_string(index=False, float_format=lambda v: f"{v:.4f}")), "",
        f"Mean delta {nz['delta'].mean():+.4f}, standard deviation {nz['delta'].std(ddof=1) if len(nz) > 1 else 0:.4f}. "
        "If every seed shows the same sign and the delta is many times the spread, "
        "the improvement is not seed noise.", "")

add("## What each group adds or changes", "")
for g in T.FINAL_GROUPS:
    if g in info["added"]:
        text = "added: " + ", ".join(info["added"][g])
        if g in info["replaced"]:
            text += "; no longer a feature: " + ", ".join(info["replaced"][g])
    else:
        text = "converted to categories: " + ", ".join(info["replaced"][g])
    add(f"- **{LABEL[g]}**: {text}")
add("", f"Final feature list ({len(features)}): see `features.txt`. "
    f"Baseline features kept: {len(base_features)}; new columns: {len(features) - len(base_features)}.", "")
if too_many:
    add(f"The baseline drops these text columns for having > {MAX_CATEGORIES} categories: "
        f"{', '.join(f'{c} ({n:,})' for c, n in too_many.items())}. T1 uses Date and T3 uses "
        "IUCR, Description and Block; hour_lst repeats the hour of Date and stays out.", "")

add("## Examples (test rows, before -> after)", "")
ex = test_c.sample(min(4, len(test_c)), random_state=1).index
if "time_features" in FG:
    add("T1, time features:", "", block(test_t.loc[ex, ["Date"] + T.TIME_FEATURES]), "")
if "codes_as_categories" in FG:
    add("T2, codes as categories (dtype before -> after):", "",
        block(pd.DataFrame({"before": test_c[T.CODE_COLUMNS].dtypes.astype(str),
                            "after": test_t[T.CODE_COLUMNS].dtypes.astype(str)})), "",
        block(pd.concat([test_c.loc[ex, T.CODE_COLUMNS].add_suffix(" (before)"),
                         test_t.loc[ex, T.CODE_COLUMNS].add_suffix(" (after)")], axis=1)), "")
te_cols = [c for c in features if c.startswith((T.TE_PREFIX, T.FREQ_PREFIX))]
if enc is not None:
    add("T3, encodings (te_ = smoothed arrest rate of that value in train, out-of-fold for train rows; "
        "freq_ = rows with that value in train):", "",
        block(test_t.loc[ex, ["IUCR", "Description", "Block", "Beat"] + te_cols].T), "")
    top = (train_t.groupby("IUCR", dropna=False)
           .agg(rows=("te_IUCR", "size"), arrest_rate=(TARGET, "mean"), te_IUCR=("te_IUCR", "mean"))
           .sort_values("rows", ascending=False).head(8))
    add("Sanity check: for common IUCR codes the encoding is close to the train arrest rate:", "",
        block(top.to_string(float_format=lambda v: f"{v:.4f}")), "")
if "iucr_category" in FG:
    cats = train_t["IUCR_cat"]
    add(f"L1, IUCR as a category: {cats.nunique()} categories (the 254 most frequent training codes + "
        f"{T.OTHER}); {(cats == T.OTHER).mean():.2%} of training rows and "
        f"{(test_t['IUCR_cat'] == T.OTHER).mean():.2%} of test rows are {T.OTHER}.", "",
        block(test_t.loc[ex, ["IUCR", "IUCR_cat", "freq_IUCR"]].T), "")
if "derived_features" in FG:
    add("T4, derived features:", "",
        block(test_t.loc[ex, ["District", "nearest_station_district", "dist_own_station_km",
                              "dist_nearest_station_km", "Latitude", "Longitude", "Block"]
                         + T.DERIVED_FEATURES].T), "")

add("## Verification", "",
    block("\n".join(f"[{'OK' if ok else 'FAIL'}] {n} {d}".rstrip() for n, ok, d in checks)), "")
add("## Environment", "",
    block("\n".join([f"python  {sys.version.split()[0]}", f"pandas  {pd.__version__}",
                     f"numpy   {np.__version__}", f"sklearn {sklearn.__version__}",
                     f"platform {platform.platform()}"])), "")

report = args.out_dir / "transformation_results.md"
report.write_text("\n".join(out), encoding="utf-8")
log(f"Wrote {report}")
log(f"Baseline {f1['baseline']:.4f}  Cleaned {f1['cleaned']:.4f}  Transformed {f1['all']:.4f}  "
    f"delta vs baseline {f1['all'] - f1['baseline']:+.4f}")
