"""Transformation stage: F1 before vs after (all groups, and each group alone).

Run from the repo root (needs data/crimes_integrated.csv and data/test_ids.csv):

    python -B src/run_transformation.py

Writes results/transformation/transformation_results.md and results/transformation/features.txt,
and adds a "Transformation" row to results/improvement_table.csv
(baseline_f1 = the untouched baseline computed in THIS run, new_f1 = cleaned + transformed).

Every F1 uses evaluate() from split_and_score.py (same model, same saved test rows, binary
F1 with Arrest=True). Transformations run on the output of the cleaning stage (all six steps).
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
    evaluate, load_integrated, load_split,
)

EXPECTED_TEST_ROWS = 323_601
EXPECTED_BASE_FEATURES = 23

LABEL = {
    "time_features": "T1. Time features from Date",
    "codes_as_categories": "T2. Codes as categories",
    "high_cardinality_encoding": "T3. Target + frequency encoding (IUCR, Description, Block, Beat)",
    "derived_features": "T4. Derived features",
    "log_and_scale": "Check: + log1p and StandardScaler",
    "cyclical_time": "Check: + sin/cos of hour, weekday, month",
}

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


def select_features(train_df, columns):
    """Same rule as run_baseline.py / run_cleaning.py."""
    candidates = [c for c in columns if c not in NEVER_FEATURES]
    too_many = {c: train_df[c].nunique() for c in candidates
                if (is_object_dtype(train_df[c]) or is_string_dtype(train_df[c]))
                and train_df[c].nunique() > MAX_CATEGORIES}
    return [c for c in candidates if c not in too_many], too_many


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
configs = {"baseline": None, "cleaned": []}
configs.update({g: [g] for g in T.GROUPS})
configs["all"] = list(T.GROUPS)
configs.update({g: T.GROUPS + [g] for g in T.CHECK_GROUPS})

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
check("time features match an independent datetime.strptime parse (2,000 test rows)",
      (test_t.loc[sample, expected.columns].astype(int) == expected).all().all())

orig = pd.to_numeric(test_c["District"])
check("codes_as_categories keeps every code (District '10' <-> 10)",
      (test_t["District"].astype(float) == orig).fillna(orig.isna()).all())

enc = info["high_cardinality_encoder"]
X_train_labels = T._as_labels(train_c, enc.columns)
full_fit = enc.encoder_.transform(X_train_labels)
oof = train_t[[T.TE_PREFIX + c for c in enc.columns]].to_numpy()
share_diff = float((~np.isclose(oof, full_fit)).mean())
check("train target encodings are out-of-fold (differ from the full-train fit)", share_diff > 0.5,
      f"({share_diff:.1%} of train values differ)")

shuffled = test_c.copy()
shuffled[TARGET] = np.random.default_rng(0).permutation(shuffled[TARGET].to_numpy())
_, test_shuf, _, _ = T.transform(train_c, shuffled, base_features, groups=T.GROUPS)
check("test features are identical when test labels are shuffled (test labels never read)",
      test_shuf[features].equals(test_t[features]))
_train2, _test2, _, _ = T.transform(train_c, test_c, base_features, groups=T.GROUPS)
check("transformation is deterministic (second run gives identical train and test features)",
      _train2[features].equals(train_t[features]) and _test2[features].equals(test_t[features]))
del _train2, _test2, test_shuf, shuffled

counts = train_c["Block"].astype("string").fillna(T.MISSING).value_counts()
check("frequency counts come from train only",
      (test_t["freq_Block"] == test_c["Block"].astype("string").fillna(T.MISSING).map(counts)
       .fillna(0).astype("int64")).all())

if not all(ok for _, ok, _ in checks):
    log("VERIFICATION FAILED; not writing results.")
    raise SystemExit(1)

# ============================================================ outputs
args.out_dir.mkdir(parents=True, exist_ok=True)
(args.out_dir / "features.txt").write_text("\n".join(features) + "\n", encoding="utf-8")

table = pd.read_csv(args.table) if args.table.exists() else pd.DataFrame(
    columns=["step", "baseline_f1", "new_f1", "delta"])
table = table[table["step"] != "Transformation"]
table = pd.concat([table, pd.DataFrame([{"step": "Transformation", "baseline_f1": f1["baseline"],
                                         "new_f1": f1["all"], "delta": f1["all"] - f1["baseline"]}])],
                  ignore_index=True)
args.table.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(args.table, index=False)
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

add("## F1 (Arrest=True, test set)", "")
rows = [("Baseline (raw data, no preparation)", "baseline"), ("Cleaned only (input to this stage)", "cleaned")]
rows += [(f"Cleaned + only {LABEL[g]}", g) for g in T.GROUPS]
rows += [("Cleaned + all of T1-T4 (Transformation)", "all")]
rows += [(f"{LABEL[g]} (on top of T1-T4)", g) for g in T.CHECK_GROUPS]
f1_table = pd.DataFrame([{"run": label, "features": n_features[k], "F1": f1[k],
                          "vs baseline": f1[k] - f1["baseline"], "vs cleaned": f1[k] - f1["cleaned"]}
                         for label, k in rows])
add(block(f1_table.to_string(index=False, formatters={
    "F1": "{:.4f}".format, "vs baseline": "{:+.4f}".format, "vs cleaned": "{:+.4f}".format})), "")
add(f"Transformation: baseline F1 {f1['baseline']:.4f} -> {f1['all']:.4f} "
    f"(**{f1['all'] - f1['baseline']:+.4f}**); against the cleaned data it is "
    f"{f1['all'] - f1['cleaned']:+.4f}.", "")
d_scale = f1["log_and_scale"] - f1["all"]
add(f"Log + scaling changes F1 by {d_scale:+.6f} against T1-T4. HistGradientBoosting puts each feature "
    "into quantile bins, and a monotonic transform keeps every value in the same bin, so the model "
    "cannot see the difference. Scaling and log transforms are left out of the final pipeline.", "")
d_cyc = f1["cyclical_time"] - f1["all"]
add(f"sin/cos time features change F1 by {d_cyc:+.4f}. A tree can already split hour or month anywhere, "
    "so they add little; they are left out to keep the feature set small.", "")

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
for g in T.GROUPS:
    cols = info["added"].get(g) or info["replaced"].get(g)
    verb = "added" if g in info["added"] else "converted to categories"
    add(f"- **{LABEL[g]}**: {verb}: {', '.join(cols)}")
add("", f"Final feature list ({len(features)}): see `features.txt`. "
    f"Baseline features kept: {len(base_features)}; new columns: {len(features) - len(base_features)}.", "")
if too_many:
    add(f"The baseline drops these text columns for having > {MAX_CATEGORIES} categories: "
        f"{', '.join(f'{c} ({n:,})' for c, n in too_many.items())}. T1 recovers Date and T3 recovers "
        "IUCR, Description and Block; hour_lst repeats the hour of Date and stays out.", "")

add("## Examples (test rows, before -> after)", "")
ex = test_c.sample(min(4, len(test_c)), random_state=1).index
add("T1, time features:", "", block(test_t.loc[ex, ["Date"] + T.TIME_FEATURES]), "")
add("T2, codes as categories (dtype before -> after):", "",
    block(pd.DataFrame({"before": test_c[T.CODE_COLUMNS].dtypes.astype(str),
                        "after": test_t[T.CODE_COLUMNS].dtypes.astype(str)})), "",
    block(pd.concat([test_c.loc[ex, T.CODE_COLUMNS].add_suffix(" (before)"),
                     test_t.loc[ex, T.CODE_COLUMNS].add_suffix(" (after)")], axis=1)), "")
te_cols = [c for c in features if c.startswith((T.TE_PREFIX, T.FREQ_PREFIX))]
add("T3, encodings (te_ = smoothed arrest rate of that value in train, out-of-fold for train rows; "
    "freq_ = rows with that value in train):", "",
    block(test_t.loc[ex, ["IUCR", "Description", "Block", "Beat"] + te_cols].T), "")
top = (train_t.groupby("IUCR", dropna=False)
       .agg(rows=("te_IUCR", "size"), arrest_rate=(TARGET, "mean"), te_IUCR=("te_IUCR", "mean"))
       .sort_values("rows", ascending=False).head(8))
add("Sanity check: for common IUCR codes the encoding is close to the train arrest rate:", "",
    block(top.to_string(float_format=lambda v: f"{v:.4f}")), "")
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
