"""Cleaning stage: baseline F1 vs cleaned F1 (all steps, and each step alone).

Run from the repo root:  python -B src/run_cleaning.py
Writes results/cleaning/cleaning_results.md and rewrites BOTH the "Baseline" and "Cleaning"
rows of results/improvement_table.csv from this run (baseline_f1 = the baseline computed in THIS run).
Every F1 uses the same 23 features and evaluate() from split_and_score.py.
"""
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn

import cleaning
from split_and_score import (
    MAX_CATEGORIES, ROOT, TARGET, TEST_IDS_CSV, ID_COL,
    evaluate, load_integrated, load_split, select_features,
)

RESULTS_CSV = ROOT / "results" / "improvement_table.csv"
REPORT = ROOT / "results" / "cleaning" / "cleaning_results.md"
EXPECTED_TEST_ROWS = 323_601
EXPECTED_FEATURES = 23

# Columns each value step may change; used to prove nothing else was touched.
STEP_COLUMNS = {
    "rename_sexual_assault": ["Primary Type"],
    "normalize_location_description": ["Location Description"],
    "null_bad_coordinates": cleaning.COORD_COLUMNS,
    "ward_zero_to_nan": ["Ward"],
    "null_weather_at_placeholder_times": cleaning.WEATHER_COLUMNS,
}
STEP_LABEL = {
    "rename_sexual_assault": "1. Rename CRIM SEXUAL ASSAULT",
    "normalize_location_description": "2. Normalize Location Description",
    "null_bad_coordinates": "3. Null bad coordinates",
    "ward_zero_to_nan": "4. Ward 0 -> NaN",
    "null_weather_at_placeholder_times": "5. Null weather at 00:00/12:00",
    "drop_train_cases_in_test": "6. Drop train Case Numbers in test",
}


def log(msg):
    print(msg, flush=True)


def timed_f1(label, train_df, test_df, features):
    t0 = time.time()
    f1 = evaluate(train_df, test_df, features)
    log(f"  {label}: F1 = {f1:.4f}  ({time.time() - t0:.0f}s)")
    return f1


def block(x):
    return "```\n" + (x if isinstance(x, str) else x.to_string()) + "\n```"


def before_after(orig, cleaned, mask, cols, n=3):
    """n example rows (before and after) for rows where mask is True."""
    idx = mask[mask].index[:n]
    if len(idx) == 0:
        return "(no rows)"
    cols = list(dict.fromkeys(["ID"] + cols))
    b, a = orig.loc[idx, cols].copy(), cleaned.loc[idx, cols].copy()
    b.insert(0, "when", "before")
    a.insert(0, "when", "after")
    return block(pd.concat([b, a]).sort_index(kind="stable"))


# ============================================================ load + baseline
log("Loading data ...")
df = load_integrated()
train_df, test_df = load_split(df)
features, too_many = select_features(train_df, df.columns)
if len(features) != EXPECTED_FEATURES:
    raise SystemExit(f"Expected {EXPECTED_FEATURES} features, got {len(features)}: {features}")
test_ids_saved = pd.read_csv(TEST_IDS_CSV)["id"].astype(df[ID_COL].dtype)
if len(test_df) != EXPECTED_TEST_ROWS or len(test_ids_saved) != EXPECTED_TEST_ROWS:
    raise SystemExit(f"Expected {EXPECTED_TEST_ROWS:,} test rows, got {len(test_df):,}")
log(f"Train {len(train_df):,} rows, test {len(test_df):,} rows, {len(features)} features")

# Step 1 safety check, on the whole table: stop if the two names are different offences.
old_iucr, new_iucr = cleaning.check_sexual_assault_iucr(df)
log(f"IUCR check passed: all {len(old_iucr)} IUCR codes of {cleaning.OLD_SEXUAL_ASSAULT!r} "
    f"also appear under {cleaning.NEW_SEXUAL_ASSAULT!r}")

log("Baseline:")
baseline_f1 = timed_f1("baseline", train_df, test_df, features)

# ============================================================ each step alone
single_f1, single_train, single_test, single_masks = {}, {}, {}, {}
for step in cleaning.STEPS:
    log(f"Step alone: {step}")
    tr, te, masks = cleaning.clean(train_df, test_df, steps=[step])
    single_masks[step] = masks[step]
    single_train[step], single_test[step] = tr, te
    single_f1[step] = timed_f1(step, tr, te, features)

# ============================================================ all steps
log("All steps:")
train_clean, test_clean, masks = cleaning.clean(train_df, test_df)
clean_f1 = timed_f1("cleaned (all 6 steps)", train_clean, test_clean, features)

# ============================================================ verification
log("Verifying ...")
checks = []


def check(name, ok, detail=""):
    checks.append((name, bool(ok), detail))
    log(f"  [{'OK' if ok else 'FAIL'}] {name} {detail}")


check("test has 323,601 rows", len(test_clean) == EXPECTED_TEST_ROWS, f"(got {len(test_clean):,})")
check("test IDs identical to data/test_ids.csv (same set, same count)",
      set(test_clean[ID_COL]) == set(test_ids_saved) and test_clean[ID_COL].is_unique)
check("test row order unchanged", test_clean[ID_COL].equals(test_df[ID_COL]))
check("test labels unchanged", test_clean[TARGET].equals(test_df[TARGET]))
check("columns unchanged (names and order)", list(train_clean.columns) == list(df.columns)
      and list(test_clean.columns) == list(df.columns))
features_after, too_many_after = select_features(train_clean, train_clean.columns)
check("feature list unchanged", features_after == features and len(features) == EXPECTED_FEATURES,
      f"({len(features)} features)")
touched = sorted({c for cols in STEP_COLUMNS.values() for c in cols})
untouched = [c for c in df.columns if c not in touched]
check("test: columns outside the steps are identical",
      all(test_clean[c].equals(test_df[c]) for c in untouched))
check("train: columns outside the steps are identical on kept rows",
      all(train_clean[c].equals(train_df.loc[train_clean.index, c]) for c in untouched))
check("no Case Number shared between cleaned train and test",
      not (set(train_clean["Case Number"].dropna()) & set(test_clean["Case Number"].dropna())))
dropped_n = int(masks["drop_train_cases_in_test"]["train"].sum())
check("only step 6 removes rows; train lost exactly the dropped rows",
      len(train_clean) == len(train_df) - dropped_n and train_clean.index.isin(train_df.index).all())
check("single-step runs also leave test at 323,601 rows with the same IDs",
      all(len(t) == EXPECTED_TEST_ROWS and t[ID_COL].equals(test_df[ID_COL]) for t in single_test.values()))
if not all(ok for _, ok, _ in checks):
    log("VERIFICATION FAILED; not writing results.")
    raise SystemExit(1)

# ============================================================ improvement table
table = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame(
    columns=["step", "baseline_f1", "new_f1", "delta"])
old_baseline = table.loc[table["step"] == "Baseline", "new_f1"]
table = table[~table["step"].isin(["Baseline", "Cleaning"])]      # drop both, rewrite both from this run
table = pd.concat([pd.DataFrame([{"step": "Baseline", "baseline_f1": baseline_f1, "new_f1": baseline_f1, "delta": 0.0}]),
                   table,
                   pd.DataFrame([{"step": "Cleaning", "baseline_f1": baseline_f1,
                                  "new_f1": clean_f1, "delta": clean_f1 - baseline_f1}])],
                  ignore_index=True)
table.to_csv(RESULTS_CSV, index=False)
log(f"Updated {RESULTS_CSV.relative_to(ROOT)}")

# ============================================================ report
out = []
add = lambda *parts: out.extend(parts)
add("# Cleaning results: before vs after",
    "",
    "Generated by `python -B src/run_cleaning.py`. Model, features and scoring are the baseline's: "
    f"`evaluate()` from `split_and_score.py`, the same {len(features)} features, the saved test split "
    "(`data/test_ids.csv`). Nothing is fitted in any cleaning step.",
    "",
    "Steps 1-5 are value rules applied identically to train and test. Step 6 only drops TRAIN rows. "
    "Test rows are never dropped, and the Arrest column is not read by any step.",
    "")

add("## F1 (Arrest=True, on the test set)", "")
rows = [{"run": "Baseline (no cleaning)", "F1": baseline_f1, "delta vs baseline": 0.0}]
for s in cleaning.STEPS:
    rows.append({"run": f"Only {STEP_LABEL[s]}", "F1": single_f1[s], "delta vs baseline": single_f1[s] - baseline_f1})
rows.append({"run": "All 6 steps (Cleaning)", "F1": clean_f1, "delta vs baseline": clean_f1 - baseline_f1})
f1_table = pd.DataFrame(rows)
add(block(f1_table.to_string(index=False, float_format=lambda v: f"{v:+.4f}" if abs(v) < 0.05 else f"{v:.4f}")), "")
add("Read the deltas with care: there is one model fit per row (fixed `random_state=42`), no repeated "
    "runs, and HistGradientBoosting early stopping uses an internal random validation split that shifts "
    "when the training rows change. Deltas of a few thousandths are within what that alone can cause, so "
    "treat only large, consistent differences as real. Steps 1 and 2 mostly relabel categories "
    "(see below) and are not expected to move F1.")
if len(old_baseline):
    add("")
    add(f"`results/improvement_table.csv` had a Baseline row with F1 = {old_baseline.iloc[0]:.4f} before this run "
        f"(this run's baseline: {baseline_f1:.4f}, difference {baseline_f1 - old_baseline.iloc[0]:+.4f}). "
        "This run rewrote both the Baseline and the Cleaning rows from this run's baseline, so they are comparable."
        + (" The difference is not caused by cleaning (this baseline uses uncleaned data); a likely cause is a "
           "different library version (see Environment), but that was not checked."
           if round(baseline_f1, 4) != round(float(old_baseline.iloc[0]), 4) else ""))
add("")

add("## Rows changed per step", "")
n_rows = []
for s in cleaning.STEPS:
    m = masks[s]
    n_rows.append({
        "step": STEP_LABEL[s],
        "train": int(m["train"].sum()),
        "test": 0 if m["test"] is None else int(m["test"].sum()),
        "kind": "rows dropped" if s == "drop_train_cases_in_test" else "rows with a value changed",
    })
add(block(pd.DataFrame(n_rows).to_string(index=False)), "")
add(f"Train: {len(train_df):,} -> {len(train_clean):,} rows "
    f"(arrest rate {100 * train_df[TARGET].mean():.3f}% -> {100 * train_clean[TARGET].mean():.3f}%). "
    f"Test: {len(test_df):,} -> {len(test_clean):,} rows (unchanged). Columns: {df.shape[1]} -> {train_clean.shape[1]}.", "")

add("## Step details and example rows", "")

add(f"### {STEP_LABEL['rename_sexual_assault']}", "",
    f"Safety check (full table): all {len(old_iucr)} IUCR codes used by the old name "
    f"({', '.join(old_iucr)}) also appear under the new name, and both use FBI code 02, so they are the same offence.", "",
    before_after(train_df, train_clean, masks["rename_sexual_assault"]["train"],
                 ["Primary Type", "IUCR", "FBI Code", "Year"]), "")

add(f"### {STEP_LABEL['normalize_location_description']}", "",
    "Rule: single spaces, trimmed, no spaces around `/` or `-`, plus 11 hand-mapped same-place pairs (below). 'OTHER' and 'OTHER (SPECIFY)' are untouched.", "")
vc = df["Location Description"].value_counts()
mapping = pd.Series({v: cleaning.normalize_location_text(v) for v in vc.index})
variants = pd.DataFrame({"raw": vc.index, "normalized": mapping[vc.index].to_numpy(), "rows": vc.to_numpy()})
variants["n_variants"] = variants.groupby("normalized")["raw"].transform("size")
variants["rank"] = variants.groupby("normalized")["rows"].rank(ascending=False, method="first")
merged_rows = int(variants.loc[(variants["n_variants"] > 1) & (variants["rank"] > 1), "rows"].sum())
changed_values = variants[variants["raw"] != variants["normalized"]]
all_maps = changed_values.sort_values("raw")[["raw", "normalized", "rows"]]
hand_maps = variants[variants["normalized"].isin(cleaning.LOCATION_PAIRS.values())
                     & (variants["n_variants"] > 1)].sort_values(["normalized", "rows"], ascending=[True, False])
log(f"Location Description: {len(all_maps)} values change; every mapping (raw -> normalized, rows in full table):")
for _, r in all_maps.iterrows():
    log(f"    {r['raw']!r} -> {r['normalized']!r}  ({r['rows']:,})")
add(f"Distinct values: {len(vc)} -> {variants['normalized'].nunique()}. "
    f"{int(changed_values['rows'].sum()):,} rows (full table) get a new string, but most are just the majority spelling "
    f"relabelled (e.g. 'HOTEL / MOTEL'). Only {merged_rows:,} rows were in a rarer spelling that now joins another "
    "category; those are the rows where the model's view actually changes.", "",
    "Spellings that were relabelled onto a spelling that already existed (full table; the surviving spelling is the 'normalized' column):", "",
    block(changed_values[changed_values["n_variants"] > 1].sort_values(["normalized", "rows"], ascending=[True, False])
          [["raw", "normalized", "rows"]]), "",
    "Hand-mapped same-place pairs (`cleaning.LOCATION_PAIRS`, from results/cleaning/audit.md section 4f); "
    "every spelling that now shares a category with another (full table):", "",
    block(hand_maps[["raw", "normalized", "rows"]]), "",
    f"Every value that changed ({len(all_maps)}):", "",
    block(all_maps), "",
    "Example rows:", "",
    before_after(train_df, train_clean, masks["normalize_location_description"]["train"],
                 ["Location Description"]), "")

add(f"### {STEP_LABEL['null_bad_coordinates']}", "",
    f"Outside lat {cleaning.LAT_RANGE[0]}-{cleaning.LAT_RANGE[1]} / lon {cleaning.LON_RANGE[0]} to {cleaning.LON_RANGE[1]}, "
    f"or dist_own_station_km > {cleaning.MAX_OWN_STATION_KM:g}. Set {', '.join(cleaning.COORD_COLUMNS)} to NaN; rows kept.", "")
m3 = masks["null_bad_coordinates"]
for name, o, c, m in [("train", train_df, train_clean, m3["train"]), ("test", test_df, test_clean, m3["test"])]:
    add(f"{name}: {int(m.sum())} rows", "",
        before_after(o, c, m, ["Block", "Latitude", "Longitude", "dist_own_station_km", "dist_nearest_station_km",
                               "nearest_station_district"], n=5), "")

add(f"### {STEP_LABEL['ward_zero_to_nan']}", "",
    before_after(train_df, train_clean, masks["ward_zero_to_nan"]["train"],
                 ["Block", "Ward", "District", "Community Area"]), "")

add(f"### {STEP_LABEL['null_weather_at_placeholder_times']}", "")
m5 = masks["null_weather_at_placeholder_times"]
t_all = df["Date"].str[11:19]
add(f"Rows at exactly 00:00:00: {int((t_all == '00:00:00').sum()):,}; at exactly 12:00:00: {int((t_all == '12:00:00').sum()):,} "
    "(full table). The rows-changed count above is lower than their sum because rows whose weather was already "
    "missing have nothing to blank.", "",
    before_after(train_df, train_clean, m5["train"], ["Date", "hour_lst", "temp_c", "precip_mm"]), "")

add(f"### {STEP_LABEL['drop_train_cases_in_test']}", "")
m6 = masks["drop_train_cases_in_test"]["train"]
dropped = train_df.loc[m6]
test_ids_by_case = test_df.groupby("Case Number")[ID_COL].apply(lambda s: ", ".join(map(str, s)))
add(f"Dropped {len(dropped):,} train rows covering {dropped['Case Number'].nunique():,} Case Numbers that also occur in test. "
    f"Arrest rate of the dropped rows: {100 * dropped[TARGET].mean():.1f}%. Primary Type of dropped rows:", "",
    block(dropped["Primary Type"].value_counts()), "",
    "Example dropped train rows and the test row IDs they share a Case Number with:", "")
ex = dropped[["ID", "Case Number", "Primary Type", "Arrest"]].head(5).copy()
ex["test_IDs_with_same_case"] = ex["Case Number"].map(test_ids_by_case)
add(block(ex), "")

add("## Verification", "", block("\n".join(f"[{'OK' if ok else 'FAIL'}] {n} {d}".rstrip() for n, ok, d in checks)), "",
    f"Features ({len(features)}, unchanged): {', '.join(features)}", "")
if too_many:
    add(f"Excluded for > {MAX_CATEGORIES} categories (as in the baseline): {', '.join(too_many)}", "")

add("## Environment", "",
    block("\n".join([f"python  {sys.version.split()[0]}  ({sys.executable})", f"pandas  {pd.__version__}",
                     f"numpy   {np.__version__}", f"sklearn {sklearn.__version__}", f"platform {platform.platform()}"])), "")

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(out), encoding="utf-8")
log(f"Wrote {REPORT.relative_to(ROOT)}")
log(f"Baseline F1 {baseline_f1:.4f}   Cleaned F1 {clean_f1:.4f}   delta {clean_f1 - baseline_f1:+.4f}")
