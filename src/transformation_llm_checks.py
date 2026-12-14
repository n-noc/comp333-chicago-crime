"""Every transformation decision, made on a VALIDATION split (the test set is never used here).

Run from the repo root:  python -B src/transformation_llm_checks.py

The cleaned training rows are split with make_validation_split() from split_and_score.py
(stratified 80/20, seed 42) into a fitting part and a validation part; every encoder is fitted
on the fitting part only. Three parts, all scored with the shared evaluate():

  A. Our groups T1-T4: each alone on top of the cleaned data, and each left out of the full set.
     A group is kept only if, alone, it beats the cleaned data by more than model-seed noise.
     The kept groups must equal transformation.FINAL_GROUPS, or the script stops with an error.
  B. The two check groups (log + scaling, sin/cos time) on top of the kept groups.
  C. Every suggestion from the two LLMs that differs from ours, one change at a time on top of
     the kept groups. A suggestion is adopted only if it beats our set by more than the noise;
     an adopted one becomes a group in transformation.py, and the final groups are scored again.

Writes results/transformation/llm_checks.md.
"""
import sys
import time

import numpy as np
import pandas as pd

import cleaning
import transformation as T
from split_and_score import (ROOT, evaluate, load_integrated, load_split, make_validation_split,
                             select_features)

OUT = ROOT / "results" / "transformation" / "llm_checks.md"
OTHER = T.OTHER
LOOP_LAT, LOOP_LON = 41.8819, -87.6278       # from Claude's answer
NOISE_SEEDS = [0, 1, 2]


def log(msg):
    print(msg, flush=True)


def top_k(fit_s, val_s):
    """Most frequent 254 values in the fitting part; others -> OTHER, NaN stays NaN."""
    return T.top_categories(fit_s, val_s)


def placeholder(df):
    return (df["time_exact_midnight"] == 1) | (df["time_exact_noon"] == 1)


# ---------------------------------------------------------------- variants
# Each takes (fit, val, features) = our T1-T4 frames and returns new (fit, val, features).
def v_mask_hour(f, v, feats):
    for d in (f, v):
        d["hour"] = d["hour"].astype(float).mask(placeholder(d))
    return f, v, feats


def v_minute(f, v, feats):
    for d in (f, v):
        d["minute"] = T.parse_dates(d).dt.minute.astype(float).mask(placeholder(d))
    return f, v, feats + ["minute"]


def v_t_days(f, v, feats):
    for d in (f, v):
        d["t_days"] = (T.parse_dates(d).dt.normalize() - pd.Timestamp("2020-01-01")).dt.days
    return f, v, feats + ["t_days"]


def v_doy_for_month(f, v, feats):
    for d in (f, v):
        d["day_of_year"] = T.parse_dates(d).dt.dayofyear
    return f, v, [c for c in feats if c != "month"] + ["day_of_year"]


def v_hour_category(f, v, feats):
    for d in (f, v):
        d["hour"] = d["hour"].astype(str).astype(object)
    return f, v, feats


def _cat_instead_of_te(col):
    def fn(f, v, feats):
        f[col + "_cat"], v[col + "_cat"] = top_k(f[col], v[col])
        return f, v, [c for c in feats if c != T.TE_PREFIX + col] + [col + "_cat"]
    return fn


def v_drop_description(f, v, feats):
    return f, v, [c for c in feats if c not in ("te_Description", "freq_Description")]


def v_beat_category(f, v, feats):
    f["Beat"], v["Beat"] = top_k(f["Beat"], v["Beat"])
    return f, v, feats


def v_no_target_encoding(f, v, feats):
    feats = [c for c in feats if not c.startswith((T.TE_PREFIX, T.FREQ_PREFIX))]
    for col in T.HIGH_CARD_COLUMNS:
        name = col if col == "Beat" else col + "_cat"
        f[name], v[name] = top_k(f[col], v[col])
        if name not in feats:
            feats.append(name)
    return f, v, feats


def _street(d):
    return d["Block"].str.split(" ", n=1).str[1]


def v_street_te(f, v, feats):
    for d in (f, v):
        d["street"] = _street(d)
    enc = T.HighCardinalityEncoder(columns=["street"])
    a, b = enc.fit_transform(f), enc.transform(v)
    for c in a.columns:
        f[c], v[c] = a[c], b[c]
    return f, v, feats + list(a.columns)


def v_street_cat_band(f, v, feats):
    f["street_cat"], v["street_cat"] = top_k(_street(f), _street(v))
    for d in (f, v):
        d["address_band"] = pd.to_numeric(d["Block"].str.split(" ", n=1).str[0].str.replace("X", "0"),
                                          errors="coerce")
    return f, v, feats + ["street_cat", "address_band"]


def v_loop(f, v, feats):
    for d in (f, v):
        x = (d["Longitude"] - LOOP_LON) * np.cos(np.radians(LOOP_LAT)) * 111.32
        y = (d["Latitude"] - LOOP_LAT) * 110.57
        d["dist_loop_km"], d["bearing"] = np.hypot(x, y), np.arctan2(y, x)
    return f, v, feats + ["dist_loop_km", "bearing"]


def v_geo_cell(f, v, feats):
    for d in (f, v):
        cell = np.floor(d["Latitude"] / 0.003) * 100_000 + (np.floor(d["Longitude"] / 0.004) + 30_000)
        d["geo_cell"] = cell.map(lambda c: f"{c:.0f}" if c == c else np.nan)
    enc = T.HighCardinalityEncoder(columns=["geo_cell"])
    a, b = enc.fit_transform(f), enc.transform(v)
    for c in a.columns:
        f[c], v[c] = a[c], b[c]
    return f, v, feats + list(a.columns)


def v_precip_any(f, v, feats):
    for d in (f, v):
        d["precip_any"] = (d["precip_mm"] > 0).astype(float).mask(d["precip_mm"].isna())
    return f, v, feats + ["precip_any"]


def v_lump_location(f, v, feats):
    counts = f["Location Description"].value_counts()
    rare = set(counts[counts < 100].index)
    for d in (f, v):
        s = d["Location Description"]
        d["Location Description"] = s.where(~s.isin(rare) & (s.isin(counts.index) | s.isna()), OTHER)
    return f, v, feats


def v_domestic_category(f, v, feats):
    for d in (f, v):
        d["Domestic"] = d["Domestic"].astype(str).astype(object)
    return f, v, feats


VARIANTS = [
    # (key, label, suggested by, function)
    ("mask_hour", "Hour = NaN at exact 00:00 / 12:00 (flags kept)", "both", v_mask_hour),
    ("minute", "+ minute (NaN at placeholder times)", "Claude", v_minute),
    ("t_days", "+ days since 2020-01-01", "Claude", v_t_days),
    ("doy", "day of year instead of month", "Claude", v_doy_for_month),
    ("hour_cat", "hour as a category", "GPT", v_hour_category),
    ("iucr_cat", "IUCR as top-254 category instead of target encoding", "both", _cat_instead_of_te("IUCR")),
    ("desc_cat", "Description as top-254 category instead of target encoding", "GPT", _cat_instead_of_te("Description")),
    ("drop_desc", "drop Description encodings (redundant with IUCR)", "Claude", v_drop_description),
    ("block_cat", "Block as top-254 category instead of target encoding", "GPT", _cat_instead_of_te("Block")),
    ("beat_cat", "Beat as top-254 category instead of a number", "both", v_beat_category),
    ("no_te", "no target/frequency encoding: top-254 categories for IUCR, Description, Block, Beat",
     "GPT", v_no_target_encoding),
    ("street_te", "+ street: target + count encoding", "Claude", v_street_te),
    ("street_cat", "+ street as top-254 category + address band", "GPT", v_street_cat_band),
    ("loop", "+ distance and bearing from the Loop", "Claude", v_loop),
    ("geo_cell", "+ ~300 m grid cell: target + count encoding", "Claude", v_geo_cell),
    ("precip_any", "+ precip_any (rain yes/no)", "GPT", v_precip_any),
    ("lump_loc", "Location Description: values with < 100 rows -> OTHER", "Claude", v_lump_location),
    ("domestic_cat", "Domestic as a category", "GPT", v_domestic_category),
]


# Suggestions that, once adopted, are a group in transformation.py (same code, same result).
AS_GROUP = {"iucr_cat": "iucr_category"}

# Groups a variant needs in our set (it edits or replaces their columns).
NEEDS = {"mask_hour": "time_features", "minute": "time_features", "doy": "time_features",
         "hour_cat": "time_features", "iucr_cat": "high_cardinality_encoding",
         "desc_cat": "high_cardinality_encoding", "drop_desc": "high_cardinality_encoding",
         "block_cat": "high_cardinality_encoding", "no_te": "high_cardinality_encoding"}


def build(variant_keys, fit_c, val_c, base, groups):
    f, v, feats, _ = T.transform(fit_c, val_c, base, groups=groups)
    fns = {k: fn for k, _, _, fn in VARIANTS}
    for k in variant_keys:
        f, v, feats = fns[k](f, v, list(feats))
    return f, v, feats


def score(groups, fit_c, val_c, base, variants=(), seed=42):
    f, v, feats = build(list(variants), fit_c, val_c, base, groups)
    return evaluate(f, v, feats, seed=seed)


def table(df, cols):
    return "```\n" + df[cols].to_string(index=False, formatters={
        "F1": "{:.4f}".format, "delta": "{:+.4f}".format, "vs cleaned": "{:+.4f}".format,
        "loss if left out": "{:+.4f}".format}) + "\n```"


def verdict(delta, threshold, yes="adopt"):
    return yes if delta > threshold else ("worse" if delta < -threshold else "no clear effect")


if __name__ == "__main__":
    t_start = time.time()
    log("Loading data ...")
    df = load_integrated()
    train_df, test_df = load_split(df)
    base, _ = select_features(train_df, df.columns)
    train_c, test_c, _ = cleaning.clean(train_df, test_df)
    del df, test_df, test_c                                   # the test set is not used below
    fit_c, val_c = make_validation_split(train_c)
    log(f"Fitting part {len(fit_c):,} rows, validation part {len(val_c):,} rows")

    # ---------------------------------------------------------- A. our groups
    cleaned = [evaluate(fit_c, val_c, base, seed=s) for s in [42] + NOISE_SEEDS]
    full = [score(T.GROUPS, fit_c, val_c, base, seed=s) for s in [42] + NOISE_SEEDS]
    sd_a = max(float(np.std(cleaned, ddof=1)), float(np.std(full, ddof=1)))
    thr_a = max(2 * sd_a, 0.001)
    log(f"A. cleaned {cleaned[0]:.4f}, T1-T4 {full[0]:.4f}, seed sd {sd_a:.4f}, threshold {thr_a:.4f}")
    rows_a = []
    for g in T.GROUPS:
        alone = score([g], fit_c, val_c, base)
        without = score([x for x in T.GROUPS if x != g], fit_c, val_c, base)
        rows_a.append({"group": T.GROUP_LABELS[g], "key": g, "F1": alone, "vs cleaned": alone - cleaned[0],
                       "loss if left out": full[0] - without})
        log(f"  {g}: alone {alone:.4f} ({alone - cleaned[0]:+.4f}), left out {without:.4f}")
    res_a = pd.DataFrame(rows_a)
    res_a["decision"] = np.where(res_a["vs cleaned"] > thr_a, "keep", "drop")
    kept = res_a.loc[res_a["decision"] == "keep", "key"].tolist()
    if kept == list(T.GROUPS):
        ref, ref_seeds = full[0], full[1:]
    else:
        ref = score(kept, fit_c, val_c, base)
        ref_seeds = [score(kept, fit_c, val_c, base, seed=s) for s in NOISE_SEEDS]
    sd = float(np.std([ref] + ref_seeds, ddof=1))
    # One threshold for every decision in B and C: the larger of the two noise estimates
    # (4 refits each are few, and 18 suggestions are tested, so we take the cautious one).
    threshold = max(2 * sd, thr_a, 0.001)
    log(f"Kept {kept}: F1 {ref:.4f}, seed sd {sd:.4f}, threshold {threshold:.4f}")

    # ---------------------------------------------------------- B. check groups
    rows_b = []
    for g in T.CHECK_GROUPS:
        if g == "cyclical_time" and "time_features" not in kept:
            continue
        sc = score(kept + [g], fit_c, val_c, base)
        rows_b.append({"check": T.GROUP_LABELS[g], "F1": sc, "delta": sc - ref,
                       "verdict": verdict(sc - ref, threshold)})
        log(f"B. {g}: {sc:.6f} ({sc - ref:+.6f})")
    res_b = pd.DataFrame(rows_b)

    # ---------------------------------------------------------- C. LLM suggestions
    per_iucr = train_c.groupby("IUCR")["Description"].nunique()
    per_desc = train_c.groupby("Description")["IUCR"].nunique()
    rows, skipped = [], []
    for key, label, who, _ in VARIANTS:
        if key in NEEDS and NEEDS[key] not in kept:
            skipped.append(label)
            continue
        t0 = time.time()
        sc = score(kept, fit_c, val_c, base, variants=[key])
        rows.append({"key": key, "suggestion": label, "from": who, "F1": sc, "delta": sc - ref})
        log(f"C. {key}: F1 {sc:.4f} ({sc - ref:+.4f})  {time.time() - t0:.0f}s")
    res = pd.DataFrame(rows)
    res["verdict"] = [verdict(d, threshold) for d in res["delta"]]
    adopted = res.loc[res["verdict"] == "adopt", "key"].tolist()
    as_groups = all(k in AS_GROUP for k in adopted)
    final = kept + [AS_GROUP[k] for k in adopted] if as_groups else None
    if adopted and as_groups:   # the adopted changes as they run in the pipeline
        combo = score(final, fit_c, val_c, base)
        combo_seeds = [score(final, fit_c, val_c, base, seed=s) for s in NOISE_SEEDS]
        log(f"Final groups {final}: F1 {combo:.4f}")
    elif adopted:
        combo, combo_seeds = score(kept, fit_c, val_c, base, variants=adopted), []

    # ---------------------------------------------------------- report
    out = [
        "# Transformation decisions on the validation split",
        "",
        "Generated by `python -B src/transformation_llm_checks.py`. Every number here is F1 (Arrest=True) on a "
        "**validation split of the cleaned training rows** (`make_validation_split()`: stratified 80/20, "
        f"seed 42; {len(fit_c):,} fitting rows, {len(val_c):,} validation rows). The saved test set is not "
        "used, so none of these decisions is tuned to it. Every encoder is fitted on the fitting part only, "
        "and every run uses the shared `evaluate()`.",
        "",
        "## A. Our groups",
        "",
        f"Cleaned data only: F1 {cleaned[0]:.4f} (model seeds {NOISE_SEEDS}: "
        f"{', '.join(f'{x:.4f}' for x in cleaned[1:])}). All of T1-T4: F1 {full[0]:.4f} "
        f"(seeds: {', '.join(f'{x:.4f}' for x in full[1:])}). Rule: a group is kept only if, alone, it beats "
        f"the cleaned data by more than {thr_a:.4f} (twice the larger seed standard deviation, {sd_a:.4f}, "
        "and at least 0.001). 'Loss if left out' is how much F1 drops when only that group is removed "
        "from T1-T4.",
        "",
        table(res_a, ["group", "F1", "vs cleaned", "loss if left out", "decision"]),
        "",
        f"Kept: **{', '.join(T.GROUP_LABELS[g] for g in kept) or 'none'}**. "
        f"F1 of the kept set: **{ref:.4f}** (seeds: {', '.join(f'{x:.4f}' for x in ref_seeds)}; "
        f"standard deviation {sd:.4f}).",
        "",
        "## B. Check groups (common LLM advice), on top of the kept set",
        "",
        "```\n" + res_b.to_string(index=False, formatters={"F1": "{:.6f}".format, "delta": "{:+.6f}".format})
        + "\n```",
        "",
        "HistGradientBoosting puts each feature into quantile bins, and a monotonic transform such as log or "
        "scaling keeps every value in the same bin, so it cannot change the model (the unit tests also show "
        "identical predictions on synthetic data).",
        "",
        "## C. The LLMs' suggestions that differ from ours, on top of the kept set",
        "",
        f"Each row changes one thing. A suggestion is adopted only if it beats our set by more than "
        f"{threshold:.4f}: the larger of the two noise thresholds (part A: {thr_a:.4f}; refits of the kept "
        f"set: {max(2 * sd, 0.001):.4f}), because each comes from only four refits and 18 suggestions are "
        "tested. 'worse' means it loses by more than that.",
        "",
        table(res, ["suggestion", "from", "F1", "delta", "verdict"]),
        "",
    ]
    if skipped:
        out += ["Not run, because they change a group that was dropped: " + "; ".join(skipped) + ".", ""]
    if adopted:
        out += [f"Adopted: {', '.join(res.loc[res['key'].isin(adopted), 'suggestion'])}. "
                + (f"In the pipeline this is `{', '.join(AS_GROUP[k] for k in adopted)}` in "
                   f"`transformation.py`. Final groups {final}: validation F1 **{combo:.4f}** "
                   f"({combo - ref:+.4f} over the kept groups, {combo - cleaned[0]:+.4f} over the cleaned data; "
                   f"seeds: {', '.join(f'{x:.4f}' for x in combo_seeds)})." if as_groups
                   else f"Together: F1 {combo:.4f} ({combo - ref:+.4f})."), ""]
    else:
        out += ["No suggestion beat our set by more than the noise threshold.", ""]
    out += [
        "Claude's claim that Description is almost a function of IUCR (training rows): an IUCR code has "
        f"at most {per_iucr.max()} Descriptions (median {per_iucr.median():.0f}); {(per_iucr > 1).sum()} of "
        f"{len(per_iucr)} codes have more than one. A Description has at most {per_desc.max()} IUCR codes.",
        "",
        f"Run time: {(time.time() - t_start) / 60:.0f} minutes.",
        "",
    ]
    OUT.write_text("\n".join(out), encoding="utf-8")
    log(f"Wrote {OUT}")
    if final != list(T.FINAL_GROUPS):
        log(f"transformation.FINAL_GROUPS = {T.FINAL_GROUPS}, but validation keeps {kept}"
            + (f" and adopts {adopted}" if adopted else "") + ". Update transformation.py, then rerun.")
        sys.exit(1)
