"""Test the two LLMs' transformation suggestions that differ from ours, on a VALIDATION split.

Run from the repo root:  python -B src/transformation_llm_checks.py

The saved test set is never used here. The cleaned training rows are split again
(stratified 80/20, seed 42) into a fitting part and a validation part; every encoder is
fitted on the fitting part only. Each variant changes ONE thing in our final feature set
(T1-T4 from transformation.py), so its F1 difference is the effect of that suggestion alone.
Writes results/transformation/llm_checks.md.
"""
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import cleaning
import transformation as T
from split_and_score import (MAX_CATEGORIES, NEVER_FEATURES, ROOT, TARGET, evaluate, load_integrated,
                             load_split)
from pandas.api.types import is_object_dtype, is_string_dtype

OUT = ROOT / "results" / "transformation" / "llm_checks.md"
OTHER = "__OTHER__"
TOP_K = 254                                  # + OTHER = 255, the native categorical limit
LOOP_LAT, LOOP_LON = 41.8819, -87.6278       # from Claude's answer
NOISE_SEEDS = [0, 1, 2]


def select_features(train_df, columns):
    """Same rule as run_baseline.py: drop never-features and text columns with > 255 values."""
    return [c for c in columns if c not in NEVER_FEATURES and not (
        (is_object_dtype(train_df[c]) or is_string_dtype(train_df[c]))
        and train_df[c].nunique() > MAX_CATEGORIES)]


def log(msg):
    print(msg, flush=True)


def top_k(fit_s, val_s, k=TOP_K):
    """Most frequent k values in the fitting part; others -> OTHER, NaN stays NaN."""
    keep = set(fit_s.astype("string").value_counts().head(k).index)

    def apply(s):
        s = s.astype("string")
        return s.where(s.isna() | s.isin(keep), OTHER).astype(object).where(s.notna(), np.nan)
    return apply(fit_s), apply(val_s)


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


def build(variant_keys, fit_c, val_c, base):
    f, v, feats, _ = T.transform(fit_c, val_c, base)
    fns = {k: fn for k, _, _, fn in VARIANTS}
    for k in variant_keys:
        f, v, feats = fns[k](f, v, list(feats))
    return f, v, feats


if __name__ == "__main__":
    log("Loading data ...")
    df = load_integrated()
    train_df, test_df = load_split(df)
    base = select_features(train_df, df.columns)
    train_c, test_c, _ = cleaning.clean(train_df, test_df)
    del df, test_df, test_c                                   # the test set is not used below
    fit_idx, val_idx = train_test_split(train_c.index, test_size=0.2, stratify=train_c[TARGET],
                                        random_state=42)
    fit_c, val_c = train_c.loc[fit_idx], train_c.loc[val_idx]
    log(f"Fitting part {len(fit_c):,} rows, validation part {len(val_c):,} rows")

    # Claude's claim: Description is almost a function of IUCR.
    per_iucr = train_c.groupby("IUCR")["Description"].nunique()
    per_desc = train_c.groupby("Description")["IUCR"].nunique()

    rows = []
    f0, v0, feats0 = build([], fit_c, val_c, base)
    ref = evaluate(f0, v0, feats0)
    noise = [evaluate(f0, v0, feats0, seed=s) for s in NOISE_SEEDS]
    cleaned_val = evaluate(fit_c, val_c, base)
    sd = float(np.std([ref] + noise, ddof=1))
    log(f"cleaned only {cleaned_val:.4f}; ours (T1-T4) {ref:.4f}; seeds {['%.4f' % x for x in noise]}; sd {sd:.4f}")
    del f0, v0

    for key, label, who, _ in VARIANTS:
        t0 = time.time()
        f, v, feats = build([key], fit_c, val_c, base)
        score = evaluate(f, v, feats)
        rows.append({"key": key, "suggestion": label, "from": who, "F1": score, "delta": score - ref})
        log(f"  {key}: F1 {score:.4f} ({score - ref:+.4f})  {time.time() - t0:.0f}s")
        del f, v

    res = pd.DataFrame(rows)
    threshold = max(2 * sd, 0.001)
    res["verdict"] = np.where(res["delta"] > threshold, "adopt",
                              np.where(res["delta"] < -threshold, "worse", "no clear effect"))
    adopted = res.loc[res["verdict"] == "adopt", "key"].tolist()
    combo = None
    if adopted:
        f, v, feats = build(adopted, fit_c, val_c, base)
        combo = evaluate(f, v, feats)
        log(f"adopted together {adopted}: F1 {combo:.4f} ({combo - ref:+.4f})")

    out = [
        "# Checking the LLMs' suggestions that differ from ours",
        "",
        "Generated by `python -B src/transformation_llm_checks.py`. Scored on a **validation split of the "
        "cleaned training rows** (stratified 80/20, seed 42); the saved test set is not used, so these "
        "decisions do not tune to it. Every encoder is fitted on the fitting part only. Each row changes one "
        "thing in our final feature set (T1-T4), with the shared `evaluate()` (same model, F1 with Arrest=True).",
        "",
        f"- Cleaned data only: F1 {cleaned_val:.4f}",
        f"- Ours (T1-T4): F1 **{ref:.4f}**; refits with model seeds {NOISE_SEEDS}: "
        f"{', '.join(f'{x:.4f}' for x in noise)} (standard deviation {sd:.4f})",
        f"- A suggestion is adopted only if it beats ours by more than {threshold:.4f} "
        "(twice the seed spread, at least 0.001); 'worse' means it loses by more than that.",
        "",
        "```",
        res[["suggestion", "from", "F1", "delta", "verdict"]].to_string(
            index=False, formatters={"F1": "{:.4f}".format, "delta": "{:+.4f}".format}),
        "```",
        "",
    ]
    if adopted:
        out += [f"Adopted suggestions together: F1 {combo:.4f} ({combo - ref:+.4f} vs ours).", ""]
    else:
        out += ["No suggestion beat our feature set by more than the noise threshold.", ""]
    out += [
        "Claude's claim that Description is almost a function of IUCR (training rows): "
        f"an IUCR code has at most {per_iucr.max()} Descriptions (median {per_iucr.median():.0f}); "
        f"{(per_iucr > 1).sum()} of {len(per_iucr)} codes have more than one. "
        f"A Description has at most {per_desc.max()} IUCR codes.",
        "",
    ]
    OUT.write_text("\n".join(out), encoding="utf-8")
    log(f"Wrote {OUT}")
