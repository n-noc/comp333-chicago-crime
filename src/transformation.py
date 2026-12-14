"""Transformation stage: categorical, numerical and time features.

Runs on the output of the cleaning stage (src/cleaning.py). The stage is FINAL_GROUPS (T1, T3, L1);
T2, T4 and the two "check" groups were tested on the validation split and left out.

  time_features              Date -> hour, day of week, month, day of month, weekend,
                             and flags for placeholder-looking times. Stateless.
  codes_as_categories        District, Ward, Community Area, nearest_station_district are
                             labels, not quantities: cast them to categories. Stateless.
  high_cardinality_encoding  IUCR, Description, Block, Beat have too many values for native
                             categorical support, so the baseline drops (or treats as a number)
                             them. Encode them with
                               - target encoding, cross-fitted on TRAIN only (sklearn
                                 TargetEncoder), and
                               - frequency = row count of the value in TRAIN.
                             Fitted on train, then applied to test. Test labels are never read.
  derived_features           station mismatch, own-minus-nearest station distance, rotated
                             coordinates, "UNKNOWN" block flag. Stateless.

  log_and_scale   (check)    log1p on skewed columns + StandardScaler (fitted on train).
                             Monotonic, so a histogram-based tree should give the same F1.
  cyclical_time   (check)    sin/cos of hour, day of week and month on top of time_features.

    from transformation import transform
    train_t, test_t, features, info = transform(train_clean, test_clean, base_features)  # FINAL_GROUPS

The input frames are never modified; row order, index and the Arrest column are unchanged.
"""
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, TargetEncoder

TARGET = "Arrest"
SEED = 42
MAX_CATEGORIES = 255          # same limit as split_and_score.py
MISSING = "__MISSING__"
# Never model inputs: the target, identifiers, the update time, and the raw columns that the
# transformation replaces (Date -> time features; hour_lst is only the weather join key).
FORBIDDEN_FEATURES = {"Arrest", "ID", "Case Number", "Updated On", "Date", "hour_lst"}

GROUPS = ["time_features", "codes_as_categories", "high_cardinality_encoding", "derived_features"]
# Changes suggested by the LLMs that beat our own groups on the validation split.
LLM_GROUPS = ["iucr_category"]
CHECK_GROUPS = ["log_and_scale", "cyclical_time"]
ALL_GROUPS = GROUPS + LLM_GROUPS + CHECK_GROUPS
# The groups kept in the pipeline, chosen on the VALIDATION split by
# src/transformation_llm_checks.py: one of our groups stays only if it beats the cleaned data
# by more than model-seed noise, and an LLM suggestion is added only if it beats the kept groups
# by more than that noise. The script stops with an error if this list disagrees with it.
FINAL_GROUPS = ["time_features", "high_cardinality_encoding", "iucr_category"]

GROUP_LABELS = {
    "time_features": "T1. Time features from Date",
    "codes_as_categories": "T2. Codes as categories",
    "high_cardinality_encoding": "T3. Target + frequency encoding (IUCR, Description, Block, Beat)",
    "derived_features": "T4. Derived features",
    "iucr_category": "L1. IUCR as a top-254 category instead of target encoding (both LLMs)",
    "log_and_scale": "Check: log1p and StandardScaler",
    "cyclical_time": "Check: sin/cos of hour, weekday, month",
}

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
TIME_FEATURES = ["hour", "day_of_week", "month", "day_of_month", "is_weekend",
                 "time_exact_midnight", "time_exact_noon", "minute_is_zero",
                 "first_of_month_midnight"]

CODE_COLUMNS = ["District", "Ward", "Community Area", "nearest_station_district"]

HIGH_CARD_COLUMNS = ["IUCR", "Description", "Block", "Beat"]
TE_PREFIX, FREQ_PREFIX = "te_", "freq_"
OTHER = "__OTHER__"
TOP_K = MAX_CATEGORIES - 1    # the 254 most frequent values + OTHER = 255 categories

DERIVED_FEATURES = ["station_mismatch", "dist_own_minus_nearest", "coord_sum", "coord_diff",
                    "block_unknown"]

LOG_COLUMNS = ["TOT_POP", "MEDINC", "INCPERCAP", "precip_mm",
               "dist_own_station_km", "dist_nearest_station_km"]
SCALE_COLUMNS = LOG_COLUMNS + ["UNEMP_RATE", "temp_c", "Latitude", "Longitude"]

CYCLICAL = {"hour": 24, "day_of_week": 7, "month": 12}


# ---------------------------------------------------------------- time
def parse_dates(df):
    """Parse Date strictly ('YYYY-MM-DD HH:MM:SS'); raises on any value in another format."""
    return pd.to_datetime(df["Date"], format=DATE_FORMAT, errors="raise")


def time_features(df):
    d = parse_dates(df)
    clock = df["Date"].str[11:19]
    out = pd.DataFrame(index=df.index)
    out["hour"] = d.dt.hour.astype("int8")
    out["day_of_week"] = d.dt.dayofweek.astype("int8")        # Monday = 0
    out["month"] = d.dt.month.astype("int8")
    out["day_of_month"] = d.dt.day.astype("int8")
    out["is_weekend"] = (d.dt.dayofweek >= 5).astype("int8")
    # Exact 00:00:00 / 12:00:00 and round minutes are mostly entered when the real time is
    # unknown (the cleaning audit found 4.9% / 2.9% arrest rates there vs 13.9% overall).
    out["time_exact_midnight"] = (clock == "00:00:00").astype("int8")
    out["time_exact_noon"] = (clock == "12:00:00").astype("int8")
    out["minute_is_zero"] = (d.dt.minute == 0).astype("int8")
    out["first_of_month_midnight"] = ((d.dt.day == 1) & (clock == "00:00:00")).astype("int8")
    return out


def cyclical_time(time_frame):
    out = pd.DataFrame(index=time_frame.index)
    for col, period in CYCLICAL.items():
        angle = 2 * np.pi * time_frame[col].astype(float) / period
        out[f"{col}_sin"] = np.sin(angle)
        out[f"{col}_cos"] = np.cos(angle)
    return out


# ---------------------------------------------------------------- codes
def codes_as_categories(df):
    """Integer codes -> string labels ('10.0' and 10 both become '10'); NaN stays missing."""
    out = pd.DataFrame(index=df.index)
    for col in CODE_COLUMNS:
        codes = pd.to_numeric(df[col]).round().astype("Int64")
        # Plain object strings with np.nan (sklearn's encoders reject pd.NA).
        out[col] = codes.astype(str).where(codes.notna(), np.nan).astype(object)
    return out


# ---------------------------------------------------------------- high cardinality
def _as_labels(df, columns):
    """Text labels with an explicit missing category, so encoders treat NaN as a value."""
    return pd.DataFrame({c: df[c].astype("string").fillna(MISSING).astype(str) for c in columns},
                        index=df.index)


def _target_encoder(seed):
    """5-fold stratified, shuffled cross-fitting. sklearn >= 1.9 wants the splitter passed as
    cv; older versions (1.3-1.8) build the same StratifiedKFold from shuffle/random_state."""
    if tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 9):
        return TargetEncoder(target_type="binary", smooth="auto",
                             cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    return TargetEncoder(target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=seed)


class HighCardinalityEncoder:
    """Target encoding (cross-fitted) + train frequency for HIGH_CARD_COLUMNS.

    fit_transform(train) returns OUT-OF-FOLD target encodings for the train rows (each row is
    encoded by a model that never saw that row's label), so the model does not learn from
    its own labels. transform(test) uses the encoder fitted on all of train; it never reads
    test labels.
    """

    def __init__(self, columns=HIGH_CARD_COLUMNS, seed=SEED):
        self.columns = list(columns)
        self.seed = seed

    def fit_transform(self, train_df):
        X = _as_labels(train_df, self.columns)
        y = train_df[TARGET].astype(int).to_numpy()
        self.encoder_ = _target_encoder(self.seed)
        te = self.encoder_.fit_transform(X, y)
        self.counts_ = {c: X[c].value_counts() for c in self.columns}
        return self._frame(X, te)

    def transform(self, df):
        X = _as_labels(df, self.columns)
        return self._frame(X, self.encoder_.transform(X))

    def _frame(self, X, te):
        out = pd.DataFrame(index=X.index)
        for i, c in enumerate(self.columns):
            out[TE_PREFIX + c] = te[:, i]
        for c in self.columns:
            # Values never seen in train get count 0.
            out[FREQ_PREFIX + c] = X[c].map(self.counts_[c]).fillna(0).astype("int64")
        return out


# ---------------------------------------------------------------- top-k category
def top_categories(train_s, test_s, k=TOP_K):
    """The k most frequent training values stay; every other value (also unseen ones in test)
    becomes OTHER; missing stays missing. Returns object columns: the shared evaluate()
    (split_and_score._to_model_frame) turns them into pandas Categorical with the categories
    learned from train, applied unchanged to test, which is what categorical_features="from_dtype"
    needs."""
    keep = set(train_s.astype("string").value_counts().head(k).index)

    def apply(s):
        s = s.astype("string")
        return s.where(s.isna() | s.isin(keep), OTHER).astype(object).where(s.notna(), np.nan)
    return apply(train_s), apply(test_s)


# ---------------------------------------------------------------- derived
def derived_features(df):
    out = pd.DataFrame(index=df.index)
    own = pd.to_numeric(df["District"])
    nearest = pd.to_numeric(df["nearest_station_district"])
    # 1.0 = the closest station belongs to another district; NaN when either is unknown.
    out["station_mismatch"] = (own != nearest).astype(float).mask(own.isna() | nearest.isna())
    out["dist_own_minus_nearest"] = df["dist_own_station_km"] - df["dist_nearest_station_km"]
    # Trees split one axis at a time; 45-degree rotations let them cut diagonal areas.
    out["coord_sum"] = df["Latitude"] + df["Longitude"]
    out["coord_diff"] = df["Latitude"] - df["Longitude"]
    out["block_unknown"] = df["Block"].str.contains("UNKNOWN", na=False).astype("int8")
    return out


# ---------------------------------------------------------------- log + scale (check)
class LogScaler:
    def fit_transform(self, train_df):
        X = self._log(train_df)
        self.scaler_ = StandardScaler().fit(X)
        return self._frame(X)

    def transform(self, df):
        return self._frame(self._log(df))

    def _log(self, df):
        X = df[SCALE_COLUMNS].astype(float).copy()
        for c in LOG_COLUMNS:
            X[c] = np.log1p(X[c])
        return X

    def _frame(self, X):
        return pd.DataFrame(self.scaler_.transform(X), index=X.index, columns=SCALE_COLUMNS)


# ---------------------------------------------------------------- pipeline
def transform(train_df, test_df, base_features, groups=None, seed=SEED):
    """Apply the chosen groups (default: FINAL_GROUPS). Returns (train_out, test_out, features, info).

    train_out / test_out are copies of the inputs with transformed or new columns
    (same index, same row order, same Arrest). `features` is base_features with
    replaced columns kept in place and new columns appended. `info` holds the fitted
    objects and the columns each group added or replaced.
    """
    groups = FINAL_GROUPS if groups is None else groups
    unknown = set(groups) - set(ALL_GROUPS)
    if unknown:
        raise ValueError(f"unknown groups: {sorted(unknown)}")
    if "cyclical_time" in groups and "time_features" not in groups:
        raise ValueError("cyclical_time adds to time_features; include both")
    if "iucr_category" in groups and "high_cardinality_encoding" not in groups:
        raise ValueError("iucr_category replaces te_IUCR from high_cardinality_encoding; include both")
    bad = FORBIDDEN_FEATURES & set(base_features)
    if bad:
        raise ValueError(f"these columns can never be features: {sorted(bad)}")

    train_out, test_out = train_df.copy(), test_df.copy()
    features = list(base_features)
    info = {"added": {}, "replaced": {}}

    def add(name, tr, te):
        clash = [c for c in tr.columns if c in train_out.columns]
        if clash:
            raise ValueError(f"{name} would overwrite existing columns {clash}")
        for c in tr.columns:
            train_out[c], test_out[c] = tr[c], te[c]
        features.extend(tr.columns)
        info["added"][name] = list(tr.columns)

    def replace(name, tr, te):
        for c in tr.columns:
            train_out[c], test_out[c] = tr[c], te[c]
        info["replaced"][name] = list(tr.columns)

    for name in ALL_GROUPS:                     # fixed order, whatever order `groups` is in
        if name not in groups:
            continue
        if name == "time_features":
            add(name, time_features(train_df), time_features(test_df))
        elif name == "cyclical_time":
            add(name, cyclical_time(train_out), cyclical_time(test_out))
        elif name == "codes_as_categories":
            replace(name, codes_as_categories(train_df), codes_as_categories(test_df))
        elif name == "high_cardinality_encoding":
            enc = HighCardinalityEncoder(seed=seed)
            tr = enc.fit_transform(train_df)
            add(name, tr, enc.transform(test_df))
            info["high_cardinality_encoder"] = enc
            # Beat is in the baseline as a number; te_Beat / freq_Beat now describe it.
        elif name == "iucr_category":
            # Both LLMs: IUCR has few enough codes to be a native category (top 254 + OTHER).
            # It replaces te_IUCR; freq_IUCR stays.
            tr, te = top_categories(train_df["IUCR"], test_df["IUCR"])
            add(name, tr.to_frame("IUCR_cat"), te.to_frame("IUCR_cat"))
            features.remove(TE_PREFIX + "IUCR")
            info["replaced"][name] = [TE_PREFIX + "IUCR"]
        elif name == "derived_features":
            add(name, derived_features(train_df), derived_features(test_df))
        elif name == "log_and_scale":
            ls = LogScaler()
            replace(name, ls.fit_transform(train_out), ls.transform(test_out))
            info["log_scaler"] = ls

    _check(train_df, test_df, train_out, test_out, features)
    return train_out, test_out, features, info


def _check(train_in, test_in, train_out, test_out, features):
    for name, a, b in [("train", train_in, train_out), ("test", test_in, test_out)]:
        if not a.index.equals(b.index):
            raise AssertionError(f"{name}: rows or row order changed")
        if not a[TARGET].equals(b[TARGET]):
            raise AssertionError(f"{name}: Arrest changed")
    if len(set(features)) != len(features):
        raise AssertionError("duplicate feature names")
    if FORBIDDEN_FEATURES & set(features):
        raise AssertionError(f"forbidden features: {sorted(FORBIDDEN_FEATURES & set(features))}")
    for c in features:
        s = train_out[c]
        if (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)) \
                and s.nunique() > MAX_CATEGORIES:
            raise AssertionError(f"{c} has {s.nunique()} categories (> {MAX_CATEGORIES})")
