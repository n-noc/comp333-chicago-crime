"""Cleaning stage: six small, rule-based steps (no statistics are learned from the data).

Steps 1-5 are deterministic value fixes, so they are applied identically to the
train and test frames. Step 6 only ever drops rows from TRAIN. Test rows are
never dropped, and no step reads the Arrest column.

Every function takes a DataFrame and returns (cleaned_copy, changed_mask), where
changed_mask is a boolean Series (aligned to the input) marking the rows that
were changed (steps 1-5) or dropped (step 6). The input frame is never modified.

    from cleaning import clean
    train_clean, test_clean, masks = clean(train_df, test_df)
"""
import re

import pandas as pd

# ---- constants (domain knowledge / the decisions for this stage, not fitted) ----
OLD_SEXUAL_ASSAULT = "CRIM SEXUAL ASSAULT"
NEW_SEXUAL_ASSAULT = "CRIMINAL SEXUAL ASSAULT"

LAT_RANGE = (41.6, 42.1)       # rough Chicago bounding box
LON_RANGE = (-87.95, -87.5)
MAX_OWN_STATION_KM = 30.0
COORD_COLUMNS = ["Latitude", "Longitude", "dist_own_station_km",
                 "dist_nearest_station_km", "nearest_station_district"]

PLACEHOLDER_TIMES = ("00:00:00", "12:00:00")   # time-of-day part of "Date"
WEATHER_COLUMNS = ["temp_c", "precip_mm"]

STEPS = ["rename_sexual_assault", "normalize_location_description", "null_bad_coordinates",
         "ward_zero_to_nan", "null_weather_at_placeholder_times", "drop_train_cases_in_test"]


def _blank(df, mask, columns):
    """Copy of df with `columns` set to NaN where mask is True (whole-column assignment)."""
    out = df.copy(deep=False)
    for col in columns:
        out[col] = df[col].mask(mask)
    return out


# ------------------------------------------------------------------ step 1
def check_sexual_assault_iucr(df):
    """Raise unless every IUCR used by the old name is also used by the new name.

    Run on the FULL table before renaming: it is a property of the whole data set,
    so it must not be re-evaluated on a train or test subset.
    """
    old = set(df.loc[df["Primary Type"] == OLD_SEXUAL_ASSAULT, "IUCR"].dropna())
    new = set(df.loc[df["Primary Type"] == NEW_SEXUAL_ASSAULT, "IUCR"].dropna())
    if not old <= new:
        raise ValueError(f"{OLD_SEXUAL_ASSAULT!r} uses IUCR codes not used by {NEW_SEXUAL_ASSAULT!r}: "
                         f"{sorted(old - new)}. Not the same offence, so do not merge them.")
    return sorted(old), sorted(new)


def rename_sexual_assault(df):
    """'CRIM SEXUAL ASSAULT' (pre-2020 name) -> 'CRIMINAL SEXUAL ASSAULT'."""
    changed = df["Primary Type"] == OLD_SEXUAL_ASSAULT
    out = df.copy(deep=False)
    out["Primary Type"] = df["Primary Type"].mask(changed, NEW_SEXUAL_ASSAULT)
    return out, changed


# ------------------------------------------------------------------ step 2
# Same-place pairs the text rule can't join (listed in results/cleaning/audit.md, section 4f):
# key = the spelling AFTER normalize_location_text, value = the spelling it is merged into.
LOCATION_PAIRS = {
    "NURSING HOME/RETIREMENT HOME": "NURSING/RETIREMENT HOME",
    "POLICE FACILITY/VEH PARKING LOT": "POLICE FACILITY/VEHICLE PARKING LOT",
    "OTHER RAILROAD PROP/TRAIN DEPOT": "OTHER RAILROAD PROPERTY/TRAIN DEPOT",
    "RESIDENCE PORCH/HALLWAY": "RESIDENCE-PORCH/HALLWAY",
    "SCHOOL, PUBLIC, BUILDING": "SCHOOL-PUBLIC BUILDING",
    "SCHOOL, PUBLIC, GROUNDS": "SCHOOL-PUBLIC GROUNDS",
    "SCHOOL, PRIVATE, BUILDING": "SCHOOL-PRIVATE BUILDING",
    "SCHOOL, PRIVATE, GROUNDS": "SCHOOL-PRIVATE GROUNDS",
    "COLLEGE/UNIVERSITY GROUNDS": "COLLEGE/UNIVERSITY-GROUNDS",
    "COLLEGE/UNIVERSITY RESIDENCE HALL": "COLLEGE/UNIVERSITY-RESIDENCE HALL",
    "VEHICLE-OTHER RIDE SHARE SERVICE (E.G., UBER, LYFT)": "VEHICLE-OTHER RIDE SHARE SERVICE (LYFT, UBER, ETC.)",
}


def normalize_location_text(value):
    """'HOTEL / MOTEL' -> 'HOTEL/MOTEL', 'RESIDENCE - GARAGE' -> 'RESIDENCE-GARAGE': single spaces,
    trimmed, no spaces around '/' or '-', then the hand-mapped same-place pairs (LOCATION_PAIRS).
    'OTHER' and 'OTHER (SPECIFY)' are not in the map and stay separate."""
    text = re.sub(r"\s*-\s*", "-", re.sub(r"\s*/\s*", "/", re.sub(r"\s+", " ", value.strip())))
    return LOCATION_PAIRS.get(text, text)


def normalize_location_description(df):
    """Normalise punctuation/spacing in Location Description. 'OTHER' and
    'OTHER (SPECIFY)' are different strings and stay separate."""
    col = df["Location Description"]
    mapping = {v: normalize_location_text(v) for v in col.dropna().unique()}
    new = col.map(mapping)                      # NaN stays NaN
    changed = col.notna() & (new != col)
    out = df.copy(deep=False)
    out["Location Description"] = new
    return out, changed


# ------------------------------------------------------------------ step 3
def null_bad_coordinates(df):
    """Outside the Chicago box, or > 30 km from the row's own station: set lat/lon and
    the distance / nearest-station columns to NaN. Rows are kept."""
    lat, lon = df["Latitude"], df["Longitude"]
    outside = (lat < LAT_RANGE[0]) | (lat > LAT_RANGE[1]) | (lon < LON_RANGE[0]) | (lon > LON_RANGE[1])
    far = df["dist_own_station_km"] > MAX_OWN_STATION_KM
    flagged = (outside | far).fillna(False)     # NaN comparisons are False already; be explicit
    changed = flagged & df[COORD_COLUMNS].notna().any(axis=1)
    return _blank(df, flagged, COORD_COLUMNS), changed


# ------------------------------------------------------------------ step 4
def ward_zero_to_nan(df):
    """Ward 0 is a placeholder (no ward), not a real ward."""
    changed = df["Ward"] == 0
    return _blank(df, changed, ["Ward"]), changed


# ------------------------------------------------------------------ step 5
def null_weather_at_placeholder_times(df):
    """Date at exactly 00:00:00 or 12:00:00 is mostly a placeholder, so the hourly weather
    joined to it describes the wrong hour: set temp_c and precip_mm to NaN."""
    flagged = df["Date"].str[11:19].isin(PLACEHOLDER_TIMES)   # "YYYY-MM-DD HH:MM:SS"
    changed = flagged & df[WEATHER_COLUMNS].notna().any(axis=1)
    return _blank(df, flagged, WEATHER_COLUMNS), changed


# ------------------------------------------------------------------ step 6
def drop_train_cases_in_test(train_df, test_df):
    """Drop TRAIN rows whose Case Number also appears in test (same-incident leakage).
    Uses only which Case Numbers exist in test, never labels. Test is not modified."""
    in_test = train_df["Case Number"].isin(set(test_df["Case Number"].dropna()))
    dropped = in_test & train_df["Case Number"].notna()
    return train_df.loc[~dropped].copy(), dropped


# ------------------------------------------------------------------ pipeline
VALUE_STEPS = {
    "rename_sexual_assault": rename_sexual_assault,
    "normalize_location_description": normalize_location_description,
    "null_bad_coordinates": null_bad_coordinates,
    "ward_zero_to_nan": ward_zero_to_nan,
    "null_weather_at_placeholder_times": null_weather_at_placeholder_times,
}


def clean(train_df, test_df, steps=STEPS):
    """Apply the chosen steps. Returns (train_clean, test_clean, masks) where masks maps
    step name -> {"train": mask, "test": mask or None}, each aligned to the INPUT frames
    (the train mask for step 6 marks dropped rows)."""
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise ValueError(f"unknown steps: {sorted(unknown)}")
    masks = {}
    train_cur, test_cur = train_df, test_df
    for name in STEPS:                          # fixed order, whatever order `steps` is given in
        if name not in steps:
            continue
        if name == "drop_train_cases_in_test":
            # Computed against the test frame, which steps 1-5 never touch Case Number in.
            train_cur, dropped = drop_train_cases_in_test(train_cur, test_cur)
            masks[name] = {"train": dropped, "test": None}
        else:
            fn = VALUE_STEPS[name]
            train_cur, m_train = fn(train_cur)
            test_cur, m_test = fn(test_cur)
            masks[name] = {"train": m_train, "test": m_test}
    return train_cur, test_cur, masks
