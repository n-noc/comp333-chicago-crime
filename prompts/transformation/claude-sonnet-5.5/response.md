# Transformation stage: Claude Sonnet 5.5

Model (exact name shown in the app): Claude Sonnet 5.5
Date: 2026-12-13
New chat, no earlier project context: yes

## Prompt 1: recommendations

Prompt: `prompts/transformation/prompts.md`, prompt 1, sent unchanged.

### Response (pasted unedited)

The biggest gains should come from the information the baseline throws away: IUCR, Block and everything in Date. They matter more than reshaping the columns you already use. I've ordered the items by the gain I expect, but those are hypotheses, and the checks at the end decide what stays.
Recommended transformations
1. Recover IUCR with a capped categorical, and lump rare levels

* Why: IUCR is the finest offence detail you have. Primary Type is only a coarse grouping of it. IUCR has more than 255 values, but its tail is long, so the 254 most frequent codes plus one OTHER bucket should cover nearly every row.
* Description: It is almost a function of IUCR, so don't encode it separately. Verify with `df.groupby("IUCR")["Description"].nunique().max()`.
* Location Description: Lump levels with fewer than about 100 rows into OTHER. HGB's categorical split sorts levels by their gradient statistics. A level with 12 rows can therefore get its own bin and overfit.
* Leakage: The vocabulary and frequency cut-offs are learned on train only. Unseen levels become NaN, which HGB handles natively.
* Check: Report the share of rows in OTHER, and compare ΔPR-AUC with and without IUCR. Break the gain down by Primary Type. It should come from types that have several IUCRs.

2. Block, street and a map-grid cell: cross-fitted target encoding plus count encoding

* Why: Arrests are strongly place-driven (hot spots, targeted patrols), and Block is currently unusable. With tens of thousands of levels at roughly 30–50 rows each, you need shrinkage. `TargetEncoder(smooth="auto")` pulls small blocks toward the global rate. Block, then street name, then a ~300 m grid cell gives back-off levels. Count encoding adds hot-spot volume and uses no labels.
* Leakage: `TargetEncoder.fit_transform` cross-fits internally (5 folds). Keep it inside the Pipeline so every CV fold refits it. Never encode before splitting. Unseen or NaN categories get the train mean.
* Check: Run a label-permutation test (code below). The score must fall to the base rate of about 0.139 PR-AUC. Also compare the encoded column's AUC on the training part with its AUC on the held-out part. If they differ a lot, the encoding is leaking.

3. Parse Date and handle the placeholder times explicitly

* Features: Build `hour`, `minute`, `dow`, `doy` and `t_days` (days since 2020-01-01, replacing Year).
* Placeholders: For rows at exactly 00:00:00 or 12:00:00, set `hour` and `minute` to NaN and add `ph_midnight` and `ph_noon` flags. Arrest rates of 4.9% and 2.9% against 13.9% overall show the flag carries real information, probably about how the report was made. If you left hour as 0 or 12, those rows would also add fake spikes to the real night and noon signal.
* Minute: Rounded minutes (:00, :15, :30) probably mean an estimated time, while precise ones suggest an officer or system recorded it. This is plausible but unproven, so test it.
* Other choices: `doy` subsumes month, so don't add both. `t_days` captures drift at finer resolution than Year (2020 unrest, recent-report lag).
* Leakage: None. All of it is row-local, and T0 is a constant.
* Check: Plot the hour histogram before and after. Ablate the flags and the hour fix separately. Compare arrest rates for minute%15==0 against other minutes.
* Caveat: Recent reports have had less time to produce an arrest, so `t_days` partly learns censoring. That is fine for this benchmark, but it won't extrapolate to brand-new reports.

4. Integer area codes become categorical (Beat, District, Ward, Community Area, nearest_station_district)

* Why: As numbers, HGB can only cut contiguous code ranges. A single categorical split can group any set of levels.
* Beat: At about 275 values it exceeds 255, so rare beats are lumped. Beat codes embed the district, so the number carries some hierarchy. Test Beat as categorical against Beat as numeric and keep the winner.
* Ward: Wards were redrawn in 2023, so check how Ward is assigned in your data before trusting it across years.
* Leakage: Same as item 1. The vocabulary comes from train only.
* Check: Assert that every categorical has at most 255 categories, and ablate the change.

5. Cheap geometry trees can't build with axis-aligned splits (expect small gains)

* Features: Distance and bearing from the Loop, 45°-rotated coordinates, `excess_station_km = dist_own − dist_nearest` and `own_is_nearest`. Trees need many splits to approximate a radius or a difference of two columns.
* Leakage: None. These are constants and row-local.
* Check: Ablate them as a group. Run permutation importance on held-out folds.

6. Weather and census: leave as they are

* Keep them numeric with NaN intact. Add no transformations.
* `hour_lst` was only the join key. Drop it.

Transformations that would not help

* Scaling, log or power transforms, and clipping of temp_c, precip_mm, distances and MEDINC. HGB bins by quantile, so any monotone transform produces identical bins. Outliers can't dominate.
* Imputation, and missing-indicator columns for precip_mm and lat/lon. HGB learns which way NaN goes at each split. Imputing erases that signal.
* One-hot encoding. It makes about 255 columns for Location Description alone, and HGB doesn't accept sparse input.
* Binning, polynomial terms, interactions and PCA. Trees already bin and find interactions.
* sin/cos encoding of hour, dow or doy. Wrap-around costs a tree one extra split, and sin/cos obscures thresholds. This is cheap to test, but I wouldn't expect a gain.
* Target encoding of low-cardinality columns such as Primary Type and FBI Code. Native categorical handling keeps more information and adds leakage risk.
* Re-deriving census values (per capita, ratios, logs). They take 77 values, one per Community Area, so Community Area already holds all of their information. Their only value is pooling neighbouring areas, which the raw numeric columns already give.
* SMOTE or resampling. Tune the decision threshold instead (see the evaluation section).

Pipeline
Requires scikit-learn ≥ 1.3. A ColumnTransformer outputs a plain array, so `categorical_features="from_dtype"` would see nothing. The code passes the categorical column indices instead.

```python
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, TargetEncoder

LOOP_LAT, LOOP_LON = 41.8819, -87.6278
T0 = pd.Timestamp("2020-01-01")                      # constant, not fitted

def build_row_features(df):
    """Stateless, row-local transforms. Nothing is learned here, so nothing can leak."""
    dt = pd.to_datetime(df["Date"], format="%Y-%m-%d %H:%M:%S")
    zero_min = (dt.dt.minute == 0) & (dt.dt.second == 0)
    midnight, noon = zero_min & (dt.dt.hour == 0), zero_min & (dt.dt.hour == 12)
    fake = midnight | noon
    out = pd.DataFrame(index=df.index)
    out["ph_midnight"] = midnight.astype("float32")
    out["ph_noon"] = noon.astype("float32")
    out["hour"] = dt.dt.hour.astype("float32").mask(fake)
    out["minute"] = dt.dt.minute.astype("float32").mask(fake)
    out["dow"] = dt.dt.dayofweek.astype("float32")
    out["doy"] = dt.dt.dayofyear.astype("float32")
    out["t_days"] = (dt.dt.normalize() - T0).dt.days.astype("float32")

    lat, lon = df["Latitude"], df["Longitude"]
    x = (lon - LOOP_LON) * np.cos(np.radians(LOOP_LAT)) * 111.32   # km east of the Loop
    y = (lat - LOOP_LAT) * 110.57                                  # km north
    out["dist_loop_km"] = np.hypot(x, y)
    out["bearing"] = np.arctan2(y, x)
    out["rot_u"], out["rot_v"] = (x + y) / np.sqrt(2), (x - y) / np.sqrt(2)
    out["geo_cell"] = np.floor(lat / 0.003) * 100_000 + (np.floor(lon / 0.004) + 30_000)

    out["excess_station_km"] = df["dist_own_station_km"] - df["dist_nearest_station_km"]
    both = df[["District", "nearest_station_district"]].notna().all(axis=1)
    out["own_is_nearest"] = (df["District"] == df["nearest_station_district"]).astype("float32").where(both)

    block = df["Block"].where(~df["Block"].str.contains("UNKNOWN", na=True))
    out["Block"], out["street"] = block, block.str.split(" ", n=1).str[1]
    out["Domestic"] = df["Domestic"].astype("float32")

    keep = ["Primary Type", "FBI Code", "Location Description", "IUCR", "District", "Ward",
            "Community Area", "nearest_station_district", "Beat", "Latitude", "Longitude",
            "TOT_POP", "MEDINC", "INCPERCAP", "UNEMP_RATE", "temp_c", "precip_mm",
            "dist_own_station_km", "dist_nearest_station_km"]
    return pd.concat([out, df[keep]], axis=1)

class CountEncoder(BaseEstimator, TransformerMixin):
    """Label-free level counts learned on the training fold; unseen/NaN -> NaN."""
    def fit(self, X, y=None):
        X = pd.DataFrame(X); self.maps_ = [X[c].value_counts() for c in X]; return self
    def transform(self, X):
        X = pd.DataFrame(X)
        return np.column_stack([X[c].map(m).to_numpy(float) for c, m in zip(X, self.maps_)])

def ordinal(**kw):
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                          encoded_missing_value=np.nan, **kw)

CAT_ALL  = ["Primary Type", "FBI Code", "District", "Ward", "Community Area", "nearest_station_district"]
CAT_LUMP = ["Location Description", "IUCR", "Beat"]   # long tails: cap at 255 incl. the OTHER bucket
HICARD   = ["Block", "street", "geo_cell"]
NUM = ["ph_midnight", "ph_noon", "hour", "minute", "dow", "doy", "t_days", "Domestic",
       "Latitude", "Longitude", "dist_loop_km", "bearing", "rot_u", "rot_v",
       "excess_station_km", "own_is_nearest", "dist_own_station_km", "dist_nearest_station_km",
       "TOT_POP", "MEDINC", "INCPERCAP", "UNEMP_RATE", "temp_c", "precip_mm"]
N_CAT = len(CAT_ALL) + len(CAT_LUMP)

def make_pipe():
    pre = ColumnTransformer([
        ("cat_all",  ordinal(), CAT_ALL),
        ("cat_lump", ordinal(min_frequency=100, max_categories=255), CAT_LUMP),
        ("te",  TargetEncoder(smooth="auto", cv=5, random_state=0), HICARD),  # cross-fitted on train
        ("cnt", CountEncoder(), HICARD),
        ("num", "passthrough", NUM),
    ], remainder="drop", sparse_threshold=0)       # categorical columns come first -> indices 0..N_CAT-1
    hgb = HistGradientBoostingClassifier(categorical_features=list(range(N_CAT)),
                                         random_state=0)   # + your existing hyperparameters
    return Pipeline([("rows", FunctionTransformer(build_row_features)), ("pre", pre), ("hgb", hgb)])

def evaluate(make_pipe, X, y, n_splits=5, seed=0):
    rows = []
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, y):
        p = make_pipe().fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1]
        yv = y.iloc[va]
        pr, rc, _ = precision_recall_curve(yv, p)
        rows.append(dict(pr_auc=average_precision_score(yv, p),
                         f1_at_05=f1_score(yv, p >= 0.5),
                         f1_best=(2 * pr * rc / np.clip(pr + rc, 1e-12, None)).max()))
    return pd.DataFrame(rows)

def permutation_check(make_pipe, X, y, seed=0):
    """Pipeline run on shuffled labels. PR-AUC must be ~ y.mean() (~0.139); more means leakage."""
    yp = pd.Series(np.random.default_rng(seed).permutation(y.to_numpy()), index=y.index)
    return evaluate(make_pipe, X, yp, n_splits=3)["pr_auc"].mean()
```

Here `X` is the 80% training frame with Arrest and the ID columns dropped. Keep Date, Block, IUCR and the other raw columns in it.
Evaluating it

* Use the training set only. Run the 5-fold evaluation above on it, and touch the 20% test set once at the end. Your cleaning step moved F1 by 0.0002, which is almost certainly noise. Run the baseline over a few seeds to get its fold-to-fold spread. Accept a change only if the paired per-fold difference exceeds about two standard errors.
* Add one group at a time. The order is IUCR, then time, then Block encodings, then categorical codes, then geometry. Record ΔPR-AUC and ΔF1 for each. PR-AUC is steadier than F1 at a fixed cutoff. `f1_best` is optimistic, but it is comparable across variants.
* Run a chronological check. Train on 2020 through mid-2026 and validate on the last few months. A random split lets Block encodings and `t_days` borrow from the same period's neighbouring rows. Gains that vanish in the chronological split won't carry over to future reports.
* Pick the F1 threshold from out-of-fold training predictions, not from the test set. At 14% positives, the best F1 cutoff is usually well below 0.5, and this may give more than any single transformation.
* Know what some features encode. For police-initiated offences (narcotics, weapons, prostitution), the offence record often exists because of the arrest. IUCR and Primary Type partly encode the outcome for those rows. That is legitimate if you predict at record-creation time, but it is not report-time prediction.

## Prompt 2: review of our implementation

Sent: version A of prompt 2 (`prompts.md`), in the **same chat** as prompt 1. Date: 2026-12-14. The message included `src/transformation.py`, `llm_checks.md` and the test F1 table, as the prompt lists.

### Response (pasted unedited)

---

The code has no direct path from the test labels, or from the target, into the features. The two things I'd act on are the hidden-duplicate check in section 1 and the freq-versus-target-encoding question in section 3.

## 1. Leakage

I found no direct leak:
- Every fitted object (the encoder, the train counts, the top-254 vocabulary) is fitted on train only. `transform()` never reads `Arrest` from the frame it transforms.
- The target encoding is cross-fitted on train rows.
- The group selection ran on a split of the training rows, and the test set was used for three runs only.
- `_check` verifies that `Arrest` and the row order are unchanged.

Three weaker risks remain. None is a bug in the code.

- **Duplicates and same-incident rows.** The target encoding's 5 folds, and the train/test split, are row-random. If one incident or case produces several rows, a sibling row in another fold or in train carries the label. That inflates the out-of-fold encodings and the test F1 alike. Check `df["Case Number"].duplicated().sum()`, and look at how many Case Numbers span train and test. If there are many, build the TE folds and the split with `GroupKFold` on Case Number.
- **Time and cluster dependence.** Block counts and target encodings use rows from the future and from the same day, such as a sweep that produced 30 arrests on one block. Both the validation split and the test set are random splits, so they share this advantage. Your numbers measure interpolation. Re-run the final comparison once on a chronological holdout, for example training on 2020 to mid-2026 and testing on the last months. Do this before you claim forward-looking performance.
- **Outcome-defined features.** For police-initiated offences, IUCR and Description are often recorded because of the arrest. Examples are retail theft, narcotics and weapons possession. This is not a code leak, but it matters for item 4.

I'd also add a deny-list to `_check`. At the moment only `Arrest` is blocked by name. `Date`, `Case Number` and `Updated On` are caught indirectly by the cardinality test, but a numeric `ID` would pass silently.

```python
FORBIDDEN = {"ID", "Case Number", "Updated On", "Arrest", "Date", "hour_lst"}
assert not FORBIDDEN & set(features)
```

## 2. Fragile or wrong in the code

- **Frequency encoding is off by one between train and test.** Train rows count themselves, but test rows don't. A block seen once in train gets `freq=1` for its own train row but also for a test row that has one train neighbour. `freq=0` never occurs in training. Use `count − 1` on the train side. A unique train value then lines up with an unseen test value. The effect is probably small, but the fix is one line, and the same counts also decide what the model does on unseen values.
- **The sklearn version branch.** I can't verify the 1.9 `TargetEncoder` API, so I'm not judging whether the parsed version check is right. A `try: ... except TypeError:` fallback would be sturdier than parsing `__version__`.
- **Categorical handling in the scorer.** `IUCR_cat` and the code columns come out as object columns. I can't see `split_and_score.py`. Make sure it builds the categorical dtype from train categories and applies the same mapping to test. Separate `astype("category")` calls on each frame would silently misalign codes on some sklearn versions.
- **`coord_sum` and `coord_diff` aren't 45° rotations in km.** A degree of longitude is about 0.75 of a degree of latitude at Chicago's latitude. This is harmless, since T4 was dropped.
- **The `te_IUCR` column stays in the frame after the swap.** Only the feature list drops it. That's fine, but `features.remove(...)` will raise if the group order ever changes.

## 3. Compared with my recommendations

| Area | You | Me | Verdict |
|---|---|---|---|
| IUCR | top-254 category (adopted) | same | Same conclusion. Category beats TE by +0.0020. |
| Time | 9 features, hour not NaN'd | NaN hour at placeholders, plus minute, `doy` and `t_days` | Your test shows NaN hour adds nothing, because the flags carry it. Mine each give +0.0003 to +0.0006, below your threshold. Try them as one bundle. |
| Codes as categories | dropped (+0.0003) | recommended | I was wrong to expect a gain. The baseline already has `Community Name` and `Station Name` as native categories, which are one-to-one with Community Area and District. Lat/lon and the census columns also identify the area. |
| Block / street / grid TE | TE and freq on Block | TE on Block, street and grid | None of these helped. My lumping of Location Description and my distance/bearing didn't help either. |
| Description | encoded | dropped as redundant | You measured the redundancy. Dropping it scored +0.0010, which is noise, so drop it for simplicity. |

Your ablations suggest something about what actually helps. Replacing the TE with a category for Description, Block and Beat individually changes F1 by +0.0008, −0.0013 and +0.0005, so about zero in total. But replacing all four columns with categories and removing every TE and freq column costs −0.0010. Adding back your +0.0020 IUCR gain implies the freq columns, which use no labels, are worth about +0.003. This assumes the effects add up, and that the single-column swaps kept the freq columns. If so, the label-fitted encoders add almost nothing. I would test two variants:

1. IUCR category plus freq columns only, with no TE.
2. The current final set minus the freq columns.

If variant 1 is within noise of 0.6323, use it. It removes the only label-fitted component and the sklearn version branch.

## 4. Do the results make sense?

- **The size of the jump is plausible.** The +0.07 is far above seed noise (0.0002 to 0.0005). The ablation says it comes from offence detail, not from location or time. Everything else you tested is worth under 0.003, apart from T1's +0.0077. My expectation that Block would be a strong second was wrong.
- **It is partly outcome-defined.** Retail theft, narcotics and weapons offences get their IUCR from the arrest itself. Report F1 by Primary Type, and once with those offence types removed. Otherwise a reader may take this as report-time prediction.
- **The headline test number is the best of four draws.** The three test refits give 0.6364 to 0.6370, while the main run gives 0.6381. The cleaned data shows the same pattern (0.5619 against 0.5605 to 0.5616). The main run uses seed 42 for both, so correlated luck is plausible. Quote the multi-seed mean, about 0.637, and +0.0757 for the gain.
- **Your noise estimate covers only model-seed noise.** It misses the variance from the choice of validation rows. Borderline calls such as IUCR (+0.0011 to +0.0022 across seeds) and Description (+0.0010) would be safer with 5-fold paired CV.
- **The validation-to-test gap is fine.** Transformed gains 0.0058 and cleaned gains 0.0036. The final fit has 25% more rows.
- **The arithmetic checks out.** Your deltas, the 23 to 40 feature count (23 + 9 time + 8 TE/freq, with IUCR_cat replacing te_IUCR) and the seed statistics are all consistent. `log_and_scale` giving exactly +0.000000 is the correct sanity result for a histogram tree.

