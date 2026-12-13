Model: Claude Sonnet 5.5 Medium
Date: 2026-12-06

### Prompt

I'm building a model to predict whether a reported Chicago crime leads to an arrest (binary classification, ~14% positive, evaluated with F1 on Arrest=True).
The model is sklearn HistGradientBoostingClassifier, which handles missing values natively. The data is 1.6M crimes (2020–2026) joined with census data by community area, police station locations, and hourly NOAA weather.

Here is an audit of the data quality problems:

COMP 333 cleaning audit: data/crimes_integrated.csv (1,618,004 rows, 32 cols, arrest rate 13.94%)
Train split (1,294,403 rows) shows the same patterns at ~80% of the counts. Audit only, nothing changed.

MISSING VALUES (row counts; arrest rate missing vs present)
1. precip_mm: 239,392 (14.8%). Not a join issue: 232,303 of these have temp_c (NOAA left the field
   blank); only 7,089 are real join misses (temp_c also missing). It is a NOAA reporting change:
   1.4% missing before 2025-09, 81.5% from 2025-09 on (220,125 rows). Meaning of blank is UNCERTAIN
   (after the change, present values are rainier, so blank leans towards "no rain" but not cleanly).
   Arrest 15.5% vs 13.7%.
2. Coordinates: 25,780 (1.6%) missing Latitude/Longitude/dist_nearest_station_km/nearest_station_district
   together (dist_own_station_km: 25,878). Arrest 13.8% vs 13.9%, but their crime-type mix predicts 16.6%.
3. "Location unknown" group: 2,166 rows have ALL of Block "...UNKNOWN AVE", Ward 0, District 61,
   Community Area missing and no coordinates. Related counts: Ward 0 = 2,204; District 61 = 2,168
   and District 31 = 98 (no police station, so Station Name/Address missing: 2,266); Community Area
   missing = 2,341 (Part C turned 0 into NaN, so census columns are missing too). Arrest ~1.9-2.0% vs 14.0%.
4. Location Description: 9,123 missing (0.56%). Arrest 0.24% vs 14.0% (type mix predicts 3.1%):
   strong signal in the missingness itself.
5. Ward: 34 missing (separate from the 2,204 Ward-0 rows).

DUPLICATES (all HOMICIDE: one row per victim)
6. 184 Case Numbers repeat (394 rows, 210 extra). 38 extra rows are exact copies except ID.
   65 repeated Case Numbers have rows in BOTH train and test (leakage risk). 3 disagree on Arrest.

INVALID / SUSPICIOUS VALUES
7. 2 rows (IDs 12852880, 12848210; both in train) have coordinates in Missouri (36.62, -91.69),
   661-679 km from stations. 1 more row is 35 km from its station (UNKNOWN AVE). No other coordinates
   fall outside the Chicago box.
8. Beat does not match District for 188 rows (e.g. Beat 1654 in District 31).
9. Placeholder-looking times: 60,824 rows at exactly 00:00 (median minute has 469), arrest 4.9%;
   40,229 at exactly 12:00, arrest 2.9%; 6,551 at 00:00 on the 1st of a month. Their weather was
   joined to that placeholder hour.
10. Location Description: 23 pairs differ only in punctuation ("HOTEL / MOTEL" vs "HOTEL/MOTEL");
    the rarer spelling covers 2,896 rows. A few likely same-place pairs (NURSING / RETIREMENT HOME vs
    NURSING HOME/RETIREMENT HOME). Vague: "OTHER (SPECIFY)" 28,046, "OTHER" 1,392. 19 values have <=5 rows.
11. Primary Type: "CRIM SEXUAL ASSAULT" (77 rows) is the pre-2020 name of "CRIMINAL SEXUAL ASSAULT" (11,533).

NOT PROBLEMS
12. No temp_c/precip_mm outside physical limits, no negative distances (temp -23.9..37.8 C, precip max 49.5 mm/h).
13. IQR "outliers" that are legitimate: Longitude 10,702 (10,700 are O'Hare, inside Chicago),
    precip_mm every rainy hour (Q1=Q3=0), INCPERCAP ~93.7k rows (whole high-income communities),
    dist_*_station_km high side (O'Hare area).

For the CLEANING stage only (missing values, duplicates, invalid values, outliers; not encoding or feature selection), what should I do for each problem and why? For each recommendation, say whether it should be fitted on the training data only, and how it could affect F1.

### Response

Nearly everything here is either a deterministic rule or a "leave it alone". Because HistGradientBoosting handles NaN natively, the main risk is that cleaning destroys signal. I haven't re-run anything; this rests on your audit numbers.

**Fit on train only?** Two kinds of step:
- **Rule-based fixes** use no statistics from the data: renames, spelling maps, domain-knowledge bounds, flags. They are safe to apply to train and test identically.
- **Anything learned from the data** (imputation values, clip percentiles, rare-category thresholds, data-derived cutoffs) must be fit on train only.

Almost nothing below is the second kind.

## Missing values

**1. precip_mm (14.8%)**
- **Action:** Leave it as NaN. Don't fill with 0, because the audit says blank is only "leaning" no-rain, and 0 would merge it with real dry hours. Don't impute from temp or neighbouring hours.
- **Fit on train?** Nothing is fitted.
- **F1:** About zero. HGB sends NaN down a learned branch. The 15.5% vs 13.7% gap is mostly the 2025-09 regime change, so missingness acts as a date proxy. That is harmless with a random split but a drift risk for future data. Say so in the report.

**2. Missing coordinates (1.6%)**
- **Action:** Leave as NaN, and don't use centroid or community-area imputation. It would invent precise locations and fake distance-to-station values.
- **Fit on train?** N/A. If you impute anyway, it must be train-only.
- **F1:** Negligible. Arrest is 13.8%, the same as average, so there's little signal to lose or gain.

**3. "Location unknown" group (~2.2k rows)**
- **Action:** Keep these rows. Convert Ward 0 to NaN (a placeholder, not a ward). Leave District 61/31 as codes. Don't drop the rows, because the test set has them too and the model should learn they are ~2% arrest.
- **Fit on train?** No, it's a rule.
- **F1:** Small but positive. These are easy true negatives, and dropping them from train only would hurt precision on the test copies.

**4. Location Description missing (0.56%)**
- **Action:** Leave as NaN, which becomes its own category at the encoding stage. Never impute with the mode. The 0.24% arrest rate is the strongest missingness signal in the data.
- **Fit on train?** Nothing is fitted.
- **F1:** Preserving it helps a little. Mode-imputing would cost a little.

**5. Ward, 34 missing**
- **Action:** Leave as NaN. Ward isn't a function of community area, so there's nothing safe to fill from.
- **Fit on train?** N/A.
- **F1:** None.

## Duplicates

**6. Repeated Case Numbers**
- **Don't dedupe by Case Number.** Homicides get one row per victim, so these are legitimate rows, including the 3 with disagreeing Arrest.
- **Drop the 38 exact copies (all columns except ID), keeping the first.** This is a rule, so apply it to train and test. It changes the test set trivially, so note it in your results.
- **Fix the leakage:** for the 65 Case Numbers in both splits, drop the train copies and leave test untouched. This only uses which Case Numbers appear in test, not labels. The cleaner long-term fix is a grouped split by Case Number, but that changes your saved test IDs and invalidates the baseline.
- **F1:** The effect is small because it's ~0.1% of rows, but homicides skew positive. The leakage inflates test F1 slightly, so you should expect a small drop after the fix. That's honest, not a regression.

## Invalid or suspicious values

**7. Missouri and 35 km coordinates (3 rows)**
- **Action:** Set Latitude, Longitude and the dist_* / nearest_station columns to NaN. Don't drop the rows.
- **Fit on train?** No. Define the Chicago bounding box from domain knowledge, not from train quantiles.
- **F1:** No measurable change. HGB bins features, so extremes barely matter. This is for correctness.

**8. Beat/District mismatch (188)**
- **Action:** Leave as is and document it. You can't tell which field is wrong, and setting both to NaN loses information.
- **F1:** None.

**9. Placeholder times (00:00 and 12:00)**
- **Action:** Add a boolean `time_is_placeholder` flag for exact 00:00:00 and 12:00:00 (a rule). Set hour and minute to NaN on flagged rows so they don't pollute real midnight and noon. Keep the flag, since the 4.9% and 2.9% arrest rates are real signal.
- **Weather on those rows:** consider NaN-ing it too, since it was joined to a fake hour. Only do that if it helps in train cross-validation. Temperature is autocorrelated, so the damage is probably small.
- **Fit on train?** The rule isn't fitted. If you also flag other "round" times based on frequency, derive that list from train only.
- **F1:** This is probably the most meaningful change here. It covers ~6% of rows with a very different arrest rate. If only hour is used as a feature, hour 0 and hour 12 are blurred, and the flag fixes that.

**10. Location Description variants**
- **Action:** Normalise punctuation and whitespace ("HOTEL / MOTEL" → "HOTEL/MOTEL") with a deterministic function. Hand-map the few clear same-place pairs.
- **Keep "OTHER" and "OTHER (SPECIFY)" separate.** Their arrest rates may differ, and merging them is a judgement call.
- **Defer rare-value grouping (≤5 rows).** That is a frequency threshold, i.e. encoding, and must be fit on train.
- **Fit on train?** The normalisation is a rule. Rare grouping is train-only.
- **F1:** Tiny positive. The rarer spelling covers 2,896 rows (0.18%).

**11. CRIM SEXUAL ASSAULT → CRIMINAL SEXUAL ASSAULT**
- **Action:** Apply a rename rule to both splits.
- **F1:** Tiny. It avoids an unseen category at test time and improves stats for a small class.

## Not problems (12–13)
- **Action:** Don't clip, winsorise, or drop. Trees are insensitive to scale, and clipping would erase the O'Hare, high-income and rainy-hour signal.
- **Fit on train?** No transform, so nothing to fit.
- **F1:** Clipping can only hurt here.

## Practical notes
- **Expected overall effect:** modest. Cleaning here protects signal rather than creating it. The placeholder-time flag and not imputing Location Description are the likeliest gains, and the leakage fix may lower F1 slightly.
- **Evaluate one change at a time** with cross-validation on train, using your shared scoring module, and log each in your improvement table.
- **Re-tune the decision threshold** on train CV after cleaning. F1 on a 14% class is very sensitive to it, and cleaning shifts the predicted probabilities. Never tune it on the test set.

I can turn this into a `src/cleaning.py` with each step as a separate, toggleable function so you can ablate them, if you'd like.
