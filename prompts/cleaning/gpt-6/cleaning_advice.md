Model: GPT-6.2 (Light)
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
Use the arrest label only for evaluation—not to decide which rows to clean or how to clean them. The audit’s arrest rates help identify patterns to preserve, but using those rates to make row-level cleaning decisions would leak the target. Keep a raw copy of the affected columns so each change is reversible.

| Audit item | Recommendation | Fit on training data only? | Possible effect on Arrest=True F1 |
|---|---|---|---|
| **1. `precip_mm` missing** | Keep the missing values. Most are NOAA blanks after a reporting change, and a blank is not reliably equivalent to zero rain. Optionally add a missingness flag; do not fill blanks with zero. Keep the small number of genuine join misses missing too. | **No** for preserving nulls or adding a null flag. Any learned imputation value would be training-only, but I would avoid imputing this field. | Preserving missingness lets the model use the distinction between reported precipitation and blank values. Filling blanks with zero could introduce false weather information and hurt F1. |
| **2. Coordinates and derived distances missing together** | Leave these values missing. Consider a flag for missing location data. Don’t impute coordinates from community or ward: that would create artificial precision. | **No** for a null flag. A learned imputation scheme, if tried, must be fit on training data only. | Missingness may carry information because the affected crimes have a different crime-type mix. Keeping it available may help F1; arbitrary imputation could dilute that signal. |
| **3. “Location unknown” group** | Preserve the original sentinel values such as Ward 0 and District 61, and preserve the missing community area and census fields. Don’t assign a community area or census values, or treat District 61 as a real police district. A flag for the all-unknown pattern is reasonable. | **No** for recognizing the explicit sentinel pattern or adding the flag. Any learned filling of census values would be training-only; preferably leave them missing. | The group has a very different arrest rate, so replacing its missingness with typical area values could remove useful signal and lower F1. |
| **4. `Location Description` missing** | Leave it missing and optionally add a missingness flag. Its missingness itself is informative; don’t replace it with the most common description or a guessed label. | **No** for a null flag. A learned replacement would be training-only, but is not recommended. | Imputation could erase the strong low-arrest pattern among missing descriptions, potentially reducing F1. |
| **5. Ward missing (34 rows)** | Leave missing. Don’t infer Ward from other fields unless you can verify the source mapping. | **No** to preserve missingness. Any learned imputation would be training-only. | Likely a small overall effect given the count, but guessed values could misclassify these records. |
| **6. Repeated homicide case numbers** | **Do not deduplicate by Case Number.** These are victim-level rows, so a repeated case can represent distinct victims and even different arrest labels. The 38 rows that match except for ID need source-level review before removal; matching fields alone don’t prove they are duplicate victims. Keep all rows unless a stable victim or record key confirms duplication. Split train/test by Case Number (or otherwise keep every case wholly in one split), and use grouped cross-validation. | The split/grouping is not a fitted cleaning transform. Deduplication based on a verified stable key is deterministic and needs no training fit. | Case leakage can make validation F1 look better than performance on unseen cases. Grouping may lower the estimate but makes it more trustworthy. Removing legitimate victim rows could distort the positive rate and hurt F1. |
| **7. Missouri coordinates and the 35 km case** | Treat the two Missouri points as invalid Chicago locations: set coordinates and distances derived from them to missing, and add an invalid-coordinate flag. Investigate the 35 km UNKNOWN AVE point; if it cannot be verified, handle it the same way. Don’t discard the crime row. Keep O’Hare coordinates and large legitimate Chicago distances. | **No** for the specified geographic validity rule, derived-field cleanup, or flag. If you estimate a boundary from the data, estimate it on training data only. | Invalid locations can create misleading splits in the model. Correcting them may help F1; deleting rows risks losing valid labeled examples. |
| **8. Beat–District mismatches** | Don’t silently “correct” either field without a trusted beat-to-district reference. Preserve the reported values and, if useful, flag mismatches using a verified mapping. If the mapping is incomplete or uncertain, leave the values as reported. | **No** for a fixed, trusted mapping or the resulting flag. A mapping inferred from this dataset should be learned from training data only. | Correcting the wrong field could improve consistency; guessing could inject errors. With only 188 rows, the overall F1 effect is likely small. |
| **9. Placeholder-looking times** | Keep the reported timestamps and flag likely placeholders (for example, exactly midnight or noon). Since weather was joined to those placeholder hours, set the joined hourly weather fields to missing for flagged rows unless you can establish the actual crime hour. Don’t shift the time or substitute an estimated hour. | **No** if the flag rule is fixed in advance. If you choose thresholds by examining the data, choose them using training data only. | Preventing false weather associations may help F1. The flag preserves possible signal in the placeholder pattern. Changing the hour by guesswork could hurt it. |
| **10. Location Description variants and vague/rare values** | Normalize punctuation variants that are confirmed to mean the same thing, using a fixed mapping. Keep vague labels such as “OTHER” and “OTHER (SPECIFY)” distinct unless source documentation supports merging them. Retain rare values unless there is a clear data error. | **No** for a fixed, documented mapping. Any rule that groups labels based on observed frequency must be determined from training data only. | Combining true spelling variants can reduce fragmentation and may help F1. Merging distinct vague or rare categories can erase useful distinctions. |
| **11. `CRIM SEXUAL ASSAULT` name variant** | Merge it with `CRIMINAL SEXUAL ASSAULT` if documentation confirms the older label is an alias for the same crime type. Otherwise preserve the original label. | **No** for a confirmed semantic alias. A mapping inferred from labels alone should be checked against a source, not learned using arrest outcomes. | A confirmed merge avoids treating a tiny legacy spelling as a separate pattern and may improve generalization; the F1 effect is likely small. |
| **12. Physical limits and negative distances** | No cleaning needed based on the audit: the reported temperature and precipitation values are plausible, and distances are nonnegative. | Not applicable. | Altering valid measurements could remove useful signal and lower F1. |
| **13. IQR “outliers”** | Don’t cap or remove the cited longitude, precipitation, income-per-capita, or distance values. The audit gives plausible explanations, including O’Hare and high-income communities. In particular, an IQR rule would label every rainy hour as an outlier because most precipitation values are zero. | **No action recommended.** If you later use any statistical outlier rule, fit its thresholds on training data only. | Capping or dropping these legitimate values could erase geographic or weather signal and hurt F1. |

A few implementation points:

- Apply fixed, source-backed corrections consistently to train, validation, and test. Fit anything that estimates a value, threshold, or frequency grouping on the training data only; use validation data for model and threshold choices, and leave the test set for final evaluation.
- Keep missingness flags only if they’re useful as model inputs; adding them is a feature choice, but they don’t require statistical fitting.
- F1 depends on the classification threshold. Compare cleaning choices using the same validation split and tune the threshold on validation data, then report test F1 once. Don’t use test-set F1 to decide cleaning rules.