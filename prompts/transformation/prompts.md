# Transformation stage: prompts

Send **the same text** to both LLMs (Claude Sonnet 5.5 and GPT-6.2), each in a **new chat**
with no earlier project context, so the two answers can be compared fairly. Paste each full
answer, unedited, into `claude-sonnet-5.5/response.md` and `gpt-6.2/response.md`, with the date
and the exact model name shown in the app.

Prompt 1 asks for recommendations before seeing our code. Prompt 2 asks the same LLM to review our
implementation (`src/transformation.py`) and its results: in the same chat when that chat still
exists, otherwise in a new chat that starts with the LLM's own prompt-1 answer (version B below).
Each response file says which version was used.

---

## Prompt 1: recommendations

```
I'm building a model to predict whether a reported Chicago crime leads to an arrest
(binary classification, ~14% positive, metric: F1 with Arrest=True as the positive class).
Model: sklearn HistGradientBoostingClassifier with categorical_features="from_dtype"
(native categorical support allows at most 255 categories per feature; it handles NaN natively).
Data: 1.6M crimes (2020-2026) from the Chicago data portal, joined with census data by community
area, police station locations, and hourly NOAA weather. Split: fixed stratified 80/20
(1,294,403 train / 323,601 test). The data is already cleaned (renamed categories, normalized
Location Description spellings, bad coordinates and placeholder values set to NaN).

Columns (32):
- IDs / never features: ID, Case Number, Updated On (can change after an arrest), Arrest (target)
- Date: text "YYYY-MM-DD HH:MM:SS". About 60,800 rows are at exactly 00:00:00 and 40,200 at
  exactly 12:00:00 (arrest rates 4.9% and 2.9%, vs 13.9% overall), probably placeholder times.
- hour_lst: text "YYYY-MM-DD HH:MM", the weather join key (same hour as Date)
- Year: integer 2020-2026
- Block: text like "001XX W CONGRESS PKWY" (tens of thousands of values; some "...UNKNOWN AVE")
- IUCR: offence code text like "0486", "041A" (> 255 values)
- Primary Type: ~30 categories; Description: offence detail text (> 255 values)
- FBI Code: ~26 categories; Location Description: ~169 categories
- Domestic: boolean
- Beat (~275 values), District (~24), Ward (1-50), Community Area (1-77),
  nearest_station_district (1-25): integer codes, currently read as numbers
- Latitude, Longitude (1.6% missing)
- Community Name, TOT_POP, MEDINC, INCPERCAP, UNEMP_RATE: census values per community area
  (77 distinct values each)
- Station Name, Station Address: police station of the row's District
- temp_c (-23.9 to 37.8), precip_mm (0 to 49.5, 75% zeros, 14.8% missing)
- dist_own_station_km, dist_nearest_station_km: km to the row's own / the nearest police station

The baseline uses every column except the never-features and the text columns with > 255
categories (so Date, hour_lst, Block, IUCR and Description are dropped). Baseline F1 = 0.5615;
after cleaning, 0.5617.

Task: recommend the data TRANSFORMATIONS for this stage (not cleaning, not feature selection,
not model tuning): how to prepare the categorical, numerical, and time features for this model.
For each recommendation, say why it should help this specific model and data, how to avoid
leaking the target or test data, and how I could check that it worked. Also say which common
transformations would NOT help here, and why. Give Python code for your recommended pipeline.
```

---

## Prompt 2: review of our implementation

Sent after both scripts have run on the real data. Version A goes in the same chat as prompt 1.
Version B is for a new chat, when the prompt-1 chat is no longer available: it is the same text,
preceded by the LLM's own prompt-1 answer, so it reviews our code against its own advice.

Attach or paste:
- `src/transformation.py`
- `results/transformation/llm_checks.md` (every decision, made on a validation split)
- the F1 table from `results/transformation/transformation_results.md` (test set)

**Version A (same chat)**

```
Here is the transformation code we wrote, the decisions we made on a validation split of the
training rows (each of our groups alone, two checks, and every suggestion of yours and of another
LLM that differs from ours), and the final F1 on the test set. Please review it:
1. Is there any way the target or the test set leaks into the features?
2. Is anything wrong or fragile in the code?
3. Compare it with your own recommendations: what did we do differently, and which choice
   is better for this model and data?
4. Do the results make sense? Is anything suspicious?

[paste src/transformation.py]
[paste results/transformation/llm_checks.md]
[paste the F1 table from transformation_results.md]
```

**Version B (new chat)**

```
Earlier, in another chat, you gave our team the recommendations below for transforming the
features of a Chicago crime arrest model (HistGradientBoostingClassifier, F1 with Arrest=True).

[paste your prompt-1 answer from the response file]

[then the full text of version A, from "Here is the transformation code" to the end]
```
