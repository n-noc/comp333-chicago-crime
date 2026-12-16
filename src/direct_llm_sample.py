"""Direct LLM prediction: draw the sample and write the prompt batches.

Draws a fixed random sample of the held-out test rows (stratified on Arrest, so it keeps the real
arrest rate) plus labelled example rows from the training rows, and writes self-contained prompt
files. Each file holds the instructions, the same labelled examples, and one batch of unlabelled
test rows. Paste one file into a NEW chat per LLM, with no tools, and save the reply.

Run from the repository root (needs data/crimes_integrated.csv):

    python -B src/direct_llm_sample.py

Writes
    prompts/direct_llm/batches/batch_01.txt ...   what to paste into the chat
    results/direct_llm/sample.csv                 row, id, arrest, batch (the answer key; never shown to the LLM)

What the LLMs see: the report's own fields (what is known when a report is entered), not the
Arrest column of the test rows and none of ID, Case Number, Updated On, hour_lst or the weather.
Weather is left out because the pipeline also drops it (it can't be shown to be available at
report entry). The labelled examples come from training rows only, and only from cases whose Case
Number is not in the test set.
"""
import argparse
from pathlib import Path

import pandas as pd

from split_and_score import ROOT, TARGET, load_integrated, load_split

SEED = 42
N_TEST, N_EXAMPLES, BATCH = 1000, 200, 100

# Columns shown to the LLM. Same information the model has (raw fields), without duplicates
# of each other (Community Area / Name, Station / District) and without identifiers.
COLUMNS = ["Date", "Block", "IUCR", "Primary Type", "Description", "Location Description",
           "Domestic", "Beat", "District", "Ward", "Community Name", "FBI Code",
           "Latitude", "Longitude", "TOT_POP", "MEDINC", "INCPERCAP", "UNEMP_RATE",
           "dist_own_station_km"]
PAD = {"IUCR": 4, "Beat": 4}          # the data portal keeps the leading zeros

INSTRUCTIONS = """\
You are given reported crimes from Chicago (January 2020 to October 2026). For each report, predict whether it led to an arrest.

PART 1 has {n_examples} past reports with their outcome (the Arrest column: True means an arrest was made).
PART 2 has {n_rows} new reports without the outcome, numbered in the "row" column.

Task: for every report in PART 2, predict whether an arrest was made. About 14% of all reports in this data end in an arrest. Your answers are scored with F1, with arrest as the positive class.

Rules:
- Use only the data in this message. Do not use web search, code or any other tool.
- Answer with exactly one line per PART 2 row, in the form: row,prediction,probability
  where prediction is 1 (arrest) or 0 (no arrest), and probability is your estimate, between 0 and 1, that an arrest was made.
- No header, no explanation, no other text. All {n_rows} rows must be answered.
"""


def stratified(df, n, seed):
    """n rows with the same share of arrests as df, shuffled."""
    n_pos = round(n * df[TARGET].mean())
    parts = [df[df[TARGET]].sample(n_pos, random_state=seed),
             df[~df[TARGET]].sample(n - n_pos, random_state=seed)]
    return pd.concat(parts).sample(frac=1.0, random_state=seed)


def render(df, with_row=None, with_label=False):
    """CSV text of the LLM columns (optionally a leading row number, optionally the Arrest label)."""
    out = df[COLUMNS].copy()
    for col, width in PAD.items():
        out[col] = out[col].map(lambda v: v if pd.isna(v) else str(v).zfill(width))
    for col in ["Latitude", "Longitude"]:
        out[col] = out[col].round(4)
    out["dist_own_station_km"] = out["dist_own_station_km"].round(2)
    for col in ["Ward", "District", "TOT_POP", "MEDINC", "INCPERCAP"]:
        out[col] = out[col].round(0).astype("Int64")
    out["UNEMP_RATE"] = out["UNEMP_RATE"].round(3)
    if with_row is not None:
        out.insert(0, "row", with_row)
    if with_label:
        out[TARGET] = df[TARGET].map({True: "True", False: "False"})
    return out.to_csv(index=False)


def build(df, out_prompts, out_results, n_test=N_TEST, n_examples=N_EXAMPLES, batch=BATCH, seed=SEED):
    train_df, test_df = load_split(df)
    # Examples: training rows only, and not from a case that also appears in the test set.
    safe = train_df[~train_df["Case Number"].isin(set(test_df["Case Number"].dropna()))]
    examples = stratified(safe, n_examples, seed)
    sample = stratified(test_df, n_test, seed)
    assert set(examples["ID"]).isdisjoint(set(test_df["ID"])), "an example is a test row"
    assert not set(examples["Case Number"].dropna()) & set(test_df["Case Number"].dropna())

    sample = sample.reset_index(drop=True)
    sample["row"] = sample.index + 1
    sample["batch"] = (sample["row"] - 1) // batch + 1
    key = sample[["row", "ID", TARGET, "batch"]].rename(columns={"ID": "id", TARGET: "arrest"})

    out_prompts.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)
    key.to_csv(out_results / "sample.csv", index=False)
    example_text = render(examples, with_label=True)
    for b, rows in sample.groupby("batch"):
        text = (INSTRUCTIONS.format(n_examples=len(examples), n_rows=len(rows))
                + "\nPART 1: past reports with outcome\n\n" + example_text
                + "\nPART 2: reports to predict (rows " f"{rows['row'].min()}-{rows['row'].max()})\n\n"
                + render(rows, with_row=rows["row"].to_numpy()))
        (out_prompts / f"batch_{b:02d}.txt").write_text(text, encoding="utf-8", newline="\n")
    return key, examples


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-test", type=int, default=N_TEST)
    ap.add_argument("--n-examples", type=int, default=N_EXAMPLES)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--out-prompts", type=Path, default=ROOT / "prompts" / "direct_llm" / "batches")
    ap.add_argument("--out-results", type=Path, default=ROOT / "results" / "direct_llm")
    a = ap.parse_args()
    key, examples = build(load_integrated(), a.out_prompts, a.out_results, a.n_test, a.n_examples, a.batch)
    print(f"Sample: {len(key):,} test rows ({key['arrest'].mean():.2%} arrests) in {key['batch'].nunique()} batches; "
          f"{len(examples)} labelled examples ({examples[TARGET].mean():.2%} arrests).")
    print(f"Wrote {a.out_prompts} and {a.out_results / 'sample.csv'}")
