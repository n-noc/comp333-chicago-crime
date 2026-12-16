# Direct LLM prediction (Person 6)

Section 3 of the project: give an LLM the data with the target column, ask it to predict, and score it on
the same held-out test rows and the same metric (F1, Arrest=True) as the trained pipeline.

## What the LLMs get

- **Sample:** 1,000 test rows, drawn at random from `data/test_ids.csv` and stratified on Arrest, so the
  arrest rate is the real one (13.9%). The answer key is `results/direct_llm/sample.csv`; the LLMs never see it.
- **Examples:** 200 labelled reports from the training rows only (14.0% arrests), the same 200 in every file.
  None of them shares a Case Number with a test row.
- **Fields:** the report's own columns (date, block, IUCR, offence type and description, location,
  domestic, beat, district, ward, community and its census figures, coordinates, distance to its station).
  Not given: Arrest of the test rows, ID, Case Number, Updated On, and the weather (the pipeline drops it too).
- **Files:** `batches/batch_01.txt` to `batch_10.txt`. Each one is a complete prompt (instructions, the
  200 examples, 100 test rows), so each goes into its **own new chat**. Made by `python -B src/direct_llm_sample.py`.

## The two LLMs

Claude Sonnet 5.5 and GPT-6.2. Write the exact name and effort setting shown in the app in each
`settings.md`, and use the same settings for all ten chats of one LLM.

## How to run it

For each LLM, and for each batch 1 to 10:

1. Open a **new chat** with that model. Turn off web search, code execution and any other tool.
   (Use the chat app, not Claude Code or an agent.)
2. Paste the whole file `batches/batch_NN.txt`, send it, and wait for the answer.
3. Copy the answer **unedited** into `prompts/direct_llm/<llm>/responses/batch_NN.txt`, where `<llm>` is
   `claude-sonnet-5.5` or `gpt-6.2`. One line per row, like `17,1,0.82`.
4. If the reply is cut off or skips rows, resend the same file in a new chat and keep the first reply too
   (as `batch_NN_failed.txt`, which the scorer ignores). Say so in `settings.md`.

Also save `prompts/direct_llm/<llm>/settings.md`:

```
Model (exact name shown in the app):
Effort / thinking setting:
Tools: none (web search off, code execution off)
Date:
Chats: a new chat for every batch: yes
Problems (replies resent, cut off, wrong format):
```

## Score it

```bash
python -B src/score_direct_llm.py
```

Compares each LLM, the baseline model and the final pipeline on the same rows (F1 with a bootstrap
interval, precision, recall, ROC AUC, and the paired gap to the pipeline). Writes
`results/direct_llm/direct_llm_results.md` and `.csv`. If some batches are still missing it scores only the
rows every LLM has answered, so you can check partial results. Unit tests: `python -m pytest -q tests/test_direct_llm.py`.
