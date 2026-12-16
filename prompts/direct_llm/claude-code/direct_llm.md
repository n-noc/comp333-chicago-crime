Tool: Claude Code (Claude Sonnet 5.5)
Date: 2026-12-15 to 2026-12-16

# Direct LLM prediction (Person 6): how Claude Code was used

Claude Code was the coding and writing assistant for this stage. It is separate from the two LLMs being
compared (Claude Sonnet 5.5 and GPT-6.2 in their chat apps, saved in the folders next to this one).

This is a summary of the session, not a full transcript. The prompts are quoted as typed.

## Prompts and what came out of them

| Prompt | What Claude Code produced |
|---|---|
| "This is how its split. [...] Im gonna be doing Person 6" | The plan for the stage |
| "go ahead with Sonnet 5.5 and GPT-6.2" | `src/direct_llm_sample.py`, the 10 batch prompts, `src/score_direct_llm.py`, `tests/test_direct_llm.py` and the folder's README |
| Pasted replies from both LLMs, one batch at a time | Response files saved and scored after each batch; aided step by step in `results/direct_llm/` after batch 10 |
| "I want you to divide the explanation the way you would answer it" | An outline of the explanation in the final notebook, later reworded by Claude Code on request and edited by hand |
| "Explain the code that needs to be added in the bottom of the colab, guide me step by step" | The two code cells under "Direct LLM prediction" in `notebooks/final_colab.ipynb` |
| "How do i run the two analysis chats" | `analysis_prompt.txt`, then a check of the counts in both replies |
| "Draft me the analysis section to put in the readme" | "How the replies were checked" and "Choices made" in the folder's README, organized a few times on request |

## What was checked

- The scorer has 11 unit tests, and it rejects a batch with missing, extra, repeated or badly formatted rows.
- Rerunning the scorer on the saved replies gives the same results as the committed file.
- The counts in the two analysis replies were recomputed from the 200 examples with a script.
- The 20 prediction chats and 2 analysis chats were run by hand, and the police-found breakdown was run again
  from the terminal by the stage owner.

## What Claude Code got wrong

- The first `analysis_prompt.txt` still contained the prediction instructions, so GPT-6.2 asked for rows that
  were not there. The file was fixed and both analyses were run on the fixed version.
- Its first description said the LLMs flagged narcotics and weapons reports and almost nothing else. The
  breakdown showed they flagged about 10% of the other reports, so that wording was dropped.
