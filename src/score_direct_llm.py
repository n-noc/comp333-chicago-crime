"""Direct LLM prediction: parse the LLMs' answers and compare them with the pipeline.

Run from the repository root, after the replies are saved:

    python -B src/score_direct_llm.py

Reads
    results/direct_llm/sample.csv                      the answer key written by direct_llm_sample.py
    results/modeling/test_predictions.csv              the baseline and the final model on every test row
    prompts/direct_llm/<llm>/responses/batch_NN.txt    each LLM's reply, pasted unedited

Every folder under prompts/direct_llm/ that has a responses/ folder is scored as one LLM. If some
batches are missing for an LLM, only the rows answered by EVERY LLM are compared, and the number of
rows is reported. Writes results/direct_llm/direct_llm_results.md and .csv.

A reply line looks like  `17,1,0.82`  (row, prediction, probability). Code fences and blank lines
are ignored; any other line is an error, so a reply that drifted from the format is noticed.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^\s*(\d+)\s*[,;\t]\s*([01])\s*[,;\t]\s*(\d*\.?\d+)\s*$")
BOOTSTRAPS = 2000


def parse_response(text):
    """{row: (prediction 0/1, probability)} from one reply. Raises on a line it can't read or a repeated row."""
    out = {}
    for n, line in enumerate(text.splitlines(), 1):
        stripped = line.strip().strip("`")
        if not stripped or stripped.lower().startswith(("csv", "row,")):
            continue
        m = LINE.match(stripped)
        if not m:
            raise ValueError(f"line {n} is not 'row,prediction,probability': {line!r}")
        row, pred, prob = int(m.group(1)), int(m.group(2)), float(m.group(3))
        if not 0 <= prob <= 1:
            raise ValueError(f"line {n}: probability {prob} is outside 0-1")
        if row in out:
            raise ValueError(f"line {n}: row {row} is answered twice")
        out[row] = (pred, prob)
    return out


def load_llm(folder, key):
    """DataFrame (row, pred, prob) for the batches this LLM has answered; checks rows against the key."""
    frames, missing = [], []
    for b, rows in key.groupby("batch"):
        path = folder / "responses" / f"batch_{b:02d}.txt"
        if not path.exists():
            missing.append(b)
            continue
        got = parse_response(path.read_text(encoding="utf-8"))
        want, have = set(rows["row"]), set(got)
        if want - have or have - want:
            raise ValueError(f"{path.name}: missing rows {sorted(want - have)[:10]}, "
                             f"unexpected rows {sorted(have - want)[:10]}")
        frames.append(pd.DataFrame({"row": list(got), "pred": [v[0] for v in got.values()],
                                    "prob": [v[1] for v in got.values()]}))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["row", "pred", "prob"])
    return df, missing


def counts(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    return (y & p).sum(), (~y & p).sum(), (y & ~p).sum(), (~y & ~p).sum()


def f1_from(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def metrics(y, p, prob=None):
    tp, fp, fn, tn = counts(y, p)
    out = {"F1": f1_from(tp, fp, fn), "precision": tp / (tp + fp) if tp + fp else 0.0,
           "recall": tp / (tp + fn) if tp + fn else 0.0, "accuracy": (tp + tn) / len(y),
           "predicted arrests": (tp + fp) / len(y)}
    out["ROC AUC"] = roc_auc_score(y, prob) if prob is not None and len(set(prob)) > 1 else np.nan
    return out


def bootstrap_f1(y, preds, n=BOOTSTRAPS, seed=0):
    """F1 for each prediction vector on the SAME resampled rows (paired), shape (n, len(preds))."""
    y = np.asarray(y, bool)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    out = np.zeros((n, len(preds)))
    for j, p in enumerate(preds):
        p = np.asarray(p, bool)
        tp = (y & p)[idx].sum(axis=1)
        fp = (~y & p)[idx].sum(axis=1)
        fn = (y & ~p)[idx].sum(axis=1)
        out[:, j] = np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    return out


def interval(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"{lo:.4f} to {hi:.4f}"


def main(args):
    key = pd.read_csv(args.sample)
    preds = pd.read_csv(args.predictions).rename(columns={"id": "id"})
    merged = key.merge(preds[["id", "baseline_pred", "final_proba", "final_pred"]], on="id", how="left",
                       validate="one_to_one")
    if merged["final_pred"].isna().any():
        raise SystemExit("some sampled rows are not in the saved test predictions")
    check = preds.set_index("id")["arrest"].loc[key["id"]].to_numpy()
    if not (check == key["arrest"].to_numpy()).all():
        raise SystemExit("labels in sample.csv and test_predictions.csv disagree")

    llms, notes = {}, []
    for folder in sorted(p for p in args.prompts.iterdir() if (p / "responses").is_dir()):
        df, missing = load_llm(folder, key)
        llms[folder.name] = df.set_index("row")
        notes.append(f"- `{folder.name}`: {len(df)} of {len(key)} rows answered"
                     + (f" (batches {missing} missing)" if missing else ""))
    if not llms:
        raise SystemExit(f"no replies found under {args.prompts}/<llm>/responses/")

    rows = sorted(set.intersection(*[set(d.index) for d in llms.values()]))
    m = merged.set_index("row").loc[rows]
    y = m["arrest"].to_numpy(bool)
    systems = {"Baseline model (raw data)": (m["baseline_pred"].to_numpy(bool), None),
               "Final pipeline (hgb_larger, 38 features)": (m["final_pred"].to_numpy(bool), m["final_proba"].to_numpy())}
    for name, d in llms.items():
        systems[f"Direct LLM: {name}"] = (d.loc[rows, "pred"].to_numpy(bool), d.loc[rows, "prob"].to_numpy())
    systems["Always predict arrest"] = (np.ones(len(y), bool), None)
    systems["Never predict arrest"] = (np.zeros(len(y), bool), None)

    boot = bootstrap_f1(y, [p for p, _ in systems.values()])
    table = []
    for j, (name, (p, prob)) in enumerate(systems.items()):
        table.append({"system": name, **metrics(y, p, prob), "F1 95% interval": interval(boot[:, j])})
    table = pd.DataFrame(table)

    final_j = list(systems).index("Final pipeline (hgb_larger, 38 features)")
    gaps = []
    for j, name in enumerate(systems):
        if name.startswith("Direct LLM"):
            d = boot[:, final_j] - boot[:, j]
            gaps.append({"comparison": f"Final pipeline minus {name}",
                         "F1 difference": table.loc[final_j, "F1"] - table.loc[j, "F1"],
                         "95% interval (paired bootstrap)": interval(d)})
    gaps = pd.DataFrame(gaps)

    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "direct_llm_results.csv", index=False)
    fmt = {c: "{:.4f}".format for c in ["F1", "precision", "recall", "accuracy", "predicted arrests", "ROC AUC"]}
    block = lambda df, f=None: "```\n" + df.to_string(index=False, formatters=f) + "\n```"
    text = ["# Direct LLM prediction vs the trained pipeline", "",
            f"Generated by `python -B src/score_direct_llm.py`. Same {len(y):,} held-out test rows for every system "
            f"({y.mean():.2%} arrests), binary F1 with Arrest=True. The LLMs saw the report's fields and "
            f"200 labelled training examples, no tools; the pipeline predictions come from "
            f"`results/modeling/test_predictions.csv`.", "", "Replies used:", *notes, "",
            "## Results", "", block(table, fmt), "",
            "F1 95% interval: bootstrap over the sampled rows (2,000 resamples). With this many arrests the "
            "interval is wide, so read gaps smaller than it as ties.", ""]
    if len(gaps):
        text += ["## Gap to the pipeline (paired bootstrap, same resampled rows)", "",
                 block(gaps, {"F1 difference": "{:+.4f}".format}), ""]
    (args.out / "direct_llm_results.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
    print(f"Wrote {args.out / 'direct_llm_results.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=Path, default=ROOT / "results" / "direct_llm" / "sample.csv")
    ap.add_argument("--predictions", type=Path, default=ROOT / "results" / "modeling" / "test_predictions.csv")
    ap.add_argument("--prompts", type=Path, default=ROOT / "prompts" / "direct_llm")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "direct_llm")
    main(ap.parse_args())
