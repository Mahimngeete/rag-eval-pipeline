"""Scores the finished benchmark runs twice and prints Markdown tables.

1. Page metrics, exactly as the app stored them. A chunk counts as relevant if it touches a
   labelled page, even when the answer itself is in a different chunk.
2. Answer-in-text (stricter): a chunk counts only if it contains a quote that fully answers the
   question (grade 3 in evidence.json).

Read-only. Run from the repository root:
    backend/.venv/Scripts/python.exe docs/benchmark/score_runs.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from build_dataset import DB, HERE, norm

DATASET = "HaGRID paper v1 (55 questions)"


def ci(x):
    rng = np.random.default_rng(20261223)
    x = np.asarray(x, float)
    m = x[rng.integers(0, len(x), size=(5000, len(x)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def load():
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    ev = {q: [norm(v["quote"]) for v in pages.values() if v["grade"] == 3]
          for q, pages in json.loads((HERE / "evidence.json").read_text(encoding="utf-8")).items()}
    runs = {}
    for name, rid, n_failed in con.execute(
        """select e.name, r.id, r.n_failed from evaluation_runs r
           join experiments e on e.id = r.experiment_id join datasets d on d.id = e.dataset_id
           where d.name = ? and r.status like 'completed%' order by r.created_at""", (DATASET,)):
        rows = {}
        for snap, chunks, metrics in con.execute(
            "select question, retrieved_chunks, retrieval_metrics from evaluation_results where run_id=?", (rid,)):
            qid = json.loads(snap)["external_id"]
            if qid not in ev:
                continue
            chunks = json.loads(chunks)
            ranks = [i for i, c in enumerate(chunks, 1) if any(q in norm(c["text"]) for q in ev[qid])]
            rows[qid] = {"rank": ranks[0] if ranks else None, "chars": sum(len(c["text"]) for c in chunks),
                         "n": len(chunks), "page": json.loads(metrics)["values"]}
        runs[name] = {"rows": rows, "failed": n_failed, "run": rid}
    return runs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    runs = load()
    print("| Run | n | Avg text (chars) | Page Hit@1 | Page Hit@5 | Recall@5 | MRR@5 | Evidence recall@5 "
          "| Answer-in-text @1 | @5 | all retrieved | 95% interval (all) |")
    print("|" + "---|" * 12)
    for name, r in runs.items():
        rows = list(r["rows"].values())
        pg = lambda k: np.mean([x["page"][k] for x in rows if k in x["page"]])  # noqa: E731
        at = lambda k: [x["rank"] is not None and x["rank"] <= k for x in rows]  # noqa: E731
        lo, hi = ci(at(999))
        print(f"| {name} | {len(rows)} | {np.mean([x['chars'] for x in rows]):,.0f} | {pg('hit@1'):.1%} | {pg('hit@5'):.1%} "
              f"| {pg('recall@5'):.1%} | {pg('mrr@5'):.3f} | {pg('evidence_recall@5'):.1%} | {np.mean(at(1)):.1%} "
              f"| {np.mean(at(5)):.1%} | {np.mean(at(999)):.1%} | {lo:.0%} to {hi:.0%} |")
    print("\nPaired differences, answer-in-text (all retrieved):\n")
    names = list(runs)
    for a, b in [(i, j) for x, i in enumerate(names) for j in names[x + 1:]]:
        if not (a.startswith(("Chunking", "Equal")) and b.startswith(("Chunking", "Equal"))):
            if not (a.startswith("Retrieval") or b.startswith("Retrieval")) or "large" in a + b or "semantic" in a + b or "Equal" in a + b:
                continue
        qs = sorted(set(runs[a]["rows"]) & set(runs[b]["rows"]))
        d = [(runs[b]["rows"][q]["rank"] is not None) - (runs[a]["rows"][q]["rank"] is not None) for q in qs]
        lo, hi = ci(d)
        print(f"- {b} minus {a}: {np.mean(d):+.1%} ({lo:+.0%} to {hi:+.0%}), "
              f"wins {d.count(1)}, losses {d.count(-1)}{'  CLEAR' if lo > 0 or hi < 0 else ''}")
    print("\nAnswer never retrieved:\n")
    for name, r in runs.items():
        print(f"- {name}: {', '.join(sorted(q for q, x in r['rows'].items() if x['rank'] is None)) or 'none'}")


if __name__ == "__main__":
    main()
