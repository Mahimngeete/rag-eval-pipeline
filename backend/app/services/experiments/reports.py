"""Exportable reports: question-level CSV and static PNG figures (Matplotlib + Seaborn).

Figures only plot measured values; every bar is labelled with its ``n`` and drawn with its
bootstrap 95% CI, so a reader of an exported PNG sees the same uncertainty as the dashboard.
"""

from __future__ import annotations

import csv
import io
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless; must precede pyplot

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

# The dashboard's validated categorical order (light mode); 8 slots max, never cycled.
SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]
TEXT = "#334155"


def _text_cell(value: str | None) -> str | None:
    """Questions, answers and errors are untrusted text: a leading apostrophe stops a
    spreadsheet from running a cell such as ``=HYPERLINK(...)`` as a formula."""
    if value and value.lstrip(" ")[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{value}"
    return value


def results_csv(rows: list[dict[str, Any]], k_values: list[int]) -> str:
    """One row per question: ground truth, outcome, every metric, failure tags."""
    retrieval_keys = sorted({k for r in rows for k in (r["retrieval_metrics"].get("values") or {})})
    answer_keys = sorted({k for r in rows for k in r["answer_metrics"]})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(
        [
            "question_id",
            "external_id",
            "question",
            "question_type",
            "difficulty",
            "execution_status",
            "error",
            "answer_status",
            "refusal_outcome",
            "generated_answer",
            "reference_answer",
            "first_relevant_rank",
            *retrieval_keys,
            *answer_keys,
            *[f"{k}_status" for k in answer_keys],
            "latency_total_ms",
            "input_tokens",
            "output_tokens",
            "failure_tags",
        ]
    )
    for r in rows:
        q = r["question"]
        rv = r["retrieval_metrics"].get("values") or {}
        am = r["answer_metrics"]
        w.writerow(
            [
                r["question_id"],
                _text_cell(q.get("external_id")),
                _text_cell(q.get("question")),
                q.get("question_type"),
                q.get("difficulty"),
                r["execution_status"],
                _text_cell(r["error"]),
                r["answer_status"],
                (r["refusal"] or {}).get("outcome"),
                _text_cell(r["generated_answer"]),
                _text_cell(r["reference_answer"]),
                r["retrieval_metrics"].get("first_relevant_rank"),
                *[rv.get(k) for k in retrieval_keys],
                *[(am.get(k) or {}).get("value") for k in answer_keys],
                *[(am.get(k) or {}).get("status") for k in answer_keys],
                r["latency"].get("total"),
                r["token_usage"].get("input_tokens"),
                r["token_usage"].get("output_tokens"),
                ";".join(r["failure_tags"]),
            ]
        )
    return buf.getvalue()


def _png(fig: plt.Figure) -> bytes:
    out = io.BytesIO()
    fig.savefig(out, format="png", dpi=144, bbox_inches="tight")
    plt.close(fig)
    return out.getvalue()


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.yaxis.label.set_color(TEXT)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.6)
    ax.set_axisbelow(True)


def run_figure(name: str, aggregate: dict[str, Any], rows: list[dict[str, Any]], k: int) -> bytes:
    """Left: mean +/- CI per metric. Right: per-question distribution (strip plot)."""
    keys = [
        m
        for m in ("hit", "precision", "recall", "mrr", "map", "ndcg", "evidence_recall")
        if f"{m}@{k}" in aggregate["retrieval"]
    ]
    items = [(f"{m}@{k}", aggregate["retrieval"][f"{m}@{k}"]) for m in keys]
    items += list(aggregate["answer"].items())
    if not items:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.axis("off")
        ax.text(0.5, 0.5, "No scorable metrics in this run", ha="center", color=TEXT)
        return _png(fig)
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(13, 0.45 * len(items) + 1.6), gridspec_kw={"width_ratios": [1, 1.2]}
    )
    labels = [n for n, _ in items]
    means = [s["mean"] for _, s in items]
    lo = [s["mean"] - s["ci95"][0] if s["ci95"] else 0 for _, s in items]
    hi = [s["ci95"][1] - s["mean"] if s["ci95"] else 0 for _, s in items]
    y = range(len(items))
    a1.barh(
        y,
        means,
        xerr=[lo, hi],
        color=SERIES[0],
        height=0.55,
        error_kw={"ecolor": TEXT, "elinewidth": 1, "capsize": 2},
    )
    a1.set_yticks(list(y), labels)
    a1.invert_yaxis()
    a1.set_xlim(0, 1.05)
    for i, (_, s) in enumerate(items):
        a1.text(
            min(s["mean"] + 0.02, 0.9),
            i,
            f"{s['mean']:.3f}  n={s['n']}",
            va="center",
            fontsize=7,
            color=TEXT,
        )
    a1.set_title("Mean with bootstrap 95% CI", fontsize=9, color=TEXT)
    _style(a1)

    long = []
    for r in rows:
        if r["execution_status"] != "ok":
            continue
        rv = r["retrieval_metrics"].get("values") or {}
        for lbl in labels:
            v = rv.get(lbl)
            if v is None:
                am = r["answer_metrics"].get(lbl) or {}
                v = am.get("value") if am.get("status") == "ok" else None
            if v is not None:
                long.append(
                    {
                        "metric": lbl,
                        "value": v,
                        "type": r["question"].get("question_type", "answerable"),
                    }
                )
    if long:
        df = pd.DataFrame(long)
        sns.stripplot(
            data=df,
            y="metric",
            x="value",
            hue="type",
            order=labels,
            ax=a2,
            size=4,
            jitter=0.25,
            alpha=0.75,
            palette=SERIES[: df["type"].nunique()],
        )
        a2.legend(fontsize=7, frameon=False, loc="lower right")
    a2.set_xlim(-0.05, 1.05)
    a2.set_ylabel("")
    a2.set_title("Per-question values (each dot = one question)", fontsize=9, color=TEXT)
    _style(a2)
    fig.suptitle(name, fontsize=11, color=TEXT, x=0.01, ha="left")
    return _png(fig)


def comparison_figure(comparison: dict[str, Any], keys: list[str]) -> bytes:
    """Grouped bars of paired means (same questions in every run) per metric."""
    names = {r["run_id"]: r["experiment_name"] for r in comparison["runs"]}
    rows = []
    for key in keys:
        entry = comparison["metrics"].get(key)
        if not entry:
            continue
        for rid, mean in entry["means"].items():
            rows.append(
                {
                    "metric": f"{key.split('.', 1)[1]} (n={entry['n']})",
                    "run": names[rid],
                    "mean": mean,
                }
            )
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(keys) + 3), 4))
    if rows:
        df = pd.DataFrame(rows)
        sns.barplot(
            data=df, x="metric", y="mean", hue="run", ax=ax, palette=SERIES[: df["run"].nunique()]
        )
        ax.legend(fontsize=7, frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis="x", rotation=20)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "No paired metrics to plot", ha="center", color=TEXT)
    ax.set_xlabel("")
    ax.set_ylabel("Mean over the same questions")
    _style(ax)
    return _png(fig)
