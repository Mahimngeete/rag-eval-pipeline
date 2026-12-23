"""Reproduces the sample benchmark in the README against a running backend.

    cd backend
    uv run uvicorn app.main:app            # first terminal
    uv run python ../sample_data/run_benchmark.py   # second terminal

Uploads the sample PDFs, indexes them with each chunking strategy, imports the questions and
runs eight retrieval experiments. Only local models are used: no API key and no cost. Running it
again reuses documents, indexes and experiments, and adds new runs. Results stay visible in the
app under Experiments and Analytics. Use an empty data folder (RAGBENCH_DATA_DIR) to keep them
apart from your own work.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from statistics import mean, median

import httpx
from build_sample_data import ANSWERABLE, CONFLICTING, squash

HERE = Path(__file__).resolve().parent
DATASET = "Larkfield sample v1"
EVIDENCE = {row[0]: [quote for _, _, quote in row[2]] for row in ANSWERABLE + CONFLICTING}
EMBEDDING = {"provider": "fastembed", "model": "BAAI/bge-small-en-v1.5"}


def call(api: httpx.Client, method: str, path: str, **kw):  # noqa: ANN003, ANN201
    r = api.request(method, path, **kw)
    if r.is_error:
        raise SystemExit(f"{method} {path} -> {r.status_code}: {r.text[:500]}")
    return r.json()


def upload_and_index(api: httpx.Client) -> dict[str, str]:
    files = [
        ("files", (p.name, p.read_bytes(), "application/pdf")) for p in sorted(HERE.glob("*.pdf"))
    ]
    results = call(api, "POST", "/documents/upload", files=files)["results"]
    ids = [r["document"]["id"] for r in results]
    while any(
        not call(api, "GET", f"/documents/{i}")["status"].startswith("processed") for i in ids
    ):
        time.sleep(1)
    index: dict[str, str] = {}
    for strategy in ("fixed", "semantic", "large"):
        for i in ids:
            body = {"chunking": {"strategy": strategy, "params": {}}, "embedding": EMBEDDING}
            index[strategy] = call(api, "POST", f"/documents/{i}/index", json=body)["index"][
                "index_id"
            ]
    while any(call(api, "GET", f"/documents/{i}")["indexing"]["in_progress"] for i in ids):
        time.sleep(1)
    return index


def dataset_id(api: httpx.Client) -> str:
    for d in call(api, "GET", "/datasets"):
        if d["name"] == DATASET:
            return d["id"]
    new = call(api, "POST", "/datasets", json={"name": DATASET})["id"]
    questions = (HERE / "questions.json").read_bytes()
    files = {"file": ("questions.json", questions, "application/json")}
    call(api, "POST", f"/datasets/{new}/import", files=files)
    return new


def start_runs(api: httpx.Client, dataset: str, index: dict[str, str]) -> dict[str, str]:
    experiments = [
        call(
            api,
            "POST",
            "/experiments",
            json={
                "name": f"Chunking: {s}",
                "dataset_id": dataset,
                "index_id": index[s],
                "mode": "retrieval",
            },
        )
        for s in index
    ]
    experiments += call(
        api,
        "POST",
        "/experiments/retrieval-matrix",
        json={
            "name_prefix": "Retrieval",
            "dataset_id": dataset,
            "index_id": index["fixed"],
            "methods": ["dense", "bm25", "hybrid"],
            "rerank": [False, True],
        },
    )
    unique = {e["id"]: e["name"] for e in reversed(experiments)}  # hybrid + rerank is "fixed"
    return {
        name: call(api, "POST", f"/experiments/{i}/runs")["id"]
        for i, name in reversed(unique.items())
    }


def report(api: httpx.Client, name: str, run_id: str) -> None:
    run = call(api, "GET", f"/runs/{run_id}")
    if run["status"] != "completed":
        print(f"{name:28}{run['status']}: {run['error']}")
        return
    found, chars, latency = [], [], []
    for row in call(api, "GET", f"/runs/{run_id}/results"):
        latency.append(row["latency"]["retrieval"])
        quotes = EVIDENCE.get(row["question"]["question"])
        if quotes:
            full = call(api, "GET", f"/runs/{run_id}/results/{row['id']}")
            texts = [squash(c["text"]) for c in full["retrieved_chunks"]]
            found.append(all(any(q in t for t in texts) for q in quotes))
            chars.append(sum(map(len, texts)))
    m = {k: v["mean"] for k, v in run["aggregate"]["retrieval"].items()}
    print(
        f"{name:28}{100 * m['hit@1']:>7.1f}{100 * m['hit@5']:>8.1f}{m['mrr@5']:>8.3f}"
        f"{100 * mean(found):>9.1f}{mean(chars):>8.0f}{median(latency):>8.0f}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--api", default="http://127.0.0.1:8000/api")
    # No keep-alive: the server may close an idle connection between two polls. The default
    # address is 127.0.0.1 because "localhost" can add seconds per connection on Windows.
    api = httpx.Client(
        base_url=p.parse_args().api, timeout=120, limits=httpx.Limits(max_keepalive_connections=0)
    )
    index = upload_and_index(api)
    runs = start_runs(api, dataset_id(api), index)
    print(f"{len(runs)} runs started. This takes several minutes on a CPU.", flush=True)
    while any(
        call(api, "GET", f"/runs/{r}")["status"] in ("queued", "running") for r in runs.values()
    ):
        time.sleep(3)
    print(
        f"{'configuration':28}{'Hit@1':>7}{'Hit@5':>8}{'MRR@5':>8}{'answer':>9}{'chars':>8}{'ms':>8}"
    )
    for name, run_id in runs.items():
        report(api, name, run_id)
    print("answer = the exact evidence is in the text of the top 5 chunks; ms = median retrieval")


if __name__ == "__main__":
    main()
