"""The fake providers are the basis of all deterministic CI tests - verify them too."""

from __future__ import annotations

import math

from app.services.generation.base import Message
from tests.fakes.providers import HashingEmbeddingProvider, ScriptedLLM


def _cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_hashing_embeddings_are_deterministic_normalised_and_meaningful():
    emb = HashingEmbeddingProvider(dimension=512)
    docs = emb.embed_documents(
        ["refund policy for annual plans", "capital city of France is Paris"]
    )
    q = emb.embed_query("annual refund policy")
    assert all(len(v) == 512 for v in docs)
    assert all(math.isclose(math.sqrt(sum(x * x for x in v)), 1.0) for v in docs)
    assert _cos(q, docs[0]) > _cos(q, docs[1])
    assert emb.embed_query("annual refund policy") == q
    assert emb.calls == [2, 1, 1]


def test_scripted_llm_sequences_and_records_calls():
    llm = ScriptedLLM(["first", lambda msgs: f"echo:{msgs[-1].content}"])
    assert llm.generate([Message("user", "a")]).text == "first"
    assert llm.generate([Message("user", "b")]).text == "echo:b"
    assert llm.generate([Message("user", "c")]).text == "echo:c"  # last repeats
    assert len(llm.calls) == 3
