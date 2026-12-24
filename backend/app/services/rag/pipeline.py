"""The RAG pipeline: rewrite -> retrieve -> (rerank) -> context -> generate -> validate.

Returns a complete, JSON-serialisable trace of every stage so the Playground can show the
pipeline and evaluation can score each stage separately. Values are measured, never
estimated: token usage is ``None`` when the provider does not report it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import ValidationFailedError
from app.core.model_registry import ModelRegistry, split_ref
from app.db.models import Document
from app.services.embeddings.registry import EmbeddingRegistry
from app.services.generation.base import LLMProvider, LLMResponse, Message
from app.services.rag import prompts
from app.services.rag.citations import (
    citation_entries,
    parse_answer,
    strip_citations,
    validate_citations,
)
from app.services.rag.context import build_context, neutralise
from app.services.retrieval.rerank import Reranker
from app.services.retrieval.service import RetrievalConfig, retrieve
from app.services.vectorstore.chroma import VectorStore

AnswerStatus = Literal["grounded", "insufficient_context", "ungrounded"]


class GenerationConfig(BaseModel):
    provider: str
    model: str
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(1024, ge=16, le=8192)
    max_context_chars: int = Field(12000, ge=500, le=200_000)
    query_rewrite: Literal["auto", "always", "never"] = "auto"
    history_turns: int = Field(3, ge=0, le=20)


def resolve_generation_config(
    presets: dict[str, Any], overrides: dict[str, Any] | None, default_llm: str | None
) -> GenerationConfig:
    base: dict[str, Any] = {
        **(presets.get("generation") or {}),
        **(presets.get("conversation") or {}),
    }
    base.pop("prompt_version", None)
    ref = split_ref(default_llm)
    if ref:
        base.setdefault("provider", ref[0])
        base.setdefault("model", ref[1])
    merged = {**base, **{k: v for k, v in (overrides or {}).items() if v is not None}}
    try:
        return GenerationConfig.model_validate(merged)
    except ValueError as exc:
        raise ValidationFailedError(
            "Invalid generation configuration",
            code="invalid_generation_config",
            details={"error": str(exc)},
        ) from exc


@dataclass
class Turn:
    question: str
    answer: str


def _usage(r: LLMResponse | None) -> dict[str, int | None]:
    if r is None:
        return {"input_tokens": None, "output_tokens": None}
    return {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}


def _sum_usage(*items: dict[str, int | None]) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for key in ("input_tokens", "output_tokens"):
        vals = [i[key] for i in items if i.get(key) is not None]
        out[key] = sum(vals) if vals else None
    return out


def rewrite_query(
    llm: LLMProvider, question: str, history: list[Turn], gen: GenerationConfig
) -> dict[str, Any]:
    """Standalone query for retrieval. Falls back to the original question, visibly."""
    convo = "\n".join(
        f"User: {t.question}\nAssistant: {strip_citations(t.answer)}" for t in history
    )
    t0 = time.perf_counter()
    resp = llm.generate(
        [
            Message("system", prompts.REWRITE_SYSTEM),
            Message(
                "user",
                prompts.REWRITE_USER.format(
                    history=neutralise(convo), question=neutralise(question)
                ),
            ),
        ],
        temperature=0.0,
        max_tokens=200,
        json_mode=True,
    )
    ms = round((time.perf_counter() - t0) * 1000, 1)
    query, error = None, None
    try:
        obj = json.loads(resp.text.strip().removeprefix("```json").removesuffix("```").strip())
        query = obj.get("query") if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        error = "rewrite output was not JSON"
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        error = error or "rewrite output had no usable query"
        query = None
    final = (query or question).strip()
    return {
        "applied": True,
        "query": final,
        "changed": final != question.strip(),
        "fallback_to_original": query is None,
        "error": error,
        "raw_output": resp.text,
        "provider": resp.provider,
        "model": resp.model,
        "latency_ms": ms,
        "llm_latency_ms": resp.latency_ms,
        "usage": _usage(resp),
        "prompt_version": prompts.REWRITE_PROMPT_VERSION,
    }


def run_rag(
    session: Session,
    store: VectorStore,
    embeddings: EmbeddingRegistry,
    rerankers: ModelRegistry[Reranker],
    llms: ModelRegistry[LLMProvider],
    *,
    index_id: str,
    question: str,
    retrieval: RetrievalConfig,
    generation: GenerationConfig,
    history: list[Turn] | None = None,
) -> dict[str, Any]:
    question = question.strip()
    if not question:
        raise ValidationFailedError("The question is empty", code="empty_query")
    if len(question) > 4000:
        raise ValidationFailedError(
            "The question is too long (max 4000 characters)", code="question_too_long"
        )
    t_total = time.perf_counter()
    history = (history or [])[-generation.history_turns :] if generation.history_turns else []
    llm = llms.get(generation.provider, generation.model)  # fail fast before retrieval
    timings: dict[str, float] = {}

    # 1. Query rewriting
    should_rewrite = generation.query_rewrite == "always" or (
        generation.query_rewrite == "auto" and bool(history)
    )
    if should_rewrite:
        rewrite = rewrite_query(llm, question, history, generation)
        timings["rewrite"] = rewrite["latency_ms"]
    else:
        reason = "no conversation history" if generation.query_rewrite == "auto" else "disabled"
        rewrite = {
            "applied": False,
            "query": question,
            "changed": False,
            "reason": reason,
            "usage": _usage(None),
        }
    retrieval_query = rewrite["query"]

    # 2-3. Retrieval (+ reranking)
    result = retrieve(
        session,
        store,
        embeddings,
        rerankers,
        index_id=index_id,
        query=retrieval_query,
        config=retrieval,
    )
    timings["retrieval"] = result.timings_ms["total"]

    # 4. Context
    t0 = time.perf_counter()
    ids = sorted({c.document_id for c in result.results})
    paginated = {
        d.id: bool((d.metadata_ or {}).get("paginated", d.file_type == "pdf"))
        for d in session.scalars(select(Document).where(Document.id.in_(ids)))
    }
    ctx = build_context(result.results, paginated, max_chars=generation.max_context_chars)
    timings["context"] = round((time.perf_counter() - t0) * 1000, 2)

    # 5. Generation
    gen_trace: dict[str, Any] = {
        "provider": generation.provider,
        "model": generation.model,
        "temperature": generation.temperature,
        "max_tokens": generation.max_tokens,
        "prompt_version": prompts.PROMPT_VERSION,
    }
    response: LLMResponse | None = None
    if not ctx.sources:
        status: AnswerStatus = "insufficient_context"
        answer = prompts.INSUFFICIENT_CONTEXT_ANSWER
        check_valid: list[int] = []
        check_invalid: list[int] = []
        gen_trace.update(
            skipped=True, skip_reason="No chunks were retrieved; the LLM was not called."
        )
        parsed_ok = True
    else:
        messages = [Message("system", prompts.ANSWER_SYSTEM)]
        for t in history:
            messages.append(Message("user", t.question))
            messages.append(Message("assistant", strip_citations(t.answer)))
        messages.append(
            Message(
                "user",
                prompts.ANSWER_USER.format(sources=ctx.block, question=neutralise(question)),
            )
        )
        t0 = time.perf_counter()
        response = llm.generate(
            messages,
            temperature=generation.temperature,
            max_tokens=generation.max_tokens,
            json_mode=True,
        )
        timings["generation"] = round((time.perf_counter() - t0) * 1000, 1)
        parsed = parse_answer(response.text)
        check = validate_citations(parsed.answer, len(ctx.sources))
        check_valid, check_invalid, parsed_ok = check.valid, check.invalid, parsed.format_ok
        if parsed.insufficient:
            status, answer = (
                "insufficient_context",
                check.text or prompts.INSUFFICIENT_CONTEXT_ANSWER,
            )
        elif not check.valid:
            status = "ungrounded"
            answer = (
                prompts.INSUFFICIENT_CONTEXT_ANSWER + " (The model's answer was withheld "
                "because it did not cite any of the retrieved sources.)"
            )
        else:
            status, answer = "grounded", check.text
        gen_trace.update(
            skipped=False,
            latency_ms=response.latency_ms,
            finish_reason=response.finish_reason,
            usage=_usage(response),
            raw_output=response.text,
            format_ok=parsed.format_ok,
            format_error=parsed.error,
            truncated=response.finish_reason in ("length", "MAX_TOKENS"),
            message_count=len(messages),
        )

    timings["total"] = round((time.perf_counter() - t_total) * 1000, 1)
    cited = set(check_valid)
    return {
        "status": status,
        "answer": answer,
        "original_question": question,
        "retrieval_query": retrieval_query,
        "rewrite": rewrite,
        "retrieval": result.as_dict(),
        "context": {
            "sources": [s.as_dict() for s in ctx.sources],
            "chars": ctx.chars,
            "max_chars": ctx.max_chars,
            "dropped_for_budget": ctx.dropped,
            "suspicious_sources": [s.n for s in ctx.sources if s.suspicious],
        },
        "generation": gen_trace,
        "citations": {
            "valid": citation_entries(check_valid, ctx.sources),
            "invalid": check_invalid,
            "uncited_sources": [s.n for s in ctx.sources if s.n not in cited],
            "format_ok": parsed_ok,
        },
        "usage": _sum_usage(rewrite["usage"], _usage(response)),
        "timings_ms": timings,
        "config": {"retrieval": retrieval.model_dump(), "generation": generation.model_dump()},
    }
