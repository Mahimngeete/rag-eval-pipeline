"""Conversational RAG: sessions, history, per-message retrieval snapshots.

For every turn the *user* message stores the original question (``content``) and the
query actually used for retrieval (``rewritten_query``); the *assistant* message stores
the answer, status, a snapshot of the retrieved chunks (text + scores as used at that
moment) and the full pipeline trace. If the pipeline fails, nothing is stored and the
error is returned - a half-recorded turn would corrupt the history.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.db.models import ChatMessage, ChatSession
from app.services.rag.pipeline import Turn, run_rag


def get_chat_or_404(s: Session, session_id: str) -> ChatSession:
    chat = s.get(ChatSession, session_id)
    if chat is None:
        raise NotFoundError("Chat session not found", details={"session_id": session_id})
    return chat


def history_for(s: Session, chat: ChatSession) -> list[Turn]:
    msgs = list(
        s.scalars(
            select(ChatMessage).where(ChatMessage.session_id == chat.id).order_by(ChatMessage.id)
        )
    )
    turns: list[Turn] = []
    pending: ChatMessage | None = None
    for m in msgs:
        if m.role == "user":
            pending = m
        elif m.role == "assistant" and pending is not None:
            turns.append(Turn(question=pending.content, answer=m.content))
            pending = None
    return turns


def snapshot(trace: dict[str, Any]) -> list[dict[str, Any]]:
    keys = (
        "final_rank",
        "chunk_id",
        "document_id",
        "filename",
        "pages",
        "page_start",
        "page_end",
        "text",
        "retrieved_by",
        "dense_rank",
        "dense_similarity",
        "bm25_rank",
        "bm25_score",
        "fused_rank",
        "rrf_score",
        "rerank_rank",
        "rerank_score",
    )
    return [{k: c.get(k) for k in keys} for c in trace["retrieval"]["results"]]


def send_message(
    s: Session,
    chat: ChatSession,
    *,
    question: str,
    index_id: str,
    registries: dict[str, Any],
    store: Any,
    retrieval: Any,
    generation: Any,
) -> tuple[ChatMessage, ChatMessage]:
    trace = run_rag(
        s,
        store,
        registries["embeddings"],
        registries["rerankers"],
        registries["llms"],
        index_id=index_id,
        question=question,
        retrieval=retrieval,
        generation=generation,
        history=history_for(s, chat),
    )
    user = ChatMessage(
        session_id=chat.id,
        role="user",
        content=trace["original_question"],
        rewritten_query=trace["retrieval_query"],
    )
    gen = trace["generation"]
    assistant = ChatMessage(
        session_id=chat.id,
        role="assistant",
        content=trace["answer"],
        status=trace["status"],
        rewritten_query=trace["retrieval_query"],
        retrieved_chunks=snapshot(trace),
        model=f"{gen['provider']}/{gen['model']}",
        latency=trace["timings_ms"],
        trace=trace,
    )
    if chat.title is None:
        chat.title = trace["original_question"][:80]
    chat.index_id = index_id
    s.add_all([user, assistant])
    s.commit()
    return user, assistant
