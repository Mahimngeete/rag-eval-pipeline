from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import (
    get_embedding_registry,
    get_llm_registry,
    get_reranker_registry,
    get_vector_store,
)
from app.core.config import AppConfig, get_app_config
from app.db.models import ChatMessage, ChatSession
from app.db.session import get_session
from app.schemas.rag import (
    AnswerRequest,
    ChatCreate,
    ChatMessageOut,
    ChatMessageRequest,
    ChatSessionDetail,
    ChatSessionOut,
    ChatTurnResponse,
    RagOptions,
    SearchRequest,
)
from app.services.rag import chat as chat_service
from app.services.rag.pipeline import resolve_generation_config, run_rag
from app.services.retrieval.service import resolve_retrieval_config, retrieve

router = APIRouter(tags=["rag"])


def _configs(cfg: AppConfig, req: AnswerRequest):  # noqa: ANN202
    retrieval = resolve_retrieval_config(
        cfg.presets,
        req.retrieval.model_dump(exclude_none=True) | _keep_nulls(req.retrieval),
        cfg.models.defaults.get("reranker"),
    )
    generation = resolve_generation_config(
        cfg.presets, req.generation.model_dump(exclude_none=True), cfg.models.defaults.get("llm")
    )
    return retrieval, generation


def _keep_nulls(r: Any) -> dict[str, Any]:
    """Explicit nulls that mean something: no threshold, all documents."""
    sent = r.model_fields_set
    return {
        k: None
        for k in ("similarity_threshold", "document_ids")
        if k in sent and getattr(r, k) is None
    }


@router.get("/rag/options", response_model=RagOptions)
def rag_options(
    cfg: AppConfig = Depends(get_app_config),
    llms=Depends(get_llm_registry),  # noqa: ANN001
    rerankers=Depends(get_reranker_registry),
) -> RagOptions:  # noqa: ANN001
    """Defaults and provider availability for the Playground (nothing hardcoded in the UI)."""
    defaults_r = resolve_retrieval_config(cfg.presets, None, cfg.models.defaults.get("reranker"))
    try:
        defaults_g: dict[str, Any] = resolve_generation_config(
            cfg.presets, None, cfg.models.defaults.get("llm")
        ).model_dump()
    except Exception:  # noqa: BLE001 - no default LLM configured
        defaults_g = {}
    return RagOptions(
        defaults={"retrieval": defaults_r.model_dump(), "generation": defaults_g},
        llm=llms.status(),
        rerankers=rerankers.status(),
        default_llm=cfg.models.defaults.get("llm"),
        default_reranker=cfg.models.defaults.get("reranker"),
    )


@router.post("/retrieval/search")
def search(
    req: SearchRequest,
    session: Session = Depends(get_session),
    cfg: AppConfig = Depends(get_app_config),
    store=Depends(get_vector_store),  # noqa: ANN001
    embeddings=Depends(get_embedding_registry),
    rerankers=Depends(get_reranker_registry),  # noqa: ANN001
) -> dict[str, Any]:
    """Retrieval only (no LLM): ranked chunks with every score and a per-stage trace."""
    config = resolve_retrieval_config(
        cfg.presets,
        req.retrieval.model_dump(exclude_none=True) | _keep_nulls(req.retrieval),
        cfg.models.defaults.get("reranker"),
    )
    return retrieve(
        session, store, embeddings, rerankers, index_id=req.index_id, query=req.query, config=config
    ).as_dict()


@router.post("/rag/answer")
def answer(
    req: AnswerRequest,
    session: Session = Depends(get_session),
    cfg: AppConfig = Depends(get_app_config),
    store=Depends(get_vector_store),  # noqa: ANN001
    embeddings=Depends(get_embedding_registry),
    rerankers=Depends(get_reranker_registry),  # noqa: ANN001
    llms=Depends(get_llm_registry),
) -> dict[str, Any]:  # noqa: ANN001
    """Single-turn RAG answer (not stored). Returns the full pipeline trace."""
    retrieval, generation = _configs(cfg, req)
    return run_rag(
        session,
        store,
        embeddings,
        rerankers,
        llms,
        index_id=req.index_id,
        question=req.question,
        retrieval=retrieval,
        generation=generation,
    )


def _session_out(s: Session, c: ChatSession) -> ChatSessionOut:
    n = s.scalar(
        select(func.count()).select_from(ChatMessage).where(ChatMessage.session_id == c.id)
    )
    return ChatSessionOut(
        id=c.id, title=c.title, index_id=c.index_id, created_at=c.created_at, message_count=n or 0
    )


@router.post("/chat/sessions", response_model=ChatSessionOut, status_code=201)
def create_chat(req: ChatCreate, session: Session = Depends(get_session)) -> ChatSessionOut:
    chat = ChatSession(title=req.title, index_id=req.index_id)
    session.add(chat)
    session.commit()
    return _session_out(session, chat)


@router.get("/chat/sessions", response_model=list[ChatSessionOut])
def list_chats(session: Session = Depends(get_session)) -> list[ChatSessionOut]:
    rows = session.scalars(select(ChatSession).order_by(ChatSession.created_at.desc()))
    return [_session_out(session, c) for c in rows]


@router.get("/chat/sessions/{session_id}", response_model=ChatSessionDetail)
def get_chat(session_id: str, session: Session = Depends(get_session)) -> ChatSessionDetail:
    chat = chat_service.get_chat_or_404(session, session_id)
    base = _session_out(session, chat)
    return ChatSessionDetail(
        **base.model_dump(), messages=[ChatMessageOut.model_validate(m) for m in chat.messages]
    )


@router.delete("/chat/sessions/{session_id}", status_code=204)
def delete_chat(session_id: str, session: Session = Depends(get_session)) -> None:
    session.delete(chat_service.get_chat_or_404(session, session_id))
    session.commit()


@router.post("/chat/sessions/{session_id}/messages", response_model=ChatTurnResponse)
def send(
    session_id: str,
    req: ChatMessageRequest,
    session: Session = Depends(get_session),
    cfg: AppConfig = Depends(get_app_config),
    store=Depends(get_vector_store),  # noqa: ANN001
    embeddings=Depends(get_embedding_registry),
    rerankers=Depends(get_reranker_registry),  # noqa: ANN001
    llms=Depends(get_llm_registry),
) -> ChatTurnResponse:  # noqa: ANN001
    """Ask a (follow-up) question in a session. Nothing is stored if the pipeline fails."""
    chat = chat_service.get_chat_or_404(session, session_id)
    retrieval, generation = _configs(cfg, req)
    user, assistant = chat_service.send_message(
        session,
        chat,
        question=req.question,
        index_id=req.index_id,
        store=store,
        registries={"embeddings": embeddings, "rerankers": rerankers, "llms": llms},
        retrieval=retrieval,
        generation=generation,
    )
    return ChatTurnResponse(
        user=ChatMessageOut.model_validate(user), assistant=ChatMessageOut.model_validate(assistant)
    )
