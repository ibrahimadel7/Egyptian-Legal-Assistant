from __future__ import annotations

import logging
import re
from functools import lru_cache
from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse, RetrievalInfo, SourceItem
from app.services.groq_service import ANSWER_TOKENS, GroqService, Route, answer_payload
from app.services.retrieval import RetrievalService
from app.storage.conversations import ConversationStore
from app.core.config import get_settings
from app.core.prompts import ANSWER_SYSTEM, KNOWLEDGE_BASE_DISCLAIMER_AR

logger = logging.getLogger(__name__)
router = APIRouter()


def _fast_intent(message: str) -> str | None:
    text = message.strip().lower()
    if not text:
        return "conversation"
    if text in {"hi", "hello", "hey", "thanks", "thank you", "مرحبا", "أهلا", "اهلا", "السلام عليكم", "شكرا", "شكرًا"}:
        return "conversation"
    legal = ("قانون", "محكمة", "دعوى", "إخلاء", "عقد", "حقوق", "واجبات", "قضية", "تشريع", "محامي", "تعويض", "law", "legal", "court", "lawsuit", "contract", "rights", "employment", "dismissal")
    if any(marker in text for marker in legal):
        return "legal"
    return None


@lru_cache
def _token_counter():
    try:
        import tiktoken
        encoding = tiktoken.get_encoding("o200k_base")
        return lambda text: len(encoding.encode_ordinary(text))
    except (ImportError, OSError, ValueError):
        return lambda text: len(text.encode("utf-8"))


def _prepare_evidence(retrieval, chunks, question, summary, recent, settings):
    count = _token_counter()
    # Reserve framing and tokenizer variance in addition to the output allowance.
    limit = settings.model_context_window - ANSWER_TOKENS - max(128, settings.model_context_window // 10)
    recent = list(recent)

    def fits(evidence):
        payload = answer_payload(question, summary, recent, evidence)
        return count(evidence) <= settings.max_context_tokens and count(ANSWER_SYSTEM) + count(payload) <= limit

    context, sources = retrieval.build_context(chunks, fits)
    while len(sources) < len({c["text"].strip() for c in chunks}) and (summary or recent):
        if summary:
            summary = ""
        else:
            recent.pop(0)
        context, sources = retrieval.build_context(chunks, fits)
    if not fits(""):
        raise HTTPException(status_code=422, detail="Question exceeds the model context window.")
    return context, sources, summary, recent


def _answer_without_knowledge_base(
    groq,
    question: str,
    summary: str,
    recent: list[dict],
    *,
    is_legal: bool,
) -> str:
    answer = groq.answer_without_evidence(question, summary, recent).strip()
    if not answer:
        raise RuntimeError("The language model returned an empty answer.")
    if is_legal and KNOWLEDGE_BASE_DISCLAIMER_AR not in answer:
        return f"{answer}\n\n{KNOWLEDGE_BASE_DISCLAIMER_AR}"
    return answer


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    settings = get_settings()
    try:
        conversations = ConversationStore()
        conversation_id = conversations.create_or_get(request.conversation_id)

        groq = GroqService()

        summary, recent = conversations.prepare_context(conversation_id, groq)
        # Route common small-talk and non-legal requests without a model call.
        # The classifier remains the conservative fallback for ambiguous text.
        intent = _fast_intent(request.message)
        if intent is None or (intent == "legal" and recent):
            route = groq.classify_intent(summary, recent, request.message)
        else:
            route = Route(intent=intent)
        if route.intent == "legal" and route.clarifying_question:
            answer = route.clarifying_question.strip()
            conversations.save_message(conversation_id, "user", request.message)
            conversations.save_message(conversation_id, "assistant", answer)
            return ChatResponse(conversation_id=conversation_id, status="needs_clarification", answer=answer)
        if route.intent != "legal":
            answer = _answer_without_knowledge_base(
                groq, request.message, summary, recent, is_legal=False
            )
            conversations.save_message(conversation_id, "user", request.message)
            conversations.save_message(conversation_id, "assistant", answer)
            return ChatResponse(
                conversation_id=conversation_id,
                status="answered",
                answer=answer,
                sources=[],
                retrieval_query="",
                retrieval=RetrievalInfo(),
            )

        retrieval_query = ""
        seed_chunks = []
        retrieval = None
        retrieval_info = RetrievalInfo()
        try:
            from app.services.vector_store import get_vector_store

            if get_vector_store().collection.count() > 0:
                retrieval_query = request.message
                if recent and route.query and route.query.strip() != request.message:
                    retrieval_query += " " + route.query.strip()
                retrieval = RetrievalService()
                seed_chunks = retrieval.search(retrieval_query)
            else:
                logger.warning("Legal retrieval skipped because the vector index is empty.")
        except Exception:
            logger.exception("Legal retrieval infrastructure is unavailable; using fallback.")

        # Chroma uses cosine distance: lower is closer. This threshold is a
        # configurable, uncalibrated baseline and must be evaluated.
        if retrieval is not None and retrieval.strategy_used == "hybrid":
            # Preserve the vector distance gate for vector-only candidates. A BM25-only
            # candidate has no cosine distance and remains eligible for fused ranking.
            seed_chunks = [
                item for item in seed_chunks
                if item.get("distance") is None
                or "bm25" in item.get("retrieval", {}).get("retrieved_by", [])
                or item["distance"] <= settings.max_cosine_distance
            ]
        if (
            not seed_chunks
            or (
                retrieval is not None
                and retrieval.strategy_used == "vector"
                and min(x["distance"] for x in seed_chunks) > settings.max_cosine_distance
            )
            or retrieval is None
        ):
            answer = _answer_without_knowledge_base(
                groq, request.message, summary, recent, is_legal=True
            )
            status = "answered"
            sources = []
        else:
            evidence_context, available_sources, summary, recent = _prepare_evidence(
                retrieval, seed_chunks, request.message, summary, recent, settings
            )
            if not evidence_context or not available_sources:
                answer = _answer_without_knowledge_base(
                    groq, request.message, summary, recent, is_legal=True
                )
                status = "answered"
                sources = []
            else:
                result = groq.assess_and_answer(
                    question=request.message,
                    summary=summary,
                    recent_messages=recent,
                    evidence_context=evidence_context,
                )
                raw_source_ids = result.get("source_ids") or []
                if isinstance(raw_source_ids, str):
                    raw_source_ids = [raw_source_ids]
                source_map = {s["source_id"]: s for s in available_sources}
                valid_ids = []
                for sid in raw_source_ids:
                    if sid in source_map and sid not in valid_ids:
                        valid_ids.append(sid)
                answer = str(result.get("answer") or "").strip()
                def validated_citations(match):
                    labels = re.findall(r"S\d+", match.group())
                    return " ".join(f"[{sid}]" for sid in dict.fromkeys(labels) if sid in source_map)

                answer = re.sub(r"\[\s*S\d+(?:\s*[,،;؛]\s*S\d+)*\s*\]",
                                validated_citations, answer).strip()
                cited_ids = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))
                if cited_ids:
                    valid_ids = [sid for sid in valid_ids if sid in cited_ids]
                    valid_ids.extend(
                        sid for sid in cited_ids
                        if sid in source_map and sid not in valid_ids
                    )
                valid_sources = [source_map[sid] for sid in valid_ids]
                if answer and valid_sources and not cited_ids:
                    answer += "\n\nالمصادر: " + "، ".join(f"[{sid}]" for sid in valid_ids)
                if not answer:
                    raise RuntimeError("Language model returned an empty grounded answer.")
                if not valid_sources:
                    answer += "\n\n" + KNOWLEDGE_BASE_DISCLAIMER_AR
                needs_clarification = result.get("needs_clarification") is True or (
                    isinstance(result.get("needs_clarification"), str)
                    and result["needs_clarification"].strip().lower() in {"true", "yes", "1"}
                )
                clarifying_question = str(result.get("clarifying_question") or "").strip()
                if needs_clarification and clarifying_question:
                    answer = f"{answer}\n\n{clarifying_question}".strip()
                    status = "needs_clarification"
                else:
                    status = "answered"
                sources = [
                    SourceItem(
                        source_id=s["source_id"],
                        chunk_id=s["chunk_id"],
                        law_name=s["law_name"],
                        categories=s["categories"],
                        unit_label=s["unit_label"],
                        unit_type=s["unit_type"],
                        article_number=s["article_number"],
                        excerpt=s["excerpt"],
                        retrieval=s.get("retrieval", {}),
                    )
                    for s in valid_sources
                ]
                if retrieval is not None:
                    retrieval_info = RetrievalInfo(**retrieval.classify_evidence(valid_sources))

        conversations.save_message(conversation_id, "user", request.message)
        conversations.save_message(
            conversation_id,
            "assistant",
            answer,
            [source.model_dump() for source in sources],
        )
        return ChatResponse(
            conversation_id=conversation_id,
            status=status,
            answer=answer,
            sources=sources,
            retrieval_query=retrieval_query,
            retrieval=retrieval_info,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail="Chat request failed. Check server logs.") from exc


@router.get("/conversations")
def list_conversations():
    return ConversationStore().list_conversations()


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    try:
        history = ConversationStore().full_history(conversation_id)
        messages = history.get("messages", [])
        source_ids = list(dict.fromkeys(
            source.get("chunk_id")
            for message in messages
            for source in message.get("sources", [])
            if isinstance(source, dict) and source.get("chunk_id")
        ))
        if not source_ids:
            for message in messages:
                message["sources"] = []
            return history

        try:
            from app.services.vector_store import get_vector_store

            collection = get_vector_store().collection
            indexed = collection.get(ids=source_ids, include=["documents", "metadatas"])
            current_sources = {
                chunk_id: (document or "", metadata or {})
                for chunk_id, document, metadata in zip(
                    indexed.get("ids", []),
                    indexed.get("documents", []),
                    indexed.get("metadatas", []),
                )
            }
            for message in messages:
                valid_sources = []
                for source in message.get("sources", []):
                    if not isinstance(source, dict):
                        continue
                    chunk_id = source.get("chunk_id")
                    document, metadata = current_sources.get(chunk_id, (None, {}))
                    if (
                        document == source.get("excerpt")
                        and metadata.get("law_name") == source.get("law_name")
                        and metadata.get("unit_label", "") == source.get("unit_label", "")
                    ):
                        valid_sources.append(source)
                message["sources"] = valid_sources
        except Exception:
            logger.exception("Could not verify historical source references against the current index.")
            for message in messages:
                message["sources"] = []
        return history
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
