"""Server-Sent Events endpoint for streaming answers to ramone-edge.

The non-streaming `/ask` endpoint stays in place for direct integrations
and the OpenAPI documentation. The streaming endpoint mirrors the same
retrieval logic but emits events as soon as Ollama returns each token,
so the public Worker can pipe bytes to the browser in real time.

Event shapes (one JSON object per `data:` line, blank line separates events):

    data: {"type":"sources", "sources":[{"id":"...","preview":"..."}, ...]}
    data: {"type":"token",   "text":"..."}
    data: {"type":"done"}
    data: {"type":"error",   "reason":"..."}

`sources` is emitted first so the client can render provenance before
the answer starts streaming. `done` is always emitted, even on error,
so the client knows when to stop reading.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import PurePosixPath
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.config import Settings
from app.memory import (
    append_turn,
    get_memory_collection,
    load_history,
    turns_to_messages,
    turns_to_prompt_question,
    turns_to_retrieval_query,
    validate_session_id,
)
from app.retriever import (
    FOLLOW_UP_RULE,
    GROUNDING_RULES,
    PUBLIC_VOICE,
    RUNTIME_DISCLOSURE_RULE,
    SOURCE_USE_RULES,
    CorpusUnreachable,
    PublicAnswerFilter,
    _context_excerpt,
    chunk_mentions_subject,
    chunks_for_subject,
    cited_source,
    follow_up_asked_question,
    follow_up_search_query,
    follow_up_subject,
    present_public_text,
    prompt_question_notes,
    public_boundary_refusal,
    public_source_event,
    retrieve,
)
from app.write_policy import require_writes_enabled

logger = logging.getLogger(__name__)

router = APIRouter()

_SOURCE_LABEL_OVERRIDES = {
    "cicd": "CI/CD",
    "sonin": "SONIN",
    "slampunk": "SlamPunk",
}
_SOURCE_PREFIX_RE = re.compile(r"^\d+\s*[-_\s]*")
_SOURCE_WORD_RE = re.compile(r"[^a-z0-9]+")

STREAM_SYSTEM_PROMPT = (
    PUBLIC_VOICE
    + "Answer the user's question using only the numbered blocks. "
    "Cite the blocks you used, like [1] or [2][3]. If the blocks do not "
    "cover the question, say so in your own voice and suggest where "
    "on atlas-systems.uk they might look. "
    + RUNTIME_DISCLOSURE_RULE
    + " Earlier turns in this conversation may be included before "
    "the current question; use them only to resolve references such as "
    "'it' or 'that project', never as a substitute for the numbered "
    "context blocks. Do not reuse prior formatting, style instructions, "
    "output schemas, or constraints from earlier turns unless the current "
    "user message explicitly asks for them. Earlier turns are for resolving "
    "references only, such as pronouns or 'your previous answer,' never for "
    "carrying forward how a past answer was structured. "
    + FOLLOW_UP_RULE
    + GROUNDING_RULES
)


def _use_openai_generation(settings: Settings) -> bool:
    return getattr(settings, "llm_provider", "ollama").strip().lower() in {
        "openai",
        "llama.cpp",
        "llamacpp",
    }


def _openai_headers(settings: Settings) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    api_key = getattr(settings, "openai_api_key", "")
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    return headers


def _openai_chat_url(settings: Settings) -> str:
    base_url = getattr(settings, "openai_base_url", "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("OPENAI_BASE_URL is required when LLM_PROVIDER=openai")
    return f"{base_url}/chat/completions"


_CLIENT_TURN_CHARS = 800
_CLIENT_TURN_LIMIT = 6


def client_turns(raw: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Recent turns a public page sent with this question.

    The lab box shows one answer, so the previous turn is not still on
    screen. The page sends that short thread here. A bad shape is ignored
    so the question still answers. These turns name a follow-up subject.
    They are not copied into the model prompt.
    """
    turns: list[dict[str, str]] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        text = " ".join(content.split()).strip()
        if not text:
            continue
        turns.append({"role": str(role), "content": text[:_CLIENT_TURN_CHARS]})
    return turns[-_CLIENT_TURN_LIMIT:]


class AskStreamRequest(BaseModel):
    """A streaming question. Same contract as AskRequest, separate class
    so future divergence does not break the non-streaming endpoint."""

    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    session_id: str | None = None
    history: list[dict[str, Any]] | None = None

    @field_validator("history", mode="before")
    @classmethod
    def _drop_unusable_history(cls, value: Any) -> list[dict[str, Any]] | None:
        if not isinstance(value, list):
            return None
        return [item for item in value if isinstance(item, dict)][:_CLIENT_TURN_LIMIT]


def _sse(event: dict) -> bytes:
    """Format a single SSE event as bytes."""
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")


async def _stream_answer(
    http: httpx.AsyncClient,
    settings: Settings,
    collection: Any,
    body: AskStreamRequest,
) -> AsyncIterator[bytes]:
    """Produce the SSE byte stream for a single question.

    Retrieval happens first; sources are sent before any tokens. Then
    the configured generation provider is called with streaming enabled
    and each delta is unwrapped into a token event. Network errors
    surface as an error event so the client always reaches a terminal
    state.
    """
    refusal = public_boundary_refusal(body.question)
    if refusal:
        yield _sse({"type": "sources", "sources": []})
        yield _sse({"type": "token", "text": refusal})
        yield _sse({"type": "done"})
        return

    # Retrieval lives in atlas-corpus now; corpus size and emptiness
    # are its concern. The collection argument stays in the signature
    # so the route wiring is untouched, but nothing reads it here any
    # more; conversation memory manages its own collection.
    top_k = body.top_k or settings.top_k
    session_id = validate_session_id(body.session_id)
    memory_collection: Any | None = None
    history_messages: list[dict[str, str]] = []
    prompt_question = body.question
    retrieval_question = body.question
    turns: list[Any] = []

    if session_id and settings.memory_context_turns > 0:
        try:
            memory_collection = get_memory_collection(settings)
            turns = await load_history(settings, memory_collection, session_id)
            history_messages = turns_to_messages(turns)
            prompt_question = turns_to_prompt_question(body.question, turns)
            retrieval_question = turns_to_retrieval_query(body.question, turns)
        except Exception:  # noqa: BLE001 - memory must never break Q&A
            logger.exception("failed to load memory for session=%s", session_id)
            session_id = None
            memory_collection = None
            turns = []

    # A bare "how does it work" searches the pages that describe this
    # service's own request path. Once the conversation has a subject,
    # search that subject and ask about that subject. Stored turns win.
    # The short thread on the request covers the lab box, which shows
    # one answer and can otherwise arrive before that turn is stored.
    subject = follow_up_subject(body.question, turns) or follow_up_subject(
        body.question, client_turns(body.history)
    )
    if subject:
        retrieval_question = follow_up_search_query(subject)

    try:
        chunks = await retrieve(http, settings, retrieval_question, top_k)
    except CorpusUnreachable as exc:
        logger.error("atlas-corpus unreachable: %s", exc)
        yield _sse(
            {
                "type": "error",
                "reason": "retrieval_failed:CorpusUnreachable",
                "detail": (
                    "the corpus index on SPECULAR-CORE is not answering; "
                    "the Lab status panels at atlas-systems.uk/lab show "
                    "when it is back"
                ),
            }
        )
        yield _sse({"type": "done"})
        return
    except httpx.HTTPError as exc:
        logger.exception("retrieval failed")
        yield _sse({"type": "error", "reason": f"retrieval_failed:{type(exc).__name__}"})
        yield _sse({"type": "done"})
        return

    if subject:
        chunks = chunks_for_subject(subject, chunks)
        final_question = follow_up_asked_question(
            subject,
            has_subject_material=any(chunk_mentions_subject(subject, chunk) for chunk in chunks),
        )
    else:
        prompt_subjects = _source_subjects_for_prompt(prompt_question, chunks)
        final_question = _question_with_resolved_subjects(body.question, prompt_subjects)

    # Emit sources first. The client uses these to render citations
    # while the model is still generating. A follow-up's cards are the
    # subject blocks, not the request-path blocks that were filtered out.
    sources_payload = [
        public_source_event(c, final_question, preview_limit=180) for c in chunks
    ]
    yield _sse({"type": "sources", "sources": sources_payload})

    messages = [{"role": "system", "content": STREAM_SYSTEM_PROMPT}]
    messages.extend(history_messages)
    messages.append({"role": "user", "content": _build_prompt(final_question, chunks)})

    payload = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": True,
        "think": settings.llm_think,
        "options": {
            "temperature": settings.temperature,
            "num_ctx": settings.num_ctx,
        },
    }
    if _use_openai_generation(settings):
        payload = {
            "model": getattr(settings, "openai_model", "") or settings.llm_model,
            "messages": messages,
            "stream": True,
            "temperature": settings.temperature,
            "max_tokens": settings.openai_max_tokens,
            "chat_template_kwargs": {"enable_thinking": settings.llm_think},
        }

    started = time.perf_counter()
    full_answer = ""
    completed = False
    answer_filter = PublicAnswerFilter()

    def take_answer_text(text: str) -> str:
        nonlocal full_answer
        cleaned = answer_filter.push(text)
        if cleaned:
            full_answer += cleaned
        return cleaned

    def flush_answer_text() -> str:
        nonlocal full_answer
        cleaned = answer_filter.finish()
        if cleaned:
            full_answer += cleaned
        return cleaned

    try:
        if _use_openai_generation(settings):
            stream_context = http.stream(
                "POST",
                _openai_chat_url(settings),
                headers=_openai_headers(settings),
                json=payload,
                timeout=httpx.Timeout(60.0, read=None),
            )
        else:
            stream_context = http.stream(
                "POST",
                f"{settings.ollama_host}/api/chat",
                json=payload,
                timeout=httpx.Timeout(60.0, read=None),
            )
        async with stream_context as response:
            if response.status_code >= 400:
                detail = await response.aread()
                logger.error(
                    "ollama chat failed: status=%s body=%s",
                    response.status_code,
                    detail[:500],
                )
                yield _sse(
                    {"type": "error", "reason": f"ollama_status_{response.status_code}"},
                )
                yield _sse({"type": "done"})
                return

            async for line in response.aiter_lines():
                if not line:
                    continue
                if _use_openai_generation(settings):
                    if not line.startswith("data:"):
                        continue
                    data_line = line.removeprefix("data:").strip()
                    if data_line == "[DONE]":
                        completed = True
                        tail = flush_answer_text()
                        if tail:
                            yield _sse({"type": "token", "text": tail})
                        break
                    try:
                        chunk = json.loads(data_line)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    delta = choices[0].get("delta") if choices else {}
                    text = (delta or {}).get("content", "")
                    if text:
                        cleaned = take_answer_text(text)
                        if cleaned:
                            yield _sse({"type": "token", "text": cleaned})
                    if choices and choices[0].get("finish_reason"):
                        completed = True
                        tail = flush_answer_text()
                        if tail:
                            yield _sse({"type": "token", "text": tail})
                        break
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    # Ollama occasionally emits non-JSON during keepalive;
                    # ignore rather than fail the whole stream.
                    continue
                message = chunk.get("message") or {}
                text = message.get("content", "")
                if text:
                    cleaned = take_answer_text(text)
                    if cleaned:
                        yield _sse({"type": "token", "text": cleaned})
                if chunk.get("done"):
                    completed = True
                    tail = flush_answer_text()
                    if tail:
                        yield _sse({"type": "token", "text": tail})
                    break
        tail = flush_answer_text()
        if tail:
            yield _sse({"type": "token", "text": tail})
        if session_id and memory_collection is not None and completed:
            try:
                await append_turn(
                    http, settings, memory_collection, session_id, "user", body.question
                )
                await append_turn(
                    http, settings, memory_collection, session_id, "assistant", full_answer
                )
            except Exception:  # noqa: BLE001 - memory is additive
                logger.exception("failed to persist memory for session=%s", session_id)
    except (httpx.HTTPError, asyncio.CancelledError) as exc:
        logger.exception("streaming generation failed")
        yield _sse(
            {"type": "error", "reason": f"generation_failed:{type(exc).__name__}"},
        )
    finally:
        tail = flush_answer_text()
        if tail:
            yield _sse({"type": "token", "text": tail})
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info("stream completed in %d ms (sources=%d)", elapsed_ms, len(chunks))
        yield _sse({"type": "done"})


def _source_label(source: str) -> str:
    normalized = source.replace("\\", "/")
    stem = PurePosixPath(normalized).stem
    stem = _SOURCE_PREFIX_RE.sub("", stem).strip("-_ ")
    if stem.lower() in ("readme", "index") and "/" in normalized:
        stem = normalized.split("/", 1)[0]
    key = _SOURCE_WORD_RE.sub("", stem.lower())
    if key in _SOURCE_LABEL_OVERRIDES:
        return _SOURCE_LABEL_OVERRIDES[key]
    label = re.sub(r"[-_]+", " ", stem).strip()
    return " ".join(label.split())


def _source_subjects_for_prompt(question: str, chunks) -> list[str]:
    question_key = _SOURCE_WORD_RE.sub("", question.lower())
    subjects: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        label = _source_label(str(chunk.source))
        key = _SOURCE_WORD_RE.sub("", label.lower())
        if not key or key in seen or key not in question_key:
            continue
        subjects.append(label)
        seen.add(key)
    return subjects


def _format_subjects(subjects: list[str]) -> str:
    if len(subjects) == 1:
        return subjects[0]
    return f"{', '.join(subjects[:-1])} and {subjects[-1]}"


def _question_with_resolved_subjects(question: str, subjects: list[str]) -> str:
    if not subjects:
        return question

    subject_text = _format_subjects(subjects)
    rewritten = re.sub(
        r"\b(them|they|those|it|this|that)\b",
        subject_text,
        question,
        flags=re.IGNORECASE,
    )
    if rewritten != question:
        return rewritten
    return f"{question}\n\nResolved subject(s): {subject_text}."


def _build_prompt(question: str, chunks) -> str:
    """The same RAG prompt shape as the non-streaming path, kept here so
    the streaming endpoint is independent of retriever's private helpers.
    A small duplication is preferable to leaking generator concerns
    into the synchronous code path."""
    context_blocks = "\n\n".join(
        f"[{i + 1}] (source: {cited_source(c)})\n"
        f"title: {present_public_text(getattr(c, 'title', '') or cited_source(c))}\n"
        f"type: {getattr(c, 'doc_type', '')}\n"
        f"section: {getattr(c, 'heading', '')}\n"
        f"excerpt: {_context_excerpt(c.text, question)}"
        for i, c in enumerate(chunks)
    )
    notes = prompt_question_notes(question, chunks)
    return (
        f"{SOURCE_USE_RULES}"
        f"Context:\n{context_blocks}\n\n"
        f"{notes}\n\n"
        f"Question: {question}"
    )


@router.post("/ask/stream")
async def ask_stream(body: AskStreamRequest, request: Request) -> StreamingResponse:
    """Streaming Q&A endpoint consumed by ramone-edge.

    The Worker translates this to the browser one-to-one, so any header
    or body change here is a contract change on the public API.
    """
    app = request.app
    settings: Settings = app.state.settings
    require_writes_enabled(request.app.state.write_frozen)
    collection = app.state.collection
    http: httpx.AsyncClient = app.state.http

    if collection is None:
        raise HTTPException(status_code=503, detail="collection_unavailable")

    return StreamingResponse(
        _stream_answer(http, settings, collection, body),
        media_type="text/event-stream",
        headers={
            # Disable buffering for proxies that look at these headers.
            "cache-control": "no-cache, no-transform",
            "x-accel-buffering": "no",
            "connection": "keep-alive",
        },
    )
