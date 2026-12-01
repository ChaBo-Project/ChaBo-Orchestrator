"""Opt-in, backend-only adapter for externally authorized retrieval results.

It reuses the graph and output guards; default public request schemas cannot
inject documents. No network retrieval credentials or human identity live here.
"""
import hmac
import json
import re
from dataclasses import dataclass, fields

from fastapi import APIRouter, HTTPException, Request
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from components.orchestration.renderers import MarkdownRenderer
from components.orchestration.streaming import (
    consume_stream, make_output_classifier, make_output_filter,
    prepare_conversation, process_query_streaming,
)


@dataclass(frozen=True)
class ManagedContextLimits:
    """Request/response bounds. Defaults match the original backend contract."""
    max_messages: int = 9
    max_message_chars: int = 16000
    max_messages_bytes: int = 24000
    max_documents: int = 5
    max_document_chars: int = 8000
    max_title_chars: int = 200
    max_documents_bytes: int = 24000
    document_id_pattern: str = r"^[a-f0-9]{32}$"
    max_body_bytes: int = 65536
    max_answer_bytes: int = 16000
    history_max_turns: int = 4
    history_max_chars: int = 16000

    @classmethod
    def from_config(cls, config, section="managed_context"):
        """Read optional [managed_context] keys; missing keys keep the defaults."""
        values = {}
        for f in fields(cls):
            if not config.has_option(section, f.name):
                continue
            if f.type is str or f.type == "str":
                value = config.get(section, f.name, raw=True).strip()
                try:
                    re.compile(value)
                except re.error as e:
                    raise ValueError(f"[{section}] {f.name} is not a valid regex: {e}") from None
            else:
                try:
                    value = config.getint(section, f.name)
                except ValueError:
                    raise ValueError(f"[{section}] {f.name} must be an integer") from None
                if value <= 0:
                    raise ValueError(f"[{section}] {f.name} must be positive")
            values[f.name] = value
        return cls(**values)


def _request_model(limits):
    class ContextDocument(BaseModel):
        model_config = ConfigDict(extra="forbid")
        content: str = Field(min_length=1, max_length=limits.max_document_chars)
        title: str = Field(min_length=1, max_length=limits.max_title_chars)
        id: str = Field(pattern=limits.document_id_pattern)
        ordinal: int = Field(ge=0, le=100000)

    class HistoryMessage(BaseModel):
        model_config = ConfigDict(extra="forbid")
        role: str = Field(pattern=r"^(user|assistant)$")
        content: str = Field(min_length=1, max_length=limits.max_message_chars)

    class ContextRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        messages: list[HistoryMessage] = Field(min_length=1, max_length=limits.max_messages)
        documents: list[ContextDocument] = Field(max_length=limits.max_documents)

    return ContextRequest


class StrictRenderer(MarkdownRenderer):
    def error(self, content):
        # Provider failure is an HTTP failure, never a successful answer string.
        raise HTTPException(503, "Generation service temporarily unavailable.")


def build_managed_context_router(graph, *, key, limits=None, blocklist=None,
                                 blocklist_notice="[response withheld]",
                                 classification_config=None):
    if not re.fullmatch(r"[a-f0-9]{64}", key or ""):
        raise ValueError("Managed context requires a dedicated 256-bit key.")
    limits = limits or ManagedContextLimits()
    ContextRequest = _request_model(limits)
    router = APIRouter()

    @router.post("/internal/v1/managed-answer", include_in_schema=False)
    async def answer(request: Request):
        expected = "Bearer " + key
        authorization = request.headers.get("authorization", "")
        if not authorization.isascii() or not hmac.compare_digest(authorization, expected):
            raise HTTPException(401, "Service credential required.")
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > limits.max_body_bytes:
                raise HTTPException(413, "Request too large.")
            raw.extend(chunk)
        try:
            value = ContextRequest.model_validate(json.loads(raw))
        except (ValidationError, ValueError, UnicodeError):
            raise HTTPException(400, "Invalid managed context.") from None
        if (value.messages[-1].role != "user"
                or sum(len(d.content.encode()) for d in value.documents) > limits.max_documents_bytes
                or sum(len(m.content.encode()) for m in value.messages) > limits.max_messages_bytes):
            raise HTTPException(400, "Invalid managed context.")
        messages = [m.model_dump() for m in value.messages]
        query, context, user_history = prepare_conversation(
            messages, max_turns=limits.history_max_turns, max_chars=limits.history_max_chars)
        documents = [Document(page_content=d.content, metadata={
            "filename": d.title, "source": "managed:" + d.id,
            "artifact_id": d.id, "segment": d.ordinal,
        }) for d in value.documents]
        renderer = StrictRenderer(trailing_flush_delay=0)
        chunks = []
        async for chunk in consume_stream(
            process_query_streaming(graph, query, conversation_context=context,
                                    user_messages_history=user_history,
                                    supplied_documents=documents, session_type="managed"),
            make_output_filter(blocklist, blocklist_notice),
            make_output_classifier(classification_config), renderer,
        ):
            chunks.append(chunk)
            if len("".join(chunks).encode()) > limits.max_answer_bytes:
                raise HTTPException(503, "Generation exceeded response limit.")
        content = "".join(chunks)
        if not content.strip():
            raise HTTPException(503, "Empty generation response.")
        return {"answer": content}

    return router
