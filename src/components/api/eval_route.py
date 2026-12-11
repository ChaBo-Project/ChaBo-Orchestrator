"""Eval-only route (internal, token-gated): POST /eval-query.

Lets the RAGAS eval tooling (tests/eval/ragas/, a separate client with its own
dependencies - see that folder) ask the real compiled graph a question over HTTP and get
back the retrieved context + internal status that the public chat routes never expose.

main.py mounts this router only when EVAL_API_KEY is set, so the route doesn't leak
corpus content on instances that haven't opted in. A wrong or missing token gets 404
(not 401), so the route's existence isn't revealed either.
"""
import logging
import secrets
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from components.build_info import build_info
from components.orchestration.renderers import BaseRenderer
from components.orchestration.streaming import (
    consume_stream, make_output_classifier, make_output_filter, process_query_streaming,
)

logger = logging.getLogger(__name__)


class EvalQueryRequest(BaseModel):
    question: str


class EvalContext(BaseModel):
    text: str
    metadata: Dict[str, Any] = {}


class EvalInstanceInfo(BaseModel):
    version: str
    commit: str


class EvalQueryResponse(BaseModel):
    answer: Optional[str] = None
    retrieved_contexts: List[EvalContext] = []
    status: str  # "ok" | "error" | "no_context" | "blocked"
    error: Optional[str] = None
    query_rewrite: Optional[str] = None
    rewriter_fallback_used: Optional[bool] = None
    metadata_filters: Optional[Dict[str, Any]] = None
    applied_filters: Optional[Dict[str, Any]] = None
    filters_narrowed: Optional[bool] = None
    # Version of the orchestrator that answered - recorded by the eval CLI with each run.
    instance: EvalInstanceInfo = Field(default_factory=lambda: EvalInstanceInfo(**build_info()))


class EvalRenderer(BaseRenderer):
    """Collects the stream for one eval answer instead of putting anything on the wire."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: List[str] = []
        self.withheld = False  # an output guard replaced the answer with its notice
        self.error_message: Optional[str] = None

    def text(self, chunk: str) -> Optional[str]:
        self.parts.append(chunk)
        return None

    def notice(self, message: str) -> Optional[str]:
        self.withheld = True
        return None

    def footnote(self, filters: Dict[str, Any], narrowed: bool) -> Optional[str]:
        return None

    def sources(self, sources_collected) -> Optional[str]:
        return None

    def error(self, message: str) -> Optional[str]:
        self.error_message = message or "graph emitted an error event"
        return None


def build_eval_router(graph, *, key, blocklist=None, blocklist_notice="[response withheld]",
                      classification_config=None):
    if not key:
        raise ValueError("The eval route requires EVAL_API_KEY.")
    router = APIRouter()

    @router.post("/eval-query", response_model=EvalQueryResponse, include_in_schema=False)
    async def eval_query(request: EvalQueryRequest, x_eval_token: Optional[str] = Header(default=None)):
        """
        Run one question through the real compiled graph and return the answer, retrieved
        context, and a status taxonomy - status is exactly one of:
        - "ok": an answer was produced from at least one retrieved chunk.
        - "error": the run raised, the graph emitted an error event, retrieval explicitly
          failed, or no answer came back at all.
        - "no_context": retrieval succeeded but returned zero chunks.
        - "blocked": the input guard blocked the question before retrieval ran, or the output
          guards (blocklist/classifier) would have withheld the answer.

        The answer is the streamed text a user sees (no footnote, no sources block); the
        retrieved contexts and the status flags come from the final graph state.
        """
        if not x_eval_token or not secrets.compare_digest(x_eval_token.encode(), key.encode()):
            raise HTTPException(status_code=404)

        # Same path as every other route: process_query_streaming -> consume_stream, so
        # the output guards and the answer text are exactly what a user would get.
        # final_state additionally captures raw_documents and the status flags.
        final_state: Dict[str, Any] = {}
        renderer = EvalRenderer()
        try:
            output_filter = make_output_filter(blocklist, blocklist_notice)
            async for _ in consume_stream(
                process_query_streaming(graph, request.question, session_type="eval",
                                        final_state=final_state),
                output_filter,
                make_output_classifier(classification_config),
                renderer,
            ):
                pass  # EvalRenderer collects everything itself
        except Exception as exc:
            logger.error(f"eval_query pipeline error: {exc}", exc_info=True)
            return EvalQueryResponse(status="error", error=str(exc))

        # The streamed text, without footnote or sources. None when an output guard
        # withheld the answer, so a withheld answer is never scored as a real one.
        output_blocked = renderer.withheld or (
            output_filter is not None and output_filter.blocked
        )
        answer = None if output_blocked else ("".join(renderer.parts).strip() or None)
        error_message = renderer.error_message

        chunks = [
            EvalContext(text=doc.page_content, metadata=doc.metadata)
            for doc in final_state.get("raw_documents", [])
        ]

        # Absent (not False) whenever retrieve_node never ran, e.g. a guard-blocked question -
        # only an explicit False means retrieval itself failed.
        metadata = final_state.get("metadata", {})
        retrieval_success = metadata.get("retrieval_success")

        if final_state.get("guard_blocked") or output_blocked:
            status = "blocked"
        elif error_message is not None:
            status = "error"
        elif retrieval_success is False:
            status = "error"
            error_message = error_message or metadata.get("retrieval_error") or "retrieval failed"
        elif not answer:
            status = "error"
            error_message = error_message or metadata.get("generation_error") or "no answer produced"
        elif not chunks:
            status = "no_context"
        else:
            status = "ok"

        return EvalQueryResponse(
            answer=answer,
            retrieved_contexts=chunks,
            status=status,
            error=error_message,
            query_rewrite=final_state.get("query_rewrite"),
            rewriter_fallback_used=final_state.get("rewriter_fallback_used"),
            metadata_filters=final_state.get("metadata_filters"),
            applied_filters=final_state.get("applied_filters"),
            filters_narrowed=final_state.get("filters_narrowed"),
        )

    return router
