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
from components.orchestration.streaming import (
    answer_withheld_by_guards, make_output_classifier, make_output_filter,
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
    # Version of the orchestrator that answered - recorded by the eval CLI with each run.
    instance: EvalInstanceInfo = Field(default_factory=lambda: EvalInstanceInfo(**build_info()))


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

        Listens on both the "custom" channel (carries the citation-cleaned final answer, same
        text a user sees) and the "values" channel (carries the final graph state - the only
        place raw_documents and internal flags like retrieval_success/guard_blocked live;
        production's process_query_streaming never needs them, so it only requests "custom").
        """
        if not x_eval_token or not secrets.compare_digest(x_eval_token.encode(), key.encode()):
            raise HTTPException(status_code=404)

        # Mirrors process_query_streaming's initial_state block (streaming.py) - keep both in
        # sync if that shape changes. No conversation history: eval questions are standalone.
        initial_state = {
            "query": request.question,
            "metadata": {"session_type": "eval"},
            "raw_documents": [],
            "conversation_context": None,
            "metadata_filters": None,
            "user_messages_history": None,
        }

        answer: Optional[str] = None
        final_state: Dict[str, Any] = {}
        error_message: Optional[str] = None
        saw_error_event = False

        try:
            async for mode, payload in graph.astream(initial_state, stream_mode=["custom", "values"]):
                if mode == "custom":
                    event = payload.get("event")
                    if event == "final_answer":
                        answer = payload["data"].get("text")
                    elif event == "error":
                        saw_error_event = True
                        error_message = payload.get("data", {}).get("error")
                elif mode == "values":
                    final_state = payload
        except Exception as exc:
            logger.error(f"eval_query pipeline error: {exc}", exc_info=True)
            return EvalQueryResponse(status="error", error=str(exc))

        # Production withholds answers via the output blocklist/classifier inside consume_stream;
        # apply the same guards here so a withheld answer is never scored as a real one.
        if answer and await answer_withheld_by_guards(
            answer,
            make_output_filter(blocklist, blocklist_notice),
            make_output_classifier(classification_config),
        ):
            answer = None
            output_guard_blocked = True
        else:
            output_guard_blocked = False

        chunks = [
            EvalContext(text=doc.page_content, metadata=doc.metadata)
            for doc in final_state.get("raw_documents", [])
        ]

        # Absent (not False) whenever retrieve_node never ran, e.g. a guard-blocked question -
        # only an explicit False means retrieval itself failed.
        metadata = final_state.get("metadata", {})
        retrieval_success = metadata.get("retrieval_success")

        if final_state.get("guard_blocked") or output_guard_blocked:
            status = "blocked"
        elif saw_error_event:
            status = "error"
            error_message = error_message or "graph emitted an error event"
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

        return EvalQueryResponse(answer=answer, retrieved_contexts=chunks, status=status, error=error_message)

    return router
