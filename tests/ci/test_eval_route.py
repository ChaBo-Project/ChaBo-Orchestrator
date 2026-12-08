"""/eval-query: token gate and status taxonomy, tested through the real router."""
import asyncio

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.documents import Document

from components.api import build_eval_router
from components.guardrails.output_guard import compile_blocklist

KEY = "eval-test-token"
DOC = Document(page_content="The silver award.", metadata={"filename": "Evidence"})


class Graph:
    """Fake compiled graph: astream(stream_mode=["custom", "values"]) like LangGraph."""

    def __init__(self, answer="The silver award [1].", documents=(DOC,), error=None,
                 metadata=None, guard_blocked=False, raises=None, final_answer=None,
                 answer_chunks=None):
        self.calls = []
        self.answer, self.documents, self.error = answer, list(documents), error
        self.metadata = {"retrieval_success": True} if metadata is None else metadata
        self.guard_blocked, self.raises = guard_blocked, raises
        self.final_answer = final_answer
        self.answer_chunks = answer_chunks

    async def astream(self, state, stream_mode):
        assert stream_mode == ["custom", "values"]
        self.calls.append(state)
        if self.raises:
            raise self.raises
        yield "values", {**state, "raw_documents": self.documents, "metadata": self.metadata,
                         "guard_blocked": self.guard_blocked}
        if self.error:
            yield "custom", {"event": "error", "data": {"error": self.error}}
        elif self.answer:
            for chunk in self.answer_chunks or (self.answer,):
                yield "custom", {"event": "data", "data": chunk}
            yield "custom", {"event": "final_answer",
                             "data": {"text": self.final_answer or self.answer, "webSources": []}}


def post(graph, token=KEY, **router_kwargs):
    async def inner():
        app = FastAPI()
        app.include_router(build_eval_router(graph, key=KEY, **router_kwargs))
        headers = {"X-Eval-Token": token} if token is not None else {}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/eval-query", json={"question": "Which award?"}, headers=headers)
    return asyncio.run(inner())


@pytest.mark.parametrize("token", [None, "wrong-token"])
def test_missing_or_wrong_token_is_404_and_never_runs_the_graph(token):
    graph = Graph()
    assert post(graph, token=token).status_code == 404
    assert graph.calls == []


def test_router_refuses_an_empty_key():
    with pytest.raises(ValueError):
        build_eval_router(Graph(), key="")


def test_route_is_not_in_public_schema():
    app = FastAPI()
    app.include_router(build_eval_router(Graph(), key=KEY))
    assert "/eval-query" not in app.openapi()["paths"]


def test_ok_returns_answer_contexts_and_instance():
    graph = Graph()
    body = post(graph).json()
    assert body["status"] == "ok" and body["error"] is None
    assert body["answer"] == "The silver award [1]."
    assert body["retrieved_contexts"] == [{"text": "The silver award.", "metadata": {"filename": "Evidence"}}]
    assert set(body["instance"]) == {"version", "commit"}
    assert graph.calls[0]["query"] == "Which award?"
    assert graph.calls[0]["metadata"] == {"session_type": "eval"}


def test_answer_is_the_streamed_text_not_the_cleaned_final_answer():
    graph = Graph(answer="As (Document 1) says, silver.", final_answer="As [1] says, silver.")
    assert post(graph).json()["answer"] == "As (Document 1) says, silver."


def test_eval_records_rewrite_and_filters_from_final_graph_state():
    details = {
        "query_rewrite": "Which award was given in 2024?",
        "rewriter_fallback_used": False,
        "metadata_filters": {"year": 2024, "category": "training"},
        "applied_filters": {"year": 2024},
        "filters_narrowed": True,
    }

    class GraphWithDetails(Graph):
        async def astream(self, state, stream_mode):
            async for mode, value in super().astream(state, stream_mode):
                if mode == "values":
                    value = {**value, **details}
                yield mode, value

    body = post(GraphWithDetails()).json()

    assert {key: body[key] for key in details} == details
    absent = post(Graph()).json()
    assert all(absent[key] is None for key in details)


def test_no_context_when_retrieval_succeeded_empty():
    assert post(Graph(documents=())).json()["status"] == "no_context"


def test_generation_error_event_is_an_error_not_an_answer():
    body = post(Graph(error="provider down")).json()
    assert (body["status"], body["error"], body["answer"]) == ("error", "provider down", None)


def test_failed_retrieval_is_an_error():
    graph = Graph(documents=(), metadata={"retrieval_success": False, "retrieval_error": "qdrant down"})
    body = post(graph).json()
    assert (body["status"], body["error"]) == ("error", "qdrant down")


def test_missing_answer_is_an_error():
    body = post(Graph(answer=None)).json()
    assert (body["status"], body["error"]) == ("error", "no answer produced")


def test_graph_exception_is_an_error():
    body = post(Graph(raises=RuntimeError("boom"))).json()
    assert (body["status"], body["error"]) == ("error", "boom")


def test_input_guard_block_is_blocked():
    body = post(Graph(answer="Blocked.", documents=(), metadata={}, guard_blocked=True)).json()
    assert body["status"] == "blocked"


def test_output_blocklist_withholds_the_answer():
    blocklist = compile_blocklist({"en": ["silver"]})
    body = post(Graph(), blocklist=blocklist).json()
    assert (body["status"], body["answer"]) == ("blocked", None)


@pytest.mark.parametrize("ending", ["silver.", "silver"])
def test_empty_blocklist_notice_withholds_the_answer(ending):
    blocklist = compile_blocklist({"en": ["silver"]})
    graph = Graph(answer_chunks=("Here is the result. ", ending))

    body = post(graph, blocklist=blocklist, blocklist_notice="").json()

    assert (body["status"], body["answer"]) == ("blocked", None)


def test_output_classifier_withholds_the_answer(monkeypatch):
    from test_stream_consumer import FlaggingClassifier

    classifier = FlaggingClassifier("silver")
    monkeypatch.setattr(
        "components.api.eval_route.make_output_classifier",
        lambda _config: classifier,
    )

    body = post(Graph()).json()

    assert (body["status"], body["answer"]) == ("blocked", None)
