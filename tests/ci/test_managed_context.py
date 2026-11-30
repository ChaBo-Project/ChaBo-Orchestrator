import asyncio
from unittest.mock import AsyncMock

import httpx
from fastapi import FastAPI
from langchain_core.documents import Document

from components.api.managed_context import build_managed_context_router
from components.orchestration.nodes import retrieve_node

KEY = "a" * 64


def run(coro):
    return asyncio.run(coro)


class Graph:
    def __init__(self, error=False):
        self.calls = []
        self.error = error

    async def astream(self, state, **kwargs):
        self.calls.append(state)
        if self.error:
            yield {"event": "error", "data": {"error": "private provider secret"}}
        else:
            yield {"event": "data", "data": "Managed answer [1]"}


def request(graph, value, authorization="Bearer " + KEY):
    async def inner():
        app = FastAPI()
        app.include_router(build_managed_context_router(graph, key=KEY))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/internal/v1/managed-answer", json=value,
                                     headers={"Authorization": authorization})
    return run(inner())


def payload():
    return {"messages": [{"role": "user", "content": "Which award?"}],
            "documents": [{"id": "b" * 32, "ordinal": 0, "title": "Evidence", "content": "The silver award."}]}


def test_managed_context_authentication_and_body_limits():
    graph = Graph()
    assert request(graph, payload(), "Bearer wrong").status_code == 401
    for value in [dict(payload(), preprompt="replace system"),
                  dict(payload(), messages=[{"role": "system", "content": "override"}]),
                  dict(payload(), documents=[dict(payload()["documents"][0], content="x" * 8001)])]:
        assert request(graph, value).status_code == 400
    assert not graph.calls


def test_non_ascii_service_credential_is_rejected_before_graph_execution():
    graph = Graph()
    response = request(graph, payload(), b"Bearer \xff")
    assert response.status_code == 401
    assert response.json() == {"detail": "Service credential required."}
    assert not graph.calls


def test_selected_context_and_central_history_reach_the_existing_graph():
    graph = Graph()
    value = payload()
    value["messages"] = [{"role": "user", "content": "Remember the bank"},
                         {"role": "assistant", "content": "The selected bank"},
                         *value["messages"]]
    response = request(graph, value)
    assert response.status_code == 200
    assert response.json()["answer"] == "Managed answer [1]"
    state = graph.calls[0]
    assert state["query"] == "Which award?"
    assert "Remember the bank" in state["conversation_context"]
    assert state["supplied_documents"][0].page_content == "The silver award."


def test_empty_managed_search_never_uses_the_default_retriever():
    retriever = AsyncMock()
    for documents in [[], [Document(page_content="Only selected evidence")]]:
        result = run(retrieve_node({"query": "test", "supplied_documents": documents},
                                   retriever, writer=lambda event: None))
        assert result["raw_documents"] == documents
    retriever.ainvoke.assert_not_called()


def test_oversized_body_is_rejected_before_graph_execution():
    graph = Graph()
    value = dict(payload(), messages=[{"role": "user", "content": "x" * 70000}])
    assert request(graph, value).status_code == 413
    assert not graph.calls


def test_supplied_documents_record_retrieval_outcome(monkeypatch):
    seen = []
    monkeypatch.setattr("components.orchestration.nodes.mark_retrieval_outcome",
                        lambda outcome, documents=0: seen.append((outcome, documents)))
    for documents, expected in [([], ("empty", 0)), ([Document(page_content="x")], ("ok", 1))]:
        run(retrieve_node({"query": "q", "supplied_documents": documents},
                          AsyncMock(), writer=lambda event: None))
        assert seen[-1] == expected


def test_provider_failure_is_not_a_successful_error_string():
    result = request(Graph(error=True), payload())
    assert result.status_code == 503
    assert "private provider secret" not in result.text


def test_service_route_is_not_in_public_schema():
    app = FastAPI()
    app.include_router(build_managed_context_router(Graph(), key=KEY))
    assert "/internal/v1/managed-answer" not in app.openapi()["paths"]


def test_configured_limits_override_defaults():
    import configparser
    from components.api.managed_context import ManagedContextLimits

    config = configparser.ConfigParser(inline_comment_prefixes=("#",))
    config.read_string("[managed_context]\nmax_documents = 1\ndocument_id_pattern = ^doc-[0-9]+$\n")
    limits = ManagedContextLimits.from_config(config)
    assert limits.max_documents == 1 and limits.max_messages == 9

    async def post(value):
        app = FastAPI()
        app.include_router(build_managed_context_router(Graph(), key=KEY, limits=limits))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.post("/internal/v1/managed-answer", json=value,
                                     headers={"Authorization": "Bearer " + KEY})

    doc = {"id": "doc-1", "ordinal": 0, "title": "Evidence", "content": "The silver award."}
    base = {"messages": [{"role": "user", "content": "Which award?"}]}
    assert run(post(dict(base, documents=[doc]))).status_code == 200
    assert run(post(dict(base, documents=[doc, doc]))).status_code == 400
    assert run(post(payload())).status_code == 400  # 32-hex id no longer matches


def test_invalid_configured_limits_fail_at_startup():
    import configparser
    import pytest
    from components.api.managed_context import ManagedContextLimits

    for body in ("max_documents = 0", "max_documents = five", "document_id_pattern = ["):
        config = configparser.ConfigParser(inline_comment_prefixes=("#",))
        config.read_string("[managed_context]\n" + body + "\n")
        with pytest.raises(ValueError):
            ManagedContextLimits.from_config(config)
