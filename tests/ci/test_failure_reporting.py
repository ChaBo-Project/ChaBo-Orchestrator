"""F11: provider and retrieval failures are reported as failures, not as answers."""
import asyncio

import httpx
import pytest
from fastapi import FastAPI

from components.api.managed_context import build_managed_context_router
from components.generator import generator_orchestrator as generator_module
from components.orchestration.nodes import generate_node_streaming, retrieve_node
from components.retriever import retriever_orchestrator

from test_execution_logging import _fail, _fake_retriever, _hit


class FailingClient:
    """An LLMClient whose stream sends one chunk and then fails."""

    async def astream(self, messages):
        yield "partial "
        raise RuntimeError("PROVIDER_DOWN")


def failing_generator(monkeypatch):
    monkeypatch.setattr(generator_module, "process_context",
                        lambda *args, **kwargs: ("context", []))
    generator = generator_module.Generator.__new__(generator_module.Generator)
    generator.llm_client = FailingClient()
    generator.context_metadata_fields = ["filename"]
    generator.title_metadata_fields = ["filename"]
    generator.link_metadata_field = "url"
    generator.system_prompt = "Answer."
    generator.instance_user_instructions = ""
    generator.sources_display = "cited"
    return generator


def run_generate_node(generator):
    state = {"query": "Which award?", "raw_documents": [], "metadata": {}}
    events = []

    async def run():
        await generate_node_streaming(state, generator, writer=events.append)

    asyncio.run(run())
    return state, events


def test_provider_failure_is_an_error_event_not_answer_text(monkeypatch):
    state, events = run_generate_node(failing_generator(monkeypatch))

    kinds = [event["event"] for event in events]
    assert kinds == ["data", "error"]  # no final_answer, so no sources either
    assert events[0]["data"] == "partial "
    assert "PROVIDER_DOWN" in events[1]["data"]["error"]
    assert not any("Error:" in str(event.get("data")) for event in events if event["event"] == "data")
    assert state["metadata"]["generation_success"] is False
    assert "PROVIDER_DOWN" in state["metadata"]["generation_error"]


def test_managed_route_returns_503_through_the_real_generator(monkeypatch):
    generator = failing_generator(monkeypatch)

    class Graph:
        async def astream(self, state, **kwargs):
            events = []
            await generate_node_streaming(
                {"query": state["query"], "raw_documents": state["supplied_documents"],
                 "metadata": {}},
                generator, writer=events.append)
            for event in events:
                yield event

    key = "a" * 64

    async def post():
        app = FastAPI()
        app.include_router(build_managed_context_router(Graph(), key=key))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            return await client.post(
                "/internal/v1/managed-answer",
                json={"messages": [{"role": "user", "content": "Which award?"}], "documents": []},
                headers={"Authorization": "Bearer " + key})

    response = asyncio.run(post())
    assert response.status_code == 503
    assert "PROVIDER_DOWN" not in response.text


@pytest.mark.parametrize("case", ["embed_fail", "search_fail"])
def test_retrieval_failure_is_not_reported_as_empty_success(monkeypatch, case):
    retriever, call_endpoint = _fake_retriever(
        embed=_fail("EMBED_DOWN") if case == "embed_fail" else (lambda p: [[0.1, 0.2]]),
        points=[_hit(i) for i in range(3)],
        search_error="QDRANT_DOWN" if case == "search_fail" else None,
        rerank=lambda p: [{"index": 0, "score": 0.9}],
    )
    monkeypatch.setattr(retriever_orchestrator, "_acall_hf_endpoint", call_endpoint)
    retriever.ainvoke = lambda input, **kwargs: retriever._aget_relevant_documents(input, **kwargs)
    # Settings retrieve_node reads for telemetry on its success path.
    retriever.dense_weight, retriever.sparse_weight, retriever.rrf_k = 1.0, 1.0, 60

    result = asyncio.run(retrieve_node({"query": "q", "metadata": {}}, retriever,
                                       writer=lambda event: None))

    assert result["raw_documents"] == []  # generation still runs, with no context
    assert result["metadata"]["retrieval_success"] is False
    assert "failed" in result["metadata"]["retrieval_error"]
