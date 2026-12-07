"""
Tests for the deep health check (components/health.py): one entry per component (APIs,
services, LLM profiles), each profile called once and outside the breakers, wake_early
endpoints never called, the optional canary query, cache and timeouts. All dependencies
are fakes; nothing touches the network.
"""
import asyncio
import configparser
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException

import components.health as health
import components.llm.breaker as breaker
from components.health import HealthChecker, health_settings

ROUTES = ["/chatfed-ui-stream", "/chatfed-with-file-stream", "/v1/chat/completions"]


class FakeChatModel:
    """Records calls; raises `error` when set. bind() keeps the kwargs for inspection."""

    def __init__(self, error=None, delay=0.0):
        self.error, self.delay, self.calls, self.bound = error, delay, 0, {}

    def bind(self, **kwargs):
        self.bound = kwargs
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return "ok"


def llm(profile, error=None, fallbacks=(), wake_early=False, endpoint_name=None, breakers=None,
        delay=0.0, task="generation"):
    return SimpleNamespace(chat_model=FakeChatModel(error, delay), profile=profile, task=task,
                           step_name=profile or "primary", circuit_name=profile or f"{task}.primary",
                           provider="huggingface_router", model=f"org/{profile}:novita",
                           fallbacks=tuple(fallbacks), wake_early=wake_early, endpoint_name=endpoint_name,
                           breakers=breakers, auth_config={"api_key": "k"})


class FakeQdrant:
    def __init__(self, error=None):
        self.error = error

    async def get_collection(self, name):
        if self.error:
            raise self.error
        return SimpleNamespace(status=SimpleNamespace(value="green"), points_count=42)


def retriever(qdrant_error=None, reranker_enabled=True):
    async def client():
        return FakeQdrant(qdrant_error)
    return SimpleNamespace(qdrant_mode="native", qdrant_collection="docs", _aget_qdrant_client=client,
                           embedding_endpoint_url="https://embed", reranker_endpoint_url="https://rerank",
                           reranker_enabled=reranker_enabled)


@pytest.fixture
def endpoints(monkeypatch):
    """Fake embedding/reranker endpoints; put a URL in `failing` to make it raise."""
    state = SimpleNamespace(failing=set(), calls=[])

    async def call(url, token, payload):
        state.calls.append(url)
        if url in state.failing:
            raise Exception("HF Service Unavailable (503)")
        return [[0.1, 0.2]] if url == "https://embed" else [{"index": 0, "score": 1.0}]

    monkeypatch.setattr(health, "_acall_hf_endpoint", call)
    return state


def checker(clients, **kwargs):
    kwargs.setdefault("retriever", retriever())
    kwargs.setdefault("guard_endpoints", {})
    kwargs.setdefault("routes", ROUTES)
    return HealthChecker(llm_clients=clients, hf_token="t", **kwargs)


def check(clients, **kwargs):
    return asyncio.run(checker(clients, **kwargs).run())


def component(result, name):
    return next(c for c in result["components"] if c["name"] == name)


def statuses(result):
    return {c["name"]: c["status"] for c in result["components"]}


def test_every_component_reported_with_its_own_status(endpoints):
    result = check({"generation": llm("qwen_novita"), "query_rewrite": llm("qwen_auto", task="query_rewrite")})
    assert "status" not in result and result["cached"] is False  # no overall verdict
    assert statuses(result) == {
        "api/chatfed-ui-stream": "ok", "api/chatfed-with-file-stream": "ok", "api/v1/chat/completions": "ok",
        "qdrant": "ok", "embedding": "ok", "reranker": "ok", "llm.qwen_novita": "ok", "llm.qwen_auto": "ok"}
    assert component(result, "qdrant")["detail"] == {"mode": "native", "collection_status": "green", "points": 42}
    profile = component(result, "llm.qwen_novita")
    assert (profile["kind"], profile["provider"], profile["model"], profile["used_by"]) == (
        "llm", "huggingface_router", "org/qwen_novita:novita", ["generation (primary)"])


def test_api_lists_the_services_it_uses(endpoints):
    gen = llm("p1", fallbacks=[llm("p2")])
    api = component(check({"generation": gen}), "api/chatfed-ui-stream")
    assert api["depends_on"] == ["qdrant", "embedding", "reranker", "llm.p1", "llm.p2"]
    assert "failing" not in api


def test_embedding_down_takes_the_apis_down(endpoints):
    endpoints.failing.add("https://embed")
    result = check({"generation": llm("p1")})
    assert component(result, "embedding")["error"] == "Exception: HF Service Unavailable (503)"
    api = component(result, "api/v1/chat/completions")
    assert (api["status"], api["failing"]) == ("error", ["embedding"])


def test_qdrant_down_takes_the_apis_down(endpoints):
    result = check({"generation": llm("p1")}, retriever=retriever(qdrant_error=ConnectionError("refused")))
    assert component(result, "qdrant")["status"] == "error"
    assert component(result, "api/chatfed-ui-stream")["status"] == "error"


def test_reranker_down_leaves_the_apis_answering(endpoints):
    endpoints.failing.add("https://rerank")
    api = component(check({"generation": llm("p1")}), "api/chatfed-ui-stream")
    assert (api["status"], api["failing"]) == ("ok", ["reranker"])


def test_reranker_disabled_is_skipped_not_called(endpoints):
    result = check({"generation": llm("p1")}, retriever=retriever(reranker_enabled=False))
    assert component(result, "reranker")["status"] == "skipped"
    assert "https://rerank" not in endpoints.calls
    assert "reranker" not in component(result, "api/chatfed-ui-stream")["depends_on"]


def test_failed_primary_with_working_fallback_keeps_the_apis_answering(endpoints):
    gen = llm("p1", error=RuntimeError("boom"), fallbacks=[llm("p2")])
    result = check({"generation": gen})
    assert (component(result, "llm.p1")["status"], component(result, "llm.p2")["status"]) == ("error", "ok")
    api = component(result, "api/chatfed-ui-stream")
    assert (api["status"], api["failing"]) == ("ok", ["llm.p1"])


def test_every_generation_profile_down_takes_the_apis_down(endpoints):
    gen = llm("p1", error=RuntimeError("boom"), fallbacks=[llm("p2", error=RuntimeError("boom"))])
    assert component(check({"generation": gen}), "api/chatfed-ui-stream")["status"] == "error"


def test_other_task_profile_down_does_not_touch_the_apis(endpoints):
    result = check({"generation": llm("p1"),
                    "query_rewrite": llm("p2", error=RuntimeError("boom"), task="query_rewrite")})
    assert component(result, "llm.p2")["status"] == "error"
    assert component(result, "api/chatfed-ui-stream")["status"] == "ok"


def test_shared_profile_is_one_entry_called_once(endpoints):
    shared, same_profile = llm("p1"), llm("p1", task="filter_extraction")
    result = check({"generation": shared, "filter_extraction": same_profile})
    assert shared.chat_model.calls + same_profile.chat_model.calls == 1
    assert component(result, "llm.p1")["used_by"] == ["generation (primary)", "filter_extraction (primary)"]
    assert [c["name"] for c in result["components"]].count("llm.p1") == 1


def test_task_without_profile_gets_its_own_entry(endpoints):
    result = check({"generation": llm(None)})
    assert component(result, "llm.generation.primary")["status"] == "ok"


def test_llm_call_uses_tiny_max_tokens(endpoints):
    gen = llm("p1")
    check({"generation": gen}, llm_max_tokens=3)
    assert gen.chat_model.bound == {"max_tokens": 3}


def test_real_client_sends_one_short_request(endpoints):
    """The probe goes through the profile's real chat model with the bound max_tokens."""
    from components.llm import LLMClient
    bodies = []

    def handler(request):  # generation streams, so ainvoke asks for an SSE stream
        bodies.append(json.loads(request.content))
        chunk = json.dumps({"id": "t", "object": "chat.completion.chunk", "choices": [
            {"index": 0, "delta": {"content": "O"}, "finish_reason": "length"}]})
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                              content=f"data: {chunk}\n\ndata: [DONE]\n\n")

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
            client = LLMClient(provider="huggingface_router", model="org/m", max_tokens=512, temperature=0.0,
                               streaming=True, task="generation", profile="router", auth_config={"api_key": "k"},
                               chat_model_kwargs={"http_async_client": transport, "max_retries": 0})
            return await checker({"generation": client}).run()
    result = asyncio.run(run())
    assert component(result, "llm.router")["status"] == "ok"
    assert len(bodies) == 1 and bodies[0]["max_completion_tokens"] == 1  # ChatOpenAI's name for max_tokens


def test_wake_early_endpoint_is_never_called(endpoints, monkeypatch):
    looked_up = []
    monkeypatch.setattr(health, "_endpoint_state", lambda name, token: looked_up.append(name) or "scaledToZero")
    own = llm("own", wake_early=True, endpoint_name="org/own")
    result = check({"generation": llm("p1", error=RuntimeError("boom"), fallbacks=[own])})
    entry = component(result, "llm.own")
    assert own.chat_model.calls == 0 and looked_up == ["org/own"]
    assert (entry["status"], entry["checked_via"], entry["detail"]) == (
        "ok", "endpoints_api", {"endpoint_state": "scaledToZero"})
    assert component(result, "api/chatfed-ui-stream")["status"] == "ok"  # it wakes on demand


def test_paused_wake_early_endpoint_is_an_error(endpoints, monkeypatch):
    monkeypatch.setattr(health, "_endpoint_state", lambda name, token: "paused")
    result = check({"generation": llm("p1", fallbacks=[llm("own", wake_early=True, endpoint_name="org/own")])})
    assert component(result, "llm.own")["error"] == "RuntimeError: endpoint org/own is paused"


def test_wake_early_without_endpoint_name_is_not_checked(endpoints):
    own = llm("own", wake_early=True)
    result = check({"generation": llm("p1", fallbacks=[own])})
    assert own.chat_model.calls == 0
    assert component(result, "llm.own")["status"] == "not_checked"


def test_circuit_state_shown_and_checks_never_touch_breakers(endpoints, monkeypatch):
    monkeypatch.setattr(breaker, "_factories", {})  # this test's open circuit stays here
    factory = breaker.breaker_factory(1, 300)

    async def open_p2():
        circuit = await factory.get_breaker("p2")
        try:
            async with circuit:
                raise RuntimeError("boom")
        except RuntimeError:
            pass
    asyncio.run(open_p2())

    gen = llm("p1", error=RuntimeError("boom"), breakers=factory, fallbacks=[llm("p2")])
    result = check({"generation": gen})
    assert (component(result, "llm.p1")["circuit"], component(result, "llm.p2")["circuit"]) == ("closed", "opened")
    # p1 failed its health call, yet no breaker was created for it.
    assert asyncio.run(factory.uow.contexts.get("p1")) is None


def test_timeout_is_an_error(endpoints):
    result = check({"generation": llm("p1", delay=1.0)}, timeout_s=0.05)
    assert component(result, "llm.p1")["error"].startswith("TimeoutError")


def test_guard_endpoint_reported_and_listed_as_dependency(endpoints, monkeypatch):
    async def down(self, url):
        raise ConnectionError("refused")
    monkeypatch.setattr(HealthChecker, "_guard_endpoint", down)
    result = check({"generation": llm("p1")},
                   guard_endpoints={"input_guard_endpoint": "https://guard", "output_guard_endpoint": ""})
    assert component(result, "input_guard_endpoint")["status"] == "error"
    assert "output_guard_endpoint" not in statuses(result)
    api = component(result, "api/chatfed-ui-stream")
    assert (api["status"], api["failing"]) == ("ok", ["input_guard_endpoint"])  # guards fail open


def _canary_app(answer="Answer.", status=200):
    app, seen = FastAPI(), []

    @app.post("/v1/chat/completions")
    async def chat(body: dict):
        seen.append(body)
        if status != 200:
            raise HTTPException(status_code=status, detail="pipeline failed")
        return {"choices": [{"message": {"role": "assistant", "content": answer}}]}
    return app, seen


def test_canary_query_runs_through_the_route(endpoints):
    app, seen = _canary_app()
    result = check({"generation": llm("p1")}, app=app, canary_query=True, canary_question="Q?")
    canary = component(result, "api/v1/chat/completions")["canary"]
    assert (canary["status"], canary["question"], canary["answer_chars"]) == ("ok", "Q?", 7)
    assert seen == [{"messages": [{"role": "user", "content": "Q?"}], "stream": False}]
    assert "canary" not in component(result, "api/chatfed-ui-stream")


@pytest.mark.parametrize("answer,status", [("", 200), ("x", 500)])
def test_failed_canary_marks_the_route_as_error(endpoints, answer, status):
    app, _ = _canary_app(answer, status)
    api = component(check({"generation": llm("p1")}, app=app, canary_query=True), "api/v1/chat/completions")
    assert (api["status"], api["canary"]["status"]) == ("error", "error")


def test_no_canary_by_default(endpoints):
    app, seen = _canary_app()
    result = check({"generation": llm("p1")}, app=app)
    assert seen == [] and "canary" not in component(result, "api/v1/chat/completions")


def test_result_is_cached(endpoints):
    gen = llm("p1")
    c = checker({"generation": gen}, cache_s=60)

    async def twice():
        return await c.run(), await c.run()
    first, second = asyncio.run(twice())
    assert (first["cached"], second["cached"]) == (False, True)
    assert gen.chat_model.calls == 1


def _config(**values):
    config = configparser.ConfigParser()
    config["health"] = values
    return config


def test_settings_defaults_and_overrides():
    assert health_settings(configparser.ConfigParser()) == {
        "timeout_s": 10.0, "cache_s": 60.0, "llm_max_tokens": 1, "canary_timeout_s": 60.0,
        "canary_query": False, "canary_question": "What topics do your documents cover?"}
    settings = health_settings(_config(cache_s="0", llm_max_tokens="16", canary_query="true"))
    assert (settings["llm_max_tokens"], settings["canary_query"]) == (16, True)


@pytest.mark.parametrize("values", [{"timeout_s": "0"}, {"cache_s": "-1"}, {"llm_max_tokens": "x"},
                                    {"canary_query": "maybe"}])
def test_invalid_settings_fail(values):
    with pytest.raises(ValueError, match=r"\[health\]"):
        health_settings(_config(**values))
