"""
Tests for the deep health check (components/health.py): one entry per component (APIs,
services, LLM profiles), each profile called once and outside the breakers, wake_early
endpoints never called, the optional test query, cache and timeouts. All dependencies
are fakes; nothing touches the network.
"""
import asyncio
import configparser
import json
import time
from types import SimpleNamespace

import httpx
import pytest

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


async def _no_discovery():
    return None


def llm(profile, error=None, fallbacks=(), wake_early=False, endpoint_name=None, breakers=None,
        delay=0.0, task="generation"):
    return SimpleNamespace(chat_model=FakeChatModel(error, delay), profile=profile, task=task,
                           step_name=profile or "primary", circuit_name=profile or f"{task}.primary",
                           provider="huggingface_router", model=f"org/{profile}:novita",
                           fallbacks=tuple(fallbacks), wake_early=wake_early, endpoint_name=endpoint_name,
                           breakers=breakers, auth_config={"api_key": "k"},
                           _retry_model_discovery=_no_discovery)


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


@pytest.mark.parametrize("response, expected_status, expected_points", [
    ('{"points_count": 42}', "ok", 42),
    ('{"error": "Qdrant Error", "message": "Collection not found"}', "error", None),
    (None, "not_checked", None),
    (ValueError("Invalid api_name metadata from server"), "error", None),
])
def test_gradio_collection_info(endpoints, response, expected_status, expected_points):
    def predict(**kwargs):
        if response is None:
            raise ValueError("Cannot find a function with `api_name`: /collection_info.")
        if isinstance(response, ValueError):
            raise response
        return response

    gradio = retriever()
    gradio.qdrant_mode = "gradio"
    gradio._get_qdrant_client = lambda: SimpleNamespace(predict=predict)

    result = check({"generation": llm("p1")}, retriever=gradio)
    entry = component(result, "qdrant")

    assert entry["status"] == expected_status
    if expected_points is not None:
        assert entry["detail"]["points"] == expected_points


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


@pytest.mark.parametrize("task", ["input_guard", "output_classification", "query_rewrite", "filter_extraction"])
def test_failed_non_generation_profile_is_reported_as_nonfatal(endpoints, task):
    result = check({
        "generation": llm("p1"),
        task: llm("p2", error=RuntimeError("boom"), task=task),
    })
    api = component(result, "api/chatfed-ui-stream")
    assert "llm.p2" in api["depends_on"]
    assert (api["status"], api["failing"]) == ("ok", ["llm.p2"])


def test_shared_profile_is_one_entry_called_once(endpoints):
    shared, same_profile = llm("p1"), llm("p1", task="filter_extraction")
    result = check({"generation": shared, "filter_extraction": same_profile})
    assert shared.chat_model.calls + same_profile.chat_model.calls == 1
    assert component(result, "llm.p1")["used_by"] == ["generation (primary)", "filter_extraction (primary)"]
    assert [c["name"] for c in result["components"]].count("llm.p1") == 1


def test_task_without_profile_gets_its_own_entry(endpoints):
    result = check({"generation": llm(None)})
    assert component(result, "llm.legacy:generation")["status"] == "ok"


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


@pytest.mark.parametrize("provider, limit_field", [
    ("azure", "max_tokens"),
    ("huggingface_router", "max_completion_tokens"),
])
def test_health_probe_sends_only_the_probe_token_limit(provider, limit_field):
    from openai import AsyncOpenAI

    from components.llm.llm_client import LLMClient

    bodies = []

    def capture_request(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "probe", "object": "chat.completion", "created": 0, "model": "probe",
            "choices": [{
                "index": 0, "message": {"role": "assistant", "content": "OK"},
                "finish_reason": "stop",
            }],
        })

    async def probe():
        url = "https://azure.example.test/v1"
        client = LLMClient(
            provider=provider, model="probe", max_tokens=512, temperature=0.0,
            azure_endpoint=url, auth_config={"api_key": "test-key"}, streaming=False,
            chat_model_kwargs={"extra_body": {"max_tokens": 512, "max_completion_tokens": 256, "seed": 7}},
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(capture_request)) as http:
            client.chat_model.async_client = AsyncOpenAI(
                base_url=url, api_key="test-key", http_client=http,
            ).chat.completions
            await checker({"generation": client})._llm_call(client)
        assert client.chat_model.extra_body["max_tokens"] == 512
        assert client.chat_model.extra_body["max_completion_tokens"] == 256

    asyncio.run(probe())

    assert len(bodies) == 1
    assert {key: value for key, value in bodies[0].items()
            if key in {"max_tokens", "max_completion_tokens", "seed"}} == {limit_field: 1, "seed": 7}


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


def test_unchecked_fallback_leaves_api_availability_unknown(endpoints):
    gen = llm("p1", error=RuntimeError("boom"), fallbacks=[llm("p2", wake_early=True)])
    result = check({"generation": gen})
    api = component(result, "api/chatfed-ui-stream")
    assert (api["status"], api["failing"]) == ("not_checked", ["llm.p1"])


@pytest.mark.parametrize("expired, expected_status", [(False, "error"), (True, "ok")])
def test_generation_circuit_cooldown_controls_api_health(endpoints, monkeypatch, expired, expected_status):
    monkeypatch.setattr(breaker, "_factories", {})
    factory = breaker.breaker_factory(1, 300)

    async def probe():
        circuit = await factory.get_breaker("p2")
        with pytest.raises(RuntimeError, match="boom"):
            async with circuit:
                raise RuntimeError("boom")
        if expired:
            from purgatory.domain.model import Context

            await factory.uow.contexts.register(
                Context("p2", threshold=1, ttl=300, state="opened", opened_at=time.time() - 301)
            )
        gen = llm("p1", error=RuntimeError("boom"), breakers=factory, fallbacks=[llm("p2")])
        result = await checker({"generation": gen}).run()
        assert (await factory.uow.contexts.get("p2")).state == "opened"
        return result

    result = asyncio.run(probe())
    assert component(result, "llm.p2")["status"] == "ok"
    api = component(result, "api/chatfed-ui-stream")
    assert api["status"] == expected_status
    assert api["failing"] == (["llm.p1"] if expired else ["llm.p1", "llm.p2"])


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


class FakeGraph:
    """Stands in for the compiled LangGraph: records outcomes the way the real nodes do,
    then emits the custom events the real graph does."""

    def __init__(self, events, retrieval=("ok", 5), generation="succeeded", blocked=None):
        self.events, self.states = events, []
        self.retrieval, self.generation, self.blocked = retrieval, generation, blocked

    async def astream(self, state, stream_mode=None):
        from components.logging_setup import mark_blocked, mark_generation_outcome, mark_retrieval_outcome
        self.states.append(state)
        if self.blocked:
            mark_blocked(self.blocked)
        if self.retrieval:
            mark_retrieval_outcome(*self.retrieval)
        if self.generation:
            mark_generation_outcome(self.generation)
        for event in self.events:
            yield event


ANSWERED = [{"event": "data", "data": "Answer."},
            {"event": "final_answer", "data": {"webSources": [{"id": 1}, {"id": 2}]}}]


def test_test_query_runs_one_question_through_the_pipeline(endpoints):
    graph = FakeGraph(ANSWERED)
    result = check({"generation": llm("p1")}, compiled_graph=graph, test_query=True, test_query_question="Q?")
    entry = component(result, "pipeline.test_query")
    assert (entry["kind"], entry["status"], entry["detail"]) == (
        "pipeline", "ok", {"question": "Q?", "answer_chars": 7, "sources": 2, "retrieval": "ok", "documents": 5})
    assert [s["query"] for s in graph.states] == ["Q?"]
    api = component(result, "api/chatfed-ui-stream")
    assert api["status"] == "ok" and api["depends_on"][-1] == "pipeline.test_query"


def test_test_query_reports_output_blocklist_hit(endpoints):
    graph = FakeGraph([{"event": "data", "data": "This contains healthblockedword."}])
    from components.guardrails.output_guard import compile_blocklist

    health = checker(
        {"generation": llm("p1")},
        compiled_graph=graph,
        test_query=True,
        blocklist=compile_blocklist({"en": ["healthblockedword"]}),
        blocklist_notice="Answer blocked.",
    )

    result = asyncio.run(health.run())

    entry = component(result, "pipeline.test_query")
    assert entry["status"] == "error"
    assert entry["error"] == "RuntimeError: blocked by output_blocklist"


def test_test_query_reports_output_classifier_hit(endpoints, monkeypatch):
    from test_stream_consumer import FlaggingClassifier

    config = object()
    classifier = FlaggingClassifier("healthblockedword")

    def build_classifier(received_config):
        assert received_config is config
        return classifier

    monkeypatch.setattr("components.orchestration.streaming.make_output_classifier", build_classifier)
    graph = FakeGraph([{"event": "data", "data": "This contains healthblockedword."}])
    result = check({"generation": llm("p1")}, compiled_graph=graph, test_query=True,
                   classification_config=config)
    entry = component(result, "pipeline.test_query")
    assert (entry["status"], entry["error"]) == ("error", "RuntimeError: blocked by output guard")
    assert classifier.closed


@pytest.mark.parametrize("graph,error", [
    # The generator streams an LLM failure as answer text and records the outcome.
    (FakeGraph([{"event": "data", "data": "Error: Connection error."}], generation="failed"),
     "RuntimeError: generation failed: Error: Connection error."),
    (FakeGraph([{"event": "error", "data": {"error": "boom"}}]), "RuntimeError: pipeline error: boom"),
    (FakeGraph(ANSWERED, retrieval=("failed",)), "RuntimeError: retrieval failed"),
    (FakeGraph(ANSWERED, retrieval=("empty",)), "RuntimeError: retrieval empty"),
    (FakeGraph([], retrieval=None, generation=None, blocked="input_guard"), "RuntimeError: blocked by input_guard"),
    (FakeGraph([{"event": "data", "data": " "}]), "RuntimeError: empty answer"),
])
def test_failed_test_query_takes_the_apis_down(endpoints, graph, error):
    result = check({"generation": llm("p1")}, compiled_graph=graph, test_query=True)
    assert component(result, "pipeline.test_query")["error"] == error
    api = component(result, "api/v1/chat/completions")
    assert (api["status"], api["failing"]) == ("error", ["pipeline.test_query"])


@pytest.mark.parametrize("failure", ["retrieval_services", "test_query"])
def test_managed_answer_excludes_default_corpus_health(endpoints, failure):
    routes = ["/v1/chat/completions", "/internal/v1/managed-answer"]
    options = {}
    if failure == "retrieval_services":
        endpoints.failing.update({"https://embed", "https://rerank"})
        options["retriever"] = retriever(qdrant_error=ConnectionError("refused"))
    else:
        options.update(compiled_graph=FakeGraph(ANSWERED, retrieval=("failed",)), test_query=True)

    result = check({"generation": llm("p1"), "input_guard": llm("guard", task="input_guard")},
                   routes=routes, **options)
    assert component(result, "api/v1/chat/completions")["status"] == "error"
    managed = component(result, "api/internal/v1/managed-answer")
    assert (managed["status"], managed["depends_on"]) == ("ok", ["llm.p1", "llm.guard"])
    assert "failing" not in managed


def test_no_test_query_by_default(endpoints):
    graph = FakeGraph(ANSWERED)
    result = check({"generation": llm("p1")}, compiled_graph=graph)
    assert graph.states == [] and "pipeline.test_query" not in statuses(result)


def test_result_is_cached(endpoints):
    gen = llm("p1")
    c = checker({"generation": gen}, cache_s=60)

    async def twice():
        return await c.run(), await c.run()
    first, second = asyncio.run(twice())
    assert (first["cached"], second["cached"]) == (False, True)
    assert gen.chat_model.calls == 1


@pytest.mark.parametrize("cancel_first", [False, True])
def test_overlapping_calls_share_a_probe_with_caching_disabled(endpoints, cancel_first):
    gen = llm("p1")
    health = checker({"generation": gen}, cache_s=0)

    async def run_checks():
        started = asyncio.Event()
        release = asyncio.Event()
        invoke = gen.chat_model.ainvoke

        async def hold_probe(messages):
            started.set()
            await release.wait()
            return await invoke(messages)

        gen.chat_model.ainvoke = hold_probe
        first = asyncio.create_task(health.run())
        await started.wait()
        second = asyncio.create_task(health.run())
        await asyncio.sleep(0)
        if cancel_first:
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        release.set()
        if not cancel_first:
            assert (await first)["cached"] is False
        assert (await second)["cached"] is True
        assert gen.chat_model.calls == 1

        await health.run()
        assert gen.chat_model.calls == 2

    asyncio.run(run_checks())


def _config(**values):
    config = configparser.ConfigParser()
    config["health"] = values
    return config


def test_settings_defaults_and_overrides():
    assert health_settings(configparser.ConfigParser()) == {
        "timeout_s": 10.0, "cache_s": 60.0, "llm_max_tokens": 1, "test_query_timeout_s": 60.0,
        "test_query": False, "test_query_question": "What topics do your documents cover?"}
    settings = health_settings(_config(cache_s="0", llm_max_tokens="16", test_query="true"))
    assert (settings["llm_max_tokens"], settings["test_query"]) == (16, True)


@pytest.mark.parametrize("values", [{"timeout_s": "0"}, {"cache_s": "-1"}, {"llm_max_tokens": "x"},
                                    {"test_query": "maybe"}])
def test_invalid_settings_fail(values):
    with pytest.raises(ValueError, match=r"\[health\]"):
        health_settings(_config(**values))


# --- route gate ---------------------------------------------------------------------

class RecordingChecker:
    def __init__(self):
        self.calls = 0

    async def run(self):
        self.calls += 1
        return {"components": []}


def get_health(key, token):
    from fastapi import FastAPI
    import httpx
    from components.api import build_health_router

    checker = RecordingChecker()

    async def inner():
        app = FastAPI()
        app.include_router(build_health_router(checker, key=key))
        headers = {"X-Health-Token": token} if token is not None else {}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.get("/health/deep", headers=headers)
    return asyncio.run(inner()), checker


@pytest.mark.parametrize("key,token", [(None, None), (None, "any"), ("", "any"),
                                       ("health-key", None), ("health-key", "wrong")])
def test_missing_key_or_wrong_token_is_404_and_never_checks(key, token):
    response, checker = get_health(key, token)
    assert response.status_code == 404
    assert checker.calls == 0


def test_right_token_returns_the_result():
    response, checker = get_health("health-key", "health-key")
    assert response.status_code == 200
    assert response.json() == {"components": []}
    assert checker.calls == 1
