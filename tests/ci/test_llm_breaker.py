"""
Tests for the circuit breakers of LLM fallback chains ([llm_fallback], purgatory).

Mock HTTP transports answer or fail per model name; purgatory's clock is moved
forward instead of sleeping through the cooldown.
*No network required.
"""
import asyncio
import configparser
import json
import logging

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatResult

import components.llm.breaker as breaker
from components.llm import LLMClient, build_llm_client

QUESTION = [("user", "Q")]


@pytest.fixture(autouse=True)
def _fresh_breakers(monkeypatch):
    monkeypatch.setattr(breaker, "_factories", {})


@pytest.fixture
def clock(monkeypatch):
    """purgatory's time.time(), moved forward by the test."""
    import purgatory.domain.model as model
    now = [1_000_000.0]
    monkeypatch.setattr(model, "time", type("Clock", (), {"time": staticmethod(lambda: now[0])}))
    return now


def _handler(status_by_model, requests):
    def handler(request):
        body = json.loads(request.content)
        model = body["model"]
        requests.append(model)
        status = status_by_model.get(model, 200)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": f"{model} down"}})
        content = f"{model} OK"
        if body.get("stream"):
            chunks = [json.dumps({"id": "t", "object": "chat.completion.chunk",
                                  "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}),
                      json.dumps({"id": "t", "object": "chat.completion.chunk",
                                  "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}), "[DONE]"]
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content="".join("data: " + c + "\n\n" for c in chunks))
        return httpx.Response(200, json={"id": "t", "object": "chat.completion", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]})
    return handler


class Chain:
    """Primary m1 (profile p1) -> fallback m2 (p2), sharing one breaker factory; the
    status per model can be changed between calls."""

    def __init__(self, streaming, threshold=3, cooldown_s=300):
        self.streaming = streaming
        self.status = {}
        self.requests = []
        self.factory = breaker.breaker_factory(threshold, cooldown_s)

    def call(self):
        async def run():
            handler = _handler(self.status, self.requests)
            with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
                async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                    kwargs = {"http_client": sync, "http_async_client": transport, "max_retries": 0}
                    clients = [LLMClient(provider="huggingface_router", model=m, max_tokens=8,
                                         temperature=0.0, streaming=self.streaming, task="generation",
                                         profile=p, chat_model_kwargs=kwargs,
                                         auth_config={"api_key": "k"})
                               for m, p in (("m1", "p1"), ("m2", "p2"))]
                    primary = clients[0]
                    primary.fallbacks, primary.breakers = (clients[1],), self.factory
                    if self.streaming:
                        return "".join([c async for c in primary.astream(QUESTION)])
                    return await primary.ainvoke(QUESTION)
        self.requests.clear()
        return asyncio.run(run())

    def state(self, circuit="profile:p1"):
        async def get():
            return (await self.factory.get_breaker(circuit)).context
        context = asyncio.run(get())
        return context.state, context.failure_count


def test_closing_breaker_step_closes_provider_stream():
    async def run():
        closed = False

        async def provider_chunks():
            nonlocal closed
            try:
                yield "first chunk"
                yield "second chunk"
            finally:
                closed = True

        provider_stream = provider_chunks()

        class FakeProvider:
            def astream(self, input, config=None, **kwargs):
                return provider_stream

        step = breaker.BreakerStep(
            FakeProvider(), "p1", "p1", breaker.breaker_factory(3, 300)
        )
        stream = step.astream(QUESTION)
        try:
            assert await anext(stream) == "first chunk"
            await stream.aclose()
            assert closed, "Closing the wrapper left the provider stream open"
        finally:
            await provider_stream.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("streaming", [False, True])
def test_one_failure_falls_back_for_that_request_only(streaming):
    chain = Chain(streaming)
    chain.status["m1"] = 503
    assert chain.call() == "m2 OK"
    chain.status.clear()
    assert (chain.call(), chain.requests) == ("m1 OK", ["m1"])
    assert chain.state() == ("closed", 0)


@pytest.mark.parametrize("streaming", [False, True])
def test_threshold_failures_open_the_circuit_and_skip_the_step(caplog, streaming):
    chain = Chain(streaming)
    chain.status["m1"] = 503
    for _ in range(3):
        assert (chain.call(), chain.requests) == ("m2 OK", ["m1", "m2"])
    assert chain.state()[0] == "opened"
    assert "LLM circuit opened: step=profile:p1" in caplog.text

    with caplog.at_level(logging.INFO):
        assert (chain.call(), chain.requests) == ("m2 OK", ["m2"])  # no request to m1
    assert "LLM step skipped: task=generation step=p1 circuit open" in caplog.text
    assert "served_by=p2 failed_steps=p1:CircuitOpen" in caplog.text


@pytest.mark.parametrize("streaming", [False, True])
def test_a_success_resets_the_failure_count(streaming):
    chain = Chain(streaming)
    for status in (503, 503, 200, 503, 503):
        chain.status["m1"] = status
        chain.call()
    assert chain.state() == ("closed", 2)
    assert chain.requests[0] == "m1"


@pytest.mark.parametrize("streaming", [False, True])
def test_after_the_cooldown_one_request_tests_the_step(caplog, clock, streaming):
    chain = Chain(streaming)
    chain.status["m1"] = 503
    for _ in range(3):
        chain.call()
    clock[0] += 299
    assert chain.call() == "m2 OK" and chain.requests == ["m2"]  # still cooling down

    clock[0] += 2
    assert (chain.call(), chain.requests) == ("m2 OK", ["m1", "m2"])  # test request failed
    assert chain.state()[0] == "opened"  # reopened at once, not after 3 more failures

    clock[0] += 301
    chain.status.clear()
    assert (chain.call(), chain.requests) == ("m1 OK", ["m1"])
    assert chain.state() == ("closed", 0)
    assert "LLM circuit half-open: step=profile:p1" in caplog.text
    assert "LLM circuit closed: step=profile:p1 answers again." in caplog.text


def test_closing_the_stream_mid_answer_is_not_a_failure():
    chain = Chain(True)

    async def read_first_chunk_only(primary):
        stream = primary.astream(QUESTION)
        await anext(stream)
        await stream.aclose()  # like a client disconnect or an output-guard block

    async def run():
        handler = _handler({}, chain.requests)
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                kwargs = {"http_client": sync, "http_async_client": transport, "max_retries": 0}
                clients = [LLMClient(provider="huggingface_router", model=m, max_tokens=8,
                                     temperature=0.0, task="generation", profile=p,
                                     chat_model_kwargs=kwargs, auth_config={"api_key": "k"})
                           for m, p in (("m1", "p1"), ("m2", "p2"))]
                clients[0].fallbacks, clients[0].breakers = (clients[1],), chain.factory
                for _ in range(3):
                    await read_first_chunk_only(clients[0])

    asyncio.run(run())
    assert chain.state() == ("closed", 0)


class _Hangs(BaseChatModel):
    @property
    def _llm_type(self):
        return "hangs"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        await asyncio.sleep(3600)

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        await asyncio.sleep(3600)
        yield  # pragma: no cover


@pytest.mark.parametrize("streaming", [False, True])
def test_cancelling_before_the_first_chunk_is_not_a_failure(streaming):
    factory = breaker.breaker_factory(3, 300)

    async def run():
        clients = [LLMClient(provider="huggingface_router", model=m, max_tokens=8, temperature=0.0,
                             streaming=True, task="input_guard", profile=p, auth_config={"api_key": "k"})
                   for m, p in (("m1", "p1"), ("m2", "p2"))]
        clients[0].chat_model = _Hangs()
        clients[0].fallbacks, clients[0].breakers = (clients[1],), factory
        for _ in range(3):
            call = (clients[0].astream(QUESTION).__anext__() if streaming
                    else clients[0].ainvoke(QUESTION))
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(call, 0.05)  # like the guard timeout
        return (await factory.get_breaker(clients[0].circuit_name)).context

    context = asyncio.run(run())
    assert (context.state, context.failure_count) == ("closed", 0)


# --- Config ------------------------------------------------------------------

def _config(**sections):
    config = configparser.ConfigParser()
    config["llm.a"] = {"provider": "huggingface_router", "model": "org/a"}
    config["llm.b"] = {"provider": "huggingface_router", "model": "org/b"}
    for name, values in sections.items():
        config[name] = values
    return config


@pytest.fixture
def _env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "k")
    for var in ("GENERATOR_PROFILE", "GENERATOR_FALLBACK_PROFILES", "QUERY_REWRITE_LLM_PROFILE",
                "QUERY_REWRITE_LLM_FALLBACK_PROFILES", "GENERATOR_PROVIDER", "GENERATOR_MODEL"):
        monkeypatch.delenv(var, raising=False)


def test_breaker_defaults_and_settings(_env):
    assert breaker.breaker_settings(_config()) == (3, 300)
    config = _config(llm_fallback={"failure_threshold": "5", "cooldown_s": "600"})
    assert breaker.breaker_settings(config) == (5, 600)


@pytest.mark.parametrize("values", [{"failure_threshold": "0"}, {"cooldown_s": "five"}])
def test_invalid_breaker_settings_fail_at_startup(_env, values):
    config = _config(generator={"profile": "a", "fallback_profiles": "b"}, llm_fallback=values)
    with pytest.raises(ValueError, match=r"\[llm_fallback\] .* must be a positive integer"):
        build_llm_client(config, "generation")


def test_tasks_share_breakers_per_profile_and_only_chains_get_them(_env):
    config = _config(generator={"profile": "a", "fallback_profiles": "b"},
                     query_rewriter={"llm_profile": "b", "llm_fallback_profiles": "a"},
                     input_guard={"llm_profile": "a"})
    generation, rewrite = build_llm_client(config, "generation"), build_llm_client(config, "query_rewrite")
    assert generation.breakers is rewrite.breakers is not None
    assert (generation.circuit_name, rewrite.circuit_name) == ("profile:a", "profile:b")
    assert build_llm_client(config, "input_guard").breakers is None


def test_legacy_primaries_get_a_circuit_per_task(_env):
    config = _config(generator={"provider": "huggingface_router", "model": "org/x", "fallback_profiles": "b"})
    assert build_llm_client(config, "generation").circuit_name == "legacy:generation.primary"
