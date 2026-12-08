"""
Tests for LLM fallback chains (FALLBACK_PROFILES / llm_fallback_profiles).

The OpenAI SDK's real HTTP boundary is exercised through httpx mock transports; a mock
answers or fails per model name, so each chain step can be made to fail on its own.
*No network required.
"""
import asyncio
import configparser
import json
import logging

import httpx
import openai
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk, ChatResult

from components.llm import LLMClient, build_llm_client

QUESTION = [("user", "Q")]


def _handler(status_by_model, requests):
    """Answer `<model> OK` (200) unless status_by_model gives the model an error status."""
    def handler(request):
        body = json.loads(request.content)
        model = body["model"]
        requests.append(model)
        status = status_by_model.get(model, 200)
        if status != 200:
            return httpx.Response(status, json={"error": {"message": f"{model} down", "type": "server_error"}})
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


def _client(model, profile, transports, streaming, fallbacks=None):
    sync, transport = transports
    return LLMClient(provider="huggingface_router", model=model, max_tokens=8, temperature=0.0,
                     streaming=streaming, task="generation", profile=profile, fallbacks=fallbacks,
                     chat_model_kwargs={"http_client": sync, "http_async_client": transport, "max_retries": 0},
                     auth_config={"api_key": "test-key"})


def _run_chain(status_by_model, streaming, models=("m1", "m2", "m3")):
    """Call a chain of router clients (profiles p1, p2, ...); returns (answer, requested models)."""
    requests = []

    async def run():
        handler = _handler(status_by_model, requests)
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                clients = [_client(m, f"p{i + 1}", (sync, transport), streaming)
                           for i, m in enumerate(models)]
                primary = clients[0]
                primary.fallbacks = clients[1:]
                if streaming:
                    return "".join([c async for c in primary.astream(QUESTION)])
                return await primary.ainvoke(QUESTION)

    return asyncio.run(run()), requests


@pytest.mark.parametrize("streaming", [False, True])
def test_primary_answers_without_touching_the_fallbacks(caplog, streaming):
    with caplog.at_level(logging.INFO):
        answer, requests = _run_chain({}, streaming)
    assert (answer, requests) == ("m1 OK", ["m1"])
    assert "served_by=p1 failed_steps=-" in caplog.text


@pytest.mark.parametrize("streaming", [False, True])
def test_failed_primary_falls_back_to_the_next_step(caplog, streaming):
    with caplog.at_level(logging.INFO):
        answer, requests = _run_chain({"m1": 503}, streaming)
    assert (answer, requests) == ("m2 OK", ["m1", "m2"])
    assert "LLM step failed: task=generation step=p1 error_type=OpenAIAPIError" in caplog.text
    assert "model=m2 output_chars=5 served_by=p2 failed_steps=p1:OpenAIAPIError" in caplog.text


@pytest.mark.parametrize("streaming", [False, True])
def test_chain_moves_on_until_a_step_answers(caplog, streaming):
    with caplog.at_level(logging.INFO):
        answer, requests = _run_chain({"m1": 429, "m2": 500}, streaming)
    assert (answer, requests) == ("m3 OK", ["m1", "m2", "m3"])
    assert "served_by=p3 failed_steps=p1:OpenAIRateLimitError,p2:OpenAIAPIError" in caplog.text


@pytest.mark.parametrize("streaming", [False, True])
def test_all_steps_failing_raises_the_first_error(caplog, streaming):
    with pytest.raises(openai.RateLimitError):
        _run_chain({"m1": 429, "m2": 500, "m3": 503}, streaming)
    failed = "LLM streaming failed" if streaming else "LLM call failed"
    assert failed in caplog.text
    assert ("served_by=- failed_steps=p1:OpenAIRateLimitError,p2:OpenAIAPIError,"
            "p3:OpenAIAPIError") in caplog.text


class _BreaksMidStream(BaseChatModel):
    """Yields one chunk, then fails: the error comes after the answer has started."""

    @property
    def _llm_type(self):
        return "breaks-mid-stream"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        raise NotImplementedError

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content="partial "))
        raise RuntimeError("connection lost mid-answer")


def test_error_after_the_first_chunk_does_not_fall_back():
    # Falling back here would append a second model's answer to the partial first one.
    requests = []

    async def run():
        handler = _handler({}, requests)
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                primary = _client("m1", "p1", (sync, transport), True,
                                  fallbacks=[_client("m2", "p2", (sync, transport), True)])
                primary.chat_model = _BreaksMidStream()
                received = []
                with pytest.raises(RuntimeError, match="mid-answer"):
                    async for chunk in primary.astream(QUESTION):
                        received.append(chunk)
                return received

    assert asyncio.run(run()) == ["partial "]
    assert requests == []


# --- Factory: FALLBACK_PROFILES ---------------------------------------------

@pytest.fixture
def _env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-key")
    for var in ("GENERATOR_PROFILE", "GENERATOR_FALLBACK_PROFILES", "GENERATOR_PROVIDER",
                "GENERATOR_MODEL", "QUERY_REWRITE_LLM_FALLBACK_PROFILES"):
        monkeypatch.delenv(var, raising=False)


def _config(generator, **sections):
    config = configparser.ConfigParser(inline_comment_prefixes=("#",))
    for name in ("novita", "auto", "own"):
        config[f"llm.{name}"] = {"provider": "huggingface_router", "model": f"org/{name}"}
    config["llm.own"] = {"provider": "huggingface", "model": "org/own", "endpoint_url": "https://ep.example"}
    config["generator"] = generator
    for name, values in sections.items():
        config[name] = values
    return config


def test_factory_builds_the_chain_in_order_with_the_task_tuning(_env, caplog):
    config = _config({"profile": "novita", "fallback_profiles": "auto, own", "max_tokens": "1024",
                      "chat_model_kwargs": '{"top_p": 0.9}'})
    with caplog.at_level(logging.INFO):
        client = build_llm_client(config, "generation")
    assert [c.profile for c in [client, *client.fallbacks]] == ["novita", "auto", "own"]
    assert [c.model for c in client.fallbacks] == ["org/auto", "org/own"]
    assert all(c.max_tokens == 1024 and c.chat_model_kwargs == {"top_p": 0.9} and c.streaming
               for c in client.fallbacks)
    assert "LLM task 'generation' fallback chain: novita -> auto -> own" in caplog.text


def test_legacy_task_can_have_fallback_profiles(_env):
    config = _config({"provider": "huggingface_router", "model": "org/legacy", "fallback_profiles": "auto"})
    client = build_llm_client(config, "generation")
    assert (client.step_name, [c.step_name for c in client.fallbacks]) == ("primary", ["auto"])


def test_legacy_task_rejects_primary_as_fallback(_env):
    config = _config({
        "provider": "huggingface_router",
        "model": "org/legacy",
        "fallback_profiles": "primary",
    })
    config["llm.primary"] = {
        "provider": "huggingface_router",
        "model": "org/backup",
    }

    with pytest.raises(ValueError, match=r"'primary'.*legacy.*Rename"):
        build_llm_client(config, "generation")


def test_named_task_allows_primary_as_fallback(_env):
    config = _config({"profile": "novita", "fallback_profiles": "primary"})
    config["llm.primary"] = {
        "provider": "huggingface_router",
        "model": "org/backup",
    }

    client = build_llm_client(config, "generation")

    assert client.step_name == "novita"
    assert [fallback.step_name for fallback in client.fallbacks] == ["primary"]


def test_fallback_profiles_env_var_and_other_tasks(_env, monkeypatch):
    monkeypatch.setenv("QUERY_REWRITE_LLM_FALLBACK_PROFILES", "own")
    config = _config({"profile": "novita"}, query_rewriter={"llm_profile": "novita",
                                                            "llm_fallback_profiles": "auto"})
    assert not build_llm_client(config, "generation").fallbacks
    rewrite = build_llm_client(config, "query_rewrite")
    assert ([c.profile for c in rewrite.fallbacks], rewrite.fallbacks[0].streaming) == (["own"], False)


@pytest.mark.parametrize("fallbacks", ["auto, auto", "novita, auto"])
def test_repeated_profiles_in_a_chain_fail_at_startup(_env, fallbacks):
    with pytest.raises(ValueError, match="lists a profile twice or repeats the task's own profile"):
        build_llm_client(_config({"profile": "novita", "fallback_profiles": fallbacks}), "generation")


def test_unknown_fallback_profile_fails_at_startup(_env):
    with pytest.raises(ValueError, match=r"LLM profile 'typo' not found"):
        build_llm_client(_config({"profile": "novita", "fallback_profiles": "auto, typo"}), "generation")


def test_failed_step_is_not_reported_as_served_after_fallback_is_skipped():
    from components.llm.llm_client import STEP_KEY, _StepTracker

    async def run():
        tracker = _StepTracker("generation")
        await tracker.on_chat_model_start(None, [], metadata={STEP_KEY: "p1"})
        await tracker.on_llm_error(RuntimeError("simulated failure"))
        tracker.skipped("p2")

        assert tracker.served_by() is None

    asyncio.run(run())


def test_legacy_and_named_profile_have_distinct_circuit_keys():
    handler = _handler({}, [])
    with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
        transport = httpx.MockTransport(handler)

        async def run():
            async with httpx.AsyncClient(transport=transport) as async_client:
                clients = (sync, async_client)
                legacy = _client("m1", None, clients, False)
                fallback = _client("m2", "generation.primary", clients, False)

                assert legacy.circuit_name != fallback.circuit_name

        asyncio.run(run())
