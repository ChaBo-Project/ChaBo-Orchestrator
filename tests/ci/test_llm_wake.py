"""
Tests for scale-to-zero endpoints in fallback chains: wake_early (background wake-up when
an earlier step fails) and scale_up_timeout_s (X-Scale-Up-Timeout header).
*No network required.
"""
import asyncio
import configparser
import json

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatResult

import components.llm.breaker as breaker
import components.llm.llm_client as llm_client
from components.llm import LLMClient, build_llm_client

QUESTION = [("user", "Q")]


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(breaker, "_factories", {})
    monkeypatch.setattr(llm_client, "_last_wake", {})


@pytest.fixture
def wakes(monkeypatch):
    sent = []

    async def send_wake(url, api_key):
        sent.append(url)
        return 503

    monkeypatch.setattr(llm_client, "_send_wake", send_wake)
    return sent


def _handler(status_by_model, requests):
    def handler(request):
        requests.append((str(request.url), dict(request.headers)))
        model = json.loads(request.content)["model"]
        if status_by_model.get(model, 200) != 200:
            return httpx.Response(status_by_model[model], json={"error": {"message": "down"}})
        return httpx.Response(200, json={"id": "t", "object": "chat.completion", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": f"{model} OK"}, "finish_reason": "stop"}]})
    return handler


def _run(status_by_model, calls=1, wake_early=True):
    """Chain: router m1 (p1) -> router m2 (p2) -> own endpoint m3 (own, scale-to-zero)."""
    requests = []

    async def run():
        handler = _handler(status_by_model, requests)
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                kwargs = {"http_client": sync, "http_async_client": transport, "max_retries": 0}
                common = dict(max_tokens=8, temperature=0.0, streaming=False, task="generation",
                              chat_model_kwargs=kwargs, auth_config={"api_key": "k"})
                p1 = LLMClient(provider="huggingface_router", model="m1", profile="p1", **common)
                p2 = LLMClient(provider="huggingface_router", model="m2", profile="p2", **common)
                own = LLMClient(provider="huggingface", model="m3", profile="own",
                                endpoint_url="https://own.example", wake_early=wake_early,
                                scale_up_timeout_s=120, **common)
                p1.fallbacks, p1.breakers = (p2, own), breaker.breaker_factory(3, 300)
                answers = [await p1.ainvoke(QUESTION) for _ in range(calls)]
                await asyncio.sleep(0)  # let the background wake-up run
                return answers

    return asyncio.run(run()), requests


def test_primary_failure_wakes_the_endpoint_without_waiting_for_it(wakes):
    answers, requests = _run({"m1": 503})
    assert answers == ["m2 OK"]  # answered by the next step, not delayed by the wake-up
    assert wakes == ["https://own.example/v1/models"]
    assert all("own.example" not in url for url, _ in requests)


def test_no_wake_when_the_primary_answers(wakes):
    assert _run({})[0] == ["m1 OK"]
    assert wakes == []


def test_wake_is_sent_once_per_cooldown(wakes):
    answers, _ = _run({"m1": 503}, calls=4)  # 3 failures open p1's circuit, the 4th skips it
    assert answers == ["m2 OK"] * 4
    assert wakes == ["https://own.example/v1/models"]


def test_endpoint_without_wake_early_is_not_woken(wakes):
    _run({"m1": 503}, wake_early=False)
    assert wakes == []


def test_requests_to_the_endpoint_carry_the_scale_up_timeout(wakes):
    answers, requests = _run({"m1": 503, "m2": 500})
    assert answers == ["m3 OK"]
    url, headers = requests[-1]
    assert url == "https://own.example/v1/chat/completions"
    assert headers["x-scale-up-timeout"] == "120"


def test_wake_survives_an_unreachable_endpoint():
    # The real sender: an unreachable endpoint is returned as a result, never raised.
    result = asyncio.run(llm_client._send_wake("http://127.0.0.1:9/v1/models", "k"))
    assert isinstance(result, str) and "Error" in result


# --- Profile config ----------------------------------------------------------

@pytest.fixture
def _env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "k")
    for var in ("GENERATOR_PROFILE", "GENERATOR_FALLBACK_PROFILES"):
        monkeypatch.delenv(var, raising=False)


def _config(own):
    config = configparser.ConfigParser(inline_comment_prefixes=("#",))
    config["llm.router"] = {"provider": "huggingface_router", "model": "org/m"}
    config["llm.own"] = own
    config["generator"] = {"profile": "router", "fallback_profiles": "own"}
    return config


OWN = {"provider": "huggingface", "model": "org/m", "endpoint_url": "https://own.example"}


def test_profile_keys_reach_the_client(_env):
    client = build_llm_client(_config({**OWN, "wake_early": "true", "scale_up_timeout_s": "120",
                                       "endpoint_name": "my-org/own"}), "generation")
    own = client.fallbacks[0]
    assert (own.wake_early, own.scale_up_timeout_s, own.endpoint_name) == (True, 120, "my-org/own")
    assert own.chat_model.default_headers == {"X-Scale-Up-Timeout": "120"}


@pytest.mark.parametrize("own,error", [
    ({**OWN, "wake_early": "maybe"}, r"\[llm.own\] wake_early must be true or false"),
    ({**OWN, "scale_up_timeout_s": "0"}, r"\[llm.own\] scale_up_timeout_s must be a positive"),
    ({"provider": "huggingface_router", "model": "org/m", "wake_early": "true"},
     r"\[llm.own\]: wake_early and scale_up_timeout_s are only used with a dedicated endpoint"),
    ({**OWN, "endpoint_name": "my-org/own"}, r"\[llm.own\]: endpoint_name is only used with wake_early"),
    ({**OWN, "wake_early": "true", "endpoint_name": "own"},
     r"\[llm.own\]: endpoint_name must be <namespace>/<name>"),
])
def test_invalid_wake_settings_fail_at_startup(_env, own, error):
    with pytest.raises(ValueError, match=error):
        build_llm_client(_config(own), "generation")


# --- A disconnect is not a failure -------------------------------------------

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
def test_cancelled_call_does_not_wake_the_fallback(wakes, streaming):
    async def run():
        common = dict(max_tokens=8, temperature=0.0, streaming=True, task="generation",
                      auth_config={"api_key": "k"})
        p1 = LLMClient(provider="huggingface_router", model="m1", profile="p1", **common)
        own = LLMClient(provider="huggingface", model="m3", profile="own",
                        endpoint_url="https://own.example", wake_early=True, **common)
        p1.chat_model = _Hangs()
        p1.fallbacks, p1.breakers = (own,), breaker.breaker_factory(3, 300)
        call = p1.astream(QUESTION).__anext__() if streaming else p1.ainvoke(QUESTION)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(call, 0.05)  # e.g. the client disconnected
        await asyncio.sleep(0)

    asyncio.run(run())
    assert wakes == []


# --- Served-name lookup (MODEL = <endpoint URL>) in a chain ------------------

def _lookups(monkeypatch, served):
    """Stub `<url>/v1/models`: served maps base URL -> name, or None while asleep."""
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        name = served.get(url.removesuffix("/v1/models"))
        if name is None:
            raise httpx.ConnectError("asleep")
        return httpx.Response(200, json={"data": [{"id": name}]}, request=httpx.Request("GET", url))

    monkeypatch.setattr(llm_client.httpx, "get", get)
    return calls


def _run_legacy_chain(primary, fallback, status_by_model, calls=1):
    requests = []

    async def run():
        handler = _handler(status_by_model, requests)
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                kwargs = {"http_client": sync, "http_async_client": transport, "max_retries": 0}
                common = dict(max_tokens=8, temperature=0.0, streaming=False, task="generation",
                              chat_model_kwargs=kwargs, auth_config={"api_key": "k"})
                p1 = LLMClient(provider="huggingface", model=primary, profile="p1", **common)
                p2 = LLMClient(provider="huggingface", model=fallback, profile="p2", **common)
                p1.fallbacks, p1.breakers = (p2,), breaker.breaker_factory(3, 300)
                return [await p1.ainvoke(QUESTION) for _ in range(calls)]

    return asyncio.run(run()), requests


def test_fallback_step_looks_up_its_served_model_name(monkeypatch):
    _lookups(monkeypatch, {"https://p1.example": None, "https://p2.example": "org/served"})
    answers, requests = _run_legacy_chain("https://p1.example", "https://p2.example",
                                          {"tgi": 503})  # vLLM rejects the placeholder
    assert answers == ["org/served OK"]
    assert requests[-1][0] == "https://p2.example/v1/chat/completions"


def test_open_circuit_skips_the_served_model_lookup(monkeypatch):
    calls = _lookups(monkeypatch, {"https://p1.example": None, "https://p2.example": "org/served"})
    answers, _ = _run_legacy_chain("https://p1.example", "https://p2.example", {"tgi": 503},
                                   calls=4)  # 3 failures open p1's circuit, the 4th skips it
    assert answers == ["org/served OK"] * 4
    assert calls.count("https://p1.example/v1/models") == 3
