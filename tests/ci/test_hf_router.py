import configparser
import asyncio
import json

import httpx
import openai
import pytest

from components.llm import LLMClient, build_llm_client


@pytest.mark.parametrize("provider,model,expected", [
    ("deepinfra", "org/model", "org/model:deepinfra"),
    ("auto", "org/model", "org/model"),
    (None, "org/model", "org/model"),
    ("deepinfra", "org/model:fastest", "org/model:fastest"),
])
def test_router_selects_provider_without_sdk_registry(provider, model, expected):
    client = LLMClient(provider="huggingface_router", model=model, max_tokens=8,
                       temperature=0.0, inference_provider=provider,
                       organization="test-org", auth_config={"api_key": "test-key"})
    assert client.chat_model.model_name == expected
    assert client.chat_model.openai_api_base == "https://router.huggingface.co/v1"
    assert client.chat_model.default_headers == {"X-HF-Bill-To": "test-org"}


def test_router_factory_uses_hf_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "test-hf-token")
    monkeypatch.delenv("GENERATOR_PROVIDER", raising=False)
    monkeypatch.delenv("GENERATOR_MODEL", raising=False)
    monkeypatch.delenv("GENERATOR_ORGANIZATION", raising=False)
    config = configparser.ConfigParser()
    config["generator"] = {"provider": "huggingface_router", "model": "org/model"}
    client = build_llm_client(config, "generation")
    assert client.chat_model.openai_api_key.get_secret_value() == "test-hf-token"
    assert client.chat_model.default_headers == {}


def test_huggingface_with_hosted_model_id_warns_and_uses_the_router(caplog):
    client = LLMClient(provider="huggingface", model="org/model", max_tokens=8, temperature=0.0,
                       inference_provider="novita", organization="test-org",
                       auth_config={"api_key": "test-key"})
    assert "is deprecated: use provider 'huggingface_router'" in caplog.text
    assert client.chat_model.model_name == "org/model:novita"
    assert client.chat_model.openai_api_base == "https://router.huggingface.co/v1"
    assert client.chat_model.default_headers == {"X-HF-Bill-To": "test-org"}


@pytest.mark.parametrize("endpoint_url", ["https://ep.example", "https://ep.example/", "https://ep.example/v1"])
def test_huggingface_endpoint_url_uses_its_v1_api_with_the_served_model(endpoint_url):
    client = LLMClient(provider="huggingface", model="Qwen/Qwen3.8-27B", max_tokens=8,
                       temperature=0.0, endpoint_url=endpoint_url, auth_config={"api_key": "test-key"})
    assert client.chat_model.openai_api_base == "https://ep.example/v1"
    assert client.chat_model.model_name == "Qwen/Qwen3.8-27B"


def _patch_models_lookup(monkeypatch, response):
    import components.llm.llm_client as module
    calls = []

    def get(url, **kwargs):
        calls.append((url, kwargs["headers"]))
        if isinstance(response, Exception):
            raise response
        return httpx.Response(200, json=response, request=httpx.Request("GET", url))

    monkeypatch.setattr(module.httpx, "get", get)
    return calls


def test_huggingface_url_as_model_does_not_look_up_the_name_at_construction(monkeypatch):
    calls = _patch_models_lookup(monkeypatch, {"data": [{"id": "Qwen/Qwen3.8-27B"}]})
    client = LLMClient(provider="huggingface", model="https://ep.example", max_tokens=8,
                       temperature=0.0, auth_config={"api_key": "test-key"})
    assert calls == []
    assert client.chat_model.openai_api_base == "https://ep.example/v1"
    assert client.chat_model.model_name == "tgi"


def test_huggingface_url_as_model_gets_the_served_name_from_the_startup_check(monkeypatch):
    from components.llm import startup_checks
    calls = _patch_models_lookup(monkeypatch, {"data": [{"id": "unused"}]})
    monkeypatch.setattr(startup_checks, "_fetch_models",
                        lambda base_url, api_key: [{"id": "Qwen/Qwen3.8-27B"}])
    client = LLMClient(provider="huggingface", model="https://ep.example", max_tokens=8,
                       temperature=0.0, auth_config={"api_key": "test-key"})
    assert startup_checks.check_llm_client(client) == []
    assert client.chat_model.model_name == "Qwen/Qwen3.8-27B"

    asyncio.run(client._retry_model_discovery())
    assert calls == []  # the request path does not look it up again


def test_huggingface_url_as_model_keeps_tgi_while_the_endpoint_is_down(monkeypatch, caplog):
    _patch_models_lookup(monkeypatch, httpx.ConnectError("asleep"))
    client = LLMClient(provider="huggingface", model="https://ep.example", max_tokens=8,
                       temperature=0.0, auth_config={"api_key": "test-key"})
    asyncio.run(client._retry_model_discovery())
    assert client.chat_model.model_name == "tgi"
    assert "Could not read the served model name" in caplog.text


@pytest.mark.parametrize("template", [None, {"enable_thinking": False}])
def test_router_preserves_optional_chat_template_kwargs(template):
    client = LLMClient(provider="huggingface_router", model="org/model", max_tokens=8,
                       temperature=0.0, chat_template_kwargs=template,
                       auth_config={"api_key": "test-key"})
    assert client.chat_model.extra_body == ({"chat_template_kwargs": template} if template else None)


def _mock_transport(sync, transport, **extra):
    """Send requests to httpx mock transports, through the CHAT_MODEL_KWARGS pass-through."""
    return {"http_client": sync, "http_async_client": transport, "max_retries": 0, **extra}


def _ok_handler(requests):
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"id": "test", "object": "chat.completion",
                                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]})
    return handler


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, 8),
        ({"max_tokens": 99}, 99),
        ({"max_tokens": 99, "extra_body": {"max_tokens": 42}}, 42),
    ],
    ids=["default", "override", "explicit-body-wins"],
)
def test_azure_http_request_sends_one_token_limit(overrides, expected):
    requests = []
    transport = httpx.MockTransport(_ok_handler(requests))

    with httpx.Client(transport=transport) as http_client:
        client = LLMClient(
            provider="azure",
            model="test-model",
            max_tokens=8,
            temperature=0.0,
            streaming=False,
            azure_endpoint="https://azure.example/openai/v1/",
            auth_config={"api_key": "test-key"},
            chat_model_kwargs={"http_client": http_client, **overrides},
        )
        client.chat_model.invoke([("user", "Reply OK")])

    assert len(requests) == 1
    body = json.loads(requests[0].content)
    limits = {
        key: body[key]
        for key in ("max_tokens", "max_completion_tokens")
        if key in body
    }
    assert limits == {"max_tokens": expected}


def test_endpoint_http_request_goes_to_its_v1_chat_completions():
    requests = []

    async def run():
        handler = _ok_handler(requests)
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                client = LLMClient(provider="huggingface", model="Qwen/Qwen3.8-27B", max_tokens=8,
                                   temperature=0.0, endpoint_url="https://ep.example", streaming=False,
                                   chat_model_kwargs=_mock_transport(sync, transport, reasoning_effort="none"),
                                   auth_config={"api_key": "test-key"})
                return await client.ainvoke([("user", "Reply OK")])

    assert asyncio.run(run()) == "OK"
    request = requests[0]
    assert str(request.url) == "https://ep.example/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    body = json.loads(request.content)
    assert body["model"] == "Qwen/Qwen3.8-27B"
    assert body["reasoning_effort"] == "none"


@pytest.mark.parametrize("streaming", [False, True])
def test_legacy_endpoint_rediscovers_model_after_waking(monkeypatch, streaming):
    served_model = "Qwen/Qwen3.8-27B"
    requests = []
    model_lookups = []
    endpoint_awake = False

    def get_models(url, **kwargs):
        model_lookups.append(url)
        if not endpoint_awake:
            raise httpx.ConnectError("endpoint is asleep")
        return httpx.Response(
            200,
            json={"data": [{"id": served_model}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("components.llm.llm_client.httpx.get", get_models)

    answer_handler = _answer_handler("OK", "stop", streaming)

    def handler(request):
        requests.append(request)
        if json.loads(request.content)["model"] != served_model:
            return httpx.Response(404, json={"error": "model not found"})  # as vLLM does
        return answer_handler(request)

    async def run():
        nonlocal endpoint_awake
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler)
            ) as transport:
                client = LLMClient(
                    provider="huggingface",
                    model="https://ep.example",
                    max_tokens=8,
                    temperature=0.0,
                    streaming=streaming,
                    auth_config={"api_key": "test-key"},
                    chat_model_kwargs=_mock_transport(sync, transport),
                )
                messages = [("user", "Reply OK")]
                with pytest.raises(Exception):  # asleep: lookup fails, request too
                    if streaming:
                        [chunk async for chunk in client.astream(messages)]
                    else:
                        await client.ainvoke(messages)
                endpoint_awake = True
                for _ in range(2):
                    if streaming:
                        answer = "".join([chunk async for chunk in client.astream(messages)])
                    else:
                        answer = await client.ainvoke(messages)
                    assert answer == "OK"

    asyncio.run(run())
    assert [json.loads(request.content)["model"] for request in requests] == ["tgi"] + [served_model] * 2
    assert model_lookups == ["https://ep.example/v1/models"] * 2


@pytest.mark.parametrize("inference_provider,model,expected", [
    ("deepinfra", "org/model", "org/model:deepinfra"),
    ("auto", "org/model", "org/model"),
    (None, "org/model", "org/model"),
    ("deepinfra", "org/model:novita", "org/model:novita"),
])
@pytest.mark.parametrize("streaming", [False, True])
def test_router_http_request_and_answer(monkeypatch, inference_provider, model, expected, streaming):
    """Exercise the real OpenAI SDK's HTTP boundary, including SSE decoding."""
    requests = []

    def handler(request):
        requests.append(request)
        if streaming:
            chunks = [json.dumps({"id": "test", "object": "chat.completion.chunk",
                                  "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}]}),
                      json.dumps({"id": "test", "object": "chat.completion.chunk",
                                  "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}), "[DONE]"]
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content="".join("data: "+chunk+"\n\n" for chunk in chunks))
        return httpx.Response(200, json={"id": "test", "object": "chat.completion",
                                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}]})

    async def run():
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                client = LLMClient(provider="huggingface_router", model=model, max_tokens=8,
                                   temperature=0.0, inference_provider=inference_provider,
                                   organization="test-org", chat_template_kwargs={"enable_thinking": False},
                                   chat_model_kwargs=_mock_transport(sync, transport, reasoning_effort="none"),
                                   streaming=streaming, auth_config={"api_key": "test-key"})
                if streaming:
                    return "".join([chunk async for chunk in client.astream([("user", "Reply OK")])])
                return await client.ainvoke([("user", "Reply OK")])

    assert asyncio.run(run()) == "OK"
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://router.huggingface.co/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["X-HF-Bill-To"] == "test-org"
    body = json.loads(request.content)
    assert body["model"] == expected
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["reasoning_effort"] == "none"  # top-level, as the router documents it
    assert body["stream"] is streaming


@pytest.mark.parametrize("streaming", [False, True])
def test_router_controlled_failure_preserves_current_logging_and_errors(monkeypatch, caplog, streaming):
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "Synthetic overload", "type": "rate_limit_error"}})

    async def run():
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                client = LLMClient(provider="huggingface_router", model="org/model", max_tokens=8,
                                   temperature=0.0, streaming=streaming, task="generation",
                                   chat_model_kwargs=_mock_transport(sync, transport),
                                   auth_config={"api_key": "test-key"})
                if streaming:
                    return [chunk async for chunk in client.astream([("user", "Reply OK")])]
                return await client.ainvoke([("user", "Reply OK")])

    with pytest.raises(openai.RateLimitError):
        asyncio.run(run())
    assert ("LLM streaming failed" if streaming else "LLM call failed") in caplog.text
    assert "task=generation" in caplog.text


def _answer_handler(content, finish_reason, streaming):
    def handler(request):
        if streaming:
            chunks = [json.dumps({"id": "t", "object": "chat.completion.chunk",
                                  "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]}),
                      json.dumps({"id": "t", "object": "chat.completion.chunk",
                                  "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}), "[DONE]"]
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content="".join("data: " + chunk + "\n\n" for chunk in chunks))
        return httpx.Response(200, json={"id": "t", "object": "chat.completion",
                                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                                     "finish_reason": finish_reason}]})
    return handler


def _answer(content, finish_reason, streaming):
    async def run():
        handler = _answer_handler(content, finish_reason, streaming)
        with httpx.Client(transport=httpx.MockTransport(handler)) as sync:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as transport:
                client = LLMClient(provider="huggingface_router", model="org/model", max_tokens=8,
                                   temperature=0.0, streaming=streaming, task="generation",
                                   chat_model_kwargs=_mock_transport(sync, transport),
                                   auth_config={"api_key": "test-key"})
                if streaming:
                    return "".join([chunk async for chunk in client.astream([("user", "Q")])])
                return await client.ainvoke([("user", "Q")])
    return asyncio.run(run())


@pytest.mark.parametrize("streaming", [False, True])
def test_empty_answer_cut_off_by_max_tokens_warns(caplog, streaming):
    assert _answer("", "length", streaming) == ""
    assert "empty answer because it hit max_tokens: task=generation" in caplog.text


@pytest.mark.parametrize("streaming", [False, True])
def test_reasoning_leaking_into_the_answer_warns(caplog, streaming):
    assert _answer("\n<think>let me see</think>391", "stop", streaming).endswith("391")
    assert "answer starts with <think>" in caplog.text


@pytest.mark.parametrize("streaming", [False, True])
def test_normal_answer_does_not_warn(caplog, streaming):
    assert _answer("391", "stop", streaming) == "391"
    assert "max_tokens" not in caplog.text and "<think>" not in caplog.text
