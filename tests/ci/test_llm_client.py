"""
Tests for LLM client config validation.

*No network required (.env / services etc.)

Covers:
- azure provider fails fast without a valid http(s) endpoint (issue #60)
- optional per-task chat_template_kwargs reach the request body only when set (issue #71)
- CHAT_MODEL_KWARGS passes constructor arguments straight to the provider's chat class
- provider = mistralai and the huggingface endpoint_url key
"""

import configparser

import pytest

from langchain_anthropic import ChatAnthropic
from langchain_mistralai import ChatMistralAI

from components.llm import LLMClient, build_llm_client


@pytest.mark.parametrize("endpoint", [None, "", "DEF", "https://"])
def test_azure_client_rejects_missing_or_invalid_endpoint(endpoint):
    with pytest.raises(ValueError, match="azure_endpoint"):
        LLMClient(provider="azure", model="m", max_tokens=8, temperature=0.0,
                  azure_endpoint=endpoint, auth_config={"api_key": "k"})


def test_azure_client_accepts_http_endpoint():
    client = LLMClient(provider="azure", model="m", max_tokens=8, temperature=0.0,
                       azure_endpoint="https://res.example/openai/v1/", auth_config={"api_key": "k"})
    assert client.chat_model.openai_api_base == "https://res.example/openai/v1/"


def test_build_llm_client_error_names_the_task_config_key():
    config = configparser.ConfigParser()
    config["query_rewriter"] = {"llm_provider": "azure", "llm_model": "m"}
    with pytest.raises(ValueError, match=r"\[query_rewriter\] llm_azure_endpoint .*QUERY_REWRITE_LLM_AZURE_ENDPOINT"):
        build_llm_client(config, "query_rewrite")


def _client(provider, **kwargs):
    return LLMClient(provider=provider, model="org/model", max_tokens=8, temperature=0.0,
                     azure_endpoint="https://res.example/openai/v1/",
                     auth_config={"api_key": "k"}, **kwargs)


THINKING_OFF = {"enable_thinking": False}


def test_chat_template_kwargs_unset_sends_nothing():
    assert _client("openai").chat_model.extra_body is None
    assert _client("azure").chat_model.extra_body == {"max_tokens": 8}
    assert _client("huggingface", endpoint_url="https://ep.example").chat_model.extra_body is None


def test_chat_template_kwargs_reach_the_request_body():
    body = {"chat_template_kwargs": THINKING_OFF}
    assert _client("openai", chat_template_kwargs=THINKING_OFF).chat_model.extra_body == body
    assert _client("azure", chat_template_kwargs=THINKING_OFF).chat_model.extra_body == {
        "max_tokens": 8, **body}
    hf = _client("huggingface", endpoint_url="https://ep.example", chat_template_kwargs=THINKING_OFF)
    assert hf.chat_model.extra_body == body


def test_chat_template_kwargs_rejected_for_unsupported_provider():
    with pytest.raises(ValueError, match="not supported for provider 'anthropic'"):
        _client("anthropic", chat_template_kwargs=THINKING_OFF)


def _rewrite_config(**extra):
    config = configparser.ConfigParser()
    config["query_rewriter"] = {"llm_provider": "openai", "llm_model": "m", **extra}
    return config


def test_build_llm_client_parses_chat_template_kwargs(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    config = _rewrite_config(llm_chat_template_kwargs='{"enable_thinking": false}')
    assert build_llm_client(config, "query_rewrite").chat_template_kwargs == THINKING_OFF
    # Empty value = unset.
    assert build_llm_client(_rewrite_config(llm_chat_template_kwargs=""), "query_rewrite").chat_template_kwargs is None


def test_chat_template_kwargs_env_var_overrides_config(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("QUERY_REWRITE_LLM_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": true}')
    client = build_llm_client(_rewrite_config(llm_chat_template_kwargs='{"enable_thinking": false}'), "query_rewrite")
    assert client.chat_template_kwargs == {"enable_thinking": True}


@pytest.mark.parametrize("value", ["enable_thinking=false", "[1, 2]", "{bad json"])
def test_invalid_chat_template_kwargs_fail_fast_naming_the_key(monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    with pytest.raises(ValueError, match=r"\[query_rewriter\] llm_chat_template_kwargs .*JSON object"):
        build_llm_client(_rewrite_config(llm_chat_template_kwargs=value), "query_rewrite")


# --- CHAT_MODEL_KWARGS pass-through -------------------------------------------

@pytest.mark.parametrize("provider,extra", [
    ("openai", {}), ("azure", {}), ("huggingface_router", {}),
    ("huggingface", {"endpoint_url": "https://ep.example"}),
])
def test_chat_model_kwargs_reach_the_openai_compatible_chat_class(provider, extra):
    client = _client(provider, chat_model_kwargs={"reasoning_effort": "none", "top_p": 0.9}, **extra)
    assert client.chat_model.reasoning_effort == "none"
    assert client.chat_model.top_p == 0.9


def test_chat_model_kwargs_reach_other_provider_classes():
    client = _client("anthropic", chat_model_kwargs={"top_k": 5})
    assert isinstance(client.chat_model, ChatAnthropic)
    assert client.chat_model.top_k == 5


def test_chat_model_kwargs_override_chabo_defaults():
    client = _client("openai", chat_model_kwargs={"temperature": 0.7, "max_tokens": 99})
    assert client.chat_model.temperature == 0.7
    assert client.chat_model.max_tokens == 99


@pytest.mark.parametrize("key", ["model", "model_name"])
def test_chat_model_kwargs_reject_model_selection(key):
    with pytest.raises(ValueError, match=rf"CHAT_MODEL_KWARGS.*{key}.*MODEL"):
        _client("openai", chat_model_kwargs={key: "another-model"})


def test_chat_model_kwargs_extra_body_merges_with_chabo_extra_body():
    client = _client("azure", chat_template_kwargs=THINKING_OFF,
                     chat_model_kwargs={"extra_body": {"top_k": 20}})
    assert client.chat_model.extra_body == {
        "max_tokens": 8, "chat_template_kwargs": THINKING_OFF, "top_k": 20}


def test_mistralai_provider_builds_the_mistral_chat_class():
    client = _client("mistralai")
    assert isinstance(client.chat_model, ChatMistralAI)
    assert client.chat_model.model == "org/model"


def test_build_llm_client_parses_chat_model_kwargs(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    config = _rewrite_config(llm_chat_model_kwargs='{"reasoning_effort": "none"}')
    client = build_llm_client(config, "query_rewrite")
    assert client.chat_model_kwargs == {"reasoning_effort": "none"}
    assert client.chat_model.reasoning_effort == "none"


def test_chat_model_kwargs_env_var_overrides_config(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("QUERY_REWRITE_LLM_CHAT_MODEL_KWARGS", '{"reasoning_effort": "low"}')
    client = build_llm_client(_rewrite_config(llm_chat_model_kwargs='{"reasoning_effort": "none"}'), "query_rewrite")
    assert client.chat_model.reasoning_effort == "low"


@pytest.mark.parametrize("value", ["reasoning_effort=none", "[1, 2]", "{bad json"])
def test_invalid_chat_model_kwargs_fail_fast_naming_the_key(monkeypatch, value):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    with pytest.raises(ValueError, match=r"\[query_rewriter\] llm_chat_model_kwargs .*JSON object"):
        build_llm_client(_rewrite_config(llm_chat_model_kwargs=value), "query_rewrite")


# --- huggingface endpoint_url -------------------------------------------------

@pytest.mark.parametrize("provider,endpoint_url,model,error", [
    ("openai", "https://ep.example", "m", "only used with provider 'huggingface'"),
    ("huggingface", "ep.example", "m", "must be an http"),
    ("huggingface", "https://ep.example", "https://ep.example", "served model name"),
])
def test_endpoint_url_misconfiguration_fails_fast(provider, endpoint_url, model, error):
    with pytest.raises(ValueError, match=error):
        LLMClient(provider=provider, model=model, max_tokens=8, temperature=0.0,
                  endpoint_url=endpoint_url, auth_config={"api_key": "k"})
