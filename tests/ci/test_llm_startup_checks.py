"""
Tests for the warn-only LLM startup checks (components/llm/startup_checks.py).

*No network required: /v1/models responses are stubbed (shapes copied from the
live HF router and a vLLM endpoint, 2026-12-04).
"""
import configparser

import pytest

from components.llm import LLMClient, build_llm_client
from components.llm import startup_checks

ROUTER_MODELS = [
    {"id": "Qwen/Qwen3.8-27B",
     "reasoning": {"default_enabled": True, "supported_efforts": ["xhigh", "medium", "low", "none"]},
     "providers": [
         {"provider": "novita", "status": "live", "max_completion_tokens": 32768,
          "supported_parameters": ["max_tokens", "temperature", "top_p", "reasoning_effort"]},
         {"provider": "cerebras", "status": "live", "max_completion_tokens": 8192,
          "supported_parameters": ["max_tokens", "temperature", "top_p"]},
         {"provider": "deepinfra", "status": "offline", "supported_parameters": []}]},
    {"id": "google/gemma-4-26B-A4B-it", "reasoning": {"default_enabled": False},
     "providers": [{"provider": "deepinfra", "status": "live", "max_completion_tokens": 16384,
                    "supported_parameters": ["max_tokens", "temperature", "top_p"]}]},
]
ENDPOINT_MODELS = [{"id": "Qwen/Qwen3.8-27B", "object": "model", "max_model_len": 262144}]


def _stub(monkeypatch, models):
    def fetch(base_url, api_key):
        if isinstance(models, Exception):
            raise models
        return models
    monkeypatch.setattr(startup_checks, "_fetch_models", fetch)


def _router(model, max_tokens=1024, inference_provider=None, **kwargs):
    return LLMClient(provider="huggingface_router", model=model, max_tokens=max_tokens,
                     temperature=0.0, inference_provider=inference_provider,
                     chat_model_kwargs=kwargs or None, auth_config={"api_key": "k"})


def _endpoint(model="Qwen/Qwen3.8-27B", max_tokens=1024):
    return LLMClient(provider="huggingface", model=model, max_tokens=max_tokens, temperature=0.0,
                     endpoint_url="https://ep.example", auth_config={"api_key": "k"})


# --- HF router ---------------------------------------------------------------

def test_router_config_that_matches_gives_no_warnings(monkeypatch):
    _stub(monkeypatch, ROUTER_MODELS)
    assert startup_checks.check_llm_client(_router("Qwen/Qwen3.8-27B:novita", reasoning_effort="none")) == []


@pytest.mark.parametrize("model,expected", [
    ("org/unknown", "not offered by the HF router"),
    ("Qwen/Qwen3.8-27B:deepinfra", "provider 'deepinfra' is not live"),
])
def test_router_model_or_provider_not_live(monkeypatch, model, expected):
    _stub(monkeypatch, ROUTER_MODELS)
    [warning] = startup_checks.check_llm_client(_router(model))
    assert expected in warning


def test_router_parameter_the_pinned_provider_does_not_accept(monkeypatch):
    _stub(monkeypatch, ROUTER_MODELS)
    warnings = startup_checks.check_llm_client(_router("Qwen/Qwen3.8-27B:cerebras", max_tokens=512,
                                                       reasoning_effort="none"))
    assert warnings == ["CHAT_MODEL_KWARGS 'reasoning_effort' is not accepted by provider "
                        "'cerebras' for 'Qwen/Qwen3.8-27B'; it will be ignored or rejected."]


def test_router_policy_suffix_checks_any_live_provider(monkeypatch):
    _stub(monkeypatch, ROUTER_MODELS)
    assert startup_checks.check_llm_client(_router("Qwen/Qwen3.8-27B:fastest", reasoning_effort="none")) == []


def test_router_client_settings_are_not_checked(monkeypatch):
    _stub(monkeypatch, ROUTER_MODELS)
    assert startup_checks.check_llm_client(_router("Qwen/Qwen3.8-27B:novita", max_retries=3, timeout=60)) == []


def test_router_reasoning_effort_on_a_model_without_reasoning_levels(monkeypatch):
    _stub(monkeypatch, ROUTER_MODELS)
    warnings = startup_checks.check_llm_client(_router("google/gemma-4-26B-A4B-it", reasoning_effort="none"))
    assert any("does not support reasoning_effort" in w for w in warnings)


def test_router_unsupported_reasoning_level(monkeypatch):
    _stub(monkeypatch, ROUTER_MODELS)
    [warning] = startup_checks.check_llm_client(_router("Qwen/Qwen3.8-27B:novita", reasoning_effort="high"))
    assert "reasoning_effort 'high' is not supported" in warning


def test_router_max_tokens_above_the_provider_limit(monkeypatch):
    _stub(monkeypatch, ROUTER_MODELS)
    [warning] = startup_checks.check_llm_client(_router("Qwen/Qwen3.8-27B:novita", max_tokens=50000))
    assert "MAX_TOKENS 50000 is above the provider's maximum output of 32768" in warning


def test_router_unavailable_skips_the_check(monkeypatch):
    _stub(monkeypatch, ConnectionError("down"))
    assert startup_checks.check_llm_client(_router("Qwen/Qwen3.8-27B:novita")) == []


def test_inference_provider_conflicting_with_the_model_suffix(monkeypatch):
    _stub(monkeypatch, ROUTER_MODELS)
    [warning] = startup_checks.check_llm_client(_router("Qwen/Qwen3.8-27B:novita", inference_provider="cerebras"))
    assert "INFERENCE_PROVIDER 'cerebras' is ignored" in warning


# --- Dedicated endpoint -------------------------------------------------------

def test_endpoint_that_matches_gives_no_warnings(monkeypatch):
    _stub(monkeypatch, ENDPOINT_MODELS)
    assert startup_checks.check_llm_client(_endpoint()) == []


def test_endpoint_unreachable_warns(monkeypatch):
    _stub(monkeypatch, ConnectionError("503"))
    [warning] = startup_checks.check_llm_client(_endpoint())
    assert "endpoint https://ep.example/v1 is not reachable" in warning


def test_endpoint_serving_another_model_warns(monkeypatch):
    _stub(monkeypatch, ENDPOINT_MODELS)
    [warning] = startup_checks.check_llm_client(_endpoint(model="Qwen/Other"))
    assert "MODEL 'Qwen/Other' is not served by this endpoint" in warning


def test_endpoint_max_tokens_above_max_model_len(monkeypatch):
    _stub(monkeypatch, ENDPOINT_MODELS)
    [warning] = startup_checks.check_llm_client(_endpoint(max_tokens=300000))
    assert "max_model_len 262144" in warning


@pytest.mark.parametrize("provider,models,endpoint_url", [
    ("huggingface_router", ROUTER_MODELS, None),
    ("huggingface", ENDPOINT_MODELS, "https://ep.example"),
])
@pytest.mark.parametrize("default_limit,overrides,warning_limit", [
    (1024, {"max_tokens": 500000}, 500000),
    (500000, {"max_tokens": 1024}, None),
    (1024, {"extra_body": {"max_tokens": 500000}}, 500000),
    (1024, {"extra_body": {"max_completion_tokens": 500000}}, 500000),
    (500000, {"max_tokens": None}, None),
])
def test_startup_warning_uses_effective_token_limit(
    monkeypatch, provider, models, endpoint_url,
    default_limit, overrides, warning_limit,
):
    _stub(monkeypatch, models)
    client = LLMClient(
        provider=provider,
        model="Qwen/Qwen3.8-27B",
        max_tokens=default_limit,
        temperature=0.0,
        endpoint_url=endpoint_url,
        chat_model_kwargs=overrides,
        auth_config={"api_key": "test-key"},
    )

    warnings = startup_checks.check_llm_client(client)

    if warning_limit is not None:
        assert any(f"MAX_TOKENS {warning_limit}" in warning for warning in warnings)
    else:
        assert warnings == []


# --- Wiring ---------------------------------------------------------------------

def test_other_providers_are_not_checked(monkeypatch):
    _stub(monkeypatch, AssertionError("must not be called"))
    client = LLMClient(provider="openai", model="m", max_tokens=8, temperature=0.0,
                       auth_config={"api_key": "k"})
    assert startup_checks.check_llm_client(client) == []


def test_build_llm_client_runs_the_check(monkeypatch, caplog):
    _stub(monkeypatch, ROUTER_MODELS)
    monkeypatch.setenv("HF_TOKEN", "k")
    for var in ("GENERATOR_PROVIDER", "GENERATOR_MODEL", "GENERATOR_CHAT_MODEL_KWARGS"):
        monkeypatch.delenv(var, raising=False)
    config = configparser.ConfigParser()
    config["generator"] = {"provider": "huggingface_router", "model": "org/unknown"}
    build_llm_client(config, "generation")
    assert "LLM config check for task 'generation': model 'org/unknown' is not offered" in caplog.text


# --- Profiles and fallback chains --------------------------------------------

def test_wake_early_endpoint_is_not_contacted(monkeypatch, caplog):
    _stub(monkeypatch, AssertionError("must not be called"))
    client = LLMClient(provider="huggingface", model="Qwen/Qwen3.8-27B", max_tokens=8, temperature=0.0,
                       endpoint_url="https://ep.example", wake_early=True, profile="own",
                       auth_config={"api_key": "k"})
    caplog.set_level("INFO")
    assert startup_checks.check_llm_client(client) == []
    assert "skipped for task '-', profile 'own': wake_early endpoint is not contacted" in caplog.text


def test_chain_fetches_each_base_url_once_and_names_the_profile(monkeypatch, caplog):
    calls = []

    def fetch(base_url, api_key):
        calls.append(base_url)
        return ROUTER_MODELS

    monkeypatch.setattr(startup_checks, "_fetch_models", fetch)
    monkeypatch.setenv("HF_TOKEN", "k")
    for var in ("GENERATOR_PROFILE", "GENERATOR_FALLBACK_PROFILES", "QUERY_REWRITE_LLM_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    config = configparser.ConfigParser()
    config["llm.novita"] = {"provider": "huggingface_router", "model": "Qwen/Qwen3.8-27B:novita"}
    config["llm.auto"] = {"provider": "huggingface_router", "model": "org/unknown"}
    config["generator"] = {"profile": "novita", "fallback_profiles": "auto"}
    config["query_rewriter"] = {"llm_profile": "novita"}
    build_llm_client(config, "generation")
    build_llm_client(config, "query_rewrite")
    assert calls == ["https://router.huggingface.co/v1"]
    assert ("LLM config check for task 'generation', profile 'auto': model 'org/unknown' "
            "is not offered") in caplog.text
