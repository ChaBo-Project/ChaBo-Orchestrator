"""
Tests for named LLM profiles ([llm.<name>] sections referenced by PROFILE / llm_profile).

*No network required (startup checks are kept offline by tests/ci/conftest.py).
"""
import configparser
import logging

import pytest

from components.llm import build_llm_client


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-key")
    for var in ("GENERATOR_PROFILE", "GENERATOR_PROVIDER", "GENERATOR_MODEL",
                "GENERATOR_CHAT_MODEL_KWARGS", "QUERY_REWRITE_LLM_PROFILE"):
        monkeypatch.delenv(var, raising=False)


ROUTER_PROFILE = {"provider": "huggingface_router", "model": "Qwen/Qwen3.8-27B:novita",
                  "chat_model_kwargs": '{"reasoning_effort": "none"}'}


def _config(generator=None, **profiles):
    config = configparser.ConfigParser(inline_comment_prefixes=("#",))
    for name, values in profiles.items():
        config[f"llm.{name}"] = values
    config["generator"] = generator or {}
    return config


def test_task_uses_the_profile_connection_and_its_own_tuning():
    config = _config({"profile": "qwen", "max_tokens": "1024"}, qwen=ROUTER_PROFILE)
    client = build_llm_client(config, "generation")
    assert client.profile == "qwen"
    assert (client.provider, client.model) == ("huggingface_router", "Qwen/Qwen3.8-27B:novita")
    assert client.max_tokens == 1024
    assert client.chat_model.reasoning_effort == "none"


def test_one_profile_serves_several_tasks():
    config = _config({"profile": "qwen"}, qwen=ROUTER_PROFILE)
    config["query_rewriter"] = {"llm_profile": "qwen", "llm_max_tokens": "256"}
    rewrite = build_llm_client(config, "query_rewrite")
    assert (rewrite.profile, rewrite.model, rewrite.max_tokens) == ("qwen", "Qwen/Qwen3.8-27B:novita", 256)


def test_profile_env_var_overrides_the_config(monkeypatch):
    monkeypatch.setenv("GENERATOR_PROFILE", "other")
    config = _config({"profile": "qwen"}, qwen=ROUTER_PROFILE,
                     other={"provider": "huggingface_router", "model": "org/other"})
    assert build_llm_client(config, "generation").model == "org/other"


def test_profile_overrides_legacy_placeholder_keys(caplog):
    # Base params.cfg keeps active placeholders; a profile must win over them.
    config = _config({"PROVIDER": "huggingface", "MODEL": "https://xxxx.huggingface.cloud",
                      "INFERENCE_PROVIDER": "XYZ", "profile": "qwen"}, qwen=ROUTER_PROFILE)
    with caplog.at_level(logging.INFO):
        client = build_llm_client(config, "generation")
    assert client.provider == "huggingface_router"
    assert "uses profile 'qwen'; its own provider, model, inference_provider keys are ignored" in caplog.text


def test_task_chat_model_kwargs_merge_over_the_profile():
    profile = {**ROUTER_PROFILE, "chat_model_kwargs": '{"reasoning_effort": "none", "extra_body": {"top_k": 20}}'}
    config = _config({"profile": "qwen", "chat_model_kwargs": '{"top_p": 0.9, "extra_body": {"seed": 1}}'},
                     qwen=profile)
    client = build_llm_client(config, "generation")
    assert client.chat_model_kwargs == {"reasoning_effort": "none", "top_p": 0.9,
                                        "extra_body": {"top_k": 20, "seed": 1}}


def test_api_key_env_selects_the_key(monkeypatch):
    monkeypatch.setenv("HF_TOKEN_TEAM2", "team2-key")
    config = _config({"profile": "qwen"}, qwen={**ROUTER_PROFILE, "api_key_env": "HF_TOKEN_TEAM2"})
    assert build_llm_client(config, "generation").chat_model.openai_api_key.get_secret_value() == "team2-key"


def test_missing_api_key_env_reports_config_setting(monkeypatch):
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    config = _config(
        {"profile": "qwen"},
        qwen={**ROUTER_PROFILE, "api_key_env": "NOT_SET_ANYWHERE"},
    )

    with pytest.raises(RuntimeError, match="configured by api_key_env") as error:
        build_llm_client(config, "generation")

    assert "task 'generation', profile [llm.qwen]" in str(error.value)
    assert "NOT_SET_ANYWHERE" not in str(error.value)


@pytest.mark.parametrize("profiles,error", [
    ({"qwen": ROUTER_PROFILE}, r"LLM profile 'missing' not found: no \[llm.missing\] section \(defined profiles: \['qwen'\]\)"),
    ({"missing": {**ROUTER_PROFILE, "modle": "typo"}}, r"\[llm.missing\]: unknown key\(s\) \['modle'\]"),
    ({"missing": {"provider": "huggingface_router"}}, r"\[llm.missing\]: model is required"),
    ({"missing": {**ROUTER_PROFILE, "chat_model_kwargs": "{bad"}}, r"\[llm.missing\] chat_model_kwargs must be a JSON object"),
    ({"missing": {"provider": "azure", "model": "m"}}, r"\[llm.missing\] endpoint_url must be an http"),
    ({"missing": {"provider": "azure", "model": "m", "azure_endpoint": "https://r.example"}},
     r"\[llm.missing\]: azure_endpoint is not a profile key; use endpoint_url"),
    ({"missing": {"provider": "openai", "model": "m", "endpoint_url": "https://ep.example"}},
     r"LLM profile \[llm.missing\]: endpoint_url is only used with provider 'huggingface' or 'azure'"),
])
def test_profile_errors_name_the_profile_section(monkeypatch, profiles, error):
    monkeypatch.setenv("AZURE_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    with pytest.raises(ValueError, match=error):
        build_llm_client(_config({"profile": "missing"}, **profiles), "generation")


def test_azure_profiles_use_endpoint_url_and_their_own_keys(monkeypatch):
    monkeypatch.setenv("AZURE_KEY_EU", "eu-key")
    monkeypatch.setenv("AZURE_KEY_US", "us-key")
    config = _config({"profile": "gpt_us"},
                     gpt_eu={"provider": "azure", "model": "gpt-mini", "api_key_env": "AZURE_KEY_EU",
                             "endpoint_url": "https://res-eu.example/openai/v1/"},
                     gpt_us={"provider": "azure", "model": "gpt", "api_key_env": "AZURE_KEY_US",
                             "endpoint_url": "https://res-us.example/openai/v1/"})
    config["query_rewriter"] = {"llm_profile": "gpt_eu"}
    us, eu = build_llm_client(config, "generation"), build_llm_client(config, "query_rewrite")
    assert (us.azure_endpoint, us.endpoint_url) == ("https://res-us.example/openai/v1/", None)
    assert str(us.chat_model.openai_api_base) == "https://res-us.example/openai/v1/"
    assert us.chat_model.openai_api_key.get_secret_value() == "us-key"
    assert str(eu.chat_model.openai_api_base) == "https://res-eu.example/openai/v1/"
    assert eu.chat_model.openai_api_key.get_secret_value() == "eu-key"


def test_task_without_profile_keeps_the_legacy_keys():
    config = _config({"provider": "huggingface_router", "model": "org/legacy"}, qwen=ROUTER_PROFILE)
    client = build_llm_client(config, "generation")
    assert (client.profile, client.model) == (None, "org/legacy")
