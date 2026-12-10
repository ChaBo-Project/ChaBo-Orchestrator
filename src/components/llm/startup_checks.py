"""
Warn-only startup checks for OpenAI-compatible HF LLM clients.

One short `GET <base_url>/models` per client, compared against its config:

- HF router: model/provider not live; a CHAT_MODEL_KWARGS request parameter the
  provider doesn't accept; a reasoning_effort level the model doesn't support;
  max_tokens above the provider's max_completion_tokens.
- Dedicated endpoint: unreachable (e.g. scaled to zero); MODEL not the served
  model; max_tokens above max_model_len. With `MODEL = <endpoint URL>`, the
  served name read here is handed to the client, so no second lookup is needed.

Plus a config-only check: INFERENCE_PROVIDER conflicting with a `:provider`
suffix already in MODEL. Nothing here raises; each lookup waits at most TIMEOUT_S.

Each base URL is fetched once per process, however many tasks and profiles use it.
A `wake_early` endpoint (scale-to-zero) is never contacted: the check would wake it.
"""
import logging
from typing import List, Optional

import httpx

from .llm_client import HF_ROUTER_URL

logger = logging.getLogger(__name__)

TIMEOUT_S = 5


def _fetch_models(base_url: str, api_key: str) -> list:
    response = httpx.get(f"{base_url}/models", headers={"Authorization": f"Bearer {api_key}"},
                         timeout=TIMEOUT_S)
    response.raise_for_status()
    return response.json()["data"]


# (base_url, api_key) -> models list, or the exception the fetch raised.
_models_cache: dict = {}


def _models(base_url: str, api_key: str) -> list:
    key = (base_url, api_key)
    if key not in _models_cache:
        try:
            _models_cache[key] = _fetch_models(base_url, api_key)
        except Exception as e:
            _models_cache[key] = e
    result = _models_cache[key]
    if isinstance(result, Exception):
        raise result
    return result


def _request_params(kwargs: Optional[dict]) -> dict:
    """CHAT_MODEL_KWARGS keys that end up in the request body (incl. extra_body)."""
    params = dict(kwargs or {})
    params.update(params.pop("extra_body", None) or {})
    return params


def _suffix_conflict(client) -> List[str]:
    model, inference_provider = client.model, client.inference_provider
    if ":" not in model or not inference_provider or inference_provider == "auto":
        return []
    suffix = model.rsplit(":", 1)[1]
    if suffix == inference_provider:
        return []
    return [f"MODEL {model!r} already selects ':{suffix}', so INFERENCE_PROVIDER "
            f"{inference_provider!r} is ignored; remove one of them."]


def _router_warnings(client, models: list) -> List[str]:
    model_id, _, suffix = client.chat_model.model_name.partition(":")
    entry = next((m for m in models if m.get("id") == model_id), None)
    if entry is None:
        return [f"model {model_id!r} is not offered by the HF router."]

    live = [p for p in entry.get("providers", []) if p.get("status") == "live"]
    if suffix and suffix not in ("fastest", "cheapest", "preferred"):
        pinned = [p for p in live if p.get("provider") == suffix]
        if not pinned:
            return [f"provider {suffix!r} is not live for {model_id!r} on the HF router "
                    f"(live: {sorted(p.get('provider') for p in live) or 'none'})."]
        candidates = pinned
    elif not live:
        return [f"no provider is live for {model_id!r} on the HF router."]
    else:
        candidates = live

    warnings = []
    # Only keys the router knows as request parameters; client settings such as
    # timeout or max_retries never reach the request and aren't checked.
    known = {param for m in models for p in m.get("providers", [])
             for param in p.get("supported_parameters", [])}
    for key in _request_params(client.chat_model_kwargs):
        if key in known and not any(key in p.get("supported_parameters", []) for p in candidates):
            warnings.append(f"CHAT_MODEL_KWARGS {key!r} is not accepted by "
                            f"{'provider ' + repr(suffix) if suffix else 'any live provider'} "
                            f"for {model_id!r}; it will be ignored or rejected.")

    effort = _request_params(client.chat_model_kwargs).get("reasoning_effort")
    if effort is not None:
        supported = (entry.get("reasoning") or {}).get("supported_efforts")
        if not supported:
            warnings.append(f"{model_id!r} does not support reasoning_effort; "
                            f"{effort!r} will be ignored or rejected.")
        elif effort not in supported:
            warnings.append(f"reasoning_effort {effort!r} is not supported by {model_id!r} "
                            f"(supported: {supported}).")

    limits = [p["max_completion_tokens"] for p in candidates if p.get("max_completion_tokens")]
    token_limit = _effective_token_limit(client)
    if limits and token_limit is not None and token_limit > max(limits):
        warnings.append(f"MAX_TOKENS {token_limit} is above the provider's maximum "
                        f"output of {max(limits)} tokens for {model_id!r}.")
    return warnings


def _effective_token_limit(client) -> int | None:
    chat_model = client.chat_model
    body = chat_model.extra_body or {}
    limit = body.get(
        "max_completion_tokens",
        body.get("max_tokens", chat_model.max_tokens),
    )
    return limit if isinstance(limit, int) else None


def _endpoint_warnings(client, models: list) -> List[str]:
    if client._needs_model_discovery and models:
        client.set_served_model(models[0]["id"])
    served = {m.get("id"): m for m in models}
    model = client.chat_model.model_name
    if model not in served:
        return [f"MODEL {model!r} is not served by this endpoint (served: {sorted(served)}); "
                f"requests will fail on vLLM."]
    max_len = served[model].get("max_model_len")
    token_limit = _effective_token_limit(client)
    if max_len and token_limit is not None and token_limit > max_len:
        return [f"MAX_TOKENS {token_limit} is above the endpoint's max_model_len {max_len}."]
    return []


def check_llm_client(client) -> List[str]:
    """Log and return config warnings for an HF client; [] for other providers."""
    if client.provider not in ("huggingface", "huggingface_router"):
        return []
    who = f"task '{client.task}'" + (f", profile '{client.profile}'" if client.profile else "")
    if getattr(client, "wake_early", False):
        logger.info("LLM config check skipped for %s: wake_early endpoint is not contacted at startup.", who)
        return []
    warnings = _suffix_conflict(client)
    base_url = str(client.chat_model.openai_api_base).rstrip("/")
    is_router = base_url == HF_ROUTER_URL
    try:
        models = _models(base_url, client.auth_config["api_key"])
    except Exception as e:
        if is_router:
            logger.info("LLM config check skipped for %s: %s unavailable (%s: %s)",
                        who, base_url, type(e).__name__, e)
        else:
            warnings.append(f"endpoint {base_url} is not reachable ({type(e).__name__}: {e}); "
                            f"it may be paused, scaled to zero or still initializing.")
        models = None
    if models is not None:
        warnings += _router_warnings(client, models) if is_router else _endpoint_warnings(client, models)
    for warning in warnings:
        logger.warning("LLM config check for %s: %s", who, warning)
    return warnings
