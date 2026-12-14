"""
Named LLM profiles: connection details defined once in an `[llm.<name>]` section,
referenced by tasks (`PROFILE` / `llm_profile`) instead of repeating provider, model,
endpoint and model settings in every task section.

    [llm.qwen_router]
    provider = huggingface_router
    model = Qwen/Qwen3.8-27B:novita
    chat_model_kwargs = {"reasoning_effort": "none"}

    [generator]
    PROFILE = qwen_router
    MAX_TOKENS = 1024
"""
from typing import Optional

PROFILE_SECTION_PREFIX = "llm."

# Profile key -> required. Everything a task needs to reach a model; task-specific
# tuning (max_tokens, temperature) stays on the task.
PROFILE_FIELDS = {
    "provider": True,
    "model": True,
    "endpoint_url": False,       # azure resource or dedicated HF endpoint
    "inference_provider": False,
    "organization": False,
    "api_key_env": False,
    "chat_model_kwargs": False,
    "chat_template_kwargs": False,
    "wake_early": False,         # dedicated endpoint that scales to zero: wake it when the chain starts failing
    "scale_up_timeout_s": False, # seconds the HF proxy holds a request while the endpoint wakes
    "endpoint_name": False,      # <namespace>/<name> of a wake_early HF endpoint: /health/deep reads its state
}


def profile_names(config) -> list:
    """Names of all `[llm.<name>]` sections in the config."""
    return sorted(s[len(PROFILE_SECTION_PREFIX):] for s in config.sections()
                  if s.startswith(PROFILE_SECTION_PREFIX))


def load_profile(config, name: str) -> dict:
    """Read and check the `[llm.<name>]` section; returns its raw values (None when unset).

    Raises ValueError naming the section for an unknown profile, an unknown key or a
    missing required key, so typos fail at startup instead of being silently ignored.
    """
    section = PROFILE_SECTION_PREFIX + name
    if not config.has_section(section):
        available = profile_names(config)
        raise ValueError(f"LLM profile {name!r} not found: no [{section}] section "
                         f"(defined profiles: {available or 'none'}).")
    # Only the section's own keys: [DEFAULT] values would otherwise appear in every profile.
    keys = set(config.options(section)) - set(config.defaults())
    unknown = sorted(keys - set(PROFILE_FIELDS))
    if "azure_endpoint" in unknown:
        raise ValueError(f"LLM profile [{section}]: azure_endpoint is not a profile key; "
                         f"use endpoint_url for the Azure resource URL.")
    if unknown:
        raise ValueError(f"LLM profile [{section}]: unknown key(s) {unknown}; "
                         f"allowed: {sorted(PROFILE_FIELDS)}.")
    profile = {}
    for key, required in PROFILE_FIELDS.items():
        value: Optional[str] = config.get(section, key, fallback=None)
        if value is not None and not value.strip():
            value = None
        if required and value is None:
            raise ValueError(f"LLM profile [{section}]: {key} is required.")
        profile[key] = value.strip() if value is not None else None
    return profile
