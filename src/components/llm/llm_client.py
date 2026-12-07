"""
LLMClient: portable, provider-agnostic LLM inference layer,
plus the per-task client factory.

"""
import asyncio
import json
import logging
import os
import time
from contextlib import aclosing
from typing import AsyncGenerator, Optional
from urllib.parse import urlparse

import httpx
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models import BaseChatModel  # for typing
from langchain_core.runnables import Runnable

from ..utils import get_auth_for_generator

logger = logging.getLogger(__name__)

HF_ROUTER_URL = "https://router.huggingface.co/v1"


def _is_http_url(value: Optional[str]) -> bool:
    parsed = urlparse((value or "").strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _openai_base_url(url: str) -> str:
    """OpenAI-compatible base URL of a server: `<url>/v1`, without doubling `/v1`."""
    url = url.strip().rstrip("/")
    return url if url.endswith("/v1") else f"{url}/v1"


# Providers whose request body can carry `chat_template_kwargs` (OpenAI-compatible
# chat completions: HF router/TGI, vLLM, SGLang, Azure AI Foundry).
CHAT_TEMPLATE_KWARGS_PROVIDERS = {"huggingface", "huggingface_router", "openai", "azure"}


def _parse_json_object(value, where: str, example: str) -> Optional[dict]:
    """Parse an optional JSON-object setting; empty/unset means "send nothing"."""
    if value is None or isinstance(value, dict):
        return value or None
    if not str(value).strip():
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM config: {where} must be a JSON object, e.g. "
                         f"{example}; got {value!r} ({e}).") from e
    if not isinstance(parsed, dict):
        raise ValueError(f"LLM config: {where} must be a JSON object, got {value!r}.")
    return parsed or None


def _served_model_name(endpoint_url: str, api_key: str) -> str | None:
    """Model name an OpenAI-compatible endpoint serves, read from `<url>/v1/models`.

    vLLM rejects any other name with a 404; TGI ignores the name.
    Returns None when the endpoint can't answer (e.g. scaled to zero or initializing).
    """
    url = f"{_openai_base_url(endpoint_url)}/models"
    try:
        response = httpx.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
        response.raise_for_status()
        return response.json()["data"][0]["id"]
    except Exception as e:
        logger.warning(
            "Could not read the served model name from %s (%s: %s); using the TGI fallback "
            "until discovery succeeds. Set MODEL to the served model name and ENDPOINT_URL "
            "to the endpoint URL to avoid this lookup.", url, type(e).__name__, e,
        )
        return None


# Background wake-ups of scale-to-zero endpoints: last wake per circuit, and the running
# tasks (kept referenced so they aren't garbage-collected mid-flight).
_last_wake: dict = {}
_wake_tasks: set = set()
WAKE_TIMEOUT_S = 10


async def _send_wake(url: str, api_key: str):
    """One short request that makes a scaled-to-zero HF endpoint start; the answer
    (usually 503 while it starts) doesn't matter. Returns the status, or the error."""
    try:
        async with httpx.AsyncClient(timeout=WAKE_TIMEOUT_S) as http:
            response = await http.get(url, headers={"Authorization": f"Bearer {api_key}"})
        return response.status_code
    except Exception as e:
        return f"{type(e).__name__}: {e}"


# Metadata key tagging each step of a fallback chain with its profile name.
STEP_KEY = "chabo_llm_step"


class _LookupServedModel(Runnable):
    """A chain step whose served model name is still unknown (`MODEL = <endpoint URL>`):
    looks it up right before the step's call. Inside the circuit breaker, so a step whose
    circuit is open is skipped without the lookup."""

    def __init__(self, inner: Runnable, client: "LLMClient"):
        self.inner = inner
        self.client = client

    def invoke(self, input, config=None, **kwargs):
        raise NotImplementedError("LLM chain steps are called asynchronously only.")

    async def ainvoke(self, input, config=None, **kwargs):
        await self.client._retry_model_discovery()
        return await self.inner.ainvoke(input, config, **kwargs)

    async def astream(self, input, config=None, **kwargs):
        await self.client._retry_model_discovery()
        async with aclosing(self.inner.astream(input, config, **kwargs)) as stream:
            async for chunk in stream:
                yield chunk


class _StepTracker(AsyncCallbackHandler):
    """Records which chain step answered and which failed, from LangChain callbacks."""

    def __init__(self, task: str, on_failure=None):
        self.task = task
        self.current: Optional[str] = None
        self.failed: list = []
        # Called with the step name whenever a step fails or is skipped.
        self.on_failure = on_failure

    async def on_chat_model_start(self, serialized, messages, *, metadata=None, **kwargs):
        self.current = (metadata or {}).get(STEP_KEY) or self.current

    async def on_llm_error(self, error, **kwargs):
        # The consumer stopped reading (client disconnect, output guard, timeout): not a
        # provider failure, so nothing is recorded and no fallback endpoint is woken.
        if isinstance(error, (asyncio.CancelledError, GeneratorExit)):
            return
        if self.current:
            self.failed.append((self.current, type(error).__name__))
            logger.warning("LLM step failed: task=%s step=%s error_type=%s error=%s",
                           self.task, self.current, type(error).__name__, error)
            if self.on_failure:
                self.on_failure(self.current)
            self.current = None

    def served_by(self) -> Optional[str]:
        """The step that answered; None before an answer or when every step failed."""
        if self.current and not (self.failed and self.failed[-1][0] == self.current):
            return self.current
        return None

    def skipped(self, step: str) -> None:
        """A step whose circuit is open was skipped without a request."""
        self.failed.append((step, "CircuitOpen"))
        logger.info("LLM step skipped: task=%s step=%s circuit open", self.task, step)
        if self.on_failure:
            self.on_failure(step)

    def failed_steps(self) -> str:
        return ",".join(f"{step}:{error}" for step, error in self.failed) or "-"


class LLMClient:
    """A single configured LLM endpoint (reusable across modules), optionally with
    fallback clients tried in order when it fails (LangChain with_fallbacks)."""

    # Class defaults, so instances made without __init__ (test doubles) behave as single clients.
    profile: Optional[str] = None
    fallbacks: tuple = ()
    breakers = None
    wake_early = False
    endpoint_name: Optional[str] = None

    _needs_model_discovery = False

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        max_tokens: int,
        temperature: float,
        inference_provider: Optional[str] = None,
        organization: Optional[str] = None,
        azure_endpoint: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        auth_config: Optional[dict] = None,
        streaming: bool = True,
        task: Optional[str] = None,
        chat_template_kwargs: Optional[dict] = None,
        chat_model_kwargs: Optional[dict] = None,
        profile: Optional[str] = None,
        fallbacks: Optional[list] = None,
        breakers=None,
        wake_early: bool = False,
        scale_up_timeout_s: Optional[int] = None,
        endpoint_name: Optional[str] = None,
    ):
        # Without an endpoint, ChatOpenAI defaults to api.openai.com and would send the Azure key there.
        if provider == "azure" and not _is_http_url(azure_endpoint):
            raise ValueError(f"provider 'azure' requires azure_endpoint to be an http(s) URL, got {azure_endpoint!r}.")
        if endpoint_url:
            if provider != "huggingface":
                raise ValueError(f"endpoint_url is only used with provider 'huggingface', got provider {provider!r}.")
            if not _is_http_url(endpoint_url):
                raise ValueError(f"endpoint_url must be an http(s) URL, got {endpoint_url!r}.")
            if _is_http_url(model):
                raise ValueError("With endpoint_url set, model must be the endpoint's served model name "
                                 f"(e.g. Qwen/Qwen3.8-27B), not a URL: got {model!r}.")
        if (wake_early or scale_up_timeout_s) and not (provider == "huggingface" and endpoint_url):
            raise ValueError("wake_early and scale_up_timeout_s are only used with a dedicated "
                             "endpoint (provider 'huggingface' with endpoint_url).")
        if endpoint_name and not wake_early:
            raise ValueError("endpoint_name is only used with wake_early = true: /health/deep "
                             "reads that endpoint's state instead of calling it.")
        if endpoint_name and len([p for p in endpoint_name.split("/") if p]) != 2:
            raise ValueError(f"endpoint_name must be <namespace>/<name> (e.g. my-org/qwen-endpoint), "
                             f"got {endpoint_name!r}.")
        if chat_template_kwargs and provider not in CHAT_TEMPLATE_KWARGS_PROVIDERS:
            raise ValueError(
                f"chat_template_kwargs is not supported for provider {provider!r} "
                f"(supported: {sorted(CHAT_TEMPLATE_KWARGS_PROVIDERS)})."
            )
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.inference_provider = inference_provider
        self.organization = organization
        self.azure_endpoint = azure_endpoint
        self.endpoint_url = endpoint_url or None
        self.streaming = streaming
        # Task name (generation, query_rewrite, ...) shown in LLM log lines.
        self.task = task or "-"
        # Name of the [llm.<name>] profile this client was built from; None for legacy keys.
        self.profile = profile
        # Extra chat-template variables (e.g. {"enable_thinking": false}); None = send nothing.
        self.chat_template_kwargs = chat_template_kwargs or None
        # Any constructor argument of the provider's LangChain chat class
        # (e.g. {"reasoning_effort": "none"}); merged last, so it wins.
        self.chat_model_kwargs = chat_model_kwargs or None
        # LLMClients tried in order when this one fails (FALLBACK_PROFILES); () = no chain.
        self.fallbacks = tuple(fallbacks or ())
        # Circuit-breaker factory (breaker.py) shared by the chain's steps; None = no breakers.
        self.breakers = breakers
        # Scale-to-zero endpoint: woken in the background as soon as an earlier chain step
        # fails, and requests ask the HF proxy to hold them while it starts.
        self.wake_early = bool(wake_early)
        self.scale_up_timeout_s = scale_up_timeout_s
        # HF Inference Endpoint <namespace>/<name>: health checks read its state, never call it.
        self.endpoint_name = endpoint_name or None

        # Resolve auth from the provider's env var unless explicitly supplied.
        self.auth_config = auth_config if auth_config is not None else get_auth_for_generator(provider)

        self.chat_model: BaseChatModel = self._build_chat_model()
        logger.info(f"LLMClient initialized with provider: {self.provider}, model: {self.model}")

    def _build_chat_model(self) -> BaseChatModel:
        """Build the provider's LangChain chat class through init_chat_model."""
        user_kwargs = dict(self.chat_model_kwargs or {})
        model_keys = sorted({"model", "model_name"}.intersection(user_kwargs))
        if model_keys:
            raise ValueError(
                f"CHAT_MODEL_KWARGS cannot set {', '.join(model_keys)}. "
                "Select the model using MODEL or the task's model setting."
            )

        model, lc_provider, kwargs = self._chat_model_args()
        kwargs = {"temperature": self.temperature, "streaming": self.streaming, **kwargs}
        kwargs.setdefault("max_tokens", self.max_tokens)

        # Sent in the request body only when configured, so unset = unchanged requests.
        extra_body = dict(kwargs.pop("extra_body", None) or {})
        if self.chat_template_kwargs:
            extra_body["chat_template_kwargs"] = self.chat_template_kwargs
        extra_body.update(user_kwargs.pop("extra_body", None) or {})
        if self.provider == "azure":
            token_limit = user_kwargs.pop("max_tokens", None)
            if token_limit is None:
                token_limit = self.max_tokens
            extra_body.setdefault("max_tokens", token_limit)
        if extra_body:
            kwargs["extra_body"] = extra_body
        kwargs.update(user_kwargs)

        return init_chat_model(model, model_provider=lc_provider, **kwargs)

    def _chat_model_args(self) -> tuple:
        """(model, init_chat_model provider, connection kwargs) for self.provider."""
        api_key = self.auth_config["api_key"]
        if self.provider == "openai":
            return self.model, "openai", {"openai_api_key": api_key}
        if self.provider == "anthropic":
            return self.model, "anthropic", {"anthropic_api_key": api_key}
        if self.provider == "cohere":
            return self.model, "cohere", {"cohere_api_key": api_key}
        if self.provider == "mistralai":
            return self.model, "mistralai", {"mistral_api_key": api_key}
        if self.provider == "azure":
            # Azure AI Foundry reads max_tokens from the body; the top-level field is not sent.
            return self.model, "openai", {
                "openai_api_key": api_key, "base_url": self.azure_endpoint,
                "max_tokens": None,
                "use_responses_api": False,
            }
        if self.provider == "huggingface_router":
            return self._hf_router_args()
        if self.provider == "huggingface":
            return self._hf_endpoint_args()
        raise ValueError(f"Unsupported provider: {self.provider}")

    def _hf_router_args(self) -> tuple:
        """Hosted models through the HF router; `:provider` in the model name picks the provider."""
        model = self.model
        if self.inference_provider and self.inference_provider != "auto" and ":" not in model:
            model = f"{model}:{self.inference_provider}"
        return model, "openai", {
            "openai_api_key": self.auth_config["api_key"],
            "base_url": HF_ROUTER_URL,
            "default_headers": {"X-HF-Bill-To": self.organization} if self.organization else {},
            "use_responses_api": False,
        }

    def _hf_endpoint_args(self) -> tuple:
        """Dedicated endpoints (HF Inference Endpoints, vLLM, TGI) via `<url>/v1`.

        A hosted model ID (no endpoint URL) is sent through the HF router instead.
        """
        if self.endpoint_url:
            url, model = self.endpoint_url, self.model
        elif _is_http_url(self.model):
            # The served name is looked up later (startup check or first request), so
            # building the client never waits on a sleeping endpoint. "tgi" until then.
            url, model = self.model, "tgi"
            self._needs_model_discovery = True
        else:
            logger.warning(
                "provider 'huggingface' with a hosted model ID (%s) is deprecated: use provider "
                "'huggingface_router' and put the provider after the model name (e.g. "
                "%s:novita, or :fastest). Sending this request through the HF router.",
                self.model, self.model,
            )
            return self._hf_router_args()
        logger.info("Using dedicated endpoint %s with model %s", url, model)
        args = {
            "openai_api_key": self.auth_config["api_key"],
            "base_url": _openai_base_url(url),
            "use_responses_api": False,
        }
        if self.scale_up_timeout_s:
            # HF Inference Endpoints: hold the request while a scaled-to-zero endpoint starts.
            args["default_headers"] = {"X-Scale-Up-Timeout": str(self.scale_up_timeout_s)}
        return model, "openai", args

    # --- Inference calls -----------------------------------------------------

    @property
    def step_name(self) -> str:
        return self.profile or "primary"

    @property
    def circuit_name(self) -> str:
        """Share breaker state by profile name or by legacy task."""
        if self.profile:
            return f"profile:{self.profile}"
        return f"legacy:{self.task}.primary"

    def _runnable(self, tracker: _StepTracker):
        """The primary chained with its fallbacks, each step inside its circuit breaker
        (built per call, so a replaced chat_model is picked up)."""
        steps = []
        for client in [self, *self.fallbacks]:
            step = client.chat_model.with_config(metadata={STEP_KEY: client.step_name},
                                                 run_name=client.step_name)
            if client._needs_model_discovery:
                step = _LookupServedModel(step, client)
            if self.breakers is not None:
                from .breaker import BreakerStep
                step = BreakerStep(step, client.step_name, client.circuit_name, self.breakers,
                                   on_skip=tracker.skipped)
            steps.append(step)
        return steps[0].with_fallbacks(steps[1:])

    def _wake_fallbacks(self, failed_step: str) -> None:
        """A step failed: wake every later wake_early step in the background, at most once
        per breaker cooldown per endpoint, without delaying this request."""
        cooldown = getattr(self.breakers, "default_ttl", None) or 300
        now = time.monotonic()
        for client in self.fallbacks:
            last = _last_wake.get(client.circuit_name)
            if (not client.wake_early or client.step_name == failed_step
                    or (last is not None and now - last < cooldown)):
                continue
            _last_wake[client.circuit_name] = now
            task = asyncio.get_running_loop().create_task(client._wake(failed_step))
            _wake_tasks.add(task)
            task.add_done_callback(_wake_tasks.discard)

    async def _wake(self, failed_step: str) -> None:
        url = f"{_openai_base_url(self.endpoint_url)}/models"
        logger.info("LLM wake-up sent: task=%s step=%s after step=%s failed", self.task,
                    self.step_name, failed_step)
        result = await _send_wake(url, self.auth_config["api_key"])
        logger.info("LLM wake-up answered: step=%s result=%s", self.step_name, result)

    def _start(self):
        """(runnable, call kwargs, tracker) for one call; without a chain the chat model
        is called exactly as before and tracker is None."""
        if not self.fallbacks:
            return self.chat_model, {}, None
        tracker = _StepTracker(self.task, on_failure=self._wake_fallbacks)
        return self._runnable(tracker), {"config": {"callbacks": [tracker]}}, tracker

    def _served(self, tracker) -> "LLMClient":
        """The client whose step answered (self without a chain)."""
        if tracker is None:
            return self
        return next((c for c in [self, *self.fallbacks] if c.step_name == tracker.served_by()), self)

    @staticmethod
    def _chain_fields(tracker) -> str:
        if tracker is None:
            return ""
        return f" served_by={tracker.served_by() or '-'} failed_steps={tracker.failed_steps()}"

    def _check_answer(self, answer_start: str, output_chars: int, finish_reason) -> None:
        """Warn about answers that point at a reasoning misconfiguration."""
        if output_chars == 0 and finish_reason == "length":
            logger.warning(
                "LLM returned an empty answer because it hit max_tokens: task=%s provider=%s "
                "model=%s max_tokens=%s. A reasoning model may have used up the budget: raise "
                "MAX_TOKENS or turn reasoning down via CHAT_MODEL_KWARGS "
                "(e.g. {\"reasoning_effort\": \"none\"}).",
                self.task, self.provider, self.model, self.max_tokens,
            )
        if answer_start.lstrip().startswith("<think>"):
            logger.warning(
                "LLM answer starts with <think>: task=%s provider=%s model=%s. The model's "
                "reasoning is reaching the answer; on a self-hosted vLLM/SGLang server, set "
                "--reasoning-parser, or turn reasoning off via CHAT_MODEL_KWARGS.",
                self.task, self.provider, self.model,
            )

    def set_served_model(self, served_model: str) -> None:
        """Use the model name a `MODEL = <endpoint URL>` endpoint reported it serves."""
        self.chat_model.model_name = served_model
        self._needs_model_discovery = False
        logger.info("LLM served model found: task=%s endpoint=%s model=%s",
                    self.task, self.model, served_model)

    async def _retry_model_discovery(self) -> None:
        if not self._needs_model_discovery:
            return

        served_model = await asyncio.to_thread(
            _served_model_name, self.model, self.auth_config["api_key"]
        )
        if served_model is not None:
            self.set_served_model(served_model)

    async def ainvoke(self, messages: list) -> str:
        """Provider-agnostic LLM call using LangChain (non-streaming)."""
        llm_started = time.perf_counter()
        runnable, call_kwargs, tracker = self._start()
        try:
            if tracker is None:  # in a chain, each step looks up its own name
                await self._retry_model_discovery()
            logger.debug("Calling LLM without streaming")
            response = await runnable.ainvoke(messages, **call_kwargs)
            served = self._served(tracker)
            # .text joins text parts of list content (e.g. Mistral thinking blocks).
            answer = response.text.strip()
            served._check_answer(answer[:32], len(answer),
                                 (response.response_metadata or {}).get("finish_reason"))
            logger.info(
                "LLM call completed: task=%s streaming=False duration_s=%.3f "
                "provider=%s inference_provider=%s model=%s output_chars=%s%s",
                self.task,
                time.perf_counter() - llm_started,
                served.provider,
                served.inference_provider or "-",
                served.model,
                len(answer),
                self._chain_fields(tracker),
            )
            return answer
        except Exception as e:
            logger.exception(
                "LLM call failed: task=%s streaming=False duration_s=%.3f "
                "provider=%s inference_provider=%s model=%s "
                "error_type=%s error=%s%s",
                self.task,
                time.perf_counter() - llm_started,
                self.provider,
                self.inference_provider or "-",
                self.model,
                type(e).__name__,
                e,
                self._chain_fields(tracker),
            )
            raise

    async def astream(self, messages: list) -> AsyncGenerator[str, None]:
        """Provider-agnostic streaming LLM call using LangChain.

        Errors are logged and re-raised, like ainvoke(); the caller decides
        what the user sees. With fallbacks, the next step is tried only if a
        step fails before its first chunk, so an answer never mixes models.
        """
        llm_started = time.perf_counter()
        runnable, call_kwargs, tracker = self._start()
        served = self
        output_chars = 0
        # Time to the first content chunk: separates a slow start (queueing,
        # prompt processing) from slow token output. "-" if none arrived.
        first_chunk_s = "-"
        # Start of the answer and the final finish_reason, for _check_answer().
        answer_start = ""
        finish_reason = None
        try:
            if tracker is None:  # in a chain, each step looks up its own name
                await self._retry_model_discovery()
            logger.debug("Calling LLM with streaming")
            async for chunk in runnable.astream(messages, **call_kwargs):
                finish_reason = (chunk.response_metadata or {}).get("finish_reason") or finish_reason
                text = chunk.text
                if text:
                    if output_chars == 0:
                        first_chunk_s = "%.3f" % (time.perf_counter() - llm_started)
                        served = self._served(tracker)
                    output_chars += len(text)
                    if len(answer_start) < 32:
                        answer_start += text
                    yield text
            served = self._served(tracker)
            served._check_answer(answer_start, output_chars, finish_reason)

            logger.info(
                "LLM call completed: task=%s streaming=True duration_s=%.3f "
                "first_chunk_s=%s provider=%s inference_provider=%s model=%s "
                "output_chars=%s%s",
                self.task,
                time.perf_counter() - llm_started,
                first_chunk_s,
                served.provider,
                served.inference_provider or "-",
                served.model,
                output_chars,
                self._chain_fields(tracker),
            )
        except (GeneratorExit, asyncio.CancelledError) as e:
            # The consumer stopped reading: client disconnect, output guard
            # block, or cancellation.
            reason = (
                "cancelled"
                if isinstance(e, asyncio.CancelledError)
                else "consumer_closed"
            )
            logger.info(
                "LLM streaming ended early: task=%s reason=%s duration_s=%.3f "
                "first_chunk_s=%s provider=%s inference_provider=%s model=%s "
                "output_chars=%s%s",
                self.task,
                reason,
                time.perf_counter() - llm_started,
                first_chunk_s,
                served.provider,
                served.inference_provider or "-",
                served.model,
                output_chars,
                self._chain_fields(tracker),
            )
            raise
        except Exception as e:
            logger.exception(
                "LLM streaming failed: task=%s duration_s=%.3f "
                "first_chunk_s=%s provider=%s inference_provider=%s model=%s "
                "output_chars=%s error_type=%s error=%s%s",
                self.task,
                time.perf_counter() - llm_started,
                first_chunk_s,
                served.provider,
                served.inference_provider or "-",
                served.model,
                output_chars,
                type(e).__name__,
                e,
                self._chain_fields(tracker),
            )
            raise

    # Backward-compatible aliases (legacy call sites / test doubles use these names).
    async def _call_llm(self, messages: list) -> str:
        return await self.ainvoke(messages)

    async def _call_llm_streaming(self, messages: list) -> AsyncGenerator[str, None]:
        async for chunk in self.astream(messages):
            yield chunk


# --- Per-task LLMClient setup
# Each task uses an independent LLM config with no fallback.

# Lookup table to pull the correct module config
TASK_CONFIG = {
    "generation":        ("generator",        "",     "GENERATOR_"),
    "filter_extraction": ("metadata_filters", "llm_", "FILTER_EXTRACTION_LLM_"),
    "query_rewrite":     ("query_rewriter",   "llm_", "QUERY_REWRITE_LLM_"),
    "input_guard":       ("input_guard",      "llm_", "INPUT_GUARD_LLM_"),
    "output_classification":      ("output_guard",     "llm_", "OUTPUT_CLASSIFICATION_LLM_"),
}

# Only "generation" is ever driven via astream() for token-by-token UI output. Every other
# task calls ainvoke() for a single short response — but LangChain chat models still open a
# streaming SSE connection internally under streaming=True even for ainvoke(), which is what
# let an external asyncio.wait_for timeout (input/output guard) cancel mid-stream and risk
# leaking the underlying httpx connection. See PR25.md Finding #2.
STREAMING_TASKS = {"generation"}

# LLMClient params
_FIELDS = {
    "provider":           ("provider",           None, True),
    "model":              ("model",              None, True),
    "max_tokens":         ("max_tokens",         512,  False),
    "temperature":        ("temperature",        0.1,  False),
    "inference_provider": ("inference_provider", None, False),
    "organization":       ("organization",       None, False),
    "azure_endpoint":     ("azure_endpoint",     None, False),
    "endpoint_url":       ("endpoint_url",       None, False),
    "chat_template_kwargs": ("chat_template_kwargs", None, False),
    "chat_model_kwargs":  ("chat_model_kwargs",  None, False),
    "profile":            ("profile",            None, False),
    "fallback_profiles":  ("fallback_profiles",  None, False),
}


def _resolve(config, section, option, env_var, fallback, required):
    """env var > [section] option > fallback (or error when required and absent)."""
    env_value = os.getenv(env_var)
    if env_value is not None:
        return env_value
    if config.has_section(section) and config.has_option(section, option):
        return config.get(section, option)
    if required:
        raise ValueError(
            f"LLM config missing: [{section}] {option} (or env {env_var}) is required. "
            f"Each task declares its own provider/model — there is no fallback to [generator]."
        )
    return fallback


# Task keys that only say how to reach a model; ignored when the task names a profile.
_CONNECTION_FIELDS = ("provider", "model", "inference_provider", "organization",
                      "azure_endpoint", "endpoint_url")


def _merge_chat_model_kwargs(base: Optional[dict], override: Optional[dict]) -> Optional[dict]:
    """Task CHAT_MODEL_KWARGS over the profile's; extra_body dicts are merged too."""
    if not base or not override:
        return override or base or None
    merged = {**base, **override}
    if isinstance(base.get("extra_body"), dict) and isinstance(override.get("extra_body"), dict):
        merged["extra_body"] = {**base["extra_body"], **override["extra_body"]}
    return merged


def _profile_connection(config, name: str) -> tuple:
    """(connection fields, chat_model_kwargs, chat_template_kwargs, api_key_env) of a profile."""
    from .profiles import PROFILE_SECTION_PREFIX, load_profile
    profile = load_profile(config, name)
    where = f"[{PROFILE_SECTION_PREFIX}{name}]"
    resolved = {field: profile.get(field) for field in _CONNECTION_FIELDS}
    # Profiles have one URL key, endpoint_url; for azure it is the resource URL.
    if resolved["endpoint_url"] and resolved["provider"] not in ("huggingface", "azure"):
        raise ValueError(f"LLM profile {where}: endpoint_url is only used with provider "
                         f"'huggingface' or 'azure', got provider {resolved['provider']!r}.")
    if resolved["provider"] == "azure":
        resolved["azure_endpoint"] = resolved.pop("endpoint_url")
        resolved["endpoint_url"] = None
    kwargs = _parse_json_object(profile["chat_model_kwargs"],
                                f"{where} chat_model_kwargs", '{"reasoning_effort": "none"}')
    template = _parse_json_object(profile["chat_template_kwargs"],
                                  f"{where} chat_template_kwargs", '{"enable_thinking": false}')
    resolved["wake_early"] = _profile_bool(profile["wake_early"], f"{where} wake_early")
    resolved["scale_up_timeout_s"] = _profile_seconds(profile["scale_up_timeout_s"],
                                                      f"{where} scale_up_timeout_s")
    resolved["endpoint_name"] = profile["endpoint_name"]
    return resolved, kwargs, template, profile["api_key_env"]


def _profile_bool(value: Optional[str], where: str) -> bool:
    if value is None:
        return False
    states = {"true": True, "yes": True, "on": True, "1": True,
              "false": False, "no": False, "off": False, "0": False}
    if value.lower() not in states:
        raise ValueError(f"LLM config: {where} must be true or false, got {value!r}.")
    return states[value.lower()]


def _profile_seconds(value: Optional[str], where: str) -> Optional[int]:
    if value is None:
        return None
    try:
        seconds = int(value)
    except ValueError:
        seconds = 0
    if seconds < 1:
        raise ValueError(f"LLM config: {where} must be a positive number of seconds, got {value!r}.")
    return seconds


def _split_names(value: Optional[str]) -> list:
    return [name.strip() for name in (value or "").split(",") if name.strip()]


def build_llm_client(config, task: str) -> "LLMClient":
    """Build the self-contained LLMClient for a single task.

    The task either names a profile (`PROFILE` / `llm_profile`, an `[llm.<name>]` section)
    or declares provider/model itself (legacy keys). Raises if neither is set.
    `FALLBACK_PROFILES` / `llm_fallback_profiles` (comma-separated profile names) adds
    clients tried in order when the task's model fails.
    """
    if task not in TASK_CONFIG:
        raise ValueError(f"build_llm_client: unknown task {task!r}; known tasks: {list(TASK_CONFIG)}")

    section, key_prefix, env_prefix = TASK_CONFIG[task]

    def task_value(option, fallback=None, required=False):
        return _resolve(config, section, key_prefix + option, env_prefix + option.upper(),
                        fallback, required)

    def task_key(option):
        return f"[{section}] {key_prefix}{option} (or env {env_prefix}{option.upper()})"

    # Task tuning, applied to the task's model and to each fallback.
    max_tokens = int(task_value("max_tokens", 512))
    temperature = float(task_value("temperature", 0.1))
    task_kwargs = _parse_json_object(task_value("chat_model_kwargs"), task_key("chat_model_kwargs"),
                                     '{"reasoning_effort": "none"}')
    task_template = _parse_json_object(task_value("chat_template_kwargs"),
                                       task_key("chat_template_kwargs"), '{"enable_thinking": false}')

    def make_client(profile_name, resolved, profile_kwargs, profile_template, api_key_env,
                    fallbacks=None, breakers=None):
        where = f"[llm.{profile_name}]" if profile_name else None
        resolved = {
            **resolved, "max_tokens": max_tokens, "temperature": temperature,
            "chat_model_kwargs": _merge_chat_model_kwargs(profile_kwargs, task_kwargs),
            "chat_template_kwargs": task_template or profile_template,
        }
        if resolved["provider"] == "azure" and not _is_http_url(resolved["azure_endpoint"]):
            key = f"{where} endpoint_url" if profile_name else task_key("azure_endpoint")
            raise ValueError(
                f"LLM config: {key} must be an http(s) URL when provider = azure, "
                f"got {resolved['azure_endpoint']!r}."
            )
        # Resolve auth eagerly so a misconfigured task provider fails fast at construction.
        try:
            auth_config = get_auth_for_generator(resolved["provider"], api_key_env)
        except RuntimeError as e:
            # Name the task and profile, not the env var (CodeQL flags key-named values).
            raise RuntimeError(f"LLM config for task '{task}'"
                               + (f", profile {where}" if where else "") + f": {e}") from e
        logger.info(
            f"LLM client for task '{task}': "
            + (f"profile={profile_name}, " if profile_name else "")
            + f"provider={resolved['provider']}, model={resolved['model']}"
            + (f", chat_template_kwargs={resolved['chat_template_kwargs']}" if resolved["chat_template_kwargs"] else "")
            + (f", chat_model_kwargs={sorted(resolved['chat_model_kwargs'])}" if resolved["chat_model_kwargs"] else "")
        )
        try:
            client = LLMClient(auth_config=auth_config, streaming=(task in STREAMING_TASKS), task=task,
                               profile=profile_name, fallbacks=fallbacks, breakers=breakers, **resolved)
        except ValueError as e:
            if profile_name:
                raise ValueError(f"LLM profile {where}: {e}") from e
            raise
        from .startup_checks import check_llm_client  # imports this module
        check_llm_client(client)
        return client

    profile_name = (task_value("profile") or "").strip() or None
    fallback_names = _split_names(task_value("fallback_profiles"))
    if profile_name is None and "primary" in fallback_names:
        raise ValueError(
            f"LLM config: {task_key('fallback_profiles')} includes 'primary', "
            "which is reserved for the legacy task's main model. "
            "Rename the fallback profile."
        )
    if profile_name in fallback_names or len(set(fallback_names)) != len(fallback_names):
        raise ValueError(f"LLM config: {task_key('fallback_profiles')} lists a profile twice "
                         f"or repeats the task's own profile: {fallback_names}.")
    fallbacks = [make_client(name, *_profile_connection(config, name)) for name in fallback_names]
    breakers = None
    if fallbacks:
        from .breaker import breaker_factory, breaker_settings
        breakers = breaker_factory(*breaker_settings(config))

    if profile_name:
        ignored = [o for o in _CONNECTION_FIELDS if task_value(o) is not None]
        if ignored:
            logger.info("LLM task '%s' uses profile '%s'; its own %s keys are ignored.",
                        task, profile_name, ", ".join(key_prefix + o for o in ignored))
        client = make_client(profile_name, *_profile_connection(config, profile_name),
                             fallbacks=fallbacks, breakers=breakers)
    else:
        resolved = {field: task_value(option, fallback, required)
                    for field, (option, fallback, required) in _FIELDS.items()
                    if field in _CONNECTION_FIELDS}
        client = make_client(None, resolved, None, None, None, fallbacks=fallbacks, breakers=breakers)
    if fallbacks:
        logger.info("LLM task '%s' fallback chain: %s", task,
                    " -> ".join(c.step_name for c in [client, *fallbacks]))
    return client


def build_llm_clients(config, tasks=None) -> dict:
    """Build clients for the given tasks (default: all). Build only ACTIVE tasks to avoid
    requiring config for disabled features."""
    tasks = tasks if tasks is not None else list(TASK_CONFIG)
    return {task: build_llm_client(config, task) for task in tasks}
