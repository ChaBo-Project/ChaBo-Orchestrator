"""
Deep health check behind /health/deep: whether each piece of this instance's
infrastructure is serving, one entry per component, no overall verdict (a dashboard
groups them).

Components, each with its own status (ok / error / not_checked / skipped) and latency:

- service: Qdrant (native: collection status + point count; Gradio: collection_info
  where the wrapper provides it), the embedding and reranker
  endpoints (one real call each; reranker skipped when disabled), guard classifier
  endpoints (GET /v1/models, no generation).
- llm: each LLM profile once, however many tasks use it: one real call to its API with
  a tiny max_tokens, made on its own chat model, outside the fallback chain and its
  circuit breakers, so a check never opens a circuit or wakes a fallback. A `wake_early`
  endpoint (scale-to-zero) is never called: its state is read through the HF Endpoints
  API (`endpoint_name` profile key). Shows which tasks use it and its circuit state.
- pipeline (opt-in, `test_query = true`): one real question through the RAG pipeline
  (process_query_streaming, the function every answer route uses), proving the pieces
  work together: error when retrieval fails or finds nothing, generation fails, a guard
  blocks it, or the answer is empty. It reads the outcome the pipeline records for
  request logging, not the answer text; a failed LLM call arrives as an error event.
  Real traffic: it costs one answer per check and counts toward circuit breakers like
  any request.
- api: each route this instance exposes, based on the services it uses. An API is
  unavailable when a required retrieval check fails or no generation step is usable.
  An eligible but unprobed generation step leaves availability unconfirmed if no
  eligible step passed. Other failures are listed under `failing`.

    [health]
    timeout_s = 10          # per check
    cache_s = 60            # reuse a result this long; protects the paid LLM calls
    llm_max_tokens = 1      # raise it if a reasoning setup rejects tiny limits
    test_query = false      # one real question through the pipeline per check
    test_query_question = What topics do your documents cover?
    test_query_timeout_s = 60
"""
import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import httpx
from langchain_core.messages import HumanMessage

from .build_info import build_info
from .utils import _acall_hf_endpoint

logger = logging.getLogger(__name__)

SECTION = "health"
NUMERIC_DEFAULTS = {"timeout_s": 10.0, "cache_s": 60.0, "llm_max_tokens": 1, "test_query_timeout_s": 60.0}
DEFAULT_TEST_QUESTION = "What topics do your documents cover?"

PROBE_TEXT = "health check"
TEST_QUERY = "pipeline.test_query"
# HF Inference Endpoint states that still serve a request (scaledToZero wakes on demand).
AVAILABLE_ENDPOINT_STATES = {"running", "scaledToZero", "initializing", "pending", "updating"}


def health_settings(config) -> dict:
    """[health] settings with defaults; numbers must be positive (cache_s may be 0)."""
    def raw(key):
        return config.get(SECTION, key, fallback=None) if config.has_section(SECTION) else None

    settings = {}
    for key, default in NUMERIC_DEFAULTS.items():
        value = raw(key)
        try:
            number = type(default)(value) if value not in (None, "") else default
        except ValueError:
            number = -1
        if number < 0 or (number == 0 and key != "cache_s"):
            raise ValueError(f"[{SECTION}] {key} must be a positive number, got {value!r}.")
        settings[key] = number
    test_query = (raw("test_query") or "false").strip().lower()
    if test_query not in ("true", "false"):
        raise ValueError(f"[{SECTION}] test_query must be true or false, got {test_query!r}.")
    settings["test_query"] = test_query == "true"
    settings["test_query_question"] = (raw("test_query_question") or "").strip() or DEFAULT_TEST_QUESTION
    return settings


def _endpoint_state(endpoint_name: str, token: Optional[str]) -> str:
    """State of an HF Inference Endpoint (<namespace>/<name>) from the Endpoints API."""
    from huggingface_hub import get_inference_endpoint
    namespace, name = endpoint_name.split("/", 1)
    return get_inference_endpoint(name, namespace=namespace, token=token).status


def _error(e: BaseException) -> str:
    if isinstance(e, asyncio.TimeoutError):
        return "TimeoutError: no answer within the check timeout"
    return f"{type(e).__name__}: {e}"


def _llm_name(client) -> str:
    """A profile's name; a task without a profile gets its own entry."""
    return f"llm.{client.profile}" if client.profile else f"llm.legacy:{client.task}"


class HealthChecker:
    def __init__(self, *, retriever, llm_clients: Dict[str, Any], guard_endpoints: Dict[str, str],
                 hf_token: Optional[str], routes: List[str], compiled_graph=None,
                 timeout_s: float = 10.0, cache_s: float = 60.0, llm_max_tokens: int = 1,
                 test_query: bool = False, test_query_question: str = DEFAULT_TEST_QUESTION,
                 test_query_timeout_s: float = 60.0, blocklist=None,
                 blocklist_notice: str = "", classification_config=None):
        """routes: the answer routes this instance exposes (all run the RAG pipeline);
        compiled_graph: the RAG pipeline, needed only for the test query."""
        self.retriever = retriever
        self.llm_clients = {task: c for task, c in llm_clients.items() if c is not None}
        self.guard_endpoints = {name: url for name, url in guard_endpoints.items() if url}
        self.hf_token = hf_token
        self.routes = list(routes)
        self.compiled_graph = compiled_graph
        self.timeout_s = timeout_s
        self.cache_s = cache_s
        self.llm_max_tokens = llm_max_tokens
        self.test_query = test_query and compiled_graph is not None
        self.test_query_question = test_query_question
        self.test_query_timeout_s = test_query_timeout_s
        self.blocklist = blocklist
        self.blocklist_notice = blocklist_notice
        self.classification_config = classification_config
        self._cached: Optional[dict] = None
        self._cached_at = 0.0
        self._in_flight: Optional[asyncio.Task] = None

    async def run(self) -> dict:
        """Share an in-progress check, then reuse its result for the cache lifetime."""
        if self._cached is not None and time.monotonic() - self._cached_at < self.cache_s:
            return {**self._cached, "cached": True}

        task = self._in_flight
        if task is None or task.done():
            task = asyncio.create_task(self._refresh())
            self._in_flight = task
            shared = False
        else:
            shared = True

        # A caller disconnecting must not cancel the probe for other callers.
        result = await asyncio.shield(task)
        return {**result, "cached": shared}

    async def _refresh(self) -> dict:
        result = await self._check_all()
        self._cached, self._cached_at = result, time.monotonic()
        return result

    # --- running one check ---------------------------------------------------------

    async def _timed(self, name: str, kind: str, check, timeout_s: Optional[float] = None) -> dict:
        """Run `check()` (returns extra fields or None) under the timeout; never raises."""
        started = time.perf_counter()
        component = {"name": name, "kind": kind, "status": "ok"}
        try:
            component.update(await asyncio.wait_for(check(), timeout=timeout_s or self.timeout_s) or {})
        except Exception as e:
            component.update(status="error", error=_error(e))
            logger.warning("Health check failed: component=%s error=%s", name, component["error"])
        component["latency_ms"] = round((time.perf_counter() - started) * 1000)
        return component

    # --- services ------------------------------------------------------------------

    async def _qdrant(self) -> dict:
        r = self.retriever
        if r.qdrant_mode.lower() == "gradio":
            client = await asyncio.to_thread(r._get_qdrant_client)
            try:
                info = await asyncio.to_thread(client.predict, collection_name=r.qdrant_collection,
                                               api_name="/collection_info")
            except ValueError as exc:
                if str(exc).startswith("Cannot find a function with `api_name`: /collection_info."):
                    return {"status": "not_checked", "detail": {
                        "mode": "gradio", "collection_info": "not provided by this Space",
                    }}
                raise
            if isinstance(info, str):
                info = json.loads(info)
            if not isinstance(info, dict):
                raise ValueError("invalid Gradio collection_info response")
            if "error" in info:
                raise RuntimeError(info.get("message", info["error"]))
            points = info.get("points_count")
            return {"detail": {"mode": "gradio", **({"points": points} if points is not None else {})}}
        client = await r._aget_qdrant_client()
        info = await client.get_collection(r.qdrant_collection)
        status = getattr(info.status, "value", info.status)
        if status == "red":
            raise RuntimeError(f"collection {r.qdrant_collection} status is red")
        return {"detail": {"mode": "native", "collection_status": status, "points": info.points_count}}

    async def _embedding(self) -> None:
        vector = await _acall_hf_endpoint(self.retriever.embedding_endpoint_url, self.hf_token,
                                          {"inputs": PROBE_TEXT})
        if not vector or not vector[0]:
            raise RuntimeError("empty embedding")

    async def _reranker(self) -> None:
        ranked = await _acall_hf_endpoint(self.retriever.reranker_endpoint_url, self.hf_token,
                                          {"query": PROBE_TEXT, "texts": [PROBE_TEXT]})
        if not ranked:
            raise RuntimeError("empty rerank result")

    async def _guard_endpoint(self, url: str) -> None:
        headers = {"Authorization": f"Bearer {self.hf_token}"} if self.hf_token else {}
        async with httpx.AsyncClient(timeout=self.timeout_s) as http:
            response = await http.get(f"{url.rstrip('/')}/v1/models", headers=headers)
        response.raise_for_status()

    async def _services(self) -> List[dict]:
        checks = [self._timed("qdrant", "service", self._qdrant),
                  self._timed("embedding", "service", self._embedding)]
        if self.retriever.reranker_enabled:
            checks.append(self._timed("reranker", "service", self._reranker))
        for name, url in self.guard_endpoints.items():
            checks.append(self._timed(name, "service", lambda url=url: self._guard_endpoint(url)))
        services = list(await asyncio.gather(*checks))
        if not self.retriever.reranker_enabled:
            services.insert(2, {"name": "reranker", "kind": "service", "status": "skipped",
                                "detail": {"reason": "disabled"}})
        return services

    # --- LLM profiles ----------------------------------------------------------------

    async def _llm_call(self, client) -> dict:
        """A real call, or for a wake_early endpoint its state from the Endpoints API."""
        if client.wake_early:
            if not client.endpoint_name:
                return {"status": "not_checked",
                        "detail": {"reason": "wake_early endpoint without endpoint_name; never called"}}
            state = await asyncio.to_thread(_endpoint_state, client.endpoint_name,
                                            client.auth_config.get("api_key"))
            if state not in AVAILABLE_ENDPOINT_STATES:
                raise RuntimeError(f"endpoint {client.endpoint_name} is {state}")
            return {"checked_via": "endpoints_api", "detail": {"endpoint_state": state}}
        await client._retry_model_discovery()
        chat_model = client.chat_model
        configured_body = getattr(chat_model, "extra_body", None)
        probe_kwargs = {}
        if configured_body or client.provider == "azure":
            probe_kwargs["extra_body"] = {
                name: value for name, value in (configured_body or {}).items()
                if name not in ("max_tokens", "max_completion_tokens")
            }
        if client.provider == "azure":
            probe_kwargs["extra_body"]["max_tokens"] = self.llm_max_tokens
        else:
            probe_kwargs["max_tokens"] = self.llm_max_tokens
        await chat_model.bind(**probe_kwargs).ainvoke([HumanMessage(PROBE_TEXT)])
        return None

    @staticmethod
    async def _circuit_state(breakers, circuit_name: str) -> Optional[tuple[str, bool]]:
        """Read the recorded state and whether a call is allowed, without changing either."""
        if breakers is None:
            return None
        try:
            context = await breakers.uow.contexts.get(circuit_name)
        except Exception:
            return None
        if context is None:
            return "closed", True
        if context.state == "opened":
            # Match purgatory's cooldown check without entering the breaker.
            expired = context.opened_at is not None and time.time() > context.opened_at + context.ttl
            return context.state, expired
        return context.state, True

    async def _llm_profiles(self) -> List[dict]:
        profiles: Dict[str, dict] = {}  # name -> {client, used_by, breakers}
        for task, head in self.llm_clients.items():
            for role, client in zip(["primary"] + ["fallback"] * len(head.fallbacks), (head, *head.fallbacks)):
                entry = profiles.setdefault(_llm_name(client), {"client": client, "used_by": [], "breakers": None})
                entry["used_by"].append(f"{task} ({role})")
                entry["breakers"] = entry["breakers"] or head.breakers
        names = list(profiles)
        results = await asyncio.gather(*(
            self._timed(name, "llm", lambda c=profiles[name]["client"]: self._llm_call(c)) for name in names))
        for name, result in zip(names, results):
            client = profiles[name]["client"]
            result["provider"] = client.provider
            result["model"] = client.model
            result["used_by"] = profiles[name]["used_by"]
            circuit = await self._circuit_state(profiles[name]["breakers"], client.circuit_name)
            if circuit is not None:
                result["circuit"] = circuit[0]
        return list(results)

    # --- test query -------------------------------------------------------------------

    async def _run_test_query(self) -> dict:
        """Run one question through the guarded stream and read its logged outcome."""
        from .api.eval_route import EvalRenderer
        from .logging_setup import RequestLogState, generation_log_context
        from .orchestration.streaming import (
            consume_stream,
            make_output_classifier,
            make_output_filter,
            process_query_streaming,
        )

        class HealthRenderer(EvalRenderer):
            source_count = 0

            def sources(self, sources_collected) -> None:
                self.source_count = len(sources_collected)

        state = RequestLogState()
        renderer = HealthRenderer()
        output_filter = make_output_filter(self.blocklist, self.blocklist_notice)
        token = generation_log_context.set(state)
        try:
            async for _ in consume_stream(
                process_query_streaming(
                    self.compiled_graph, self.test_query_question, session_type="health"
                ),
                output_filter,
                make_output_classifier(self.classification_config),
                renderer,
            ):
                pass
        finally:
            generation_log_context.reset(token)

        if renderer.error_message is not None:
            raise RuntimeError(f"pipeline error: {renderer.error_message}")
        if state.blocked_by != "-":
            raise RuntimeError(f"blocked by {state.blocked_by}")
        if renderer.withheld or (output_filter is not None and output_filter.blocked):
            raise RuntimeError("blocked by output guard")

        text = "".join(renderer.parts).strip()
        if state.retrieval_outcome in ("failed", "empty"):
            raise RuntimeError(f"retrieval {state.retrieval_outcome}")
        if state.outcome != "succeeded":
            raise RuntimeError(f"generation {state.outcome}" + (f": {text[:200]}" if text else ""))
        if not text:
            raise RuntimeError("empty answer")
        return {"detail": {"question": self.test_query_question, "answer_chars": len(text),
                           "sources": renderer.source_count, "retrieval": state.retrieval_outcome,
                           "documents": state.documents}}

    # --- APIs --------------------------------------------------------------------------

    async def _apis(self, services: List[dict], llms: List[dict], test_query: Optional[dict]) -> List[dict]:
        by_name = {component["name"]: component["status"] for component in services + llms}
        if test_query is not None:
            by_name[TEST_QUERY] = test_query["status"]

        generation = self.llm_clients.get("generation")
        generation_statuses = set()
        blocked_generation = set()
        if generation is not None:
            for client in (generation, *generation.fallbacks):
                name = _llm_name(client)
                circuit = await self._circuit_state(generation.breakers, client.circuit_name)
                if circuit is not None and not circuit[1]:
                    blocked_generation.add(name)
                else:
                    generation_statuses.add(by_name[name])

        if "ok" in generation_statuses:
            generation_status = "ok"
        elif "not_checked" in generation_statuses:
            generation_status = "not_checked"
        else:
            generation_status = "error"

        default_corpus_checks = {"qdrant", "embedding", "reranker", TEST_QUERY}
        required_corpus_checks = {"qdrant", "embedding", TEST_QUERY}
        apis = []
        for route in self.routes:
            # Managed answers supply their own documents. The optional test query
            # uses the default corpus, so it only verifies routes that search it.
            managed = route == "/internal/v1/managed-answer"
            depends_on = [
                name for name, status in by_name.items()
                if status != "skipped" and (not managed or name not in default_corpus_checks)
            ]
            status = generation_status
            if any(name in required_corpus_checks and by_name[name] == "error" for name in depends_on):
                status = "error"
            failing = [
                name for name in depends_on if by_name[name] == "error" or name in blocked_generation
            ]
            api = {"name": f"api{route}", "kind": "api", "status": status, "depends_on": depends_on}
            if failing:
                api["failing"] = failing
            apis.append(api)
        return apis

    async def _check_all(self) -> dict:
        jobs = [self._services(), self._llm_profiles()]
        if self.test_query:
            jobs.append(self._timed(TEST_QUERY, "pipeline", self._run_test_query,
                                    timeout_s=self.test_query_timeout_s))
        services, llms, *rest = await asyncio.gather(*jobs)
        test_query = rest[0] if rest else None
        info = build_info()
        apis = await self._apis(services, llms, test_query)
        return {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "version": info.get("version"), "commit": info.get("commit"),
                "components": apis + services + llms
                              + ([test_query] if test_query else [])}
