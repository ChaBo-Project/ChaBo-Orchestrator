"""
Deep health check behind /health/deep: whether each piece of this instance's
infrastructure is serving, one entry per component, no overall verdict (a dashboard
groups them).

Components, each with its own status (ok / error / not_checked / skipped) and latency:

- service: Qdrant (native: collection status + point count; gradio: the Space answers,
  plus collection_info where the wrapper provides it), the embedding and reranker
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
  request logging, not the answer text: a failed LLM call reaches the answer stream as
  "Error: ..." text, which the answer routes return with HTTP 200. Real traffic: it
  costs one answer per check and counts toward circuit breakers like any request.
- api: each route this instance exposes. Its status comes from what it uses: error when
  Qdrant, embedding, every generation profile or the test query fails (it cannot
  answer); other failures (reranker, guards, a fallback) are listed under `failing`.

    [health]
    timeout_s = 10          # per check
    cache_s = 60            # reuse a result this long; protects the paid LLM calls
    llm_max_tokens = 1      # raise it if a reasoning setup rejects tiny limits
    test_query = false      # one real question through the pipeline per check
    test_query_question = What topics do your documents cover?
    test_query_timeout_s = 60
"""
import asyncio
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
    return f"llm.{client.profile}" if client.profile else f"llm.{client.task}.primary"


class HealthChecker:
    def __init__(self, *, retriever, llm_clients: Dict[str, Any], guard_endpoints: Dict[str, str],
                 hf_token: Optional[str], routes: List[str], compiled_graph=None,
                 timeout_s: float = 10.0, cache_s: float = 60.0, llm_max_tokens: int = 1,
                 test_query: bool = False, test_query_question: str = DEFAULT_TEST_QUESTION,
                 test_query_timeout_s: float = 60.0):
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
        self._cached: Optional[dict] = None
        self._cached_at = 0.0
        self._lock = asyncio.Lock()

    async def run(self) -> dict:
        """The latest result, re-checked when older than cache_s; concurrent callers share a run."""
        async with self._lock:
            if self._cached is not None and time.monotonic() - self._cached_at < self.cache_s:
                return {**self._cached, "cached": True}
            result = await self._check_all()
            self._cached, self._cached_at = result, time.monotonic()
            return {**result, "cached": False}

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
            client = await asyncio.to_thread(r._get_qdrant_client)  # fetches the Space config
            try:
                info = await asyncio.to_thread(client.predict, collection_name=r.qdrant_collection,
                                               api_name="/collection_info")
            except ValueError as e:
                if "api_name" in str(e):  # older wrapper without collection_info: reachable is all we know
                    return {"detail": {"mode": "gradio", "collection_info": "not provided by this Space"}}
                raise
            if isinstance(info, dict) and "error" in info:
                raise RuntimeError(info.get("message", info["error"]))
            points = info.get("points_count") if isinstance(info, dict) else None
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
        await client.chat_model.bind(max_tokens=self.llm_max_tokens).ainvoke([HumanMessage(PROBE_TEXT)])
        return None

    @staticmethod
    async def _circuit_state(breakers, circuit_name: str) -> Optional[str]:
        """Breaker state, read without creating a breaker; None when not in any chain."""
        if breakers is None:
            return None
        try:
            context = await breakers.uow.contexts.get(circuit_name)
        except Exception:
            return None
        return context.state if context is not None else "closed"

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
                result["circuit"] = circuit
        return list(results)

    # --- test query -------------------------------------------------------------------

    async def _run_test_query(self) -> dict:
        """One question through the pipeline. Its outcome is read from the per-request log
        state the pipeline records (generation / retrieval outcome), not from the answer
        text: a failed LLM call reaches the stream as "Error: ..." answer text."""
        from .logging_setup import RequestLogState, generation_log_context
        from .orchestration.streaming import process_query_streaming  # imports the graph stack
        state = RequestLogState()
        token = generation_log_context.set(state)  # this task's own copy: other checks unaffected
        try:
            answer, sources = [], 0
            async for event in process_query_streaming(self.compiled_graph, self.test_query_question,
                                                       session_type="health"):
                if event["type"] == "error":
                    raise RuntimeError(f"pipeline error: {event['content']}")
                if event["type"] == "data":
                    answer.append(str(event["content"]))
                elif event["type"] == "sources":
                    sources = len(event["content"])
        finally:
            generation_log_context.reset(token)
        text = "".join(answer).strip()
        if state.blocked_by != "-":
            raise RuntimeError(f"blocked by {state.blocked_by}")
        if state.retrieval_outcome in ("failed", "empty"):
            raise RuntimeError(f"retrieval {state.retrieval_outcome}")
        if state.outcome != "succeeded":
            raise RuntimeError(f"generation {state.outcome}" + (f": {text[:200]}" if text else ""))
        if not text:
            raise RuntimeError("empty answer")
        return {"detail": {"question": self.test_query_question, "answer_chars": len(text),
                           "sources": sources, "retrieval": state.retrieval_outcome,
                           "documents": state.documents}}

    # --- APIs --------------------------------------------------------------------------

    def _apis(self, services: List[dict], llms: List[dict], test_query: Optional[dict]) -> List[dict]:
        by_name = {c["name"]: c for c in services}
        generation = self.llm_clients.get("generation")
        generation_steps = [_llm_name(c) for c in (generation, *generation.fallbacks)] if generation else []
        llm_status = {c["name"]: c["status"] for c in llms}
        if test_query is not None:
            by_name[TEST_QUERY] = test_query
        depends_on = [c["name"] for c in services if c["status"] != "skipped"] + generation_steps
        depends_on += [TEST_QUERY] if test_query is not None else []
        failing = [n for n in depends_on if (by_name.get(n) or {"status": llm_status.get(n)})["status"] == "error"]
        cannot_answer = (any(by_name[n]["status"] == "error" for n in ("qdrant", "embedding"))
                         or not any(llm_status.get(n) == "ok" for n in generation_steps)
                         or (test_query is not None and test_query["status"] == "error"))
        apis = []
        for route in self.routes:
            api = {"name": f"api{route}", "kind": "api", "status": "error" if cannot_answer else "ok",
                   "depends_on": depends_on}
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
        return {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "version": info.get("version"), "commit": info.get("commit"),
                "components": self._apis(services, llms, test_query) + services + llms
                              + ([test_query] if test_query else [])}
