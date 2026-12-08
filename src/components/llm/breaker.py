"""
Circuit breakers for LLM fallback chains (purgatory).

A single failed request only falls back for itself. After `failure_threshold`
consecutive failures, a profile's circuit opens: chains skip it at once, with no
request, for `cooldown_s`. Then one request tests it: success closes the circuit,
failure opens it again.

    [llm_fallback]
    failure_threshold = 3
    cooldown_s = 300

A step counts as failed when it errors before its first chunk (the same rule that
makes with_fallbacks move on) and as succeeded once that chunk arrives, so a client
disconnect mid-answer never counts. Breakers are per profile and shared by every
task using it; state lives in this process's memory.
"""
import asyncio
import logging
from contextlib import aclosing
from typing import Callable, Optional

from langchain_core.runnables import Runnable
from purgatory import AsyncCircuitBreakerFactory
from purgatory.domain.model import OpenedState

logger = logging.getLogger(__name__)

SECTION = "llm_fallback"
DEFAULT_FAILURE_THRESHOLD = 3
DEFAULT_COOLDOWN_S = 300

_factories: dict = {}

_TRANSITIONS = {
    "opened": "LLM circuit opened: step=%s failed repeatedly; skipped until its cooldown ends.",
    "half-opened": "LLM circuit half-open: step=%s cooldown ended; the next request tests it.",
    "closed": "LLM circuit closed: step=%s answers again.",
}


def _log_transition(name: str, event_type: str, event) -> None:
    if event_type == "state_changed" and event.state in _TRANSITIONS:
        logger.warning(_TRANSITIONS[event.state], name)


def breaker_settings(config) -> tuple:
    """(failure_threshold, cooldown_s) from [llm_fallback]; both must be positive."""
    settings = []
    for key, default in (("failure_threshold", DEFAULT_FAILURE_THRESHOLD),
                         ("cooldown_s", DEFAULT_COOLDOWN_S)):
        raw = config.get(SECTION, key, fallback=None) if config.has_section(SECTION) else None
        try:
            value = int(raw) if raw not in (None, "") else default
        except ValueError:
            value = 0
        if value < 1:
            raise ValueError(f"LLM config: [{SECTION}] {key} must be a positive integer, got {raw!r}.")
        settings.append(value)
    return tuple(settings)


def breaker_factory(failure_threshold: int, cooldown_s: int) -> AsyncCircuitBreakerFactory:
    """The process-wide breaker factory for these settings (one per process in practice)."""
    key = (failure_threshold, cooldown_s)
    if key not in _factories:
        # A cancelled request (client gone, timeout) says nothing about the model.
        factory = AsyncCircuitBreakerFactory(default_threshold=failure_threshold,
                                             default_ttl=cooldown_s, exclude=[asyncio.CancelledError])
        factory.add_listener(_log_transition)
        _factories[key] = factory
    return _factories[key]


class BreakerStep(Runnable):
    """One chain step run inside its circuit breaker; an open circuit raises OpenedState,
    which with_fallbacks treats as a failure and moves on, without a request."""

    def __init__(self, inner: Runnable, step: str, circuit: str, factory: AsyncCircuitBreakerFactory,
                 on_skip: Optional[Callable[[str], None]] = None):
        self.inner = inner
        self.step = step
        self.circuit = circuit
        self.factory = factory
        self.on_skip = on_skip

    def _skipped(self) -> None:
        if self.on_skip:
            self.on_skip(self.step)

    def invoke(self, input, config=None, **kwargs):
        raise NotImplementedError("LLM chain steps are called asynchronously only.")

    async def ainvoke(self, input, config=None, **kwargs):
        breaker = await self.factory.get_breaker(self.circuit)
        try:
            async with breaker:
                return await self.inner.ainvoke(input, config, **kwargs)
        except OpenedState:
            self._skipped()
            raise

    async def astream(self, input, config=None, **kwargs):
        breaker = await self.factory.get_breaker(self.circuit)
        async with aclosing(self.inner.astream(input, config, **kwargs)) as stream:
            try:
                async with breaker:
                    try:
                        first = await anext(stream)
                    except StopAsyncIteration:
                        return
            except OpenedState:
                self._skipped()
                raise

            yield first
            async for chunk in stream:
                yield chunk
