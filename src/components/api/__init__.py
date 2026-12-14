"""
HTTP surfaces that are not the legacy LangServe routes.

  openai_compat.py   /v1/chat/completions and /v1/models
  eval_route.py      /eval-query (internal, only when EVAL_API_KEY is set)
  health_route.py    /health/deep (internal, 404 unless HEALTH_API_KEY is set)
"""
from .eval_route import build_eval_router
from .health_route import build_health_router
from .openai_compat import build_openai_router

__all__ = ["build_eval_router", "build_health_router", "build_openai_router"]
