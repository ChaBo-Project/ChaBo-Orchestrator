"""/health/deep (internal): per-component health of this instance, see components/health.py."""
import secrets
from typing import Optional

from fastapi import APIRouter, Header, HTTPException


def build_health_router(checker, *, key: Optional[str]) -> APIRouter:
    """404 (not 401) when the key is unset or the token is missing or wrong, like
    /eval-query: the check makes paid LLM calls."""
    router = APIRouter()

    @router.get("/health/deep", include_in_schema=False)
    async def health_deep(x_health_token: Optional[str] = Header(default=None)):
        if not key or not x_health_token or not secrets.compare_digest(
            x_health_token.encode(), key.encode()
        ):
            raise HTTPException(status_code=404)
        return await checker.run()

    return router
