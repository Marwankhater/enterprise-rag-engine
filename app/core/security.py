"""API key authentication, per-principal rate limiting, and the seam that decides what may be read.

Authentication and the read rule both come from the configured AccessPolicy, so a host project
that has its own identity or permission system replaces this module's default rather than editing
it. Rate limiting stays here: it is about load, not about who may see what.
"""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import APIKeyHeader
from redis.asyncio import Redis

from app.core.config import AccessLevel, Principal, Settings, get_settings
from app.core.observability import principal_var
from app.seams.base import AccessPolicy
from app.seams.defaults import ApiKeyAccessPolicy

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def default_access_policy(settings: Settings | None = None) -> AccessPolicy:
    return ApiKeyAccessPolicy(settings or get_settings())


def authenticate(raw_key: str | None, settings: Settings, policy: AccessPolicy | None = None) -> Principal:
    if not raw_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing X-API-Key header")
    principal = (policy or default_access_policy(settings)).authenticate(raw_key)
    if principal is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid API key")
    return principal


def policy_for(request: Request) -> AccessPolicy:
    services = getattr(request.app.state, "services", None)
    return services.access_policy if services is not None else default_access_policy()


async def current_principal(
    request: Request,
    raw_key: Annotated[str | None, Depends(api_key_header)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Principal:
    principal = authenticate(raw_key, settings, policy_for(request))
    principal_var.set(principal.name)
    request.state.principal = principal
    return principal


async def require_ingest(principal: Annotated[Principal, Depends(current_principal)]) -> Principal:
    if not principal.can_ingest:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This key cannot ingest documents")
    return principal


class RateLimiter:
    """Fixed one-minute window per principal, kept in Redis so it holds across API replicas."""

    def __init__(self, redis: Redis, per_minute: int) -> None:
        self.redis = redis
        self.per_minute = per_minute

    async def hit(self, who: str) -> tuple[bool, int]:
        window = int(time.time() // 60)
        key = f"rl:{who}:{window}"
        async with self.redis.pipeline(transaction=True) as pipe:
            count, _ = await pipe.incr(key).expire(key, 65).execute()
        return count <= self.per_minute, max(0, self.per_minute - count)


async def rate_limited(request: Request, principal: Annotated[Principal, Depends(current_principal)]) -> Principal:
    limiter: RateLimiter = request.app.state.rate_limiter
    allowed, remaining = await limiter.hit(principal.name)
    if not allowed:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "Rate limit exceeded, retry in a minute", headers={"Retry-After": "60"}
        )
    request.state.rate_remaining = remaining
    return principal


__all__ = [
    "AccessLevel",
    "Principal",
    "RateLimiter",
    "authenticate",
    "current_principal",
    "default_access_policy",
    "rate_limited",
    "require_ingest",
]
