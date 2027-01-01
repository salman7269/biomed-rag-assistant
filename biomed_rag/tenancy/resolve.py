"""Turning an HTTP request into a tenant.

The tenant is taken from the credential and nowhere else. A header or body field naming
a tenant is ignored, because a caller who could name their own tenant could name somebody
else's, which is the whole attack.
"""

from __future__ import annotations

from .models import Tenant, UnknownTenant
from .registry import TenantRegistry

BEARER = "bearer "


def bearer_token(authorization: str | None) -> str:
    """Pull the token out of an Authorization header, accepting only the Bearer scheme."""
    if not authorization:
        return ""
    value = authorization.strip()
    if value.lower().startswith(BEARER):
        return value[len(BEARER) :].strip()
    return ""


def resolve_tenant(registry: TenantRegistry, authorization: str | None) -> Tenant:
    """The tenant this request belongs to, or an error. Never a default.

    Falling back to a default tenant when the credential is missing would mean a request
    with no key at all reads somebody's documents. There is no such fallback.
    """
    token = bearer_token(authorization)
    if not token:
        raise UnknownTenant(
            "This deployment requires an API key. Send: Authorization: Bearer <key>"
        )
    return registry.authenticate(token)
