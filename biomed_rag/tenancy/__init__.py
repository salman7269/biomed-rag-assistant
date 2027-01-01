"""Per-tenant isolation: who is asking, and which index they may see.

One rule drives the design. A tenant must never receive a passage from another tenant's
documents, and the failure must be impossible rather than unlikely. That rules out a
shared index with a tenant filter on the query: a filter is one forgotten argument away
from leaking, and the leak looks like a normal answer, so nobody notices.

Each tenant gets its own collection instead. A missing or wrong tenant resolves to no
collection at all and the request fails closed.
"""

from .models import Tenant, TenantError, UnknownTenant
from .registry import TenantRegistry
from .resolve import bearer_token, resolve_tenant

__all__ = [
    "Tenant",
    "TenantError",
    "TenantRegistry",
    "UnknownTenant",
    "bearer_token",
    "resolve_tenant",
]
