"""What a tenant is, and the errors raised when one cannot be established."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

#: A tenant id becomes part of a collection name and a filesystem path, so it is limited
#: to characters that cannot traverse a directory or collide once lowercased.
TENANT_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,38}[a-z0-9]$")


class TenantError(RuntimeError):
    """Raised when a request cannot be attributed to a tenant."""


class UnknownTenant(TenantError):
    """The credential presented does not belong to any known tenant."""


class Tenant(BaseModel):
    """A customer of the deployment, and the limits that apply to them."""

    tenant_id: str = Field(min_length=3, max_length=40)
    name: str = Field(min_length=1, max_length=120)
    #: Requests a tenant may make per minute. None means the deployment default applies.
    rate_limit_per_minute: int | None = Field(default=None, ge=1, le=10_000)
    #: Hard ceiling on what one answer may cost, in US cents, across every provider call.
    cost_ceiling_cents: int | None = Field(default=None, ge=1)
    #: Answerer this tenant is pinned to. None means the router decides.
    answerer: str | None = None

    def model_post_init(self, _context: object) -> None:
        if not TENANT_ID.match(self.tenant_id):
            raise ValueError(
                f"Tenant id {self.tenant_id!r} must be lowercase letters, digits and "
                "hyphens, 3 to 40 characters, not starting or ending with a hyphen."
            )

    @property
    def collection(self) -> str:
        """The store collection that holds only this tenant's passages.

        Prefixed rather than bare, so a tenant cannot be named to collide with a
        collection the deployment uses for something else.
        """
        return f"tenant-{self.tenant_id}"
