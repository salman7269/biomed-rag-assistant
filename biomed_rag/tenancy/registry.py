"""Where tenants and their credentials come from.

Keys are stored as SHA-256 digests, never in the clear. That keeps the plaintext key out
of the registry file, out of process memory after load, and out of any log or traceback
that happens to render the registry.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path

from .models import Tenant, TenantError, UnknownTenant


def key_digest(api_key: str) -> str:
    """The stored form of a key. Plaintext keys are never written down."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class TenantRegistry:
    """Resolves a presented API key to the tenant that owns it."""

    def __init__(self, tenants: dict[str, Tenant], keys: dict[str, str]) -> None:
        self._tenants = tenants
        # digest -> tenant_id
        self._keys = keys
        unknown = set(keys.values()) - set(tenants)
        if unknown:
            raise TenantError(
                f"Registry has keys for tenants that are not defined: {sorted(unknown)}"
            )

    def __len__(self) -> int:
        return len(self._tenants)

    @property
    def tenants(self) -> list[Tenant]:
        return sorted(self._tenants.values(), key=lambda t: t.tenant_id)

    def get(self, tenant_id: str) -> Tenant:
        try:
            return self._tenants[tenant_id]
        except KeyError as exc:
            raise UnknownTenant(f"No tenant {tenant_id!r}.") from exc

    def authenticate(self, api_key: str) -> Tenant:
        """Resolve a key to its tenant, in time that does not depend on the key.

        A plain dictionary lookup on the digest would already be constant-time in
        practice, but every candidate is compared with compare_digest so that adding a
        different lookup later cannot quietly reintroduce a timing signal.
        """
        if not api_key:
            raise UnknownTenant("No API key presented.")
        presented = key_digest(api_key)
        matched: str | None = None
        for digest, tenant_id in self._keys.items():
            if hmac.compare_digest(digest, presented):
                matched = tenant_id
        if matched is None:
            raise UnknownTenant("The API key presented does not belong to a tenant.")
        return self._tenants[matched]

    @classmethod
    def from_file(cls, path: str | Path) -> TenantRegistry:
        """Load a registry from JSON.

        Shape:
            {"tenants": [{"tenant_id": "acme", "name": "Acme", "keys": ["<sha256>"]}]}

        Keys are digests. A registry holding plaintext keys is rejected rather than
        hashed on the fly, because accepting it would make the plaintext form normal.
        """
        file = Path(path)
        if not file.exists():
            raise TenantError(f"No tenant registry at {file}.")
        try:
            raw = json.loads(file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TenantError(f"The tenant registry at {file} is not valid JSON: {exc}") from exc

        tenants: dict[str, Tenant] = {}
        keys: dict[str, str] = {}
        for entry in raw.get("tenants", []):
            entry = dict(entry)
            digests = entry.pop("keys", [])
            tenant = Tenant(**entry)
            if tenant.tenant_id in tenants:
                raise TenantError(f"Tenant {tenant.tenant_id!r} is defined twice.")
            tenants[tenant.tenant_id] = tenant
            for digest in digests:
                if not _looks_hashed(digest):
                    raise TenantError(
                        f"Tenant {tenant.tenant_id!r} has a key that is not a SHA-256 "
                        "digest. Store digests, never plaintext keys."
                    )
                if digest in keys:
                    raise TenantError("The same key is registered to two tenants.")
                keys[digest] = tenant.tenant_id
        if not tenants:
            raise TenantError(f"The tenant registry at {file} defines no tenants.")
        return cls(tenants, keys)


def _looks_hashed(value: str) -> bool:
    return len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())
