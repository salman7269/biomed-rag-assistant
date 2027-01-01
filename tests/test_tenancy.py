"""Tenant isolation. The failure this guards against is silent, so it is tested hard."""

import json

import pytest

from biomed_rag.tenancy import Tenant, TenantError, TenantRegistry, UnknownTenant, resolve_tenant
from biomed_rag.tenancy.registry import key_digest
from biomed_rag.tenancy.resolve import bearer_token


@pytest.fixture
def registry():
    tenants = {
        "acme": Tenant(tenant_id="acme", name="Acme"),
        "globex": Tenant(tenant_id="globex", name="Globex"),
    }
    keys = {key_digest("key-acme"): "acme", key_digest("key-globex"): "globex"}
    return TenantRegistry(tenants, keys)


def test_each_tenant_gets_its_own_collection():
    a = Tenant(tenant_id="acme", name="Acme").collection
    b = Tenant(tenant_id="globex", name="Globex").collection
    assert a != b
    # Prefixed, so a tenant cannot be named to collide with another collection.
    assert a.startswith("tenant-")


@pytest.mark.parametrize(
    "bad",
    ["", "ab", "-acme", "acme-", "ACME", "acme/../etc", "acme space", "a" * 41],
)
def test_ids_that_could_escape_or_collide_are_refused(bad):
    """The id becomes a collection name and a path, so it is constrained at the edge."""
    with pytest.raises(ValueError):
        Tenant(tenant_id=bad, name="x")


def test_a_key_resolves_only_to_its_own_tenant(registry):
    assert registry.authenticate("key-acme").tenant_id == "acme"
    assert registry.authenticate("key-globex").tenant_id == "globex"


@pytest.mark.parametrize("presented", ["", "key-unknown", "KEY-ACME", "key-acme "])
def test_a_key_that_is_not_exact_is_refused(registry, presented):
    with pytest.raises(UnknownTenant):
        registry.authenticate(presented)


@pytest.mark.parametrize(
    "header",
    [None, "", "key-acme", "Basic key-acme", "Bearer", "Bearer ", "bearerkey-acme"],
)
def test_resolution_fails_closed(registry, header):
    """No credential means no tenant. There is deliberately no default."""
    with pytest.raises(UnknownTenant):
        resolve_tenant(registry, header)


def test_bearer_scheme_is_case_insensitive_but_required(registry):
    assert resolve_tenant(registry, "bearer key-acme").tenant_id == "acme"
    assert resolve_tenant(registry, "BEARER key-acme").tenant_id == "acme"
    assert bearer_token("Bearer   key-acme  ") == "key-acme"


def test_plaintext_keys_in_a_registry_file_are_rejected(tmp_path):
    """Accepting plaintext would make storing plaintext normal."""
    file = tmp_path / "t.json"
    file.write_text(
        json.dumps({"tenants": [{"tenant_id": "acme", "name": "Acme", "keys": ["hunter2"]}]})
    )
    with pytest.raises(TenantError, match="digest"):
        TenantRegistry.from_file(file)


def test_one_key_cannot_belong_to_two_tenants(tmp_path):
    shared = key_digest("same")
    file = tmp_path / "t.json"
    file.write_text(
        json.dumps(
            {
                "tenants": [
                    {"tenant_id": "acme", "name": "Acme", "keys": [shared]},
                    {"tenant_id": "globex", "name": "Globex", "keys": [shared]},
                ]
            }
        )
    )
    with pytest.raises(TenantError, match="two tenants"):
        TenantRegistry.from_file(file)


def test_a_missing_registry_is_an_error_not_an_empty_one(tmp_path):
    """Coming up with no tenants would mean every request is refused, looking like a bug."""
    with pytest.raises(TenantError, match="No tenant registry"):
        TenantRegistry.from_file(tmp_path / "absent.json")


def test_keys_for_undefined_tenants_are_refused():
    with pytest.raises(TenantError, match="not defined"):
        TenantRegistry({}, {key_digest("k"): "ghost"})
