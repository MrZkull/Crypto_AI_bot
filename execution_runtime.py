"""Explicit, fail-closed construction of the shared Deribit Testnet gateway.

This module performs no automatic environment discovery beyond required
operator-provided environment variables. It never prints or persists DSNs.
The trade executor imports it only behind its permanently-disabled integration
gate; installing this module does not authorize exchange mutations.
"""
from __future__ import annotations

import atexit
import os
from typing import Mapping, Optional

from deribit_client import TESTNET_BASE
from deribit_execution_gateway import create_deribit_execution_gateway
from execution_storage import create_execution_ledger


class ExecutionRuntimeConfigurationError(RuntimeError):
    """Runtime configuration is insufficient for durable Testnet execution."""


def _required(env: Mapping[str, str], key: str) -> str:
    value = str(env.get(key, "") or "").strip()
    if not value:
        raise ExecutionRuntimeConfigurationError(f"Required execution setting is missing: {key}")
    return value


def bind_durable_testnet_gateway(client, *, environ: Optional[Mapping[str, str]] = None):
    """Create a PostgreSQL-backed fenced gateway and bind it to one client.

    Required configuration:
      DERIBIT_TESTNET_MUTATIONS_ENABLED=true
      EXECUTION_LEDGER_BACKEND=postgresql
      EXECUTION_LEDGER_SHARED_REQUIRED=true
      EXECUTION_LEDGER_REQUIRE_WRITER_FENCE=true
      EXECUTION_LEDGER_INITIALIZE_SCHEMA=false
      EXECUTION_LEDGER_SSLMODE=verify-full
      EXECUTION_LEDGER_DSN=<secret, supplied through secret manager>
      DERIBIT_EXECUTION_ACCOUNT_ID=<non-secret stable account scope>
      EXECUTION_OWNER_ID=<unique process/runner owner id>

    No SQLite fallback is allowed for this multi-runner runtime. The schema must
    already have been owner-migrated; this function refuses schema initialization.
    """
    env = os.environ if environ is None else environ
    if getattr(client, "allow_mutations", False) is not True:
        raise ExecutionRuntimeConfigurationError("A write-enabled Deribit Testnet client is required")
    if getattr(client, "base", None) != TESTNET_BASE:
        raise ExecutionRuntimeConfigurationError("Execution runtime is restricted to Deribit Testnet")
    if _required(env, "DERIBIT_TESTNET_MUTATIONS_ENABLED").lower() != "true":
        raise ExecutionRuntimeConfigurationError("Testnet mutation authorization environment gate is not enabled")
    if _required(env, "EXECUTION_LEDGER_BACKEND").lower() not in {"postgres", "postgresql"}:
        raise ExecutionRuntimeConfigurationError("Shared PostgreSQL is mandatory; local SQLite fallback is forbidden")
    if _required(env, "EXECUTION_LEDGER_SHARED_REQUIRED").lower() != "true":
        raise ExecutionRuntimeConfigurationError("EXECUTION_LEDGER_SHARED_REQUIRED must be true")
    if _required(env, "EXECUTION_LEDGER_REQUIRE_WRITER_FENCE").lower() != "true":
        raise ExecutionRuntimeConfigurationError("EXECUTION_LEDGER_REQUIRE_WRITER_FENCE must be true")
    if _required(env, "EXECUTION_LEDGER_INITIALIZE_SCHEMA").lower() != "false":
        raise ExecutionRuntimeConfigurationError("Runtime schema initialization is forbidden; use owner migrations")
    if _required(env, "EXECUTION_LEDGER_SSLMODE").lower() != "verify-full":
        raise ExecutionRuntimeConfigurationError("PostgreSQL TLS hostname verification must use verify-full")

    dsn = _required(env, "EXECUTION_LEDGER_DSN")
    account_id = _required(env, "DERIBIT_EXECUTION_ACCOUNT_ID")
    owner_id = _required(env, "EXECUTION_OWNER_ID")
    if len(account_id) > 128 or len(owner_id) > 200:
        raise ExecutionRuntimeConfigurationError("Execution account or owner identifier exceeds its allowed length")

    ledger = None
    gateway = None
    try:
        ledger = create_execution_ledger(
            backend="postgresql",
            dsn=dsn,
            shared_required=True,
            sslmode="verify-full",
            require_writer_fence=True,
            initialize_postgres_schema=False,
        )
        gateway = create_deribit_execution_gateway(
            ledger,
            client._get_order_breaker(),
            account_id=account_id,
            owner_id=owner_id,
            lease_key=f"DERIBIT:TESTNET:{account_id}",
            ttl_seconds=120.0,
            close_ledger=True,
        )
        # Bind the explicitly write-enabled Testnet client to the gateway for
        # read-only exact-order trade/fee lookups before exposing the gateway
        # through the client's mutation-routing interface.
        gateway.bind_exchange_client(client)
        client.bind_execution_gateway(gateway)
        # One process may own one gateway; release its lease and connection on exit.
        atexit.register(gateway.close)
        return gateway
    except Exception as exc:
        if gateway is not None:
            try:
                gateway.close()
            except Exception:
                pass
        elif ledger is not None:
            try:
                ledger.close()
            except Exception:
                pass
        if isinstance(exc, ExecutionRuntimeConfigurationError):
            raise
        # Suppress adapter/driver exception text because some drivers include
        # endpoint or DSN fragments in error messages. Preserve only exception type.
        raise ExecutionRuntimeConfigurationError(
            f"Durable PostgreSQL gateway initialization failed ({type(exc).__name__}); no order was submitted"
        ) from None
