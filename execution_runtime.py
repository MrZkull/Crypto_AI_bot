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

    def _safe_blocked_code(err: Exception) -> str:
        msg = str(err or "")
        if "Another execution owner currently holds the writer lease" in msg:
            return "WRITER_LEASE_HELD"
        if "WriterFence" in msg:
            return "WRITER_FENCE_MISSING"
        if "restricted to Deribit Testnet" in msg:
            return "ENVIRONMENT_NOT_TESTNET"
        if "write-enabled Testnet client" in msg:
            return "CLIENT_NOT_WRITE_ENABLED"
        if "already bound" in msg:
            return "CLIENT_ALREADY_BOUND"
        return "EXECUTION_GATEWAY_BLOCKED"

    ledger = None
    gateway = None
    try:
        import random
        import time as _time

        ledger = create_execution_ledger(
            backend="postgresql",
            dsn=dsn,
            shared_required=True,
            sslmode="verify-full",
            require_writer_fence=True,
            initialize_postgres_schema=False,
        )
        max_wait_s = float(env.get("EXECUTION_LEASE_RETRY_MAX_SECONDS") or 150.0)
        deadline = _time.monotonic() + max(0.0, max_wait_s)
        while True:
            try:
                gateway = create_deribit_execution_gateway(
                    ledger,
                    client._get_order_breaker(),
                    account_id=account_id,
                    owner_id=owner_id,
                    lease_key=f"DERIBIT:TESTNET:{account_id}",
                    ttl_seconds=120.0,
                    close_ledger=True,
                )
                break
            except Exception as lease_exc:
                if (
                    "Another execution owner currently holds the writer lease" in str(lease_exc)
                    and _time.monotonic() < deadline
                ):
                    sleep_s = min(15.0 + random.uniform(0.5, 4.5), max(0.5, deadline - _time.monotonic()))
                    _time.sleep(sleep_s)
                    continue
                raise
        gateway.bind_exchange_client(client)
        client.bind_execution_gateway(gateway)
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
        code_tag = f":{_safe_blocked_code(exc)}" if type(exc).__name__ == "ExecutionGatewayBlocked" else ""
        raise ExecutionRuntimeConfigurationError(
            f"Durable PostgreSQL gateway initialization failed ({type(exc).__name__}{code_tag}); no order was submitted"
        ) from None
