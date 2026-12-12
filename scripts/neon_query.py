"""Scoped Neon Postgres read-only query runner (verify-full + certifi + DoH fallback)."""
from __future__ import annotations

import json
import os
import socket
import sys
import time
from urllib.parse import urlparse

import certifi
import psycopg
from scripts.f09_db_preflight import _resolve_hostaddr_fallback

DEFAULT_SQL = """
SELECT audit_id, cycle_id, symbol, decision, reason_code,
       mainnet_close, testnet_mark, basis_drift_pct, created_at_utc
FROM public.f09_decision_audit
ORDER BY audit_id DESC
LIMIT 15;
"""


def run_query(sql: str, retries: int = 3, *, read_only: bool = True) -> list[dict]:
    dsn = os.environ.get("EXECUTION_LEDGER_DSN", "").strip()
    if not dsn:
        raise RuntimeError("Set EXECUTION_LEDGER_DSN in the current shell before running neon_query.py")
    parsed = urlparse(dsn)
    host = (parsed.hostname or "").strip().strip("[]")
    port = parsed.port or 5432
    hostaddr = None
    if host:
        try:
            socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            hostaddr = _resolve_hostaddr_fallback(host, port)

    kwargs: dict = {
        "sslmode": "verify-full",
        "sslrootcert": certifi.where(),
        "connect_timeout": 25,
    }
    if hostaddr:
        kwargs["hostaddr"] = hostaddr

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with psycopg.connect(dsn, **kwargs) as conn:
                conn.read_only = read_only
                with conn.cursor() as cur:
                    cur.execute(sql)
                    if cur.description is None:
                        if not read_only:
                            conn.commit()
                        return [{"status": cur.statusmessage}]
                    cols = [d.name for d in cur.description]
                    return [dict(zip(cols, row)) for row in cur.fetchall()]
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Query failed after {retries} attempts: {last_exc}")


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]).strip() or DEFAULT_SQL
    rows = run_query(query, read_only=True)
    print(json.dumps(rows, indent=2, default=str))
