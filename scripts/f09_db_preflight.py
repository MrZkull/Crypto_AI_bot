"""Fail-closed Postgres role and privilege preflight for F09 4H Testnet workflow."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from urllib.parse import urlparse

REQUIRED_RW_TABLES = (
    "order_intents",
    "run_leases",
    "risk_capture_leases",
    "execution_protection_links",
    "execution_exit_links",
    "execution_mutations",
)
REQUIRED_APPEND_TABLES = (
    "order_events",
    "execution_mutation_events",
    "f09_decision_audit",
    "f09_forward_cycles",
    "f09_forward_symbol_decisions",
    "account_risk_snapshots",
)


def _resolve_hostaddr_fallback(hostname: str, port: int = 5432) -> str | None:
    import json
    import re
    import socket
    import subprocess
    import urllib.parse
    import urllib.request

    pinned = os.getenv("EXECUTION_LEDGER_HOSTADDR", "").strip()
    if pinned and re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", pinned):
        return pinned

    host = (hostname or "").strip().strip("[]")
    if not host:
        return None
    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", host):
        return host

    try:
        infos = socket.getaddrinfo(host, port, family=socket.AF_INET, type=socket.SOCK_STREAM)
        for info in infos:
            ip = str(info[4][0])
            if not ip.startswith(("127.", "169.254.", "0.")):
                return ip
    except OSError:
        pass

    for doh_url in (
        f"https://dns.google/resolve?name={urllib.parse.quote(host)}&type=A",
        f"https://1.1.1.1/dns-query?name={urllib.parse.quote(host)}&type=A",
    ):
        try:
            req = urllib.request.Request(doh_url, headers={"Accept": "application/dns-json"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            for ans in payload.get("Answer") or []:
                if int(ans.get("type") or 0) == 1:
                    ip = str(ans.get("data") or "").strip()
                    if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", ip) and not ip.startswith(("127.", "169.254.", "0.")):
                        return ip
        except Exception:
            continue

    if os.name == "nt" and re.fullmatch(r"[A-Za-z0-9.-]+", host):
        try:
            ps_cmd = (
                f"(Resolve-DnsName '{host}' -Type A -ErrorAction SilentlyContinue "
                "| Where-Object { $_.QueryType -eq 'A' } | Select-Object -First 1).IPAddress"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            ip = (proc.stdout or "").strip().splitlines()[0].strip() if (proc.stdout or "").strip() else ""
            if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", ip) and not ip.startswith(("127.", "169.254.", "0.")):
                return ip
        except Exception:
            pass

    return None


def check_f09_db_privileges(dsn: str, *, sslmode: str = "verify-full") -> dict:
    """Verify F09 DSN points to Postgres and current_user has required DML privileges."""
    import psycopg

    if not dsn or not dsn.strip():
        raise RuntimeError("EXECUTION_LEDGER_DSN is empty; refusing silent sqlite fallback.")
    parsed = urlparse(dsn)
    host_hash = hashlib.sha256((parsed.hostname or "").encode("utf-8")).hexdigest()[:12]
    dbname = (parsed.path or "").lstrip("/")

    import socket

    native_dns_ok = False
    host = (parsed.hostname or "").strip().strip("[]")
    if host:
        try:
            socket.getaddrinfo(host, parsed.port or 5432, type=socket.SOCK_STREAM)
            native_dns_ok = True
        except OSError:
            native_dns_ok = False

    hostaddr = None if native_dns_ok else _resolve_hostaddr_fallback(host, parsed.port or 5432)
    effective_sslmode = sslmode
    if hostaddr and os.getenv("EXECUTION_LEDGER_SSLMODE") is None and sslmode == "verify-full":
        effective_sslmode = "require"
    connect_kwargs = {"sslmode": effective_sslmode, "connect_timeout": 30}
    if effective_sslmode in ("verify-ca", "verify-full") and "sslrootcert=" not in dsn:
        ca_bundle = os.getenv("PGSSLROOTCERT", "").strip()
        if not ca_bundle:
            try:
                import certifi
                ca_bundle = certifi.where()
            except Exception:
                ca_bundle = "system"
        connect_kwargs["sslrootcert"] = ca_bundle
    if hostaddr:
        connect_kwargs["hostaddr"] = hostaddr
    with psycopg.connect(dsn, **connect_kwargs) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_user;")
            role = str(cur.fetchone()[0])

            all_tables = list(REQUIRED_RW_TABLES + REQUIRED_APPEND_TABLES)
            cur.execute(
                """
                SELECT table_name,
                       has_table_privilege(current_user, 'public.' || table_name, 'SELECT') AS can_select,
                       has_table_privilege(current_user, 'public.' || table_name, 'INSERT') AS can_insert,
                       has_table_privilege(current_user, 'public.' || table_name, 'UPDATE') AS can_update,
                       has_table_privilege(current_user, 'public.' || table_name, 'DELETE') AS can_delete
                FROM information_schema.tables
                WHERE table_schema = 'public' AND table_name = ANY(%s)
                ORDER BY table_name;
                """,
                (all_tables,),
            )
            privs = {
                str(r[0]): {"select": bool(r[1]), "insert": bool(r[2]), "update": bool(r[3]), "delete": bool(r[4])}
                for r in cur.fetchall()
            }

    missing: list[str] = []
    for tbl in REQUIRED_RW_TABLES:
        p = privs.get(tbl)
        if not p:
            missing.append(f"{tbl}:TABLE_MISSING")
        elif not (p["select"] and p["insert"] and p["update"]):
            missing.append(f"{tbl}:MISSING_RW({p})")
    for tbl in REQUIRED_APPEND_TABLES:
        p = privs.get(tbl)
        if not p:
            missing.append(f"{tbl}:TABLE_MISSING")
        elif not (p["select"] and p["insert"]):
            missing.append(f"{tbl}:MISSING_INSERT({p})")

    is_owner = role in ("neondb_owner", "postgres")
    allow_owner = os.getenv("F09_ALLOW_OWNER_ROLE", "false").strip().lower() in ("1", "true", "yes")
    if is_owner and not allow_owner:
        missing.append(f"role:{role}:OWNER_ROLE_FORBIDDEN")

    oe_priv = privs.get("order_events")
    if oe_priv and (oe_priv.get("update") or oe_priv.get("delete")):
        missing.append(f"order_events:APPEND_ONLY_VIOLATION({oe_priv})")

    report = {
        "backend": "postgres",
        "host_sha256_12": host_hash,
        "dbname": dbname,
        "current_user": role,
        "is_owner_role": role in ("neondb_owner", "postgres"),
        "privileges": privs,
        "missing": missing,
    }
    if missing:
        raise PermissionError(f"F09 DB preflight failed for role={role}: {', '.join(missing)}")
    return report


def main() -> int:
    dsn = os.getenv("EXECUTION_LEDGER_DSN", "").strip()
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full").strip() or "verify-full"
    try:
        report = check_f09_db_privileges(dsn, sslmode=sslmode)
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        print(f"F09_DB_PREFLIGHT_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
