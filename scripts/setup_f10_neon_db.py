#!/usr/bin/env python3
"""
scripts/setup_f10_neon_db.py — Local PowerShell Provisioner for Isolated F10 Neon DB.

Creates an isolated database (`f10db`, default) inside your existing Neon project so
`f10_writer` cannot read, alter, or corrupt F09/X01 tables in `neondb`.

Usage (PowerShell):
  $env:NEON_ADMIN_DSN = Read-Host "Paste neondb_owner DSN (hidden)" -AsSecureString | ...
  # or pass via prompt interactively:
  py -3 scripts/setup_f10_neon_db.py --db-name f10db --writer-role f10_writer
"""
from __future__ import annotations

import argparse
import getpass
import os
import re
import secrets
import socket
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import certifi
import psycopg
import requests
from psycopg import sql

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from postgres_execution_ledger import _SCHEMA_STATEMENTS

_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")


def _validate_ident(val: str, label: str) -> str:
    v = str(val or "").strip()
    if not _IDENT_RE.fullmatch(v):
        raise ValueError(f"Invalid SQL identifier for {label}: {v!r}")
    return v


def _sanitize_dsn_input(raw: str) -> str:
    s = str(raw or "").strip()
    if s.lower().startswith("psql "):
        s = s[5:].strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()
    return s


def _resolve_ipv4_doh(hostname: str) -> str | None:
    try:
        r = requests.get(
            "https://1.1.1.1/dns-query",
            params={"name": hostname, "type": "A"},
            headers={"accept": "application/dns-json"},
            timeout=10,
        ).json()
        for ans in (r.get("Answer") or []):
            if ans.get("type") == 1 and ans.get("data"):
                return str(ans["data"]).strip()
    except Exception:
        return None
    return None


def _connect_neon(dsn: str):
    host = urlsplit(dsn).hostname or ""
    try:
        if host:
            socket.getaddrinfo(host, 5432)
        return psycopg.connect(dsn, sslmode="verify-full", autocommit=True)
    except OSError:
        ip = _resolve_ipv4_doh(host) if host else None
        if not ip:
            raise
        print(f"  [DNS fallback] Local ISP DNS failed for {host}; connecting via DoH-resolved {ip} with verify-full TLS SNI...")
        return psycopg.connect(dsn, hostaddr=ip, sslmode="verify-full", autocommit=True)


def _replace_db_in_dsn(dsn: str, new_db: str) -> str:
    parts = urlsplit(dsn)
    return urlunsplit((parts.scheme, parts.netloc, f"/{new_db}", parts.query, parts.fragment))


def _prompt_masked(prompt: str) -> str:
    if os.name == "nt" and sys.stdin.isatty():
        import msvcrt

        sys.stdout.write(prompt)
        sys.stdout.flush()
        chars: list[str] = []
        while True:
            ch = msvcrt.getwch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                break
            if ch == "\x03":
                sys.stdout.write("\n")
                raise KeyboardInterrupt
            if ch == "\b":
                if chars:
                    chars.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
                continue
            if ch in ("\x00", "\xe0"):
                msvcrt.getwch()
                continue
            chars.append(ch)
            sys.stdout.write("*")
            sys.stdout.flush()
        val = "".join(chars)
        print(f"  [input received: {len(val)} chars]")
        return val
    val = getpass.getpass(prompt)
    print(f"  [input received: {len(val)} chars]")
    return val


def _ensure_ssl_cert_env() -> None:
    ca = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", ca)
    os.environ.setdefault("PGSSLROOTCERT", ca)


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision isolated F10 database and least-privilege roles in Neon.")
    parser.add_argument("--db-name", default="f10db", help="Isolated database name in Neon project (default: f10db)")
    parser.add_argument("--source-db", default="neondb", help="Main DB name to ensure f10_writer has NO table access there")
    parser.add_argument("--writer-role", default="f10_writer", help="Least-privilege F10 execution writer role")
    parser.add_argument("--reader-role", default="cryptobot_ledger_reader", help="Existing read-only Watchtower role")
    parser.add_argument("--risk-role", default="f10_risk_capture_writer", help="Dedicated F10 baseline snapshot capture role")
    parser.add_argument("--create-risk-role", action="store_true", help="Create risk role if missing (prompts password)")
    parser.add_argument("--revoke-writer-on-source", action="store_true", default=True, help="Revoke f10_writer table/DB grants in neondb")
    args = parser.parse_args()

    _ensure_ssl_cert_env()
    db_name = _validate_ident(args.db_name, "db-name")
    source_db = _validate_ident(args.source_db, "source-db")
    writer_role = _validate_ident(args.writer_role, "writer-role")
    reader_role = _validate_ident(args.reader_role, "reader-role")
    risk_role = _validate_ident(args.risk_role, "risk-role")
    if db_name == source_db:
        raise ValueError("db-name must differ from source-db to preserve blast-radius isolation.")

    admin_dsn = _sanitize_dsn_input(os.getenv("NEON_ADMIN_DSN") or "")
    if not admin_dsn:
        admin_dsn = _sanitize_dsn_input(
            _prompt_masked("Paste OWNER DSN from Neon project 'cryptobot-f10_New' (Database: neondb, Role: neondb_owner): ")
        )
    if not admin_dsn:
        raise SystemExit("ERROR: Empty admin DSN.")

    generated_pws: dict[str, str] = {}
    base_dsn = _replace_db_in_dsn(admin_dsn, source_db)
    print(f"[1/5] Connecting to {source_db} as owner to verify roles & create database `{db_name}`...")
    with _connect_neon(base_dsn) as conn:
        exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (db_name,)).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(db_name)))
            print(f"  Created database `{db_name}`.")
        else:
            print(f"  Database `{db_name}` already exists.")

        for role_name, prompt_create in ((writer_role, True), (risk_role, args.create_risk_role), (reader_role, True)):
            has_role = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role_name,)).fetchone()
            if not has_role and prompt_create:
                pw = secrets.token_urlsafe(24)
                conn.execute(
                    sql.SQL("CREATE ROLE {} WITH LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT")
                    .format(sql.Identifier(role_name), sql.Literal(pw))
                )
                generated_pws[role_name] = pw
                print(f"  Created least-privilege role `{role_name}` with auto-generated strong password.")

        if args.revoke_writer_on_source:
            has_writer = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (writer_role,)).fetchone()
            if has_writer:
                conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM {}").format(sql.Identifier(source_db), sql.Identifier(writer_role)))
                conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {}").format(sql.Identifier(writer_role)))
                conn.execute(sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {}").format(sql.Identifier(writer_role)))
                conn.execute(sql.SQL("REVOKE USAGE ON SCHEMA public FROM {}").format(sql.Identifier(writer_role)))
                print(f"  Revoked `{writer_role}` privileges on `{source_db}` so F09/X01 remain strictly isolated.")

    f10_dsn = _replace_db_in_dsn(admin_dsn, db_name)
    print(f"[2/5] Applying base ledger schema and migrations inside `{db_name}`...")
    with _connect_neon(f10_dsn) as conn:
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)
        for mig in ("008_run_lease_generation.sql", "009_execution_lifecycle.sql", "010_f09_forward_telemetry.sql", "011_daily_risk_tables.sql", "012_f10_shadow_and_telemetry.sql"):
            p = REPO_ROOT / "migrations" / mig
            if p.is_file():
                conn.execute(p.read_text(encoding="utf-8"))
                print(f"  Applied {mig}.")

        print(f"[3/5] Applying least-privilege grants inside `{db_name}`...")
        conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(sql.Identifier(db_name)))

        rw_tables = (
            "order_intents",
            "execution_exit_links",
            "execution_protection_links",
            "execution_mutations",
            "run_leases",
            "account_risk_snapshots",
            "risk_capture_leases",
            "daily_risk_halts",
            "f10_forward_cycles",
            "f10_shadow_positions",
            "f10_shadow_decisions",
            "f10_halt_state",
        )
        append_only_tables = (
            "order_events",
            "execution_mutation_events",
            "operator_resolutions",
        )
        ro_tables = (
            "execution_ledger_schema",
        )

        has_writer = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (writer_role,)).fetchone()
        if has_writer:
            # Strip elevated Neon UI default memberships without requiring platform SUPERUSER attribute
            try:
                conn.execute(sql.SQL("ALTER ROLE {} NOCREATEDB NOCREATEROLE NOINHERIT").format(sql.Identifier(writer_role)))
            except Exception as exc:
                print(f"  [note] Could not alter role flags for `{writer_role}` ({type(exc).__name__}); continuing with REVOKEs.")
            for parent_role in ("neon_superuser", "pg_write_all_data", "pg_read_all_data", "pg_database_owner", "neondb_owner"):
                try:
                    conn.execute(sql.SQL("REVOKE {} FROM {}").format(sql.Identifier(parent_role), sql.Identifier(writer_role)))
                except Exception:
                    pass
            conn.execute("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC")
            conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db_name), sql.Identifier(writer_role)))
            conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(writer_role)))
            conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {}").format(sql.Identifier(writer_role)))
            conn.execute(sql.SQL("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {}").format(sql.Identifier(writer_role)))
            for tbl in rw_tables:
                conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE ON TABLE public.{} TO {}").format(sql.Identifier(tbl), sql.Identifier(writer_role)))
                conn.execute(sql.SQL("REVOKE DELETE ON TABLE public.{} FROM {}").format(sql.Identifier(tbl), sql.Identifier(writer_role)))
            for tbl in append_only_tables:
                conn.execute(sql.SQL("GRANT SELECT, INSERT ON TABLE public.{} TO {}").format(sql.Identifier(tbl), sql.Identifier(writer_role)))
                conn.execute(sql.SQL("REVOKE UPDATE, DELETE ON TABLE public.{} FROM {}").format(sql.Identifier(tbl), sql.Identifier(writer_role)))
            for tbl in ro_tables:
                conn.execute(sql.SQL("GRANT SELECT ON TABLE public.{} TO {}").format(sql.Identifier(tbl), sql.Identifier(writer_role)))
                conn.execute(sql.SQL("REVOKE INSERT, UPDATE, DELETE ON TABLE public.{} FROM {}").format(sql.Identifier(tbl), sql.Identifier(writer_role)))
            print(f"  Granted write/append/ro privileges (no DELETE, no DDL, stripped superuser/owner inheritance) to `{writer_role}`.")

        has_risk = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (risk_role,)).fetchone()
        if has_risk:
            conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db_name), sql.Identifier(risk_role)))
            conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(risk_role)))
            conn.execute(sql.SQL("GRANT SELECT, INSERT ON TABLE public.account_risk_snapshots TO {}").format(sql.Identifier(risk_role)))
            conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE ON TABLE public.risk_capture_leases TO {}").format(sql.Identifier(risk_role)))
            print(f"  Granted isolated baseline capture privileges to `{risk_role}`.")

        has_reader = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (reader_role,)).fetchone()
        if has_reader:
            conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db_name), sql.Identifier(reader_role)))
            conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(reader_role)))
            conn.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(sql.Identifier(reader_role)))
            print(f"  Granted SELECT on all tables in `{db_name}` to `{reader_role}`.")

        print("[4/5] Verifying effective privileges...")
        if has_writer:
            row = conn.execute(
                """
                SELECT
                    has_table_privilege(%s, 'public.order_intents', 'UPDATE') AS can_update_intents,
                    has_table_privilege(%s, 'public.order_intents', 'DELETE') AS can_delete_intents,
                    has_table_privilege(%s, 'public.order_events', 'UPDATE') AS can_update_events,
                    has_table_privilege(%s, 'public.f10_shadow_decisions', 'INSERT') AS can_insert_f10,
                    has_sequence_privilege(%s, 'public.f10_shadow_decisions_decision_id_seq', 'USAGE') AS can_use_seq,
                    has_table_privilege(%s, 'public.execution_ledger_schema', 'SELECT') AS can_read_schema
                """,
                (writer_role, writer_role, writer_role, writer_role, writer_role, writer_role),
            ).fetchone()
            print(f"  {writer_role} checks: update_intents={row[0]} delete_intents={row[1]} update_events={row[2]} insert_f10={row[3]} use_seq={row[4]} read_schema={row[5]}")
            if not row[0] or not row[3] or not row[4] or not row[5]:
                raise RuntimeError(
                    f"Missing required least-privilege grant on `{writer_role}`: "
                    f"update_intents={row[0]} insert_f10={row[3]} use_seq={row[4]} read_schema={row[5]}"
                )
            if row[1] or row[2]:
                print(
                    f"  WARNING: `{writer_role}` still has delete_intents={row[1]} / update_events={row[2]} (usually because it was created as a Neon UI owner/neon_superuser role). Create a plain non-owner role via SQL instead of Neon UI!",
                )

    host_part = urlsplit(admin_dsn).hostname or "<your-neon-host>"
    w_pw = generated_pws.get(writer_role) or f"<YOUR_{writer_role.upper()}_PASSWORD>"
    rk_pw = generated_pws.get(risk_role) or f"<YOUR_{risk_role.upper()}_PASSWORD>"
    rd_pw = generated_pws.get(reader_role) or f"<YOUR_{reader_role.upper()}_PASSWORD>"
    print("\n[5/5] Done for `cryptobot-f10_New`! Copy these straight into GitHub Environment 'deribit-testnet-f10' & Render:")
    print(f"  GitHub F10_NEON_DSN         = postgresql://{writer_role}:{w_pw}@{host_part}/{db_name}?sslmode=require")
    print(f"  GitHub F10_RISK_CAPTURE_DSN = postgresql://{risk_role}:{rk_pw}@{host_part}/{db_name}?sslmode=require")
    print(f"  Render F10_LEDGER_READER_DSN = postgresql://{reader_role}:{rd_pw}@{host_part}/{db_name}?sslmode=require")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
