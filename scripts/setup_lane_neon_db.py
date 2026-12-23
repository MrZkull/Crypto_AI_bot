#!/usr/bin/env python3
"""
scripts/setup_lane_neon_db.py — Local PowerShell Provisioner for Isolated F09 / X01 Neon Projects.

Features:
  - DoH (1.1.1.1 / dns.google) IPv4 fallback with verify-full TLS SNI (bypasses ISP DNS failures).
  - Asterisk-masked DSN paste prompt on Windows so you immediately see characters were pasted.
  - Auto-generates strong URL-safe passwords (secrets.token_urlsafe(24)) for new roles and prints
    ready-to-paste GitHub / Render DSNs right in your local terminal (never written to disk/git).
  - Applies base schema + migrations 008–011, 014, 015 (includes f09_decision_audit!).
  - Creates least-privilege SQL roles (NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT) and verifies
    all f09_db_preflight.py / x01_db_preflight.py checks on the spot.

Usage (PowerShell):
  py -3 scripts/setup_lane_neon_db.py --lane f09
  py -3 scripts/setup_lane_neon_db.py --lane f09 --reset-passwords   # if roles already exist
  py -3 scripts/setup_lane_neon_db.py --lane x01
"""
from __future__ import annotations

import argparse
import getpass
import os
import secrets
import socket
import sys
from pathlib import Path
from urllib.parse import urlsplit

import certifi
import psycopg
import requests
from psycopg import sql

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from postgres_execution_ledger import _SCHEMA_STATEMENTS
from scripts.f09_db_preflight import REQUIRED_APPEND_TABLES, REQUIRED_RW_TABLES
from scripts.migrate_execution_ledger import _split_sql_statements

_LANE_CONFIGS = {
    "f09": {
        "project_hint": "cryptobot-f09_New",
        "writer_role": "cryptobot_writer",
        "risk_role": "cryptobot_risk_capture_writer",
        "reader_role": "cryptobot_ledger_reader",
        "migrations": (
            "008_run_lease_generation.sql",
            "009_execution_lifecycle.sql",
            "010_f09_forward_telemetry.sql",
            "011_daily_risk_tables.sql",
            "014_f09_dedup_and_shadow_book.sql",
            "015_f09_decision_audit.sql",
        ),
        "extra_rw_tables": ("daily_risk_halts",),
        "extra_append_tables": ("operator_resolutions", "f09_funnel_shadow_book"),
    },
    "x01": {
        "project_hint": "cryptobot-x01_New",
        "writer_role": "x01_writer",
        "risk_role": None,
        "reader_role": "cryptobot_ledger_reader",
        "migrations": (
            "008_run_lease_generation.sql",
            "009_execution_lifecycle.sql",
            "010_f09_forward_telemetry.sql",
            "011_daily_risk_tables.sql",
            "014_f09_dedup_and_shadow_book.sql",
            "015_f09_decision_audit.sql",
            "016_x01_exercise_runs.sql",
            "017_flat_verified_zero_required_check.sql",
        ),
        "extra_rw_tables": ("daily_risk_halts", "x01_exercise_runs"),
        "extra_append_tables": ("operator_resolutions", "f09_funnel_shadow_book"),
    },
}


def prompt_masked(prompt: str) -> str:
    """Prompt for a secret string while echoing '*' per character on Windows PowerShell."""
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
                msvcrt.getwch()  # consume extended key byte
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


def _sanitize_dsn_input(raw: str) -> str:
    s = str(raw or "").strip()
    if s.lower().startswith("psql "):
        s = s[5:].strip()
    if (s.startswith("'") and s.endswith("'")) or (s.startswith('"') and s.endswith('"')):
        s = s[1:-1].strip()
    return s


def _resolve_ipv4_doh(hostname: str) -> str | None:
    for url in (
        "https://1.1.1.1/dns-query",
        "https://dns.google/resolve",
    ):
        try:
            r = requests.get(
                url,
                params={"name": hostname, "type": "A"},
                headers={"accept": "application/dns-json"},
                timeout=10,
            ).json()
            for ans in (r.get("Answer") or []):
                if ans.get("type") == 1 and ans.get("data"):
                    return str(ans["data"]).strip()
        except Exception:
            continue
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
        print(f"  [DNS fallback] Local ISP DNS failed for {host}; connecting via DoH-resolved {ip} (verify-full TLS SNI)...")
        return psycopg.connect(dsn, hostaddr=ip, sslmode="verify-full", autocommit=True)


def _generate_password() -> str:
    return secrets.token_urlsafe(24)


def _ensure_role(conn, role_name: str, label: str, *, reset_passwords: bool) -> tuple[bool, str | None]:
    exists = bool(conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role_name,)).fetchone())
    generated_pw: str | None = None
    if not exists:
        generated_pw = _generate_password()
        conn.execute(
            sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT").format(
                sql.Identifier(role_name),
                sql.Literal(generated_pw),
            )
        )
        print(f"  Created least-privilege role `{role_name}` ({label}) with auto-generated strong password.")
    elif reset_passwords:
        generated_pw = _generate_password()
        conn.execute(
            sql.SQL("ALTER ROLE {} WITH LOGIN PASSWORD {} NOCREATEDB NOCREATEROLE NOINHERIT").format(
                sql.Identifier(role_name),
                sql.Literal(generated_pw),
            )
        )
        print(f"  Reset password for `{role_name}` ({label}) to a new auto-generated strong password.")
    else:
        print(f"  Role `{role_name}` already exists; keeping existing password & refreshing grants (pass --reset-passwords to rotate).")
    try:
        conn.execute(sql.SQL("ALTER ROLE {} NOCREATEDB NOCREATEROLE NOINHERIT").format(sql.Identifier(role_name)))
    except Exception:
        pass
    for parent in ("neon_superuser", "pg_write_all_data", "pg_read_all_data", "pg_database_owner", "neondb_owner"):
        try:
            conn.execute(sql.SQL("REVOKE {} FROM {}").format(sql.Identifier(parent), sql.Identifier(role_name)))
        except Exception:
            pass
    return True, generated_pw


def _apply_migrations(conn, mig_names: tuple[str, ...]) -> list[str]:
    for stmt in _SCHEMA_STATEMENTS:
        s = stmt.strip()
        if s:
            conn.execute(s)
    applied: list[str] = []
    mig_dir = REPO_ROOT / "migrations"
    for name in mig_names:
        path = mig_dir / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8").strip()
        for stmt in _split_sql_statements(text):
            conn.execute(stmt)
        applied.append(name)
        print(f"  Applied {name}.")
    return applied


def _print_secret_summary(lane: str, host: str, dbname: str, cfg: dict, pws: dict[str, str | None]) -> None:
    def _dsn(role: str, placeholder: str) -> str:
        pw = pws.get(role) or placeholder
        return f"postgresql://{role}:{pw}@{host}/{dbname}?sslmode=require"

    print(f"\n[5/5] Done for `{cfg['project_hint']}`! Copy these straight into GitHub Secrets & Render Env Vars:")
    print("  (Generated passwords appear ONLY in this terminal — save them directly in GitHub/Render.)")
    if lane == "f09":
        w_dsn = _dsn(cfg["writer_role"], "<EXISTING_F09_WRITER_PW>")
        rk_dsn = _dsn(cfg["risk_role"], "<EXISTING_F09_RISK_PW>")
        rd_dsn = _dsn(cfg["reader_role"], "<EXISTING_F09_READER_PW>")
        print(f"  GitHub EXECUTION_LEDGER_DSN              = {w_dsn}")
        print(f"  GitHub EXECUTION_LEDGER_MIGRATION_DSN    = <YOUR neondb_owner DSN from {cfg['project_hint']} / {dbname}>")
        print(f"  GitHub EXECUTION_LEDGER_RISK_CAPTURE_DSN = {rk_dsn}")
        print(f"  GitHub EXECUTION_LEDGER_READONLY_DSN     = {rd_dsn}")
        print(f"  GitHub NEON_READONLY_DSN                 = {rd_dsn}")
        print(f"  Render EXECUTION_LEDGER_DSN              = {rd_dsn}")
    else:
        w_dsn = _dsn(cfg["writer_role"], "<EXISTING_X01_WRITER_PW>")
        rd_dsn = _dsn(cfg["reader_role"], "<EXISTING_X01_READER_PW>")
        print(f"  GitHub X01_NEON_DSN                      = {w_dsn}")
        print(f"  GitHub X01_LEDGER_READER_DSN             = {rd_dsn}")
        print(f"  Render X01_NEON_DSN                      = {rd_dsn}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision isolated F09 or X01 Neon Free project via PowerShell (with DoH DNS fallback).")
    parser.add_argument("--lane", choices=("f09", "x01"), required=True, help="Target lane: f09 (cryptobot-f09_New) or x01 (cryptobot-x01_New)")
    parser.add_argument("--reset-passwords", action="store_true", help="Rotate existing lane role passwords to new auto-generated strong passwords")
    args = parser.parse_args()

    cfg = _LANE_CONFIGS[args.lane]
    ca = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", ca)
    os.environ.setdefault("PGSSLROOTCERT", ca)

    prompt = (
        f"Paste OWNER DSN from Neon project '{cfg['project_hint']}' "
        f"(Database: neondb, Role: neondb_owner): "
    )
    owner_dsn = _sanitize_dsn_input(os.getenv("LANE_NEON_ADMIN_DSN") or prompt_masked(prompt))
    if not owner_dsn:
        print("Aborted: empty DSN.", file=sys.stderr)
        return 2

    parts = urlsplit(owner_dsn)
    host = parts.hostname or ""
    dbname = (parts.path or "/neondb").lstrip("/") or "neondb"
    if not host:
        print("Aborted: invalid Postgres DSN (missing hostname).", file=sys.stderr)
        return 2

    generated_pws: dict[str, str | None] = {}
    print(f"[1/5] Connecting to `{cfg['project_hint']}` ({host} / {dbname}) as owner...")
    with _connect_neon(owner_dsn) as conn:
        print("[2/5] Applying base execution ledger schema & migrations...")
        _apply_migrations(conn, cfg["migrations"])

        print("[3/5] Creating/verifying least-privilege SQL roles & applying grants...")
        conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(sql.Identifier(dbname)))
        conn.execute("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC")

        writer_role = cfg["writer_role"]
        has_writer, generated_pws[writer_role] = _ensure_role(
            conn, writer_role, f"{args.lane.upper()} runtime writer", reset_passwords=args.reset_passwords
        )
        if has_writer:
            conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(dbname), sql.Identifier(writer_role)))
            conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(writer_role)))
            conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {}").format(sql.Identifier(writer_role)))
            conn.execute(sql.SQL("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {}").format(sql.Identifier(writer_role)))
            for tbl in tuple(REQUIRED_RW_TABLES) + tuple(cfg["extra_rw_tables"]):
                conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE ON TABLE public.{} TO {}").format(sql.Identifier(tbl), sql.Identifier(writer_role)))
            for tbl in tuple(REQUIRED_APPEND_TABLES) + tuple(cfg["extra_append_tables"]):
                conn.execute(sql.SQL("GRANT SELECT, INSERT ON TABLE public.{} TO {}").format(sql.Identifier(tbl), sql.Identifier(writer_role)))
            conn.execute(sql.SQL("GRANT SELECT ON TABLE public.execution_ledger_schema TO {}").format(sql.Identifier(writer_role)))
            conn.execute(sql.SQL("REVOKE UPDATE, DELETE ON TABLE public.order_events FROM {}").format(sql.Identifier(writer_role)))
            conn.execute(sql.SQL("REVOKE DELETE ON ALL TABLES IN SCHEMA public FROM {}").format(sql.Identifier(writer_role)))
            print(f"  Applied RW/append/append-only grants to `{writer_role}`.")

        risk_role = cfg["risk_role"]
        if risk_role:
            has_risk, generated_pws[risk_role] = _ensure_role(
                conn, risk_role, "F09 daily-risk baseline capture", reset_passwords=args.reset_passwords
            )
            if has_risk:
                conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(dbname), sql.Identifier(risk_role)))
                conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(risk_role)))
                conn.execute(sql.SQL("GRANT SELECT, INSERT ON TABLE public.account_risk_snapshots TO {}").format(sql.Identifier(risk_role)))
                conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE ON TABLE public.risk_capture_leases TO {}").format(sql.Identifier(risk_role)))
                conn.execute(sql.SQL("GRANT SELECT ON TABLE public.f09_forward_cycles, public.f09_forward_symbol_decisions TO {}").format(sql.Identifier(risk_role)))
                print(f"  Applied baseline capture grants to `{risk_role}`.")

        reader_role = cfg["reader_role"]
        if reader_role:
            has_reader, generated_pws[reader_role] = _ensure_role(
                conn, reader_role, "read-only Watchtower/Render reader", reset_passwords=args.reset_passwords
            )
            if has_reader:
                conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(dbname), sql.Identifier(reader_role)))
                conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(sql.Identifier(reader_role)))
                conn.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(sql.Identifier(reader_role)))
                print(f"  Applied SELECT-only grants to `{reader_role}`.")

        print("[4/5] Verifying effective privileges & schema parity (decision_id & f09_decision_audit)...")
        has_dec_id = bool(
            conn.execute(
                """
                SELECT 1 FROM information_schema.columns
                WHERE table_schema = 'public' AND table_name = 'f09_forward_symbol_decisions' AND column_name = 'decision_id'
                """
            ).fetchone()
        )
        has_audit = bool(
            conn.execute(
                """
                SELECT 1 FROM information_schema.tables
                WHERE table_schema = 'public' AND table_name = 'f09_decision_audit'
                """
            ).fetchone()
        )
        print(f"  decision_id exists: {has_dec_id} | f09_decision_audit exists: {has_audit}")
        if not has_dec_id or not has_audit:
            raise RuntimeError(f"Schema check failed: decision_id={has_dec_id}, f09_decision_audit={has_audit}")
        if args.lane == "x01":
            stuck_flat = conn.execute(
                """
                SELECT COUNT(*) FROM order_intents
                WHERE account_id = 'deribit_testnet_x01'
                  AND protection_state IN ('FLAT_VERIFIED', 'FLAT_UNEXPLAINED')
                  AND CAST(required_protection_quantity AS NUMERIC) <> 0
                """
            ).fetchone()[0]
            unresolved_cnt = conn.execute(
                """
                SELECT COUNT(*) FROM order_intents
                WHERE account_id = 'deribit_testnet_x01'
                  AND (
                    (reduce_only = FALSE AND state IN ('INTENT_CREATED','SUBMITTING','ACKNOWLEDGED','PARTIALLY_FILLED','UNKNOWN','RECONCILING'))
                    OR (reduce_only = TRUE AND state IN ('INTENT_CREATED','SUBMITTING','UNKNOWN','RECONCILING'))
                    OR (reduce_only = FALSE AND CAST(filled_quantity AS NUMERIC) > 0
                        AND (protection_state NOT IN ('PROTECTED','FLAT_VERIFIED')
                             OR (protection_state = 'PROTECTED' AND CAST(protected_quantity AS NUMERIC) < CAST(required_protection_quantity AS NUMERIC))
                             OR (protection_state = 'FLAT_VERIFIED' AND CAST(required_protection_quantity AS NUMERIC) <> 0)))
                  )
                """
            ).fetchone()[0]
            print(f"  X01 order_intents check: unresolved={unresolved_cnt} | flat_with_nonzero_req={stuck_flat}")
        if has_writer:
            row = conn.execute(
                """
                SELECT
                    has_table_privilege(%s, 'public.order_intents', 'UPDATE') AS rw_intents,
                    has_table_privilege(%s, 'public.order_intents', 'DELETE') AS del_intents,
                    has_table_privilege(%s, 'public.order_events', 'INSERT') AS ins_events,
                    has_table_privilege(%s, 'public.order_events', 'UPDATE') AS upd_events,
                    has_table_privilege(%s, 'public.order_events', 'DELETE') AS del_events,
                    has_table_privilege(%s, 'public.f09_forward_symbol_decisions', 'INSERT') AS ins_f09,
                    has_table_privilege(%s, 'public.f09_decision_audit', 'INSERT') AS ins_audit
                """,
                (writer_role,) * 7,
            ).fetchone()
            print(
                f"  {writer_role}: rw_intents={row[0]} del_intents={row[1]} "
                f"ins_events={row[2]} upd_events={row[3]} del_events={row[4]} ins_f09={row[5]} ins_audit={row[6]}"
            )
            if not (row[0] and row[2] and row[5] and row[6]) or (row[1] or row[3] or row[4]):
                raise RuntimeError(f"Least-privilege check failed for `{writer_role}`: {row}")

    _print_secret_summary(args.lane, host, dbname, cfg, generated_pws)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
