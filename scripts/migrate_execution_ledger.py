"""Apply execution-ledger PostgreSQL schema migrations (privileged operation)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from postgres_execution_ledger import PostgresExecutionLedger


def _apply_sql_files(ledger: PostgresExecutionLedger, migrations_dir: Path) -> list[str]:
    applied: list[str] = []
    if not migrations_dir.exists():
        return applied
    sql_files = sorted(migrations_dir.glob("*.sql"))
    with ledger._connect() as conn:
        with conn.cursor() as cur:
            for sql_file in sql_files:
                sql_text = sql_file.read_text(encoding="utf-8").strip()
                if sql_text:
                    cur.execute(sql_text)
                    applied.append(sql_file.name)
        conn.commit()
    return applied


def main() -> int:
    dsn = os.getenv("EXECUTION_LEDGER_MIGRATION_DSN", "").strip()
    if not dsn:
        print("EXECUTION_LEDGER_MIGRATION_DSN is required; no migration attempted.", file=sys.stderr)
        return 2
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "require").strip().lower()
    try:
        ledger = PostgresExecutionLedger(dsn=dsn, sslmode=sslmode, initialize_schema=True)
        applied_sql = _apply_sql_files(ledger, _REPO_ROOT / "migrations")
        ledger._verify_schema()
        with ledger._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COALESCE(MAX(version), 0) AS version FROM execution_ledger_schema")
                row = cur.fetchone()
                version = row["version"] if isinstance(row, dict) else row[0]
    except Exception as exc:
        print(f"Execution-ledger migration failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"Execution-ledger schema verified: version={version} | sql_files={applied_sql}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
