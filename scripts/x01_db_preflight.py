"""Fail-closed PostgreSQL preflight check for X01 Testnet Exercise lanes."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.f09_db_preflight import check_f09_db_privileges


def main() -> int:
    dsn = os.getenv("X01_NEON_DSN", "").strip()
    sslmode = os.getenv("X01_NEON_SSLMODE", os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full")).strip() or "verify-full"
    try:
        report = check_f09_db_privileges(dsn, sslmode=sslmode)
    except Exception as exc:
        print(f"X01_DB_PREFLIGHT_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
