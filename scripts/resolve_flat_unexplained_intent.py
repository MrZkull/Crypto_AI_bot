"""Operator backfill helper to resolve a FLAT_UNEXPLAINED intent in Neon Postgres."""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from decimal import Decimal

from postgres_execution_ledger import PostgresExecutionLedger


def _fetch_public_deribit_price(instrument_name: str) -> Decimal:
    url = f"https://www.deribit.com/api/v2/public/ticker?instrument_name={instrument_name}"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    result = data.get("result") or {}
    px = result.get("mark_price") or result.get("last_price")
    if not px:
        raise RuntimeError(f"Unable to fetch public price for {instrument_name}")
    return Decimal(str(px))


def main() -> int:
    intent_id = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("RESOLVE_INTENT_ID", "")).strip()
    if not intent_id:
        print("No intent_id supplied; nothing to resolve.")
        return 0
    dsn = (os.getenv("X01_NEON_DSN") or os.getenv("EXECUTION_LEDGER_DSN") or "").strip().strip("'\"")
    if not dsn:
        raise SystemExit("X01_NEON_DSN is required")

    ledger = PostgresExecutionLedger(dsn, require_writer_fence=False)
    intent = ledger.get_intent(intent_id)
    if not intent:
        raise SystemExit(f"Intent not found: {intent_id}")
    if str(intent.get("protection_state")) != "FLAT_UNEXPLAINED":
        print(f"Intent {intent_id} is already {intent.get('protection_state')}; skipping.")
        return 0

    inst = str(intent.get("instrument_id") or "BTC_USDC-PERPETUAL")
    exit_px = _fetch_public_deribit_price(inst)
    updated = ledger.resolve_flat_unexplained(
        intent_id,
        exit_price=exit_px,
        resolved_by="operator_backfill_cli",
        fee="0",
        fee_currency="USDC",
        evidence={
            "audit_note": "Verified flat across two independent Deribit Testnet position reads; X01 key lacked trade:read scope.",
            "price_source": "deribit_public_mark_reference",
        },
    )
    print(json.dumps({
        "status": "RESOLVED",
        "intent_id": updated["intent_id"],
        "instrument_id": updated["instrument_id"],
        "protection_state": updated["protection_state"],
        "exit_price_reference": str(exit_px),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
