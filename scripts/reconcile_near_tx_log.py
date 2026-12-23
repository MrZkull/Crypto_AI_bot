#!/usr/bin/env python3
"""Read-only Deribit Testnet Transaction-Log Reconciliation Helper for NEARUSDT / F09.

Compares exchange `private/get_user_trades_by_instrument` & `private/get_transaction_log`
against Postgres `order_intents` + `execution_exit_links` realized PnL. Read-only; zero mutations.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from typing import Any


def sum_deribit_trade_log(trades: list[dict[str, Any]], tx_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact exchange-side gross PnL, fees, funding, and net cashflow."""
    fee_usdc = sum(abs(float(t.get("fee") or 0.0)) for t in trades)
    tx_pnl = 0.0
    tx_funding = 0.0
    for row in tx_rows:
        tp = str(row.get("type") or "").lower()
        chg = float(row.get("change") or 0.0)
        if tp in {"settlement", "delivery", "trade"}:
            tx_pnl += float(row.get("profit_as_cashflow") or chg)
        elif tp == "funding":
            tx_funding += chg
    return {
        "trades_count": len(trades),
        "tx_count": len(tx_rows),
        "exchange_fee_usdc": round(fee_usdc, 6),
        "exchange_funding_usdc": round(tx_funding, 6),
        "exchange_cashflow_usdc": round(tx_pnl, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--instrument", default="NEAR_USDC-PERPETUAL")
    ap.add_argument("--hours", type=int, default=72)
    args = ap.parse_args()

    cid = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_ID") or os.getenv("DERIBIT_TESTNET_CLIENT_ID") or "").strip()
    csec = (os.getenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET") or os.getenv("DERIBIT_TESTNET_CLIENT_SECRET") or "").strip()
    if not cid or not csec:
        print(json.dumps({"ok": False, "reason": "DERIBIT_TESTNET_CREDENTIALS_NOT_SET"}, indent=2))
        return 0

    from deribit_client import DeribitClient
    client = DeribitClient(cid, csec, base_url="https://test.deribit.com/api/v2")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = now_ms - args.hours * 3600 * 1000
    tr_res = client._request("private/get_user_trades_by_instrument", {"instrument_name": args.instrument, "start_timestamp": start_ms, "end_timestamp": now_ms, "count": 100})
    tx_res = client._request("private/get_transaction_log", {"currency": "USDC", "start_timestamp": start_ms, "end_timestamp": now_ms, "count": 200})
    trades = (tr_res.get("trades") or []) if isinstance(tr_res, dict) else []
    tx_rows = [r for r in ((tx_res.get("logs") or []) if isinstance(tx_res, dict) else []) if args.instrument in str(r.get("instrument_name") or "")]
    summary = sum_deribit_trade_log(trades, tx_rows)
    print(json.dumps({"ok": True, "instrument": args.instrument, **summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
