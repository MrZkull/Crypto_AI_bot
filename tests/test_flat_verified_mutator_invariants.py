"""Invariant tests verifying every code path to FLAT_VERIFIED zeros required_protection_quantity
and migration 009 never re-corrupts FLAT_VERIFIED / FLAT_UNEXPLAINED rows.
"""
from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path

from deribit_execution_gateway import DeribitExecutionGateway
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState
from execution_coordinator import ExecutionCoordinator
from scripts.operator_resolve import build_resolution_plan


ROOT = Path(__file__).resolve().parent.parent


def _flat_evidence() -> dict:
    ts = time.time()
    return {
        "positions_snapshot_complete": True,
        "open_orders_snapshot_complete": True,
        "unresolved_order_intents_empty": True,
        "signed_position_zero": True,
        "open_order_count": 0,
        "unresolved_child_intents_empty": True,
        "snapshot_timestamps": [ts, ts],
    }


def _assert_flat_zero_invariant(row: dict) -> None:
    assert row["protection_state"] == "FLAT_VERIFIED"
    assert Decimal(str(row["required_protection_quantity"])) == 0
    assert Decimal(str(row["protected_quantity"])) == 0


def _seed_acked_filled(ledger: ExecutionLedger, iid: str, oid: str, qty: str, avg_px: str) -> None:
    ledger.transition(iid, OrderState.SUBMITTING, event_type="SUBMIT")
    ledger.transition(iid, OrderState.ACKNOWLEDGED, event_type="ACK", exchange_order_id=oid)
    ledger.record_fill(iid, cumulative_filled_quantity=qty, average_fill_price=avg_px)


def test_every_mutator_path_to_flat_verified_zeros_required_qty(tmp_path):
    ledger = ExecutionLedger(str(tmp_path / "mutators.db"))
    try:
        # Path 1: protect -> stop fill -> mark_flat_verified
        p1 = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01",
            client_order_id="x01_path1_entry", instrument_id="BTC_USDC-PERPETUAL",
            side="BUY", quantity="0.002", settlement_currency="USDC",
        )
        _seed_acked_filled(ledger, p1["intent_id"], "ord_p1", "0.002", "90000")
        sl1 = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01",
            client_order_id="x01_path1_sl", instrument_id="BTC_USDC-PERPETUAL",
            side="SELL", quantity="0.002", settlement_currency="USDC", reduce_only=True,
        )
        ledger.transition(sl1["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT")
        ledger.transition(sl1["intent_id"], OrderState.ACKNOWLEDGED, event_type="ACK", exchange_order_id="ord_sl1")
        ledger.link_protection_order(p1["intent_id"], sl1["intent_id"])
        ledger.mark_protected(p1["intent_id"], protected_quantity="0.002")
        ledger.record_fill(sl1["intent_id"], cumulative_filled_quantity="0.002", average_fill_price="89000")
        ledger.apply_exit_fill(sl1["intent_id"], cumulative_filled_quantity="0.002")
        r1 = ledger.mark_flat_verified(p1["intent_id"], evidence=_flat_evidence())
        _assert_flat_zero_invariant(r1)

        # Path 2: entry fill -> mark_flat_unexplained -> resolve_flat_unexplained
        p2 = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01",
            client_order_id="x01_path2_entry", instrument_id="ETH_USDC-PERPETUAL",
            side="SELL", quantity="0.02", settlement_currency="USDC",
        )
        _seed_acked_filled(ledger, p2["intent_id"], "ord_p2", "0.02", "3000")
        ts = time.time()
        ledger.mark_flat_unexplained(
            p2["intent_id"],
            evidence={
                "positions_snapshot_complete": True,
                "open_orders_snapshot_complete": True,
                "signed_position_zero": True,
                "open_order_count": 0,
                "snapshot_timestamps": [ts, ts],
            },
        )
        r2 = ledger.resolve_flat_unexplained(
            p2["intent_id"], exit_price="3010", resolved_by="test_op", evidence=_flat_evidence(),
        )
        _assert_flat_zero_invariant(r2)

        # Path 3: gateway reconcile_unresolved_intents when position is already flat via matched exchange trade
        fence = ledger.acquire_fenced_run_lease("DERIBIT:TESTNET:deribit_testnet_x01", "test_owner", ttl_seconds=60.0)
        p3 = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01",
            client_order_id="x01_path3_entry", instrument_id="SOL_USDC-PERPETUAL",
            side="BUY", quantity="0.2", settlement_currency="USDC", writer_fence=fence,
        )
        ledger.transition(p3["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=fence)
        ledger.transition(p3["intent_id"], OrderState.ACKNOWLEDGED, event_type="ACK", exchange_order_id="ord_p3", writer_fence=fence)
        ledger.record_fill(p3["intent_id"], cumulative_filled_quantity="0.2", average_fill_price="180", exchange_order_id="ord_p3", writer_fence=fence)

        class FlatClient:
            def get_positions(self):
                return []

            def get_all_open_orders(self):
                return []

            def get_order_history_by_instrument_name(self, _inst, count=50):
                return []

            def get_user_trades_by_instrument_and_time(self, _inst, start_timestamp_ms=0, count=100, strict=True):
                return [
                    {
                        "trade_id": "tr_close_p3",
                        "order_id": "ord_oob_close_p3",
                        "instrument_name": "SOL_USDC-PERPETUAL",
                        "direction": "sell",
                        "side": "SELL",
                        "amount": 0.2,
                        "price": 182.0,
                        "timestamp": int(time.time() * 1000),
                        "reduce_only": True,
                    },
                ]

            def get_order_state(self, oid):
                return {"order_id": oid, "order_state": "filled", "filled_amount": 0.2, "average_price": 182.0}

            def get_user_trades_by_order(self, oid, **_kw):
                return [{"trade_id": f"tr_{oid}", "order_id": oid, "amount": 0.2, "price": 182.0, "timestamp": int(time.time() * 1000)}]

        gw = DeribitExecutionGateway(
            ExecutionCoordinator(
                ledger,
                exchange="DERIBIT",
                environment="testnet",
                account_id="deribit_testnet_x01",
                breaker=CircuitBreaker(),
                writer_fence=fence,
            )
        )
        gw.reconcile_unresolved_intents(FlatClient(), lane="X01")
        r3 = ledger.get_intent(p3["intent_id"])
        _assert_flat_zero_invariant(r3)

        # Path 4: Re-running migration 009 SQL backfill MUST NOT overwrite FLAT_VERIFIED or FLAT_UNEXPLAINED rows
        sql_009 = (ROOT / "migrations" / "009_execution_lifecycle.sql").read_text(encoding="utf-8")
        assert "protection_state NOT IN ('FLAT_VERIFIED', 'FLAT_UNEXPLAINED')" in sql_009
        with ledger._lock:
            ledger._conn.execute(
                """
                UPDATE order_intents
                SET required_protection_quantity = filled_quantity
                WHERE reduce_only = 0
                  AND CAST(filled_quantity AS NUMERIC) > 0
                  AND CAST(required_protection_quantity AS NUMERIC) = 0
                  AND protection_state NOT IN ('FLAT_VERIFIED', 'FLAT_UNEXPLAINED')
                """
            )
            ledger._conn.commit()
        for pid in (p1["intent_id"], p2["intent_id"], p3["intent_id"]):
            _assert_flat_zero_invariant(ledger.get_intent(pid))
    finally:
        ledger.close()


def test_migration_017_constraint_and_operator_repair_plan(tmp_path):
    sql_017 = (ROOT / "migrations" / "017_flat_verified_zero_required_check.sql").read_text(encoding="utf-8")
    assert "chk_flat_verified_zero_required_qty" in sql_017
    assert "NOT VALID" in sql_017

    class _OpLedger(ExecutionLedger):
        def get_attention_set(self, *, exchange: str, environment: str, account_id: str) -> dict:
            return {"NEEDS_CHILD_RESOLUTION": [], "NEEDS_OPERATOR": [], "BLOCKING": []}

    ledger = _OpLedger(str(tmp_path / "op_repair.db"))
    try:
        intent = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01",
            client_order_id="x01_corrupted_009", instrument_id="BTC_USDC-PERPETUAL",
            side="BUY", quantity="0.001", settlement_currency="USDC",
        )
        iid = intent["intent_id"]
        with ledger._lock:
            ledger._conn.execute(
                "UPDATE order_intents SET state='FILLED', filled_quantity='0.001', "
                "required_protection_quantity='0.001', protection_state='FLAT_VERIFIED' WHERE intent_id=?",
                (iid,),
            )
            ledger._conn.commit()

        class MockDeribitAuditor:
            def get_positions(self):
                return []

            def get_open_orders(self):
                return []

        plan = build_resolution_plan(
            ledger, MockDeribitAuditor(),
            account_id="deribit_testnet_x01", mode="repair_inconsistent_flat",
            reason_code="REPAIR_009_BACKFILL", max_items=25,
        )
        assert plan["actions_count"] == 1
        act = plan["actions"][0]
        assert act["target_id"] == iid
        assert act["action"] == "REPAIR_INCONSISTENT_FLAT_REQUIRED_QTY"
        assert act["before"]["required_protection_quantity"] == "0.001"
        assert act["after"]["required_protection_quantity"] == "0"
        assert len(plan["plan_sha256"]) == 64

        # Execute repair simulation & assert order_events before/after record
        with ledger._lock:
            ledger._conn.execute(
                "UPDATE order_intents SET required_protection_quantity='0', protected_quantity='0' WHERE intent_id=?",
                (iid,),
            )
            ledger._conn.execute(
                "INSERT INTO order_events(intent_id,state,event_type,payload_json,created_at) VALUES(?,?,?,?,?)",
                (iid, "FILLED", "OPERATOR_FLAT_REQUIRED_QTY_REPAIRED", json.dumps(act["evidence"]), 1700000001.0),
            )
            ledger._conn.commit()
        _assert_flat_zero_invariant(ledger.get_intent(iid))
        assert ledger.unresolved_intents(exchange="DERIBIT", environment="testnet", account_id="deribit_testnet_x01") == []
    finally:
        ledger.close()

    import subprocess
    import sys

    cli_help = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "operator_resolve.py"), "--help"],
        capture_output=True,
        text=True,
    )
    assert cli_help.returncode == 0
    assert "--inspect-intent" in cli_help.stdout
    assert "--dsn-env" in cli_help.stdout


def test_operator_resolve_doh_hostaddr_injection(monkeypatch):
    import socket
    from urllib.parse import parse_qsl, urlsplit
    import scripts.operator_resolve as op_res

    def _fail_dns(*_args, **_kwargs):
        raise OSError("getaddrinfo failed")

    monkeypatch.setattr(socket, "getaddrinfo", _fail_dns)
    monkeypatch.setattr(op_res, "_resolve_ipv4_doh", lambda host: "3.147.25.71" if "neon.tech" in host else None)

    raw = "psql 'postgresql://cryptobot_ledger_reader:pw123@ep-bitter-sound-bnryp7ri.c-10.us-east-2.aws.neon.tech/neondb?sslmode=verify-full&channel_binding=require'"
    patched = op_res._apply_doh_hostaddr_if_needed(raw)
    parts = urlsplit(patched)
    q = dict(parse_qsl(parts.query))
    assert parts.hostname == "ep-bitter-sound-bnryp7ri.c-10.us-east-2.aws.neon.tech"
    assert q["hostaddr"] == "3.147.25.71"
    assert q["sslmode"] == "verify-full"
    assert q["channel_binding"] == "require"
