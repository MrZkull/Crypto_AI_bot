"""Unit tests for scripts/operator_resolve.py, scoped link deactivation, and X01 stale-parent self-heal."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exchange_reliability import ExecutionLedger, OrderState
import scripts.operator_resolve as operator_resolve
import scripts.run_x01_testnet_exercise as x01_runner


def _seed_protected_parent(
    ledger: ExecutionLedger,
    *,
    account_id: str,
    client_order_id: str,
    stop_client_order_id: str,
    instrument_id: str = "ETH_USDC-PERPETUAL",
    qty: str = "10.0",
    price: str = "3000.0",
    fence=None,
) -> tuple[dict, dict]:
    parent = ledger.create_intent(
        client_order_id=client_order_id,
        exchange="DERIBIT",
        environment="testnet",
        account_id=account_id,
        instrument_id=instrument_id,
        side="SELL",
        quantity=qty,
        settlement_currency="USDC",
        reduce_only=False,
        writer_fence=fence,
    )
    ledger.transition(parent["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=fence)
    ledger.transition(
        parent["intent_id"],
        OrderState.ACKNOWLEDGED,
        event_type="ACK",
        exchange_order_id=f"ex_{client_order_id}",
        writer_fence=fence,
    )
    ledger.record_fill(
        parent["intent_id"],
        cumulative_filled_quantity=qty,
        average_fill_price=price,
        writer_fence=fence,
    )
    stop = ledger.create_intent(
        client_order_id=stop_client_order_id,
        exchange="DERIBIT",
        environment="testnet",
        account_id=account_id,
        instrument_id=instrument_id,
        side="BUY",
        quantity=qty,
        settlement_currency="USDC",
        reduce_only=True,
        writer_fence=fence,
    )
    ledger.transition(stop["intent_id"], OrderState.SUBMITTING, event_type="SUBMIT", writer_fence=fence)
    ledger.transition(
        stop["intent_id"],
        OrderState.ACKNOWLEDGED,
        event_type="ACK",
        exchange_order_id=f"ex_{stop_client_order_id}",
        writer_fence=fence,
    )
    ledger.link_protection_order(parent["intent_id"], stop["intent_id"], writer_fence=fence)
    ledger.mark_protected(parent["intent_id"], protected_quantity=qty, writer_fence=fence)
    return ledger.get_intent(parent["intent_id"]), ledger.get_intent(stop["intent_id"])


class _FakeDeribitAuditor:
    def __init__(self, positions=None, open_orders=None, order_states=None, trades=None):
        self._positions = positions or []
        self._open_orders = open_orders or []
        self._order_states = order_states or {}
        self._trades = trades or {}

    def get_positions(self):
        return list(self._positions)

    def get_open_orders(self):
        return list(self._open_orders)

    def get_order_state(self, order_id: str):
        return self._order_states.get(order_id)

    def get_trades_by_order(self, order_id: str, *, historical: bool):
        return list(self._trades.get((order_id, bool(historical)), []))


def test_deactivate_protection_links_requires_scope_and_isolates_parents(tmp_path: Path) -> None:
    ledger = ExecutionLedger(tmp_path / "ledger.db")
    try:
        fence = ledger.acquire_fenced_run_lease("DERIBIT:TESTNET:test", "owner-1", ttl_seconds=60.0)
        p1, _ = _seed_protected_parent(
            ledger,
            account_id="deribit_testnet_f09",
            client_order_id="f09_p1",
            stop_client_order_id="f09_s1",
            fence=fence,
        )
        p2, _ = _seed_protected_parent(
            ledger,
            account_id="deribit_testnet_x01",
            client_order_id="x01_p2",
            stop_client_order_id="x01_s2",
            fence=fence,
        )

        with pytest.raises(ValueError, match="requires protective_intent_id, parent_intent_id"):
            ledger.deactivate_protection_links(writer_fence=fence)

        deactivated = ledger.deactivate_protection_links(parent_intent_id=p1["intent_id"], writer_fence=fence)
        assert deactivated == 1
        assert ledger.active_protection_links(p1["intent_id"]) == []
        assert len(ledger.active_protection_links(p2["intent_id"])) == 1
    finally:
        ledger.close()


def test_operator_resolve_handles_unprotected_and_flat_unexplained_without_touching_other_parents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "op_resolve.db"
    ledger = ExecutionLedger(db_path)
    try:
        fence = ledger.acquire_fenced_run_lease("DERIBIT:TESTNET:deribit_testnet_f09", "seed", ttl_seconds=60.0)
        # 1) OOB-flattened UNPROTECTED parent with a lingering protection link
        unprot_p, _ = _seed_protected_parent(
            ledger,
            account_id="deribit_testnet_f09",
            client_order_id="f09e_canary_short_se03",
            stop_client_order_id="f09e_canary_short_sl03",
            fence=fence,
        )
        ledger.mark_unprotected(unprot_p["intent_id"], payload={"reason": "oob_close"}, writer_fence=fence)

        # 2) Existing FLAT_UNEXPLAINED parent
        flat_p, _ = _seed_protected_parent(
            ledger,
            account_id="deribit_testnet_f09",
            client_order_id="f09e_legacy_flat",
            stop_client_order_id="f09e_legacy_flat_sl",
            fence=fence,
        )
        ledger.deactivate_protection_links(parent_intent_id=flat_p["intent_id"], writer_fence=fence)
        ts = time.time()
        ledger.mark_flat_unexplained(
            flat_p["intent_id"],
            evidence={
                "positions_snapshot_complete": True,
                "open_orders_snapshot_complete": True,
                "signed_position_zero": True,
                "open_order_count": 0,
                "snapshot_timestamps": [ts, ts],
            },
            writer_fence=fence,
        )

        # 3) Unrelated PROTECTED parent in another account that MUST remain protected
        other_p, _ = _seed_protected_parent(
            ledger,
            account_id="deribit_testnet_x01",
            client_order_id="x01_other_protected",
            stop_client_order_id="x01_other_protected_sl",
            fence=fence,
        )
        ledger.release_fenced_run_lease(fence)
    finally:
        ledger.close()

    class _WrappedSqliteLedger(ExecutionLedger):
        def __init__(self, _dsn, **_kwargs):
            super().__init__(db_path)

        def get_attention_set(self, *, exchange: str, environment: str, account_id: str) -> dict:
            cur_rows = self._conn.execute(
                "SELECT * FROM order_intents WHERE exchange=? AND environment=? AND account_id=?",
                (str(exchange).upper(), str(environment).lower(), str(account_id)),
            ).fetchall()
            rows = [dict(r) for r in cur_rows if not bool(r["reduce_only"])]
            return {
                "NEEDS_CHILD_RESOLUTION": [],
                "NEEDS_OPERATOR": [r for r in rows if r.get("protection_state") == "FLAT_UNEXPLAINED"],
                "BLOCKING": [r for r in rows if r.get("protection_state") == "UNPROTECTED"],
            }

        def record_operator_resolution(self, **_kwargs):
            return None

    auditor = _FakeDeribitAuditor(positions=[], open_orders=[])
    monkeypatch.setenv("EXECUTION_LEDGER_DSN", "sqlite://unused")
    monkeypatch.setenv("DERIBIT_TESTNET_READONLY_CLIENT_ID", "cid")
    monkeypatch.setenv("DERIBIT_TESTNET_READONLY_CLIENT_SECRET", "csec")

    with (
        patch.object(operator_resolve, "PostgresExecutionLedger", _WrappedSqliteLedger),
        patch.object(operator_resolve, "ReadOnlyDeribitAuditor", return_value=auditor),
    ):
        # Dry-run first to get plan_sha256
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "operator_resolve.py",
                "--account-id",
                "deribit_testnet_f09",
                "--mode",
                "all",
                "--reason-code",
                "TEST_CLEANUP",
            ],
        )
        assert operator_resolve.main() == 0
        dry_out = json.loads(capsys.readouterr().out)
        assert dry_out["dry_run"] is True
        assert dry_out["actions_count"] == 2
        plan_sha = dry_out["plan_sha256"]

        # Execute with confirmed SHA-256
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "operator_resolve.py",
                "--account-id",
                "deribit_testnet_f09",
                "--mode",
                "all",
                "--reason-code",
                "TEST_CLEANUP",
                "--execute",
                "--confirm-sha256",
                plan_sha,
            ],
        )
        assert operator_resolve.main() == 0
        exec_out = json.loads(capsys.readouterr().out)
        assert exec_out["dry_run"] is False
        assert exec_out["applied_count"] == 2

    verify_ledger = ExecutionLedger(db_path)
    try:
        assert verify_ledger.get_intent(unprot_p["intent_id"])["protection_state"] == "FLAT_VERIFIED"
        assert verify_ledger.get_intent(flat_p["intent_id"])["protection_state"] == "FLAT_VERIFIED"
        assert verify_ledger.active_protection_links(unprot_p["intent_id"]) == []
        assert verify_ledger.get_intent(other_p["intent_id"])["protection_state"] == "PROTECTED"
        assert len(verify_ledger.active_protection_links(other_p["intent_id"])) == 1
    finally:
        verify_ledger.close()


def test_x01_heal_stale_protected_parents_if_flat(tmp_path: Path) -> None:
    ledger = ExecutionLedger(tmp_path / "x01_heal.db")
    try:
        fence = ledger.acquire_fenced_run_lease("DERIBIT:TESTNET:deribit_testnet_x01", "x01", ttl_seconds=60.0)
        stale_x01, _ = _seed_protected_parent(
            ledger,
            account_id="deribit_testnet_x01",
            client_order_id="x01_998559_01c41c8778_en",
            stop_client_order_id="x01_998559_01c41c8778_sl",
            instrument_id="BTC_USDC-PERPETUAL",
            qty="0.0005",
            price="95000.0",
            fence=fence,
        )

        class _FlatClient:
            def get_positions(self):
                return []

            def get_all_open_orders(self):
                return []

        class _FakeGw:
            def _lease_kwargs(self):
                return {"writer_fence": fence}

        healed = x01_runner._heal_stale_protected_parents_if_flat(
            _FlatClient(), _FakeGw(), ledger, "deribit_testnet_x01", lane="X01"
        )
        assert len(healed) == 1
        assert healed[0]["intent_id"] == stale_x01["intent_id"]
        assert ledger.get_intent(stale_x01["intent_id"])["protection_state"] == "FLAT_VERIFIED"
        assert ledger.active_protection_links(stale_x01["intent_id"]) == []
    finally:
        ledger.close()
