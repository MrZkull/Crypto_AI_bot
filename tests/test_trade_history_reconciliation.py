from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any
import pytest

from deribit_execution_gateway import DeribitExecutionGateway
from exchange_reliability import (
    CircuitBreaker,
    ExecutionLedger,
    OrderState,
    ProtectionInvariantError,
    UnresolvedExecutionState,
    WriterFence,
)
from execution_coordinator import ExecutionCoordinator


def _acquire_fence(ledger: ExecutionLedger, lease_key: str, owner_id: str) -> WriterFence:
    res = ledger.acquire_fenced_run_lease(lease_key=lease_key, owner_id=owner_id, ttl_seconds=300)
    if isinstance(res, WriterFence):
        return res
    if isinstance(res, dict):
        if isinstance(res.get("writer_fence"), WriterFence):
            return res["writer_fence"]
        return WriterFence(
            lease_key=str(res.get("lease_key") or lease_key),
            owner_id=str(res.get("owner_id") or owner_id),
            generation=int(res["generation"]),
        )
    raise AssertionError(f"Unexpected lease return type: {type(res)!r}")


def _make_stack(
    tmp_path: Path,
    *,
    db_name: str = "reconcile.sqlite",
    account_id: str = "deribit_testnet_x01",
    lease_key: str = "x01-test-lease",
):
    ledger = ExecutionLedger(tmp_path / db_name)
    fence = _acquire_fence(ledger, lease_key=lease_key, owner_id=f"owner-{account_id}")
    coord = ExecutionCoordinator(
        ledger,
        CircuitBreaker(),
        exchange="DERIBIT",
        environment="testnet",
        account_id=account_id,
        writer_fence=fence,
    )
    gw = DeribitExecutionGateway(coord)
    return ledger, coord, gw, fence


def _seed_sanitized_filled_unprotected_entry(
    ledger: ExecutionLedger,
    fence: WriterFence,
    *,
    account_id: str = "deribit_testnet_x01",
    client_order_id: str = "x01_sanitized_entry_en",
    instrument_id: str = "SOL_USDC-PERPETUAL",
    side: str = "SELL",
    quantity: str = "0.367",
    avg_price: str = "68.027",
    exchange_order_id: str = "USDC-TEST-ENTRY-001",
) -> dict:
    """Sanitized fixture modeled on Neon row c991f414-90fc-548f-a580-56a089e9d3e5."""
    intent = ledger.create_intent(
        exchange="DERIBIT",
        environment="testnet",
        account_id=account_id,
        client_order_id=client_order_id,
        instrument_id=instrument_id,
        side=side,
        quantity=quantity,
        settlement_currency="USDC",
        reduce_only=False,
        payload={"label": client_order_id, "order_type": "limit", "price": float(avg_price)},
        enforce_unresolved_gate=False,
        writer_fence=fence,
    )
    iid = intent["intent_id"]
    ledger.transition(iid, OrderState.SUBMITTING, event_type="SUBMISSION_CLAIMED", writer_fence=fence)
    ledger.transition(
        iid,
        OrderState.ACKNOWLEDGED,
        exchange_order_id=exchange_order_id,
        event_type="ORDER_ACK",
        writer_fence=fence,
    )
    ledger.record_fill(
        iid,
        cumulative_filled_quantity=quantity,
        average_fill_price=avg_price,
        exchange_order_id=exchange_order_id,
        payload={"exchange_order_state": "filled"},
        writer_fence=fence,
    )
    ledger.mark_unprotected(iid, payload={"reason": "protective_order_mutation_requested"}, writer_fence=fence)
    return ledger.get_intent(iid)


class FakeDeribitClient:
    """Deterministic read-only Deribit Testnet stub for reconciliation evidence tests."""

    def __init__(
        self,
        *,
        open_orders: list[dict] | None = None,
        positions_reads: list[list[dict]] | None = None,
        order_history: list[dict] | None = None,
        user_trades: list[dict] | None = None,
        fail_on: str | None = None,
    ) -> None:
        self.open_orders = list(open_orders or [])
        self.positions_reads = list(positions_reads if positions_reads is not None else [[], []])
        self.order_history = list(order_history or [])
        self.user_trades = list(user_trades or [])
        self.fail_on = fail_on
        self.positions_call_count = 0
        self.trade_history_calls: list[dict[str, Any]] = []

    def get_all_open_orders(self) -> list[dict]:
        if self.fail_on == "open_orders":
            raise RuntimeError("simulated open_orders timeout")
        return list(self.open_orders)

    def get_positions(self) -> list[dict]:
        self.positions_call_count += 1
        if self.fail_on == "positions_first" and self.positions_call_count == 1:
            raise RuntimeError("simulated positions read #1 timeout")
        if self.fail_on == "positions_second" and self.positions_call_count == 2:
            raise RuntimeError("simulated positions read #2 timeout")
        idx = min(self.positions_call_count - 1, len(self.positions_reads) - 1)
        return list(self.positions_reads[idx])

    def get_order_history_by_instrument_name(self, instrument_name: str, count: int = 50) -> list[dict]:
        if self.fail_on == "order_history":
            raise RuntimeError("simulated order_history timeout")
        return [r for r in self.order_history if r.get("instrument_name") == instrument_name]

    def get_user_trades_by_instrument_and_time(
        self,
        instrument_name: str,
        start_timestamp_ms: int,
        end_timestamp_ms: int | None = None,
        *,
        count: int = 100,
        strict: bool = True,
    ) -> list[dict]:
        self.trade_history_calls.append(
            {
                "instrument_name": instrument_name,
                "start_timestamp_ms": start_timestamp_ms,
                "end_timestamp_ms": end_timestamp_ms,
                "count": count,
            }
        )
        if self.fail_on == "user_trades":
            raise RuntimeError("simulated user_trades timeout")
        return [
            t
            for t in self.user_trades
            if t.get("instrument_name") == instrument_name
            and int(t.get("timestamp", 0)) >= int(start_timestamp_ms)
        ]


# ---------------------------------------------------------------------------
# Step 1 Diagnostic Bugs (confirmed on Neon dump)
# ---------------------------------------------------------------------------


def test_filled_reduce_only_exit_does_not_block_new_entry(tmp_path):
    """Step 1 Bug 2: Filled reduce-only exit intents (protection_state=NOT_APPLICABLE) must not block new entries."""
    ledger, _, _, fence = _make_stack(tmp_path, db_name="bug2_reduce_only.sqlite")
    parent = _seed_sanitized_filled_unprotected_entry(ledger, fence)

    exit_intent = ledger.create_intent(
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_x01",
        client_order_id="x01_sanitized_exit_ex",
        instrument_id="SOL_USDC-PERPETUAL",
        side="BUY",
        quantity="0.367",
        settlement_currency="USDC",
        reduce_only=True,
        enforce_unresolved_gate=False,
        writer_fence=fence,
    )
    eid = exit_intent["intent_id"]
    ledger.transition(eid, OrderState.SUBMITTING, event_type="SUBMITTING", writer_fence=fence)
    ledger.transition(eid, OrderState.ACKNOWLEDGED, exchange_order_id="USDC-TEST-EXIT-001", event_type="ACK", writer_fence=fence)
    ledger.record_fill(
        eid,
        cumulative_filled_quantity="0.367",
        average_fill_price="67.500",
        exchange_order_id="USDC-TEST-EXIT-001",
        writer_fence=fence,
    )
    ledger.link_exit_order(parent["intent_id"], eid, writer_fence=fence)
    ledger.apply_exit_fill(eid, "0.367", writer_fence=fence)
    ledger.mark_flat_verified(
        parent["intent_id"],
        evidence={
            "positions_snapshot_complete": True,
            "open_orders_snapshot_complete": True,
            "unresolved_order_intents_empty": True,
            "signed_position_zero": True,
            "open_order_count": 0,
            "unresolved_child_intents_empty": True,
        },
        writer_fence=fence,
    )

    # New entry must be admitted; filled reduce-only exit must NOT block create_intent.
    next_entry = ledger.create_intent(
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_x01",
        client_order_id="x01_next_entry_after_flat",
        instrument_id="SOL_USDC-PERPETUAL",
        side="BUY",
        quantity="0.1",
        settlement_currency="USDC",
        reduce_only=False,
        enforce_unresolved_gate=True,
        writer_fence=fence,
    )
    assert next_entry["state"] == OrderState.INTENT_CREATED.value


def test_postgres_migration_sql_does_not_reset_flat_verified_required_protection_qty():
    """Step 1 Bug 1: Postgres migration SQL must exclude FLAT_VERIFIED and FLAT_UNEXPLAINED rows."""
    pg_text = " ".join(Path("postgres_execution_ledger.py").read_text(encoding="utf-8").split())
    backfill_stmt = (
        "UPDATE order_intents SET required_protection_quantity=filled_quantity "
        "WHERE reduce_only=FALSE AND CAST(filled_quantity AS NUMERIC)>0 "
        "AND CAST(required_protection_quantity AS NUMERIC)=0"
    )
    assert backfill_stmt in pg_text, "Expected required_protection_quantity backfill statement in postgres_execution_ledger.py"
    guarded_stmt = backfill_stmt + " AND protection_state NOT IN ('FLAT_VERIFIED','FLAT_UNEXPLAINED')"
    assert guarded_stmt in pg_text, (
        "Postgres backfill must exclude FLAT_VERIFIED and FLAT_UNEXPLAINED rows on every startup/migration"
    )


# ---------------------------------------------------------------------------
# Step 2 Mentor Evidence Table & Edge Cases
# ---------------------------------------------------------------------------


def test_reconcile_filled_unprotected_entry_from_trade_history_real_row_fixture(tmp_path):
    """Sanitized real row: filled entry, UNPROTECTED, flat on 2 reads, empty order history, real closing trade."""
    ledger, _, gw, fence = _make_stack(tmp_path, db_name="trade_hist_happy.sqlite")
    parent = _seed_sanitized_filled_unprotected_entry(ledger, fence)
    created_ms = int(float(parent["created_at"]) * 1000)

    client = FakeDeribitClient(
        open_orders=[],
        positions_reads=[[], []],
        order_history=[],
        user_trades=[
            {
                "trade_id": "USDC-TRD-9001",
                "order_id": "USDC-EX-9001",
                "instrument_name": "SOL_USDC-PERPETUAL",
                "direction": "buy",
                "amount": 0.367,
                "price": 67.50,
                "fee": 0.012,
                "fee_currency": "USDC",
                "timestamp": created_ms + 5000,
                "reduce_only": True,
            }
        ],
    )

    gw.reconcile_unresolved_intents(client)

    updated = ledger.get_intent(parent["intent_id"])
    assert client.positions_call_count >= 2, "Must verify instrument flat on two separate position reads"
    assert len(client.trade_history_calls) >= 1, "Must query user-trade history over time range"
    assert updated["protection_state"] == "FLAT_VERIFIED"
    assert Decimal(str(updated["required_protection_quantity"])) == Decimal("0")

    # Verify exit allocation came from actual trade price/fee, not fabricated entry price
    events = ledger.events(parent["intent_id"])
    exit_events = [e for e in events if e["event_type"] == "EXIT_FILL_APPLIED"]
    assert len(exit_events) == 1
    payload_str = str(exit_events[0]["payload_json"])
    assert "USDC-TRD-9001" in payload_str
    assert "67.5" in payload_str
    assert "0.012" in payload_str


def test_reconcile_flat_without_trade_history_marks_flat_unexplained_no_synthetic_fill(tmp_path):
    """Flat on 2 reads but empty trade history -> terminal FLAT_UNEXPLAINED, exit price NULL, no fabricated fill."""
    ledger, _, gw, fence = _make_stack(tmp_path, db_name="flat_unexplained.sqlite")
    parent = _seed_sanitized_filled_unprotected_entry(ledger, fence)

    client = FakeDeribitClient(
        open_orders=[],
        positions_reads=[[], []],
        order_history=[],
        user_trades=[],
    )

    gw.reconcile_unresolved_intents(client)

    updated = ledger.get_intent(parent["intent_id"])
    assert updated["protection_state"] == "FLAT_UNEXPLAINED"
    events = ledger.events(parent["intent_id"])
    assert not any(e["event_type"] == "EXIT_FILL_APPLIED" for e in events), (
        "Must never fabricate a synthetic exit fill when trade history is missing"
    )
    unexplained_events = [e for e in events if e["event_type"] == "POSITION_FLAT_UNEXPLAINED"]
    assert len(unexplained_events) == 1
    assert '"exit_price":null' in str(unexplained_events[0]["payload_json"]).replace(" ", "")


def test_reconcile_partial_trade_history_evidence_marks_flat_unexplained(tmp_path):
    """Partial trade history (0.200 of 0.367) must NOT mark FLAT_VERIFIED or fabricate the missing 0.167."""
    ledger, _, gw, fence = _make_stack(tmp_path, db_name="partial_evidence.sqlite")
    parent = _seed_sanitized_filled_unprotected_entry(ledger, fence, quantity="0.367")
    created_ms = int(float(parent["created_at"]) * 1000)

    client = FakeDeribitClient(
        open_orders=[],
        positions_reads=[[], []],
        order_history=[],
        user_trades=[
            {
                "trade_id": "USDC-TRD-PARTIAL-1",
                "order_id": "USDC-EX-PARTIAL-1",
                "instrument_name": "SOL_USDC-PERPETUAL",
                "direction": "buy",
                "amount": 0.200,
                "price": 67.40,
                "fee": 0.006,
                "fee_currency": "USDC",
                "timestamp": created_ms + 3000,
                "reduce_only": True,
            }
        ],
    )

    gw.reconcile_unresolved_intents(client)

    updated = ledger.get_intent(parent["intent_id"])
    assert updated["protection_state"] == "FLAT_UNEXPLAINED"


def test_reconcile_two_intents_same_instrument_no_double_counting(tmp_path):
    """Two unresolved entries on the same instrument cannot both claim the same closing trade."""
    ledger, _, gw, fence = _make_stack(tmp_path, db_name="two_intents.sqlite")
    p1 = _seed_sanitized_filled_unprotected_entry(
        ledger, fence, client_order_id="x01_two_1", quantity="0.200", exchange_order_id="USDC-EN-1"
    )
    p2 = _seed_sanitized_filled_unprotected_entry(
        ledger, fence, client_order_id="x01_two_2", quantity="0.200", exchange_order_id="USDC-EN-2"
    )
    created_ms = int(float(p1["created_at"]) * 1000)

    # Only ONE closing trade of 0.200 exists ? cannot explain 0.400 total entry exposure.
    client = FakeDeribitClient(
        open_orders=[],
        positions_reads=[[], []],
        order_history=[],
        user_trades=[
            {
                "trade_id": "USDC-TRD-ONLY-ONE",
                "order_id": "USDC-EX-ONLY-ONE",
                "instrument_name": "SOL_USDC-PERPETUAL",
                "direction": "buy",
                "amount": 0.200,
                "price": 67.60,
                "fee": 0.005,
                "fee_currency": "USDC",
                "timestamp": created_ms + 4000,
                "reduce_only": True,
            }
        ],
    )

    gw.reconcile_unresolved_intents(client)

    states = {
        ledger.get_intent(p1["intent_id"])["protection_state"],
        ledger.get_intent(p2["intent_id"])["protection_state"],
    }
    assert states != {"FLAT_VERIFIED"}, "Single 0.200 closing trade must not mark two 0.200 entries FLAT_VERIFIED"
    assert "FLAT_UNEXPLAINED" in states


def test_reconcile_failed_api_call_holds_instrument(tmp_path):
    """Any failed evidence query (positions or trade history) must HOLD the instrument without mutating protection_state."""
    for fail_mode in ("positions_second", "user_trades", "open_orders"):
        ledger, _, gw, fence = _make_stack(tmp_path, db_name=f"fail_{fail_mode}.sqlite")
        parent = _seed_sanitized_filled_unprotected_entry(ledger, fence)
        client = FakeDeribitClient(
            open_orders=[],
            positions_reads=[[], []],
            order_history=[],
            user_trades=[],
            fail_on=fail_mode,
        )

        gw.reconcile_unresolved_intents(client)

        after = ledger.get_intent(parent["intent_id"])
        assert after["protection_state"] == "UNPROTECTED", (
            f"Expected HOLD (UNPROTECTED) when {fail_mode} fails, got {after['protection_state']}"
        )


def test_reconcile_account_and_environment_scope_isolation(tmp_path):
    """Hypothesis 4: Unresolved intent in another account must not be mutated or block this account."""
    ledger = ExecutionLedger(tmp_path / "scope_iso.sqlite")
    fence_f09 = _acquire_fence(ledger, lease_key="f09-lease", owner_id="owner-f09")
    fence_x01 = _acquire_fence(ledger, lease_key="x01-lease", owner_id="owner-x01")

    f09_parent = _seed_sanitized_filled_unprotected_entry(
        ledger, fence_f09, account_id="deribit_testnet_f09", client_order_id="f09_other_acct_en"
    )

    coord_x01 = ExecutionCoordinator(
        ledger,
        CircuitBreaker(),
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_x01",
        writer_fence=fence_x01,
    )
    gw_x01 = DeribitExecutionGateway(coord_x01)
    client = FakeDeribitClient(open_orders=[], positions_reads=[[], []], order_history=[], user_trades=[])

    gw_x01.reconcile_unresolved_intents(client)

    assert ledger.get_intent(f09_parent["intent_id"])["protection_state"] == "UNPROTECTED"
    x01_entry = ledger.create_intent(
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_x01",
        client_order_id="x01_independent_entry",
        instrument_id="SOL_USDC-PERPETUAL",
        side="BUY",
        quantity="0.1",
        settlement_currency="USDC",
        reduce_only=False,
        enforce_unresolved_gate=True,
        writer_fence=fence_x01,
    )
    assert x01_entry["state"] == OrderState.INTENT_CREATED.value


def test_reconcile_idempotent_rerun(tmp_path):
    """Running reconcile_unresolved_intents twice must not duplicate exits or corrupt FLAT_VERIFIED."""
    ledger, _, gw, fence = _make_stack(tmp_path, db_name="idempotent.sqlite")
    parent = _seed_sanitized_filled_unprotected_entry(ledger, fence)
    created_ms = int(float(parent["created_at"]) * 1000)

    client = FakeDeribitClient(
        open_orders=[],
        positions_reads=[[], [], [], []],
        order_history=[],
        user_trades=[
            {
                "trade_id": "USDC-TRD-IDEM-1",
                "order_id": "USDC-EX-IDEM-1",
                "instrument_name": "SOL_USDC-PERPETUAL",
                "direction": "buy",
                "amount": 0.367,
                "price": 67.55,
                "fee": 0.011,
                "fee_currency": "USDC",
                "timestamp": created_ms + 5000,
                "reduce_only": True,
            }
        ],
    )

    gw.reconcile_unresolved_intents(client)
    first_events_count = len(ledger.events(parent["intent_id"]))

    gw.reconcile_unresolved_intents(client)
    second_events_count = len(ledger.events(parent["intent_id"]))

    updated = ledger.get_intent(parent["intent_id"])
    assert updated["protection_state"] == "FLAT_VERIFIED"
    assert Decimal(str(updated["required_protection_quantity"])) == Decimal("0")
    assert second_events_count == first_events_count


def test_protection_link_backfill_refuses_stop_owned_by_other_intent(tmp_path):
    """A protective stop already linked to Parent A must be refused when Parent B tries to link it."""
    ledger, _, _, fence = _make_stack(tmp_path, db_name="foreign_stop.sqlite")
    parent_a = _seed_sanitized_filled_unprotected_entry(
        ledger, fence, client_order_id="parent_a_en", exchange_order_id="USDC-EN-A"
    )
    parent_b = _seed_sanitized_filled_unprotected_entry(
        ledger, fence, client_order_id="parent_b_en", exchange_order_id="USDC-EN-B"
    )
    stop_a = ledger.create_intent(
        exchange="DERIBIT",
        environment="testnet",
        account_id="deribit_testnet_x01",
        client_order_id="stop_owned_by_a",
        instrument_id="SOL_USDC-PERPETUAL",
        side="BUY",
        quantity="0.367",
        settlement_currency="USDC",
        reduce_only=True,
        enforce_unresolved_gate=False,
        writer_fence=fence,
    )
    ledger.transition(stop_a["intent_id"], OrderState.SUBMITTING, event_type="SUB", writer_fence=fence)
    ledger.transition(
        stop_a["intent_id"],
        OrderState.ACKNOWLEDGED,
        exchange_order_id="USDC-SL-A",
        event_type="ACK",
        writer_fence=fence,
    )

    ledger.link_protection_order(parent_a["intent_id"], stop_a["intent_id"], writer_fence=fence)

    with pytest.raises(ProtectionInvariantError):
        ledger.link_protection_order(parent_b["intent_id"], stop_a["intent_id"], writer_fence=fence)


def test_deribit_client_get_user_trades_merges_recent_and_historical_windows():
    """Default historical=None queries both recent (<24h) and historical (>=24h) windows and deduplicates by trade_id."""
    from deribit_client import DeribitClient

    client = DeribitClient.__new__(DeribitClient)
    calls = []

    def fake_get(path, params):
        calls.append((path, dict(params)))
        if params.get("historical"):
            return {
                "trades": [
                    {"trade_id": "t-old", "timestamp": 1000, "amount": 0.05, "price": 2000.0},
                    {"trade_id": "t-dup", "timestamp": 2000, "amount": 0.05, "price": 2010.0},
                ]
            }
        return {
            "trades": [
                {"trade_id": "t-dup", "timestamp": 2000, "amount": 0.05, "price": 2010.0},
                {"trade_id": "t-new", "timestamp": 3000, "amount": 0.05, "price": 2020.0},
            ]
        }

    client._get = fake_get
    trades = client.get_user_trades_by_instrument_and_time("ETH_USDC-PERPETUAL", start_timestamp_ms=500)
    assert len(calls) == 2
    assert "historical" not in calls[0][1]
    assert calls[1][1].get("historical") is True
    assert [t["trade_id"] for t in trades] == ["t-old", "t-dup", "t-new"]


def test_resolve_flat_unexplained_operator_backfill(tmp_path):
    """Operator can attach verified exit price/fee to a FLAT_UNEXPLAINED intent to promote it to FLAT_VERIFIED."""
    ledger = ExecutionLedger(tmp_path / "backfill.sqlite3", require_writer_fence=True)
    fence = ledger.acquire_fenced_run_lease("lease-bf", "owner-bf")
    try:
        intent = ledger.create_intent(
            exchange="DERIBIT", environment="testnet", account_id="acct-bf",
            client_order_id="entry-bf", instrument_id="ETH_USDC-PERPETUAL",
            side="BUY", quantity="0.1", settlement_currency="USDC",
            reduce_only=False, writer_fence=fence,
        )
        ledger.transition(intent["intent_id"], OrderState.SUBMITTING, writer_fence=fence)
        ledger.transition(intent["intent_id"], OrderState.ACKNOWLEDGED, exchange_order_id="ex-bf", writer_fence=fence)
        ledger.record_fill(intent["intent_id"], cumulative_filled_quantity="0.1", average_fill_price="2000", writer_fence=fence)
        ledger.mark_flat_unexplained(
            intent["intent_id"],
            evidence={
                "reason": "no_trade_history",
                "positions_snapshot_complete": True,
                "open_orders_snapshot_complete": True,
                "signed_position_zero": True,
                "open_order_count": 0,
                "snapshot_timestamps": ["2026-12-10T00:00:00Z", "2026-12-10T00:00:01Z"],
            },
            writer_fence=fence,
        )
        resolved = ledger.resolve_flat_unexplained(
            intent["intent_id"],
            exit_price="2050.5",
            fee="0.12",
            resolved_by="operator-abhi",
            evidence={"ticket": "X01-reconcile"},
            writer_fence=fence,
        )
        assert resolved["protection_state"] == "FLAT_VERIFIED"
        assert resolved["required_protection_quantity"] == "0"
        import json
        rows = ledger._conn.execute(
            "SELECT event_type, payload_json FROM order_events WHERE intent_id=? AND event_type=?",
            (intent["intent_id"], "POSITION_FLAT_UNEXPLAINED_RESOLVED"),
        ).fetchall()
        assert len(rows) == 1
        ev_payload = json.loads(rows[0]["payload_json"])
        assert ev_payload["exit_price"] == "2050.5"
        assert ev_payload["excluded_from_stats"] is False
        assert ev_payload["resolved_by"] == "operator-abhi"
    finally:
        ledger.close()
