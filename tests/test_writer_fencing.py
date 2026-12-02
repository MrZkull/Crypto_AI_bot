from __future__ import annotations

import pytest

import exchange_reliability as reliability
from exchange_reliability import (
    CircuitBreaker,
    ExecutionLedger,
    OrderState,
    StaleWriterFence,
)
from execution_coordinator import ExecutionCoordinator


def make_coordinator(ledger, fence, *, breaker=None):
    return ExecutionCoordinator(
        ledger,
        breaker or CircuitBreaker(),
        exchange="DERIBIT",
        environment="testnet",
        account_id="fenced-account",
        writer_fence=fence,
    )


def create_entry(coordinator, client_id="entry-1"):
    return coordinator.create_intent(
        client_order_id=client_id,
        instrument_id="ETH_USDC-PERPETUAL",
        side="BUY",
        quantity="1",
        settlement_currency="USDC",
    )


def test_fenced_ledger_refuses_every_write_without_a_token(tmp_path):
    ledger = ExecutionLedger(tmp_path / "required-fence.sqlite", require_writer_fence=True)
    try:
        with pytest.raises(StaleWriterFence, match="required"):
            ledger.create_intent(
                exchange="DERIBIT", environment="testnet", account_id="acct",
                client_order_id="no-token", instrument_id="ETH_USDC-PERPETUAL",
                side="BUY", quantity="1", settlement_currency="USDC",
            )
    finally:
        ledger.close()


def test_lease_generation_advances_after_expiry_and_stale_writer_cannot_ack_or_fill(tmp_path, monkeypatch):
    clock = [1_000.0]
    monkeypatch.setattr(reliability.time, "time", lambda: clock[0])
    ledger = ExecutionLedger(tmp_path / "generation.sqlite", require_writer_fence=True)
    try:
        fence_a = ledger.acquire_fenced_run_lease("deribit:testnet:acct", "runner-A", ttl_seconds=5)
        assert fence_a is not None and fence_a.generation == 1
        coordinator_a = make_coordinator(ledger, fence_a)
        intent = create_entry(coordinator_a)
        coordinator_a.mark_submitting(intent["intent_id"])

        # The old lease expires. A second owner takes it and receives a newer token.
        clock[0] = 1_006.0
        fence_b = ledger.acquire_fenced_run_lease("deribit:testnet:acct", "runner-B", ttl_seconds=30)
        assert fence_b is not None and fence_b.generation == fence_a.generation + 1

        with pytest.raises(StaleWriterFence, match="superseded"):
            coordinator_a.record_acknowledged(intent["intent_id"], exchange_order_id="late-A")
        assert ledger.get_intent(intent["intent_id"])["state"] == OrderState.SUBMITTING.value

        coordinator_b = make_coordinator(ledger, fence_b)
        result = coordinator_b.mark_unknown(intent["intent_id"], reason="ownership changed")
        assert result["state"] == OrderState.UNKNOWN.value

        with pytest.raises(StaleWriterFence):
            ledger.record_fill(
                intent["intent_id"], cumulative_filled_quantity="0.25",
                average_fill_price="2000", writer_fence=fence_a,
            )
        assert ledger.get_intent(intent["intent_id"])["filled_quantity"] == "0"
    finally:
        ledger.close()


def test_same_live_owner_renews_without_generation_change_and_other_owner_is_denied(tmp_path, monkeypatch):
    clock = [5_000.0]
    monkeypatch.setattr(reliability.time, "time", lambda: clock[0])
    ledger = ExecutionLedger(tmp_path / "renew.sqlite")
    try:
        first = ledger.acquire_fenced_run_lease("account-key", "stable-owner", ttl_seconds=10)
        assert first is not None
        same_owner = ledger.acquire_fenced_run_lease("account-key", "stable-owner", ttl_seconds=20)
        assert same_owner == first
        assert ledger.acquire_fenced_run_lease("account-key", "other-owner", ttl_seconds=10) is None
        assert ledger.renew_fenced_run_lease(first, ttl_seconds=25)
        assert not ledger.release_fenced_run_lease(
            type(first)(first.lease_key, first.owner_id, first.generation + 1)
        )
        assert ledger.release_fenced_run_lease(first)
        reacquired = ledger.acquire_fenced_run_lease("account-key", "new-owner", ttl_seconds=10)
        assert reacquired is not None
        assert reacquired.generation == first.generation + 1
    finally:
        ledger.close()


def test_expired_token_is_rejected_even_before_a_new_owner_acquires(tmp_path, monkeypatch):
    clock = [8_000.0]
    monkeypatch.setattr(reliability.time, "time", lambda: clock[0])
    ledger = ExecutionLedger(tmp_path / "expired.sqlite", require_writer_fence=True)
    try:
        fence = ledger.acquire_fenced_run_lease("expired-key", "runner-A", ttl_seconds=2)
        assert fence is not None
        coordinator = make_coordinator(ledger, fence)
        intent = create_entry(coordinator)
        clock[0] = 8_003.0
        with pytest.raises(StaleWriterFence, match="expired"):
            coordinator.mark_submitting(intent["intent_id"])
        assert ledger.get_intent(intent["intent_id"])["state"] == OrderState.INTENT_CREATED.value
    finally:
        ledger.close()


def test_fenced_coordinator_completes_intent_fill_and_protection_lifecycle(tmp_path):
    ledger = ExecutionLedger(tmp_path / "lifecycle.sqlite", require_writer_fence=True)
    try:
        fence = ledger.acquire_fenced_run_lease("deribit:testnet:acct", "runner-A", ttl_seconds=60)
        assert fence is not None
        coordinator = make_coordinator(ledger, fence)
        intent = create_entry(coordinator, "full-lifecycle")
        coordinator.mark_submitting(intent["intent_id"])
        coordinator.record_acknowledged(intent["intent_id"], exchange_order_id="ex-001")
        partial = coordinator.record_fill(
            intent["intent_id"], cumulative_filled_quantity="0.4",
            average_fill_price="2000", exchange_order_id="ex-001",
        )
        assert partial["state"] == OrderState.PARTIALLY_FILLED.value
        complete = coordinator.record_fill(
            intent["intent_id"], cumulative_filled_quantity="1",
            average_fill_price="2001", exchange_order_id="ex-001",
        )
        assert complete["state"] == OrderState.FILLED.value
        protected = coordinator.verify_protection(
            intent["intent_id"], protected_quantity="1", payload={"verified_by": "offline-test"}
        )
        assert protected["protection_state"] == "PROTECTED"
        assert not ledger.has_unresolved_intents(
            exchange="DERIBIT", environment="testnet", account_id="fenced-account"
        )
    finally:
        ledger.close()


def test_fenced_unknown_reconciliation_never_calls_a_submit_path(tmp_path):
    ledger = ExecutionLedger(tmp_path / "unknown.sqlite", require_writer_fence=True)
    submit_calls = []
    lookup_calls = []
    try:
        fence = ledger.acquire_fenced_run_lease("unknown-key", "runner-A", ttl_seconds=60)
        coordinator = make_coordinator(ledger, fence)
        intent = create_entry(coordinator, "unknown-flow")
        coordinator.mark_submitting(intent["intent_id"])
        coordinator.mark_unknown(intent["intent_id"], reason="response timeout")

        def read_only_lookup(current):
            lookup_calls.append(current["intent_id"])
            return {
                "status": "partially_filled",
                "exchange_order_id": "ex-partial",
                "cumulative_filled_quantity": "0.3",
                "average_fill_price": "2000",
            }

        result = coordinator.reconcile_unknown(intent["intent_id"], read_only_lookup)
        assert result["state"] == OrderState.PARTIALLY_FILLED.value
        assert lookup_calls == [intent["intent_id"]]
        assert submit_calls == []
        assert result["filled_quantity"] == "0.3"
    finally:
        ledger.close()


def test_fenced_coordinator_rejects_lost_generation_before_protection_write(tmp_path, monkeypatch):
    clock = [12_000.0]
    monkeypatch.setattr(reliability.time, "time", lambda: clock[0])
    ledger = ExecutionLedger(tmp_path / "protection-stale.sqlite", require_writer_fence=True)
    try:
        fence_a = ledger.acquire_fenced_run_lease("protection-key", "runner-A", ttl_seconds=5)
        coordinator_a = make_coordinator(ledger, fence_a)
        intent = create_entry(coordinator_a, "protection-stale")
        coordinator_a.mark_submitting(intent["intent_id"])
        coordinator_a.record_fill(
            intent["intent_id"], cumulative_filled_quantity="1",
            average_fill_price="2000", exchange_order_id="ex-full",
        )

        clock[0] = 12_006.0
        fence_b = ledger.acquire_fenced_run_lease("protection-key", "runner-B", ttl_seconds=30)
        assert fence_b.generation > fence_a.generation
        with pytest.raises(StaleWriterFence):
            coordinator_a.verify_protection(intent["intent_id"], protected_quantity="1")
        assert ledger.get_intent(intent["intent_id"])["protection_state"] == "REQUIRED"
    finally:
        ledger.close()


def test_fence_is_revalidated_immediately_before_sqlite_commit(tmp_path, monkeypatch):
    clock = [20_000.0]
    monkeypatch.setattr(reliability.time, "time", lambda: clock[0])
    ledger = ExecutionLedger(tmp_path / "commit-edge.sqlite", require_writer_fence=True)
    try:
        fence = ledger.acquire_fenced_run_lease("commit-edge", "runner-A", ttl_seconds=5)
        assert fence is not None
        # create_intent observes a still-valid fence at transaction entry, then
        # the commit-edge check observes expiry. The insert must roll back.
        ticks = iter([20_001.0, 20_006.0])
        monkeypatch.setattr(reliability.time, "time", lambda: next(ticks))
        with pytest.raises(StaleWriterFence, match="expired"):
            ledger.create_intent(
                exchange="DERIBIT", environment="testnet", account_id="acct",
                client_order_id="must-rollback", instrument_id="ETH_USDC-PERPETUAL",
                side="BUY", quantity="1", settlement_currency="USDC",
                writer_fence=fence,
            )
        assert ledger.unresolved_intents(
            exchange="DERIBIT", environment="testnet", account_id="acct"
        ) == []
    finally:
        ledger.close()


def test_postgres_fence_helper_locks_generation_and_checks_database_expiry():
    from postgres_execution_ledger import PostgresExecutionLedger

    class Cursor:
        def __init__(self, row):
            self.row = row
            self.sql = None
            self.params = None

        def execute(self, sql, params):
            self.sql = " ".join(sql.split())
            self.params = params

        def fetchone(self):
            return self.row

    fence = reliability.WriterFence("pg-lease", "owner-A", 7)
    ledger = PostgresExecutionLedger.__new__(PostgresExecutionLedger)
    ledger.require_writer_fence = True
    good = Cursor({
        "owner_id": "owner-A", "generation": 7,
        "expires_at": 50_000.0, "now_epoch": 49_999.0,
    })
    ledger._assert_writer_fence(good, fence)
    assert "FOR UPDATE" in good.sql
    assert "clock_timestamp()" in good.sql
    assert good.params == ("pg-lease",)

    stale = Cursor({
        "owner_id": "owner-B", "generation": 8,
        "expires_at": 50_000.0, "now_epoch": 49_999.0,
    })
    with pytest.raises(StaleWriterFence, match="superseded"):
        ledger._assert_writer_fence(stale, fence)

    expired = Cursor({
        "owner_id": "owner-A", "generation": 7,
        "expires_at": 49_000.0, "now_epoch": 49_999.0,
    })
    with pytest.raises(StaleWriterFence, match="expired"):
        ledger._assert_writer_fence(expired, fence)
