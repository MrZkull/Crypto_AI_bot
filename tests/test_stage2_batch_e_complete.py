"""Tests for X01 preflight, rolling baseline edge cases, pre-cutover allow-list, and canary locks."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from daily_risk_control import evaluate_daily_risk_guard
from deribit_execution_gateway import CircuitBreaker, create_deribit_execution_gateway
from exchange_reliability import ExecutionLedger
from f09_run_contract import (
    PRE_CUTOVER_HISTORICAL_F09_LABELS,
    audit_exchange_to_ledger,
    evaluate_rolling_daily_baseline,
)
from scripts.run_f09_canary import (
    APPROVED_CANARY_SPEC_HASHES,
    build_canary_candidate,
    filter_strategy_records,
    validate_canary_authorization,
)
from tests.test_daily_risk_guard_e2e import _FakeDeribitWithLogs


def test_rolling_baseline_boundary_cases_exact_midnight_stale_transfer_and_pre_midnight_loss(tmp_path: Path) -> None:
    midnight_dt = datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc)
    midnight_ts = midnight_dt.timestamp()

    # 1. Exact 00:00 UTC snapshot
    exact = evaluate_rolling_daily_baseline(
        now_utc=datetime(2026, 12, 13, 2, 0, tzinfo=timezone.utc),
        snapshots=[{"ts": midnight_ts, "equity": 8019.64}],
    )
    assert exact.allowed is True and exact.status == "OK" and exact.snapshot_age_hours == 0.0

    # 2. Stale (> 5h) snapshot fails closed
    stale = evaluate_rolling_daily_baseline(
        now_utc=datetime(2026, 12, 13, 2, 0, tzinfo=timezone.utc),
        snapshots=[{"ts": midnight_ts - 5.1 * 3600, "equity": 8019.64}],
    )
    assert stale.allowed is False and stale.status == "FAIL_CLOSED_STALE"

    # 3. Transfer / testnet funding reset in gap fails closed
    reset = evaluate_rolling_daily_baseline(
        now_utc=datetime(2026, 12, 13, 2, 0, tzinfo=timezone.utc),
        snapshots=[{"ts": midnight_ts + 600, "equity": 10000.0}],
        tx_log_since_midnight=[{"ts": midnight_ts + 300, "type": "deposit", "change": 1980.36}],
    )
    assert reset.allowed is False and reset.status == "FAIL_CLOSED_TRANSFER_DETECTED"

    # 4. Pre-midnight loss between last snapshot (20:05 UTC) and 00:00 UTC counts conservatively against new day
    ledger = ExecutionLedger(str(tmp_path / "rolling.db"), require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="deribit_testnet_f09", owner_id="test", lease_key="F09:ROLLING", ttl_seconds=60.0
    )
    try:
        ledger.record_account_risk_snapshot(
            exchange="DERIBIT",
            environment="testnet",
            account_id="deribit_testnet_f09",
            currency="USDC",
            observed_at=midnight_ts - 3.9 * 3600,  # 20:06 UTC prior day
            equity="8019.64",
            source="f09_4h_cycle_snapshot",
        )

        res = evaluate_daily_risk_guard(
            _FakeDeribitWithLogs(gw),
            current_equity=Decimal("7900.00"),  # -119.64 loss (< 2% of 8019.64)
            now=datetime(2026, 12, 13, 0, 10, tzinfo=timezone.utc),
        )
        assert res.allowed is True
        assert res.baseline_source == "ROLLING_PRE_MIDNIGHT"
        assert res.baseline_equity == Decimal("8019.64")
        assert res.daily_pnl == Decimal("-119.64")
    finally:
        gw.close()
        ledger.close()


def test_pre_cutover_historical_labels_allowlisted_in_exchange_audit() -> None:
    assert "f09f_suiusdt_1797033987" in PRE_CUTOVER_HISTORICAL_F09_LABELS
    assert "f09s_btcusdt_4ec2cc33549a45" in PRE_CUTOVER_HISTORICAL_F09_LABELS
    audit = audit_exchange_to_ledger(
        exchange_positions=[],
        exchange_orders_and_trades=[{"label": "f09f_suiusdt_1797033987"}],
        ledger_intents=[],
    )
    assert audit["status"] == "OK"
    assert audit["anomaly_count"] == 0


def test_canary_requires_workflow_dispatch_and_excludes_strategy_stats() -> None:
    valid_hash = next(iter(APPROVED_CANARY_SPEC_HASHES))
    with pytest.raises(PermissionError):
        validate_canary_authorization(
            env={"DERIBIT_ENVIRONMENT": "testnet", "GITHUB_EVENT_NAME": "schedule", "F09_CANARY_WORKFLOW_INPUT": "true"},
            spec_hash=valid_hash,
        )
    with pytest.raises(PermissionError):
        validate_canary_authorization(
            env={"DERIBIT_ENVIRONMENT": "mainnet", "GITHUB_EVENT_NAME": "workflow_dispatch", "F09_CANARY_WORKFLOW_INPUT": "true"},
            spec_hash=valid_hash,
        )

    validate_canary_authorization(
        env={"DERIBIT_ENVIRONMENT": "testnet", "GITHUB_EVENT_NAME": "workflow_dispatch", "F09_CANARY_WORKFLOW_INPUT": "true"},
        spec_hash=valid_hash,
    )

    cand = build_canary_candidate(
        instrument="ETH_USDC-PERPETUAL",
        side="LONG",
        mark_price=1500.0,
        atr=25.0,
        min_lot_size=0.01,
        run_tag="t01",
    )
    assert cand["counts_toward_f09_strategy"] is False

    real_trade = {"client_order_id": "f09e_btcusdt_real", "net_r": 2.4}
    canary_trade = {"client_order_id": cand["entry_label"], "net_r": -1.0, "counts_toward_f09_strategy": False}
    assert filter_strategy_records([real_trade, canary_trade]) == [real_trade]


def test_exec_code_hash_and_canary_quarantine_isolation() -> None:
    from f09_run_contract import compute_exec_code_hash, find_canary_quarantined_instruments
    from scripts.run_f09_canary import make_canary_label, run_canary_reconcile_via_production_path

    h1 = compute_exec_code_hash(".")
    h2 = compute_exec_code_hash(".")
    assert len(h1) == 64 and h1 == h2

    lbl = make_canary_label("entry", "long", "doge01")
    quarantined = find_canary_quarantined_instruments(
        open_orders=[{"instrument_name": "DOGE_USDC-PERPETUAL", "label": lbl}],
        open_positions=[{"instrument_name": "DOGE_USDC-PERPETUAL", "size": 10.0}],
    )
    assert quarantined == {"DOGE_USDC-PERPETUAL"}

    called = []

    class _FakeGw:
        def reconcile_unresolved_intents(self, client, *, lane="F09", flat_recheck_delay_s=0.5):
            called.append((lane, flat_recheck_delay_s))
            return {"ok": True}

    assert run_canary_reconcile_via_production_path(_FakeGw(), object(), flat_recheck_delay_s=0.0) == {"ok": True}
    assert called == [("F09", 0.0)]


def test_exec_code_hash_ignores_research_and_tracks_client_changes(tmp_path) -> None:
    from f09_run_contract import EXECUTION_HASH_FILES, compute_exec_code_hash
    from scripts.run_f09_canary import evaluate_canary_stop_outcome

    for rel in EXECUTION_HASH_FILES:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# stub {rel}\n", encoding="utf-8")

    h_base = compute_exec_code_hash(tmp_path)

    # Research file change MUST leave exec_code_hash unchanged
    res_file = tmp_path / "research" / "a01" / "analyst.py"
    res_file.parent.mkdir(parents=True, exist_ok=True)
    res_file.write_text("MODEL = 'changed'\n", encoding="utf-8")
    assert compute_exec_code_hash(tmp_path) == h_base

    # Client file change MUST change exec_code_hash
    (tmp_path / "deribit_client.py").write_text("# modified client\n", encoding="utf-8")
    assert compute_exec_code_hash(tmp_path) != h_base

    # Untriggered native stop within window MUST be INCONCLUSIVE, never PASS
    inc = evaluate_canary_stop_outcome(
        scenario="native_stop_trigger",
        stop_triggered=False,
        reconciled_state="PROTECTED",
        post_invariants_passed=False,
    )
    assert inc["outcome"] == "INCONCLUSIVE"


def test_ratchet_holds_unlinked_canary_position_without_flattening() -> None:
    from scripts.run_f09_testnet_live import ratchet_open_position_stops

    placed = []

    class _FakeClient:
        def get_all_open_orders(self):
            return []

        def place_reduce_only_market_order(self, *args, **kwargs):
            placed.append((args, kwargs))

    class _EmptyLedger:
        def unresolved_intents(self, **kwargs):
            return []

        def protected_entry_intents(self, **kwargs):
            return []

    class _FakeGw:
        exchange = "DERIBIT"
        environment = "testnet"
        account_id = "deribit_testnet_f09"
        ledger = _EmptyLedger()

    updates = ratchet_open_position_stops(
        client=_FakeClient(),
        gateway=_FakeGw(),
        positions=[{"instrument_name": "DOGE_USDC-PERPETUAL", "size": 100.0, "direction": "buy", "average_price": 0.05}],
        latest_bar_by_inst={"DOGE_USDC-PERPETUAL": {"close": 0.05, "atr": 0.001}},
        spec={},
        allow_live_orders=True,
    )
    assert len(updates) == 1
    assert updates[0]["status"] == "HOLD_UNLINKED_CANARY_POSITION_ALERT"
    assert placed == []
