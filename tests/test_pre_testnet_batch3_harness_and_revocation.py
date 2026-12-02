"""Pre-Testnet Batch 3: Attended harness gateway binding, confirm_protection trigger/direction,
and Stage 7A old-key revocation proof verification."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from deribit_client import DeribitClient
from deribit_execution_gateway import ExecutionGatewayBlocked, create_deribit_execution_gateway
from exchange_environment_guard import TESTNET_MUTATION_ACK
from exchange_reliability import CircuitBreaker, ExecutionLedger
from scripts import deribit_testnet_attended_harness as harness
from scripts import verify_key_revocation_proof as rev_proof


def test_gateway_confirm_protection_validates_trigger_and_opposing_direction(tmp_path):
    ledger = ExecutionLedger(tmp_path / "gw_prot.sqlite3", require_writer_fence=True)
    gw = create_deribit_execution_gateway(
        ledger, CircuitBreaker(), account_id="acct-b3", owner_id="owner-b3", close_ledger=False,
    )
    try:
        gw.submit_order(
            "/private/buy",
            {"instrument_name": "ETH_USDC-PERPETUAL", "amount": "0.1", "type": "limit", "price": "2000", "label": "e-b3", "reduce_only": False},
            lambda: {"order": {"order_id": "oe-1", "order_state": "filled", "filled_amount": "0.1", "average_price": "2000"}},
        )
        gw.submit_order(
            "/private/sell",
            {"instrument_name": "ETH_USDC-PERPETUAL", "amount": "0.1", "type": "stop_market", "trigger_price": "1950", "trigger": "mark_price", "label": "sl-b3", "reduce_only": True},
            lambda: {"order": {"order_id": "os-1", "order_state": "open", "filled_amount": "0"}},
        )
        with pytest.raises(ExecutionGatewayBlocked, match="oppose entry direction"):
            gw.confirm_protection(
                entry_client_order_id="e-b3", stop_client_order_id="sl-b3",
                protective_order_id="os-1", protected_quantity="0.1", live_signed_position="0.1",
                verified_trigger_price="1950", verified_order_direction="BUY",
            )
    finally:
        gw.close()
        ledger.close()


def test_attended_harness_mutation_client_binds_fenced_execution_gateway(monkeypatch, tmp_path):
    state_dir = tmp_path / "attended_state"
    monkeypatch.setattr(harness, "state_directory", lambda: state_dir)
    monkeypatch.setattr(DeribitClient, "_verify_instruments", lambda self: None)
    for k in list(harness.os.environ.keys()):
        if any(tok in k.upper() for tok in ("DERIBIT", "DSN", "NEON", "EXECUTION_LEDGER")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DERIBIT_ENVIRONMENT", "TESTNET")
    monkeypatch.setenv("DERIBIT_BASE_URL", "https://test.deribit.com/api/v2")
    monkeypatch.setenv("DERIBIT_TESTNET_MUTATIONS_ENABLED", "true")
    monkeypatch.setenv("DERIBIT_TESTNET_MUTATION_ACK", TESTNET_MUTATION_ACK)
    monkeypatch.setenv("DERIBIT_TESTNET_CLIENT_ID", "test-write-id")
    monkeypatch.setenv("DERIBIT_TESTNET_CLIENT_SECRET", "test-write-secret")

    client = harness._get_deribit_client(mutation=True)
    try:
        assert client.allow_mutations is True
        assert client.require_execution_gateway is True
        assert client.execution_gateway is not None
        assert client.execution_gateway.coordinator.writer_fence is not None
    finally:
        client.execution_gateway.close()


def test_revocation_proof_evaluator_distinguishes_revoked_vs_active_vs_bad_params():
    active = rev_proof.evaluate_auth_response(
        http_status=200,
        payload={"result": {"access_token": "still-valid-token"}},
        client_id_fingerprint="abc123def456",
    )
    assert active["revoked_verified"] is False
    assert active["status"] == "CRITICAL_OLD_KEY_STILL_ACTIVE"

    bad_params = rev_proof.evaluate_auth_response(
        http_status=400,
        payload={"error": {"code": -32602, "message": "invalid_params"}},
        client_id_fingerprint="abc123def456",
    )
    assert bad_params["revoked_verified"] is False
    assert bad_params["status"] == "INVALID_PARAMS_NOT_REVOCATION_PROOF"

    revoked = rev_proof.evaluate_auth_response(
        http_status=400,
        payload={"error": {"code": 13004, "message": "invalid_credentials"}},
        client_id_fingerprint="abc123def456",
    )
    assert revoked["revoked_verified"] is True
    assert revoked["status"] == "PASS_OLD_KEY_AUTH_REJECTED"


def test_macro_calendar_json_loads_cleanly():
    cal_path = Path(__file__).resolve().parents[1] / "config" / "macro_calendar_2026_2027.json"
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0.0"
    assert len(data["events"]) >= 2
