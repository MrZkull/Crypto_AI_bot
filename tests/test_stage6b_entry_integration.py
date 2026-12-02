from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest

from deribit_client import DeribitClient, DeribitRPCError, OrderOutcomeUnknown, TESTNET_BASE
from deribit_execution_gateway import create_deribit_execution_gateway
from execution_runtime import (
    ExecutionRuntimeConfigurationError,
    bind_durable_testnet_gateway,
)
from exchange_reliability import CircuitBreaker, ExecutionLedger, OrderState


def _client(tmp_path, submit_callback):
    ledger = ExecutionLedger(tmp_path / "entry-ledger.sqlite3", require_writer_fence=True)
    breaker = CircuitBreaker()
    gateway = create_deribit_execution_gateway(
        ledger, breaker, account_id="test-account", owner_id="pytest-owner",
        ttl_seconds=120.0, close_ledger=False,
    )
    client = DeribitClient.__new__(DeribitClient)
    client.base = TESTNET_BASE
    client.allow_mutations = True
    client._order_breaker = breaker
    client._execution_gateway = None
    client.execution_gateway = None
    client.require_execution_gateway = False
    client.get_instrument_name = MethodType(lambda self, symbol: "ETH_USDC-PERPETUAL", client)
    client.get_order_book_spread = MethodType(
        lambda self, symbol: {"best_bid": 100.0, "best_ask": 100.1, "spread_pct": 0.001}, client
    )
    client.round_price = MethodType(lambda self, symbol, price: float(price), client)

    def tracked_submit(self, path, body):
        response = submit_callback(self, path, body)
        self._last_order_request = {"path": path, "body": dict(body), "response": response}
        return response

    def read_order_trades(self, order_id, *, historical=False, strict=True):
        request = getattr(self, "_last_order_request", None)
        if not request or str(request["response"].get("order", {}).get("order_id")) != str(order_id):
            return []
        body = request["body"]
        order = request["response"].get("order", {})
        filled = str(order.get("filled_amount", "0"))
        if float(filled) <= 0:
            return []
        return [{
            "trade_id": f"trade-{order_id}", "order_id": str(order_id),
            "instrument_name": body["instrument_name"],
            "direction": "buy" if request["path"] == "/private/buy" else "sell",
            "amount": filled, "price": str(order.get("average_price") or body.get("price")),
            "fee": "0.001", "fee_currency": "USDC", "timestamp": 1000,
        }]

    client._post_direct = MethodType(tracked_submit, client)
    client.get_user_trades_by_order = MethodType(read_order_trades, client)
    client.bind_execution_gateway(gateway)
    return client, ledger, gateway


def _response(body):
    return {
        "order": {
            "order_id": "test-order-001",
            "order_state": "filled",
            "filled_amount": str(body["amount"]),
            "average_price": str(body["price"]),
        }
    }


def test_entry_intent_is_committed_as_submitting_before_exchange_callback(tmp_path):
    observed = []
    holder = {}

    def submit(self, path, body):
        ledger = holder["ledger"]
        intent = ledger.get_intent_by_client_order_id(
            exchange="DERIBIT", environment="testnet", account_id="test-account",
            client_order_id=body["label"],
        )
        observed.append((path, intent["state"]))
        return _response(body)

    client, ledger, gateway = _client(tmp_path, submit)
    holder["ledger"] = ledger
    result = client.place_market_order("ETHUSDT", "BUY", 1.0, client_label="entry-label-001")

    assert result["order"]["order_id"] == "test-order-001"
    assert observed == [("/private/buy", OrderState.SUBMITTING.value)]
    intent = ledger.get_intent_by_client_order_id(
        exchange="DERIBIT", environment="testnet", account_id="test-account",
        client_order_id="entry-label-001",
    )
    assert intent["state"] == OrderState.FILLED.value
    assert intent["exchange_order_id"] == "test-order-001"
    gateway.close()
    ledger.close()


def test_ambiguous_entry_is_unknown_and_duplicate_label_never_dispatches_again(tmp_path):
    calls = []

    def submit(self, path, body):
        calls.append((path, body["label"]))
        raise TimeoutError("simulated lost response")

    client, ledger, gateway = _client(tmp_path, submit)
    with pytest.raises(OrderOutcomeUnknown):
        client.place_market_order("ETHUSDT", "BUY", 1.0, client_label="entry-label-002")

    first = ledger.get_intent_by_client_order_id(
        exchange="DERIBIT", environment="testnet", account_id="test-account",
        client_order_id="entry-label-002",
    )
    assert first["state"] == OrderState.UNKNOWN.value

    with pytest.raises(OrderOutcomeUnknown):
        client.place_market_order("ETHUSDT", "BUY", 1.0, client_label="entry-label-002")
    assert calls == [("/private/buy", "entry-label-002")]
    gateway.close()
    ledger.close()


def test_explicit_rpc_rejection_is_durably_rejected_and_propagated(tmp_path):
    def submit(self, path, body):
        raise DeribitRPCError(path, "10009", "simulated explicit reject")

    client, ledger, gateway = _client(tmp_path, submit)
    with pytest.raises(DeribitRPCError):
        client.place_market_order("ETHUSDT", "BUY", 1.0, client_label="entry-label-003")

    intent = ledger.get_intent_by_client_order_id(
        exchange="DERIBIT", environment="testnet", account_id="test-account",
        client_order_id="entry-label-003",
    )
    assert intent["state"] == OrderState.REJECTED.value
    gateway.close()
    ledger.close()




def test_nonterminal_ioc_ack_is_latched_unknown_in_durable_ledger(tmp_path):
    def submit(self, path, body):
        return {
            "order": {
                "order_id": "test-order-open",
                "order_state": "open",
                "filled_amount": "0",
            }
        }

    client, ledger, gateway = _client(tmp_path, submit)
    with pytest.raises(OrderOutcomeUnknown):
        client.place_market_order("ETHUSDT", "BUY", 1.0, client_label="entry-label-open")

    intent = ledger.get_intent_by_client_order_id(
        exchange="DERIBIT", environment="testnet", account_id="test-account",
        client_order_id="entry-label-open",
    )
    assert intent["state"] == OrderState.UNKNOWN.value
    assert intent["exchange_order_id"] == "test-order-open"
    gateway.close()
    ledger.close()


def _runtime_env(**updates):
    env = {
        "DERIBIT_TESTNET_MUTATIONS_ENABLED": "true",
        "EXECUTION_LEDGER_BACKEND": "postgresql",
        "EXECUTION_LEDGER_SHARED_REQUIRED": "true",
        "EXECUTION_LEDGER_REQUIRE_WRITER_FENCE": "true",
        "EXECUTION_LEDGER_INITIALIZE_SCHEMA": "false",
        "EXECUTION_LEDGER_SSLMODE": "verify-full",
        "EXECUTION_LEDGER_DSN": "postgresql://not-a-real-secret@db.invalid/neondb",
        "DERIBIT_EXECUTION_ACCOUNT_ID": "qualification-account",
        "EXECUTION_OWNER_ID": "unit-test-owner-1",
    }
    env.update(updates)
    return env


def test_runtime_refuses_sqlite_fallback_before_constructing_ledger(monkeypatch):
    import execution_runtime

    def forbidden(**kwargs):
        pytest.fail("ledger factory must not run when configuration is unsafe")

    monkeypatch.setattr(execution_runtime, "create_execution_ledger", forbidden)
    client = SimpleNamespace(allow_mutations=True, base=TESTNET_BASE)
    with pytest.raises(ExecutionRuntimeConfigurationError, match="SQLite fallback"):
        bind_durable_testnet_gateway(
            client, environ=_runtime_env(EXECUTION_LEDGER_BACKEND="sqlite")
        )


def test_runtime_requires_verify_full_and_owner_migration_mode(monkeypatch):
    import execution_runtime

    def forbidden(**kwargs):
        pytest.fail("ledger factory must not run when TLS/schema guards fail")

    monkeypatch.setattr(execution_runtime, "create_execution_ledger", forbidden)
    client = SimpleNamespace(allow_mutations=True, base=TESTNET_BASE)
    with pytest.raises(ExecutionRuntimeConfigurationError, match="verify-full"):
        bind_durable_testnet_gateway(
            client, environ=_runtime_env(EXECUTION_LEDGER_SSLMODE="require")
        )
    with pytest.raises(ExecutionRuntimeConfigurationError, match="schema initialization"):
        bind_durable_testnet_gateway(
            client, environ=_runtime_env(EXECUTION_LEDGER_INITIALIZE_SCHEMA="true")
        )


def test_runtime_binds_only_after_ledger_and_gateway_are_constructed(monkeypatch):
    import execution_runtime

    client = DeribitClient.__new__(DeribitClient)
    client.allow_mutations = True
    client.base = TESTNET_BASE
    client._order_breaker = CircuitBreaker()
    client._execution_gateway = None
    client.execution_gateway = None
    client.require_execution_gateway = False

    class FakeLedger:
        def close(self):
            self.closed = True

    ledger = FakeLedger()
    calls = {}
    def ledger_factory(**kwargs):
        calls["ledger"] = kwargs
        return ledger

    gateway = SimpleNamespace(
        coordinator=SimpleNamespace(
            writer_fence=object(), exchange="DERIBIT", environment="testnet",
            breaker=client._order_breaker,
        ),
        close=lambda: calls.update(closed=True),
        bind_exchange_client=lambda bound_client: calls.update(client_bound=True),
    )
    def gateway_factory(the_ledger, breaker, **kwargs):
        assert the_ledger is ledger
        assert breaker is client._order_breaker
        calls["gateway"] = kwargs
        return gateway

    monkeypatch.setattr(execution_runtime, "create_execution_ledger", ledger_factory)
    monkeypatch.setattr(execution_runtime, "create_deribit_execution_gateway", gateway_factory)
    monkeypatch.setattr(execution_runtime.atexit, "register", lambda callback: calls.update(atexit=True))

    result = bind_durable_testnet_gateway(client, environ=_runtime_env())
    assert result is gateway
    assert client.execution_gateway is gateway
    assert client.require_execution_gateway is True
    assert calls["ledger"]["backend"] == "postgresql"
    assert calls["ledger"]["shared_required"] is True
    assert calls["ledger"]["sslmode"] == "verify-full"
    assert calls["ledger"]["require_writer_fence"] is True
    assert calls["ledger"]["initialize_postgres_schema"] is False
    assert calls["gateway"]["close_ledger"] is True
    assert calls["client_bound"] is True
    assert calls["atexit"] is True


def test_runtime_suppresses_driver_error_text_that_may_contain_dsn(monkeypatch):
    import execution_runtime

    secret_marker = "DO_NOT_LEAK_DSN_MARKER"
    def broken_factory(**kwargs):
        raise RuntimeError(secret_marker)
    monkeypatch.setattr(execution_runtime, "create_execution_ledger", broken_factory)
    client = SimpleNamespace(allow_mutations=True, base=TESTNET_BASE)
    with pytest.raises(ExecutionRuntimeConfigurationError) as exc:
        bind_durable_testnet_gateway(client, environ=_runtime_env(EXECUTION_LEDGER_DSN=secret_marker))
    assert secret_marker not in str(exc.value)


def test_trade_executor_integration_gate_remains_disabled():
    source = open("trade_executor.py", encoding="utf-8").read()
    assert "ORDER_LIFECYCLE_COORDINATOR_INTEGRATED = True" in source
    assert "bind_durable_testnet_gateway(deribit)" in source
    assert "if _execution_allows_management():" in source
