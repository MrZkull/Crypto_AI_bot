import math

import trade_executor


class FakeDeribit:
    def __init__(self, snapshot, positions=None):
        self.snapshot = snapshot
        self.positions = positions if positions is not None else []
        self.summary_reads = 0

    def get_risk_capital_snapshot(self):
        self.summary_reads += 1
        if isinstance(self.snapshot, Exception):
            raise self.snapshot
        return self.snapshot

    def get_positions(self):
        return list(self.positions)


def segregated_snapshot():
    return {
        "entry_enabled": True,
        "risk_equity": 1500.0,
        "risk_currency": "USDC",
        "available_funds": 900.0,
        "margin_mode": "segregated",
        "account_equity_usd": None,
        "assets": [
            {"asset": "USDC", "equity": 1500.0, "available": 900.0, "unit": "USDC"}
        ],
        "source": "private/get_account_summaries",
        "risk_block_reason": None,
    }


def test_save_balance_uses_one_snapshot_and_never_adds_upnl(monkeypatch):
    captured = {}
    fake = FakeDeribit(segregated_snapshot(), [{"floating_profit_loss_usd": 42.5}])
    monkeypatch.setattr(trade_executor, "save_json", lambda path, payload: captured.update(payload))

    result = trade_executor.save_balance(fake)

    assert result == 1500.0
    assert fake.summary_reads == 1
    assert captured["risk_equity"] == 1500.0
    assert captured["risk_equity_currency"] == "USDC"
    assert captured["usdt"] == 0.0
    assert captured["equity"] == 0.0
    assert captured["unrealised_usd"] == 42.5
    assert fake._last_risk_capital_snapshot["entry_enabled"] is True


def test_save_balance_cross_collateral_disables_entries(monkeypatch):
    captured = {}
    snapshot = segregated_snapshot()
    snapshot.update({
        "entry_enabled": False,
        "risk_equity": None,
        "available_funds": None,
        "margin_mode": "cross_collateral",
        "account_equity_usd": 2200.0,
        "risk_block_reason": "CROSS_COLLATERAL_USDC_ALLOCATION_NOT_VERIFIED",
    })
    fake = FakeDeribit(snapshot)
    monkeypatch.setattr(trade_executor, "save_json", lambda path, payload: captured.update(payload))

    assert trade_executor.save_balance(fake) == 0.0
    assert captured["account_equity_usd"] == 2200.0
    assert captured["risk_equity"] == 0.0
    assert captured["risk_entry_enabled"] is False


def test_save_balance_failure_invalidates_previous_risk_capital(monkeypatch):
    captured = {}
    fake = FakeDeribit(TimeoutError("snapshot failed"))
    monkeypatch.setattr(trade_executor, "save_json", lambda path, payload: captured.update(payload))

    assert trade_executor.save_balance(fake) == 0.0
    assert captured["risk_equity"] == 0.0
    assert captured["risk_entry_enabled"] is False
    assert captured["source"] == "unavailable"


def test_execute_trade_blocks_without_validated_usdc_snapshot(monkeypatch):
    monkeypatch.setattr(trade_executor, "_execution_allows_new_entries", lambda: True)
    monkeypatch.setattr(trade_executor, "_deribit_testnet_mutations_enabled", lambda: True)
    fake = FakeDeribit(segregated_snapshot())
    fake._last_risk_capital_snapshot = {
        "entry_enabled": False,
        "risk_currency": "USDC",
        "risk_equity": None,
    }

    result = trade_executor.execute_trade(
        fake, {}, 1.0, 1500.0, base_min_conf=55.0
    )

    assert result is False


def test_execute_trade_blocks_usd_balance_for_usdc_settled_strategy(monkeypatch):
    monkeypatch.setattr(trade_executor, "_execution_allows_new_entries", lambda: True)
    monkeypatch.setattr(trade_executor, "_deribit_testnet_mutations_enabled", lambda: True)
    fake = FakeDeribit(segregated_snapshot())
    fake._last_risk_capital_snapshot = {
        "entry_enabled": True,
        "risk_currency": "USD",
        "risk_equity": 1500.0,
        "available_funds": 1000.0,
    }

    result = trade_executor.execute_trade(
        fake, {"symbol": "ETHUSDT"}, 1.0, 1500.0, base_min_conf=55.0
    )

    assert result is False
