"""AST import quarantine tests & unit tests for offline/shadow research modules."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research.edge_decay_and_allocation import (
    append_trial_record,
    compute_deflated_sharpe_ratio,
    compute_lane_capital_allocation,
    evaluate_edge_decay_cusum_sprt,
)
from scripts.research_effective_n_and_carry import (
    compute_effective_number_of_bets,
    simulate_funding_basis_carry_shadow,
)
from scripts.research_orderflow_shadow import (
    build_positioning_shadow_row,
    compute_bar_orderflow_features,
    fetch_paginated_raw_tape,
)
from scripts.research_paper_shortfall_shadow import (
    audit_f09_win_rate_assumption,
    evaluate_implementation_shortfall,
)

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"deribit_client", "deribit_execution_gateway"}


def test_research_code_quarantine_no_mutation_client_imports() -> None:
    targets = list((ROOT / "research").glob("*.py")) + list((ROOT / "scripts").glob("research_*.py"))
    assert len(targets) >= 5
    violations: list[str] = []
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod in FORBIDDEN_IMPORTS:
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                if root_mod in FORBIDDEN_IMPORTS:
                    violations.append(f"{path.name}: from {node.module} import ...")
    assert violations == [], f"Quarantine violation: {violations}"


def test_f09_win_rate_audit_and_shortfall_shadow() -> None:
    audit = audit_f09_win_rate_assumption()
    assert audit["F09_v1_FROZEN_win_rate_pct"] == 58.8
    assert audit["F09_v1_MATURE_90D_win_rate_pct"] == 36.8

    sf = evaluate_implementation_shortfall(
        [
            {"instrument_name": "BTC_USDC-PERPETUAL", "side": "BUY", "decision_mid": 50000.0, "fill_price": 50010.0, "stop_distance_bps": 180.0},
            {"instrument_name": "ETH_USDC-PERPETUAL", "side": "SELL", "decision_mid": 2000.0, "fill_price": 1999.6, "stop_distance_bps": 200.0},
        ],
        fee_tier="STANDARD",
    )
    assert sf["avg_shortfall_bps"] == 2.0
    assert sf["justify_maker_entry_wrapper"] is False
    assert sf["recommendation"] == "SKIP_ENTRY_WRAPPER_USE_POST_ONLY_TP_ONLY"


def test_effective_n_and_carry_shadow() -> None:
    rng = np.random.default_rng(42)
    btc = rng.normal(0.0, 0.02, 200)
    # 10 highly correlated alts + 1 independent factor
    cols = {f"ALT_{i}": 0.9 * btc + rng.normal(0.0, 0.005, 200) for i in range(10)}
    df = pd.DataFrame(cols)
    res = compute_effective_number_of_bets(df)
    assert res["num_assets"] == 10
    assert res["effective_n_eigenvalue"] < 2.0
    assert res["verdict"] == "HIGH_BTC_BETA_CONCENTRATION"

    carry = simulate_funding_basis_carry_shadow(
        annualized_funding_rate=0.14,
        spot_perp_basis_bps=18.0,
        holding_days=30.0,
        leverage=2.0,
        adverse_squeeze_move_pct=0.25,
    )
    assert carry["net_yield_bps"] > 0.0
    assert carry["stress_tests"]["survives_squeeze_without_leg_liquidation"] is True


def test_orderflow_pagination_snapshot_and_bounded_features() -> None:
    class StubClient:
        def __init__(self) -> None:
            self.calls = 0

        def public_get(self, path: str, params=None):
            self.calls += 1
            if self.calls == 1:
                return {
                    "has_more": True,
                    "trades": [
                        {"trade_id": "t1", "timestamp": 1000, "direction": "buy", "amount": 2.0, "price": 50000.0},
                        {"trade_id": "t2", "timestamp": 1005, "direction": "sell", "amount": 1.0, "price": 50005.0, "liquidation": "M"},
                    ],
                }
            return {
                "has_more": False,
                "trades": [
                    {"trade_id": "t2", "timestamp": 1005, "direction": "sell", "amount": 1.0, "price": 50005.0, "liquidation": "M"},
                    {"trade_id": "t3", "timestamp": 1010, "direction": "buy", "amount": 1.0, "price": 50010.0, "liquidation": "MT"},
                ],
            }

    snap = fetch_paginated_raw_tape(StubClient(), "BTC_USDC-PERPETUAL", start_timestamp_ms=1000, end_timestamp_ms=2000)
    assert snap["trade_count"] == 3
    assert len(snap["raw_tape_sha256"]) == 64

    feats = compute_bar_orderflow_features(snap["trades"], bar_open=50000.0, bar_close=50010.0, atr_4h=20.0)
    assert -1.0 <= feats["delta_over_volume"] <= 1.0
    assert feats["delta_over_volume"] == 0.5
    assert feats["body_over_atr"] == 0.5
    assert feats["liquidation_share"] == 0.5

    pos_row = build_positioning_shadow_row(
        bar_close_utc="2026-12-11T12:00:00+00:00",
        instrument_name="BTC_USDC-PERPETUAL",
        oi_current=1050.0,
        oi_prev_bar=1000.0,
        funding_8h=0.0001,
        perp_mark=50015.0,
        index_price=50000.0,
        dvol_index=52.4,
        liquidation_share=feats["liquidation_share"],
    )
    assert pos_row["oi_change_pct_8h_delayed"] == 5.0
    assert pos_row["basis_bps"] == 3.0


def test_edge_decay_trial_registry_and_lane_allocation(tmp_path: Path) -> None:
    reg_file = tmp_path / "trial_registry.json"
    t1 = append_trial_record(
        reg_file,
        hypothesis="Test H1",
        candidate_params={"dvol_max": 1.75},
        spec_hash="abc123",
        status="REJECTED_OOS",
        out_of_sample_metrics={"sharpe": 0.4},
    )
    assert t1["trial_id"] == "TRIAL-0001"
    loaded = json.loads(reg_file.read_text(encoding="utf-8"))
    assert loaded["total_trials"] == 1

    dsr_single = compute_deflated_sharpe_ratio([0.02, -0.005, 0.015, 0.018, -0.004, 0.022] * 10, num_trials=1)
    dsr_many = compute_deflated_sharpe_ratio([0.02, -0.005, 0.015, 0.018, -0.004, 0.022] * 10, num_trials=200)
    assert dsr_many["dsr"] <= dsr_single["dsr"]

    decay = evaluate_edge_decay_cusum_sprt([-0.015] * 12, expected_mean_return=0.005, expected_std_return=0.01)
    assert decay["action"] == "RETIRE_OR_HALT_LANE"
    assert decay["recommended_size_multiplier"] == 0.0

    alloc = compute_lane_capital_allocation(
        [{"lane_id": "F09_TREND", "expected_return_per_trade": 0.008, "return_variance": 0.0004, "realized_vol_annual": 0.30, "target_vol_annual": 0.15}],
        total_equity_usdc=10000.0,
        portfolio_drawdown_pct=0.08,
        daily_loss_pct=0.005,
    )
    assert alloc["halted"] is False
    assert alloc["portfolio_dd_multiplier"] == 0.75
    assert 0.0025 <= alloc["allocations"][0]["approved_risk_per_trade"] <= 0.015
