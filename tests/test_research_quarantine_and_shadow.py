"""Full transitive AST import quarantine & unit tests for offline/shadow research modules."""
from __future__ import annotations

import ast
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from f09_graduation_gates import evaluate_gate_o_split
from research.edge_decay_and_allocation import (
    append_trial_record,
    compute_deflated_sharpe_ratio,
    compute_lane_capital_allocation,
    enforce_feature_availability_guard,
    evaluate_edge_decay_cusum_sprt,
)
from scripts.research_effective_n_and_carry import (
    compute_effective_number_of_bets,
    simulate_funding_basis_carry_shadow,
)
from scripts.research_long_history_replay import (
    compute_cscv_pbo,
    compute_near_miss_telemetry,
    run_live_sized_exit_variant_replay,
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
FORBIDDEN_WORKFLOW_SECRETS = (
    "DERIBIT_TESTNET_CLIENT_SECRET",
    "DERIBIT_TESTNET_X01_CLIENT_SECRET",
    "DERIBIT_MAINNET_CLIENT_SECRET",
)


def _extract_imports_and_dynamic_calls(path: Path) -> tuple[set[str], list[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    mods: set[str] = set()
    dynamic_hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "__import__":
                dynamic_hits.append(f"{path.name}: __import__()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "import_module":
                dynamic_hits.append(f"{path.name}: import_module()")
    return mods, dynamic_hits


def _resolve_local_module_path(mod_name: str) -> Path | None:
    parts = mod_name.split(".")
    cand_file = ROOT.joinpath(*parts).with_suffix(".py")
    if cand_file.exists():
        return cand_file
    cand_pkg = ROOT.joinpath(*parts, "__init__.py")
    if cand_pkg.exists():
        return cand_pkg
    return None


def test_research_code_quarantine_transitive_graph_and_workflow_secrets() -> None:
    seeds = list((ROOT / "research").glob("*.py")) + list((ROOT / "scripts").glob("research_*.py"))
    assert len(seeds) >= 6

    visited: set[Path] = set()
    queue: deque[tuple[Path, str]] = deque((p, p.name) for p in seeds)
    violations: list[str] = []

    while queue:
        curr, chain = queue.popleft()
        if curr in visited:
            continue
        visited.add(curr)
        mods, dyn = _extract_imports_and_dynamic_calls(curr)
        if curr in seeds:
            violations.extend(dyn)
        for mod in mods:
            root_mod = mod.split(".")[0]
            if root_mod in FORBIDDEN_IMPORTS:
                violations.append(f"{chain} -> {mod}")
                continue
            local_p = _resolve_local_module_path(mod)
            if local_p is not None and local_p not in visited:
                queue.append((local_p, f"{chain} -> {mod}"))

    assert violations == [], f"Transitive quarantine violation: {violations}"

    for wf in (ROOT / ".github" / "workflows").glob("*research*.yml"):
        txt = wf.read_text(encoding="utf-8")
        for sec in FORBIDDEN_WORKFLOW_SECRETS:
            assert sec not in txt, f"Research workflow {wf.name} must not mount mutation secret {sec}"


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


def test_effective_n_ledoit_wolf_and_carry_shadow() -> None:
    rng = np.random.default_rng(42)
    btc = rng.normal(0.0, 0.02, 200)
    cols = {f"ALT_{i}": 0.9 * btc + rng.normal(0.0, 0.005, 200) for i in range(10)}
    res = compute_effective_number_of_bets(pd.DataFrame(cols))
    assert res["estimator"] == "LEDOIT_WOLF_SHRINKAGE"
    assert res["effective_n_eigenvalue"] < 2.0
    assert res["stress_window_effective_n"] <= res["num_assets"]

    carry = simulate_funding_basis_carry_shadow(
        annualized_funding_rate=0.14,
        spot_perp_basis_bps=18.0,
        holding_days=30.0,
        leverage=2.0,
        adverse_squeeze_move_pct=0.25,
    )
    assert carry["net_yield_bps"] > 0.0
    assert carry["stress_tests"]["survives_squeeze_without_leg_liquidation"] is True


def test_orderflow_pagination_snapshot_and_availability_guard() -> None:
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
    feats = compute_bar_orderflow_features(snap["trades"], bar_open=50000.0, bar_close=50010.0, atr_4h=20.0)
    assert -1.0 <= feats["delta_over_volume"] <= 1.0
    assert feats["liquidation_share"] == 0.5

    # Generalized availability timestamp guard catches 8h-lagged OI lookahead
    with pytest.raises(ValueError, match="Lookahead violation"):
        enforce_feature_availability_guard(
            [{"feature_id": "deribit_oi_change_delayed", "bar_close_timestamp_sec": 1000.0, "availability_lag_sec": 28800.0}],
            decision_timestamp_sec=5000.0,
        )


def test_bootstrap_cusum_fixed_fractional_and_split_gate_o(tmp_path: Path) -> None:
    reg_file = tmp_path / "trial_registry.json"
    append_trial_record(reg_file, hypothesis="H1", candidate_params={}, spec_hash="abc", status="REJECTED_OOS")
    assert json.loads(reg_file.read_text(encoding="utf-8"))["total_trials"] == 1

    hist_r = [-1.0, -1.0, -1.0, 2.8, -1.0, 3.2] * 10
    decay = evaluate_edge_decay_cusum_sprt(
        [-1.0] * 12,
        expected_mean_return=0.25,
        expected_std_return=1.4,
        historical_reference_returns=hist_r,
    )
    assert decay["threshold_mode"] == "EMPIRICAL_BOOTSTRAP"
    assert decay["action"] == "RETIRE_OR_HALT_LANE"
    assert decay["human_decision_required"] is True
    assert decay["recommended_size_multiplier"] == 0.5

    # Small sample (<100 trades) uses fixed fractional risk instead of noisy 0.25x Kelly
    alloc = compute_lane_capital_allocation(
        [{"lane_id": "F09_TREND", "sample_trades": 30, "expected_return_per_trade": 0.008, "return_variance": 0.0004}],
        total_equity_usdc=10000.0,
        portfolio_drawdown_pct=0.08,
        daily_loss_pct=0.005,
    )
    assert alloc["allocations"][0]["sizing_regime"] == "FIXED_FRACTIONAL_SMALL_SAMPLE"

    gate_split = evaluate_gate_o_split({
        "x01_clean_days": 14,
        "f09_forward_days": 28,
        "unprotected_positions": 0,
        "unreconciled_positions": 0,
        "slot_realization_pct": 99.5,
        "kill_switch_drills_passed": True,
        "f09_canary_fills_verified": 0,
    })
    assert gate_split["plumbing_health_passed"] is True
    assert gate_split["f09_path_canary_passed"] is False
    assert gate_split["all_gate_o_passed"] is False


def test_live_sized_exit_variants_near_miss_and_cscv_pbo() -> None:
    ts = [1700000000000 + i * 14400000 for i in range(70)]
    prices = [50000.0 + i * 120.0 for i in range(70)]
    df = pd.DataFrame({
        "instrument_name": ["BTC_USDC-PERPETUAL"] * 70,
        "timestamp_ms": ts,
        "open": prices,
        "high": [p + 250.0 for p in prices],
        "low": [p - 100.0 for p in prices],
        "close": [p + 100.0 for p in prices],
        "volume": [100.0] * 70,
    })
    nm = compute_near_miss_telemetry(df, donchian_window=20)
    assert "dist_to_dc_high_atr" in nm.columns and "btc_dist_ema200_atr" in nm.columns

    sigs = [{"instrument_name": "BTC_USDC-PERPETUAL", "side": "BUY", "timestamp_ms": ts[25], "stop_price": prices[25] - 300.0}]
    base = run_live_sized_exit_variant_replay(df, sigs, exit_variant="baseline")
    part = run_live_sized_exit_variant_replay(df, sigs, exit_variant="partial_1r_plus_trail")
    assert base["trade_count"] == 1 and part["trade_count"] == 1
    assert base["live_sized_max_drawdown_pct"] <= 5.0

    rng = np.random.default_rng(7)
    pbo = compute_cscv_pbo(rng.normal(0.0, 0.01, size=(64, 5)), num_slices=8)
    assert 0.0 <= pbo["pbo"] <= 1.0
