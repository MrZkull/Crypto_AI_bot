#!/usr/bin/env python3
"""Zero-spec-change F09 All-Pairs Shadow Evaluator (includes testnet-locked mature pairs).

Evaluates the FROZEN F09 specification (`config/f09_spec_v1.json`) across all mature (>=180d) pairs
regardless of Deribit Testnet instrument locks (ALGO, DOGE, etc.), labeling locked instruments clearly.
Does NOT alter `config/f09_spec_v1.json` or any file in `EXECUTION_HASH_FILES`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent


ISOLATED_ALL_PAIRS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS f09_all_pairs_shadow_decisions (
    decision_id TEXT PRIMARY KEY,
    bar_timestamp_ms BIGINT NOT NULL,
    symbol TEXT NOT NULL,
    instrument_name TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    testnet_locked BOOLEAN NOT NULL DEFAULT FALSE,
    counts_toward_f09_strategy BOOLEAN NOT NULL DEFAULT FALSE CHECK (counts_toward_f09_strategy = FALSE),
    spec_id TEXT NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def evaluate_all_pairs_frozen_f09(
    decisions: Sequence[Mapping[str, Any]],
    *,
    locked_instruments: set[str] | frozenset[str] = frozenset({"ALGO_USDC-PERPETUAL", "DOGE_USDC-PERPETUAL"}),
) -> dict[str, Any]:
    """Evaluate frozen-spec signals on all age-eligible pairs, tagging testnet locks separately.

    Writes strictly to isolated `f09_all_pairs_shadow_decisions` with `counts_toward_f09_strategy=False`
    so results never mix into `f09_forward_symbol_decisions` or Gate E counts.
    """
    spec = json.loads((REPO_ROOT / "config" / "f09_spec_v1.json").read_text(encoding="utf-8"))
    max_fz = float(spec["signal_rule"]["max_abs_funding_zscore_72h"])
    min_age = float(spec["universe_rule"]["min_listing_age_days"])

    eligible_signals: list[dict[str, Any]] = []
    locked_signals: list[dict[str, Any]] = []
    for d in decisions:
        age = d.get("coin_age_days")
        if age is None or float(age) < min_age:
            continue
        inst = str(d.get("instrument_name") or "")
        close = d.get("mainnet_close")
        dh = d.get("donchian_high")
        dl = d.get("donchian_low")
        p200 = d.get("price_vs_ema200")
        b200 = d.get("btc_ema200")
        fz = d.get("funding_zscore_72h")
        if None in (close, dh, dl, p200, b200):
            continue
        side = "BUY" if float(close) > float(dh) else ("SELL" if float(close) < float(dl) else None)
        if side is None:
            continue
        if (side == "BUY" and (float(p200) <= 0 or float(b200) <= 0)) or (side == "SELL" and (float(p200) >= 0 or float(b200) >= 0)):
            continue
        if fz is not None and abs(float(fz)) >= max_fz:
            continue
        row = {
            "symbol": d.get("symbol"),
            "instrument_name": inst,
            "bar_timestamp_ms": d.get("bar_timestamp_ms"),
            "side": side,
            "testnet_locked": inst in locked_instruments or str(d.get("reason_code") or "").startswith("TESTNET_UNAVAILABLE"),
            "counts_toward_f09_strategy": False,
        }
        eligible_signals.append(row)
        if row["testnet_locked"]:
            locked_signals.append(row)

    return {
        "spec_id": spec["spec_id"],
        "mode": "ZERO_SPEC_CHANGE_ALL_AGE_ELIGIBLE_SHADOW",
        "target_table": "f09_all_pairs_shadow_decisions",
        "counts_toward_f09_strategy": False,
        "min_listing_age_days": min_age,
        "all_mature_signals": len(eligible_signals),
        "testnet_locked_extra_signals": len(locked_signals),
        "signals": eligible_signals,
    }
