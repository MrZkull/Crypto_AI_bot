"""Modular Strategy Plugin, Venue Adapter, Portfolio Risk, Cost & Drift Framework."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import json
import math
from typing import Any, Mapping, Protocol, Sequence
import urllib.request


@dataclass(frozen=True)
class StrategyIntent:
    signal_key: str
    symbol: str
    instrument_name: str
    bar_close_ms: int
    side: str
    reference_price: Decimal
    stop_price: Decimal
    spec_id: str
    spec_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def deterministic_client_order_id(self, prefix: str = "f09e") -> str:
        return f"{prefix}_{self.symbol.lower()}_{self.bar_close_ms}_{self.spec_hash[:8]}"[:64]


class StrategyPlugin(Protocol):
    spec_id: str
    spec_hash: str

    def evaluate(
        self,
        candles_4h: Any,
        funding_hourly: Any,
        *,
        now_ms: int,
    ) -> tuple[list[StrategyIntent], list[dict[str, Any]]]:
        ...


class VenueAdapter(Protocol):
    exchange: str
    environment: str

    def get_account_summary(self, currency: str) -> dict[str, Any]:
        ...

    def get_positions(self) -> list[dict[str, Any]]:
        ...

    def get_all_open_orders(self) -> list[dict[str, Any]]:
        ...


@dataclass(frozen=True)
class LaneConfig:
    lane_id: str
    account_id: str
    lease_key: str
    label_prefix: str
    spec_id: str
    spec_hash: str
    max_concurrent_positions: int = 4
    max_daily_loss_fraction: Decimal = Decimal("0.02")

    def validate_isolation(self, other: "LaneConfig") -> None:
        if self.account_id == other.account_id:
            raise ValueError(f"Lanes {self.lane_id} and {other.lane_id} must not share account_id {self.account_id}")
        if self.lease_key == other.lease_key:
            raise ValueError(f"Lanes {self.lane_id} and {other.lane_id} must not share lease_key {self.lease_key}")
        if self.label_prefix == other.label_prefix:
            raise ValueError(f"Lanes {self.lane_id} and {other.lane_id} must not share label_prefix {self.label_prefix}")


def compute_dvol_regime_features(dvol_closes: Sequence[float], realized_vol_pct: float) -> dict[str, float]:
    """Compute shadow implied-vs-realized volatility features from Deribit DVOL."""
    vals = [float(x) for x in dvol_closes if x is not None and math.isfinite(float(x))]
    if not vals:
        return {"dvol_current": 0.0, "dvol_percentile": 0.5, "iv_rv_ratio": 1.0}
    cur = vals[-1]
    rank = sum(1 for v in vals if v <= cur) / len(vals)
    rv = max(float(realized_vol_pct), 1e-6)
    return {
        "dvol_current": round(cur, 4),
        "dvol_percentile": round(rank, 4),
        "iv_rv_ratio": round(cur / rv, 4),
    }


def check_correlated_beta_exposure(
    open_positions: Sequence[Mapping[str, Any]],
    *,
    proposed_side: str,
    proposed_notional_usdc: Decimal,
    equity_usdc: Decimal,
    max_same_direction_equity_mult: Decimal = Decimal("1.5"),
) -> tuple[bool, str]:
    """Cap net same-direction beta exposure across correlated crypto perpetuals."""
    if equity_usdc <= 0:
        return False, "ZERO_OR_NEGATIVE_EQUITY"
    same_dir_notional = Decimal(str(proposed_notional_usdc))
    target = str(proposed_side).upper()
    for pos in open_positions:
        inst = str(pos.get("instrument_name") or "")
        raw_base = pos.get("size_currency")
        raw_size = pos.get("size")
        direction_raw = str(pos.get("direction") or "").lower()
        if raw_base is not None:
            base_qty = abs(Decimal(str(raw_base)))
            if base_qty == 0:
                continue
            pos_side = "BUY" if (direction_raw == "buy" or (not direction_raw and Decimal(str(raw_base)) > 0)) else "SELL"
            mark = Decimal(str(pos.get("mark_price") or pos.get("average_price") or "0"))
            notional_usdc = base_qty * mark
        else:
            size = Decimal(str(raw_size or "0"))
            if size == 0:
                continue
            pos_side = "BUY" if (direction_raw == "buy" or (not direction_raw and size > 0)) else "SELL"
            mark = Decimal(str(pos.get("mark_price") or pos.get("average_price") or "0"))
            notional_usdc = abs(size) if inst.endswith("_USDC-PERPETUAL") else (abs(size) * mark)
        if pos_side == target:
            same_dir_notional += notional_usdc
    cap = equity_usdc * max_same_direction_equity_mult
    if same_dir_notional > cap:
        return False, f"CORRELATED_DIRECTIONAL_CAP_EXCEEDED:{same_dir_notional:.2f}>{cap:.2f}"
    return True, "OK"


def analyze_execution_slippage_and_fees(
    trades: Sequence[Mapping[str, Any]],
    *,
    reference_price: Decimal,
    side: str,
) -> dict[str, str]:
    """Measure realized slippage bps and total fees from verified exchange trade snapshots."""
    if not trades or reference_price <= 0:
        return {"realized_slippage_bps": "0", "total_fee": "0", "filled_qty": "0"}
    tot_qty = Decimal("0")
    tot_val = Decimal("0")
    tot_fee = Decimal("0")
    for t in trades:
        q = Decimal(str(t.get("amount") or "0"))
        px = Decimal(str(t.get("price") or "0"))
        fee = Decimal(str(t.get("fee") or "0"))
        tot_qty += q
        tot_val += q * px
        tot_fee += fee
    if tot_qty <= 0:
        return {"realized_slippage_bps": "0", "total_fee": str(tot_fee), "filled_qty": "0"}
    vwap = tot_val / tot_qty
    sign = Decimal("1") if str(side).upper() == "BUY" else Decimal("-1")
    slip_bps = ((vwap - reference_price) / reference_price) * Decimal("10000") * sign
    return {
        "realized_slippage_bps": f"{slip_bps:.4f}",
        "total_fee": str(tot_fee),
        "filled_qty": str(tot_qty),
    }


def compute_psi_and_brier(
    expected_probs: Sequence[float],
    actual_probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    bins: int = 10,
) -> dict[str, float]:
    """Compute Population Stability Index (PSI) and Brier calibration score for drift monitoring."""
    if not expected_probs or not actual_probs:
        return {"psi": 0.0, "brier_score": 0.0}
    eps = 1e-6
    psi = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        e_cnt = sum(1 for p in expected_probs if (lo <= p < hi) or (b == bins - 1 and p == 1.0))
        a_cnt = sum(1 for p in actual_probs if (lo <= p < hi) or (b == bins - 1 and p == 1.0))
        e_pct = max(e_cnt / len(expected_probs), eps)
        a_pct = max(a_cnt / len(actual_probs), eps)
        psi += (a_pct - e_pct) * math.log(a_pct / e_pct)
    brier = 0.0
    if outcomes and len(outcomes) == len(actual_probs):
        brier = sum((float(p) - float(y)) ** 2 for p, y in zip(actual_probs, outcomes)) / len(outcomes)
    return {"psi": round(psi, 6), "brier_score": round(brier, 6)}


def expected_dry_spell_tail_probability(lambda_per_day: float, dry_days: float) -> float:
    """Compute Poisson tail probability P(0 trades over dry_days) = exp(-lambda * dry_days)."""
    return math.exp(-max(0.0, float(lambda_per_day)) * max(0.0, float(dry_days)))


def ping_deadman_switch(webhook_url: str, payload: Mapping[str, Any], *, timeout: float = 5.0) -> bool:
    """Ping an external dead-man's switch heartbeat URL; never raises on network failure."""
    url = str(webhook_url or "").strip()
    if not url:
        return False
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(dict(payload)).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= int(resp.status) < 300
    except Exception:
        return False
