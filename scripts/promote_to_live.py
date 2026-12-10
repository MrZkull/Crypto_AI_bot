"""Programmatic Pre-Mainnet Promotion Gate Verifier."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def evaluate_promotion_readiness(
    *,
    gate_o_summary: Mapping[str, Any],
    unresolved_blockers: Sequence[Mapping[str, Any]],
    stop_breaches: Sequence[str],
    human_signoff_token: str,
    kill_switch_armed: bool,
    daily_loss_cap_fraction: float,
    max_orders_per_hour: int,
    api_key_scopes: Sequence[str],
) -> dict[str, Any]:
    reasons: list[str] = []
    clean_days = int(gate_o_summary.get("clean_days") or 0)
    required_days = int(gate_o_summary.get("required_clean_days") or 7)
    if clean_days < required_days:
        reasons.append(f"GATE_O_CLEAN_DAYS_INSUFFICIENT:{clean_days}<{required_days}")
    if unresolved_blockers:
        reasons.append(f"UNRESOLVED_LEDGER_BLOCKERS:{len(unresolved_blockers)}")
    if stop_breaches:
        reasons.append(f"STOP_BREACHES_PRESENT:{len(stop_breaches)}")
    if str(human_signoff_token or "").strip() != "APPROVED_FOR_MAINNET_CANARY":
        reasons.append("MISSING_HUMAN_SIGNOFF")
    if not kill_switch_armed:
        reasons.append("KILL_SWITCH_NOT_ARMED")
    if not (0.0 < float(daily_loss_cap_fraction) <= 0.05):
        reasons.append("INVALID_DAILY_LOSS_CAP")
    if int(max_orders_per_hour) < 1 or int(max_orders_per_hour) > 60:
        reasons.append("INVALID_ORDER_RATE_CAP")
    scopes = {str(s).strip().lower() for s in api_key_scopes}
    if any("wallet" in s or "withdraw" in s for s in scopes):
        reasons.append("FORBIDDEN_WALLET_OR_WITHDRAW_SCOPE")
    if "trade:read_write" not in scopes and "trade:read" not in scopes:
        reasons.append("MISSING_TRADE_SCOPE")
    return {
        "promoted": len(reasons) == 0,
        "reasons": reasons,
        "clean_days": clean_days,
        "required_clean_days": required_days,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify mainnet promotion readiness")
    parser.add_argument("--gate-o-json", required=True)
    parser.add_argument("--signoff", default="")
    parser.add_argument("--kill-switch-armed", action="store_true")
    parser.add_argument("--daily-loss-cap", type=float, default=0.02)
    parser.add_argument("--max-orders-per-hour", type=int, default=12)
    parser.add_argument("--scopes", default="account:read,trade:read_write")
    args = parser.parse_args(argv)

    gate_o = json.loads(Path(args.gate_o_json).read_text(encoding="utf-8"))
    verdict = evaluate_promotion_readiness(
        gate_o_summary=gate_o,
        unresolved_blockers=gate_o.get("unresolved_blockers") or [],
        stop_breaches=gate_o.get("stop_breaches") or [],
        human_signoff_token=args.signoff,
        kill_switch_armed=args.kill_switch_armed,
        daily_loss_cap_fraction=args.daily_loss_cap,
        max_orders_per_hour=args.max_orders_per_hour,
        api_key_scopes=args.scopes.split(","),
    )
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0 if verdict["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
