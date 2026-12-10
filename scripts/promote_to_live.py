"""Programmatic Pre-Mainnet Promotion Gate Verifier (Cryptographically Bound Sign-Off)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def compute_signoff_digest(gate_o_summary: Mapping[str, Any], commit_sha: str, expires_utc: str) -> str:
    canonical = json.dumps(
        {"gate_o": dict(gate_o_summary), "commit_sha": str(commit_sha).strip(), "expires_utc": str(expires_utc).strip()},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluate_promotion_readiness(
    *,
    gate_o_summary: Mapping[str, Any],
    unresolved_blockers: Sequence[Mapping[str, Any]],
    stop_breaches: Sequence[str],
    human_signoff_token: str,
    commit_sha: str = "",
    signoff_expires_utc: str = "",
    kill_switch_tested_ok: bool = False,
    daily_loss_cap_fraction: float = 0.02,
    max_orders_per_hour: int = 12,
    api_key_scopes: Sequence[str] = (),
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    checks = gate_o_summary.get("checks") if isinstance(gate_o_summary.get("checks"), Mapping) else {}
    x01_days = int(gate_o_summary.get("x01_clean_days") or gate_o_summary.get("clean_days") or 0)
    req_x01 = int(gate_o_summary.get("required_x01_clean_days") or 14)
    f09_days = int(gate_o_summary.get("f09_forward_days") or 0)
    req_f09 = int(gate_o_summary.get("required_f09_forward_days") or 28)

    if x01_days < req_x01:
        reasons.append(f"GATE_O_X01_CLEAN_DAYS_INSUFFICIENT:{x01_days}<{req_x01}")
    if f09_days < req_f09:
        reasons.append(f"GATE_O_F09_FORWARD_DAYS_INSUFFICIENT:{f09_days}<{req_f09}")
    if checks and not bool(gate_o_summary.get("passed", False)):
        reasons.append("GATE_O_SUMMARY_NOT_PASSED")
    if unresolved_blockers:
        reasons.append(f"UNRESOLVED_LEDGER_BLOCKERS:{len(unresolved_blockers)}")
    if stop_breaches:
        reasons.append(f"STOP_BREACHES_PRESENT:{len(stop_breaches)}")

    now = now_utc or datetime.now(timezone.utc)
    if not commit_sha or not signoff_expires_utc:
        reasons.append("MISSING_COMMIT_OR_SIGNOFF_EXPIRY")
    else:
        try:
            exp_dt = datetime.fromisoformat(str(signoff_expires_utc).replace("Z", "+00:00"))
            if exp_dt <= now:
                reasons.append("SIGNOFF_EXPIRED")
            expected_digest = compute_signoff_digest(gate_o_summary, commit_sha, signoff_expires_utc)
            if str(human_signoff_token or "").strip() != expected_digest:
                reasons.append("SIGNOFF_DIGEST_MISMATCH")
        except ValueError:
            reasons.append("INVALID_SIGNOFF_EXPIRY_FORMAT")

    if not kill_switch_tested_ok:
        reasons.append("KILL_SWITCH_LIVE_DRILL_NOT_VERIFIED")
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
        "x01_clean_days": x01_days,
        "required_x01_clean_days": req_x01,
        "f09_forward_days": f09_days,
        "required_f09_forward_days": req_f09,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify mainnet promotion readiness")
    parser.add_argument("--gate-o-json", required=True)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--expires-utc", required=True)
    parser.add_argument("--signoff-digest", default="")
    parser.add_argument("--kill-switch-tested-ok", action="store_true")
    parser.add_argument("--daily-loss-cap", type=float, default=0.02)
    parser.add_argument("--max-orders-per-hour", type=int, default=12)
    parser.add_argument("--scopes", default="account:read,trade:read_write")
    args = parser.parse_args(argv)

    gate_o = json.loads(Path(args.gate_o_json).read_text(encoding="utf-8"))
    verdict = evaluate_promotion_readiness(
        gate_o_summary=gate_o,
        unresolved_blockers=gate_o.get("unresolved_blockers") or [],
        stop_breaches=gate_o.get("stop_breaches") or [],
        human_signoff_token=args.signoff_digest,
        commit_sha=args.commit_sha,
        signoff_expires_utc=args.expires_utc,
        kill_switch_tested_ok=args.kill_switch_tested_ok,
        daily_loss_cap_fraction=args.daily_loss_cap,
        max_orders_per_hour=args.max_orders_per_hour,
        api_key_scopes=args.scopes.split(","),
    )
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0 if verdict["promoted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
