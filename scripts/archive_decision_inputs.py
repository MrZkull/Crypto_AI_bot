#!/usr/bin/env python3
"""Input Archive & Deterministic Replay Verifier (Pick #2 — Zero Orders, Compressed Daily JSON.gz).

Archives exact closed 4H bar inputs, BTC EMA200, funding z72h, rank, and listing age
per decision bar under `data/decision_archives/YYYY-MM-DD.json.gz`, and replays
frozen F09 gating rules deterministically to verify zero silent drift or data revisions.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent


def evaluate_frozen_f09_row_from_inputs(
    inp: Mapping[str, Any],
    *,
    min_age_days: float = 180.0,
    top_k: int = 10,
    max_abs_fz: float = 2.2,
) -> tuple[str, str]:
    """Pure deterministic replay of F09 symbol decision rules from archived inputs."""
    age = inp.get("coin_age_days")
    rank = inp.get("liq_rank")
    vol = inp.get("volume")
    if vol is not None and float(vol) <= 0.0:
        return "SKIP", "SKIP_ZERO_VOLUME_BAR"
    if age is None or float(age) < min_age_days:
        return "SKIP", "SKIP_YOUNG_COIN"
    if rank is None or int(rank) > top_k:
        return "SKIP", "SKIP_OUTSIDE_TOP_10"

    close = inp.get("mainnet_close")
    dh = inp.get("donchian_high")
    dl = inp.get("donchian_low")
    p200 = inp.get("price_vs_ema200")
    b200 = inp.get("btc_ema200")
    fz = inp.get("funding_zscore_72h")
    if None in (close, dh, dl, p200, b200):
        return "SKIP", "SKIP_INDICATORS_NOT_READY"

    c_f, dh_f, dl_f = float(close), float(dh), float(dl)
    side = "BUY" if c_f > dh_f else ("SELL" if c_f < dl_f else None)
    if side is None:
        return "SKIP", "SKIP_NO_BREAKOUT"
    if (side == "BUY" and float(p200) <= 0.0) or (side == "SELL" and float(p200) >= 0.0):
        return "SKIP", "SKIP_COIN_EMA200"
    if (side == "BUY" and float(b200) <= 0.0) or (side == "SELL" and float(b200) >= 0.0):
        return "SKIP", "SKIP_BTC_REGIME"
    if fz is not None and abs(float(fz)) >= max_abs_fz:
        return "SKIP", "SKIP_FUNDING_CROWDED"
    return f"SIGNAL_{side}", "DONCHIAN_BREAKOUT_REGIME_ALIGNED"


def verify_f09_decision_replay(
    archived_inputs: Sequence[Mapping[str, Any]],
    logged_decisions: Sequence[Mapping[str, Any]],
    *,
    spec_path: Path | None = None,
) -> dict[str, Any]:
    """Assert every archived input bar reproduces the exact logged decision & reason prefix."""
    sp = json.loads((spec_path or (REPO_ROOT / "config" / "f09_spec_v1.json")).read_text(encoding="utf-8"))
    u_cfg = sp["universe_rule"]
    s_cfg = sp["signal_rule"]
    min_age = float(u_cfg["min_listing_age_days"])
    top_k = int(u_cfg["top_k"])
    max_fz = float(s_cfg["max_abs_funding_zscore_72h"])

    logged_by_key = {
        (str(d.get("symbol") or "").upper(), int(d.get("bar_timestamp_ms") or 0)): d
        for d in logged_decisions
    }
    checked = 0
    mismatches: list[dict[str, Any]] = []
    for inp in archived_inputs:
        key = (str(inp.get("symbol") or "").upper(), int(inp.get("bar_timestamp_ms") or 0))
        logged = logged_by_key.get(key)
        if not logged:
            continue
        checked += 1
        exp_dec, exp_rc_pfx = evaluate_frozen_f09_row_from_inputs(
            inp, min_age_days=min_age, top_k=top_k, max_abs_fz=max_fz
        )
        got_dec = str(logged.get("decision") or "")
        got_rc = str(logged.get("reason_code") or "")
        # Skip runtime-only late window/testnet-unavailable comparisons when checking input determinism
        if got_rc in {"MISSED_ENTRY_WINDOW"} or got_rc.startswith("TESTNET_UNAVAILABLE"):
            continue
        if got_dec != exp_dec or not got_rc.startswith(exp_rc_pfx):
            mismatches.append({
                "symbol": key[0],
                "bar_timestamp_ms": key[1],
                "expected": f"{exp_dec}:{exp_rc_pfx}",
                "logged": f"{got_dec}:{got_rc}",
            })
    return {
        "ok": len(mismatches) == 0,
        "checked": checked,
        "mismatches_count": len(mismatches),
        "mismatches": mismatches[:20],
    }


def write_daily_decision_archive(
    rows: Sequence[Mapping[str, Any]],
    *,
    lane: str = "f09",
    archive_dir: Path | None = None,
    captured_at: datetime | None = None,
) -> Path:
    now = (captured_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    out_dir = archive_dir or (REPO_ROOT / "data" / "decision_archives")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{now.strftime('%Y-%m-%d')}_{lane}.json.gz"
    digest = hashlib.sha256(json.dumps(list(rows), sort_keys=True, default=str).encode("utf-8")).hexdigest()
    payload = {
        "captured_at_utc": now.isoformat(),
        "lane": lane,
        "rows_count": len(rows),
        "inputs_sha256": digest,
        "rows": list(rows),
    }
    with gzip.open(target, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"), default=str)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-json", default="", help="Optional path to replay archive bundle JSON")
    ap.parse_args(argv)
    print(json.dumps({"ok": True, "note": "Use verify_f09_decision_replay / write_daily_decision_archive"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
