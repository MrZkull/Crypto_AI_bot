#!/usr/bin/env python3
"""Read-only F10 shadow-vs-testnet locked-skip attribution helper.

Reports:
- shadow_vs_testnet_locked_skips
- locked_skip_variant_split
- locked_skip_counterfactual_r

Strictly read-only; never modifies config/f10_spec_v1.json or live execution files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from typing import Any, Mapping, Sequence


def summarize_f10_locked_skips(
    decisions: Sequence[Mapping[str, Any]],
    shadow_positions: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Summarize F10 live TESTNET_UNAVAILABLE / locked skips matched against F10 shadow outcomes."""
    shadow_r_by_key: dict[tuple[str, str, int], float] = {}
    for p in shadow_positions:
        vid = str(p.get("variant_id") or "")
        sym = str(p.get("symbol") or "").upper()
        day_ms = int(p.get("entry_day_ms") or 0)
        if p.get("weighted_r") is not None:
            shadow_r_by_key[(vid, sym, day_ms)] = float(p["weighted_r"])
        elif p.get("net_r") is not None:
            shadow_r_by_key[(vid, sym, day_ms)] = float(p["net_r"])

    locked_rows: list[dict[str, Any]] = []
    variant_split: Counter[str] = Counter()
    matched_r: list[float] = []
    for d in decisions:
        rc = str(d.get("reason_code") or "").upper()
        act = str(d.get("action") or "").upper()
        if "LOCK" not in rc and "TESTNET_UNAVAILABLE" not in rc:
            continue
        vid = str(d.get("variant_id") or "UNKNOWN")
        sym = str(d.get("symbol") or "").upper()
        day_ms = int(d.get("day_bar_ms") or 0)
        cf_r = shadow_r_by_key.get((vid, sym, day_ms))
        if cf_r is not None:
            matched_r.append(cf_r)
        variant_split[vid] += 1
        locked_rows.append({
            "variant_id": vid,
            "symbol": sym,
            "day_bar_ms": day_ms,
            "action": act,
            "reason_code": rc,
            "shadow_counterfactual_r": round(cf_r, 4) if cf_r is not None else None,
        })

    return {
        "shadow_vs_testnet_locked_skips": len(locked_rows),
        "locked_skip_variant_split": dict(variant_split.most_common()),
        "locked_skip_counterfactual_n": len(matched_r),
        "locked_skip_counterfactual_r": round(sum(matched_r), 4) if matched_r else 0.0,
        "locked_skip_counterfactual_mean_r": round(sum(matched_r) / len(matched_r), 4) if matched_r else None,
        "rows": locked_rows[:100],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dsn-env", default="F10_LEDGER_READER_DSN")
    args = ap.parse_args()
    dsn = (os.getenv(args.dsn_env) or "").strip()
    if not dsn:
        print(json.dumps({"ok": False, "reason": f"{args.dsn_env}_NOT_SET"}, indent=2))
        return 0
    import psycopg
    from psycopg.rows import dict_row
    sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full").strip().lower()
    kw: dict[str, Any] = {"sslmode": sslmode, "connect_timeout": 15, "row_factory": dict_row}
    if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
        try:
            import certifi
            kw["sslrootcert"] = certifi.where()
        except Exception:
            pass
    with psycopg.connect(dsn, **kw) as conn:
        conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;")
        with conn.cursor() as cur:
            cur.execute(
                """SELECT variant_id, symbol, day_bar_ms, action, reason_code
                   FROM f10_shadow_decisions
                   WHERE counterfactual_eligible = TRUE
                   ORDER BY created_at DESC LIMIT 500"""
            )
            decs = [dict(r) for r in cur.fetchall()]
            cur.execute(
                """SELECT variant_id, symbol, entry_day_ms, net_r, weighted_r
                   FROM f10_shadow_positions
                   ORDER BY updated_at DESC LIMIT 500"""
            )
            pos = [dict(r) for r in cur.fetchall()]
    print(json.dumps({"ok": True, **summarize_f10_locked_skips(decs, pos)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
