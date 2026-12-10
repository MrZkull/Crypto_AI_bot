"""10-Day Mainnet vs. Testnet Replay Parity & Golden-Day Diff Harness."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def diff_replay_decisions(
    mainnet_decisions: Sequence[Mapping[str, Any]],
    testnet_decisions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare per-(symbol, bar_close_ms) decisions across Mainnet and Testnet feeds."""
    m_idx = {(str(d["symbol"]), int(d.get("bar_close_ms") or d.get("timestamp_ms") or 0)): dict(d) for d in mainnet_decisions}
    t_idx = {(str(d["symbol"]), int(d.get("bar_close_ms") or d.get("timestamp_ms") or 0)): dict(d) for d in testnet_decisions}
    all_keys = sorted(set(m_idx.keys()) | set(t_idx.keys()))
    divergences: list[dict[str, Any]] = []
    for key in all_keys:
        m = m_idx.get(key)
        t = t_idx.get(key)
        if m is None or t is None:
            divergences.append({"symbol": key[0], "bar_close_ms": key[1], "type": "MISSING_BAR", "mainnet": m, "testnet": t})
            continue
        if m.get("decision") != t.get("decision") or m.get("reason_code") != t.get("reason_code"):
            divergences.append({
                "symbol": key[0],
                "bar_close_ms": key[1],
                "type": "DECISION_DIVERGENCE",
                "mainnet_decision": m.get("decision"),
                "mainnet_reason": m.get("reason_code"),
                "mainnet_fz": m.get("funding_zscore_72h"),
                "testnet_decision": t.get("decision"),
                "testnet_reason": t.get("reason_code"),
                "testnet_fz": t.get("funding_zscore_72h"),
            })
    return {
        "total_pairs": len(all_keys),
        "divergence_count": len(divergences),
        "parity_ratio": round((len(all_keys) - len(divergences)) / max(1, len(all_keys)), 6),
        "divergences": divergences,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diff F09 Mainnet vs Testnet decisions over replay snapshots")
    parser.add_argument("--mainnet-snapshot", required=True)
    parser.add_argument("--testnet-snapshot", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    m_data = json.loads(Path(args.mainnet_snapshot).read_text(encoding="utf-8"))
    t_data = json.loads(Path(args.testnet_snapshot).read_text(encoding="utf-8"))
    report = diff_replay_decisions(
        m_data.get("symbol_decisions", m_data) if isinstance(m_data, dict) else m_data,
        t_data.get("symbol_decisions", t_data) if isinstance(t_data, dict) else t_data,
    )
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
