"""Human-readable console scan report formatter for F09 4H cycles."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


def format_f09_console_report(
    result: Mapping[str, Any],
    *,
    symbol_decisions: Sequence[Mapping[str, Any]] = (),
    commit_sha: str = "unknown",
    account_id: str = "unknown",
    signal_source: str = "DERIBIT_MAINNET_PUBLIC",
    execution_venue: str = "DERIBIT_TESTNET",
    telemetry_sink: str = "JSONL_ONLY",
) -> str:
    """Render a clean, legacy-style structured console summary for GitHub Actions logs."""
    sep = "=" * 78
    thin = "-" * 78
    ts = str(result.get("timestamp_utc", ""))[:19].replace("T", " ")
    mode = "LIVE-TESTNET" if result.get("allow_live_orders") else "DRY-RUN"
    status = str(result.get("status", "UNKNOWN"))
    equity = result.get("risk_equity_usdc", "N/A")
    avail = result.get("available_funds_usdc", "N/A")
    open_cnt = result.get("open_positions_count", "?")
    max_pos = result.get("max_positions", 4)
    q_cnt = result.get("quarantined_locked_count", 0)
    btc_regime = result.get("btc_regime", "UNKNOWN")

    lines = [
        sep,
        f"F09 4H SCAN — {ts} UTC | Mode: {mode} | Status: {status} | Commit: {commit_sha[:8]}",
        sep,
        f"  Data Sources : Signals={signal_source} | Execution={execution_venue}",
        f"  Account      : subaccount={account_id} | Equity={equity} USDC | Avail={avail} USDC",
        f"  Portfolio    : Open={open_cnt}/{max_pos} (Quarantined Locked: {q_cnt}) | BTC Regime: {btc_regime}",
        thin,
    ]

    if not symbol_decisions:
        lines.append("  (No per-symbol decisions recorded in this cycle)")
    else:
        for dec in symbol_decisions:
            sym = dec.get("symbol", dec.get("instrument_name", "?"))
            rank = dec.get("liq_rank", "-")
            age = dec.get("coin_age_days", "-")
            close_px = dec.get("mainnet_close")
            dh = dec.get("donchian_high")
            dl = dec.get("donchian_low")
            ema_pct = dec.get("price_vs_ema200_pct")
            fz = dec.get("funding_zscore_72h")
            atr = dec.get("atr")
            action = dec.get("decision", "SKIP")
            reason = dec.get("reason_code", "")
            drift = dec.get("basis_drift_pct")
            shadow_p = dec.get("shadow_meta_prob")

            lines.append(f"  -- {sym} (Rank #{rank} | Age: {age}d) --")
            if close_px is not None:
                dh_s = f"{dh:.4f}" if isinstance(dh, (int, float)) else "N/A"
                dl_s = f"{dl:.4f}" if isinstance(dl, (int, float)) else "N/A"
                ema_s = f"{ema_pct:+.2f}%" if isinstance(ema_pct, (int, float)) else "N/A"
                lines.append(f"    4H Bar     : close={close_px:.4f} | DH40={dh_s} | DL40={dl_s} | EMA200={ema_s}")
            fz_s = f"{fz:+.2f}" if isinstance(fz, (int, float)) else "N/A"
            atr_s = f"{atr:.4f}" if isinstance(atr, (int, float)) else "N/A"
            extra = []
            if isinstance(drift, (int, float)):
                extra.append(f"Drift={drift*100:.2f}%")
            if isinstance(shadow_p, (int, float)):
                extra.append(f"ShadowP={shadow_p:.3f}")
            extra_s = f" | {' | '.join(extra)}" if extra else ""
            lines.append(f"    Metrics    : funding_z72h={fz_s} | ATR={atr_s}{extra_s}")
            lines.append(f"    Decision   : [{action}] {reason}".rstrip())

    cands = result.get("candidates_evaluated", 0)
    execs = len(result.get("executed_entries") or [])
    trails = len(result.get("trailing_updates") or [])
    skipped = sum(1 for d in symbol_decisions if str(d.get("decision", "")).startswith("SKIP") or str(d.get("decision", "")).startswith("HOLD"))

    lines.extend([
        thin,
        f"DONE — Candidates: {cands} | Executed: {execs} | Trail Edits: {trails} | Skipped/Hold: {skipped} | Telemetry: {telemetry_sink}",
        sep,
    ])
    return "\n".join(lines)
