"""Append-only Neon PostgreSQL forward telemetry sink for F09."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from typing import Any, Mapping, Sequence


def compute_spec_hash(spec: Mapping[str, Any]) -> str:
    raw = json.dumps(spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def resolve_commit_sha() -> str:
    env_sha = (os.getenv("GITHUB_SHA") or os.getenv("RENDER_GIT_COMMIT") or "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, timeout=5)
        sha = out.decode("utf-8").strip()
        if sha:
            return sha
    except Exception:
        pass
    return "unknown"


def persist_f09_forward_telemetry_postgres(
    *,
    dsn: str,
    sslmode: str = "verify-full",
    account_id: str,
    spec_id: str,
    spec_hash: str,
    commit_sha: str,
    data_source_hash: str,
    bar_timestamp_ms: int | None,
    mode: str,
    result: Mapping[str, Any],
    symbol_decisions: Sequence[Mapping[str, Any]],
    is_pre_clock: bool = False,
) -> tuple[bool, str]:
    """Write one cycle row and all per-symbol decision rows atomically to Neon."""
    if not dsn:
        return False, "SKIPPED_NO_DSN"
    try:
        import psycopg
    except Exception as exc:
        return False, f"PSYCOPG_UNAVAILABLE:{type(exc).__name__}"

    cycle_id = f"f09c_{uuid.uuid4().hex[:20]}"
    try:
        import socket
        from urllib.parse import urlparse

        parsed = urlparse(dsn)
        host = (parsed.hostname or "").strip().strip("[]")
        port = parsed.port or 5432
        hostaddr = None
        if host:
            try:
                socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            except OSError:
                try:
                    from scripts.f09_db_preflight import _resolve_hostaddr_fallback
                    hostaddr = _resolve_hostaddr_fallback(host, port)
                except Exception:
                    hostaddr = None

        effective_sslmode = "require" if (hostaddr and sslmode == "verify-full") else sslmode
        conn_kwargs: dict[str, Any] = {"sslmode": effective_sslmode, "connect_timeout": 20}
        if hostaddr:
            conn_kwargs["hostaddr"] = hostaddr
        if effective_sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in dsn.lower():
            rootcert = None
            try:
                import certifi
                rootcert = certifi.where()
            except Exception:
                for cand in ("/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/cert.pem"):
                    if os.path.exists(cand):
                        rootcert = cand
                        break
            if rootcert:
                conn_kwargs["sslrootcert"] = rootcert
        with psycopg.connect(dsn, **conn_kwargs) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS f09_decision_audit (
                        id BIGSERIAL PRIMARY KEY,
                        cycle_id TEXT NOT NULL,
                        account_id TEXT NOT NULL,
                        spec_id TEXT NOT NULL,
                        spec_hash TEXT NOT NULL,
                        commit_sha TEXT NOT NULL,
                        data_source_hash TEXT NOT NULL,
                        bar_timestamp_ms BIGINT,
                        symbol TEXT NOT NULL,
                        instrument_name TEXT NOT NULL,
                        decision TEXT NOT NULL,
                        reason_code TEXT NOT NULL,
                        mainnet_close DOUBLE PRECISION,
                        testnet_fill_price DOUBLE PRECISION,
                        stop_atr_distance DOUBLE PRECISION,
                        entry_delay_s DOUBLE PRECISION,
                        payload_json JSONB NOT NULL,
                        created_at DOUBLE PRECISION NOT NULL DEFAULT EXTRACT(EPOCH FROM NOW())
                    )
                    """
                )
                cur.execute(
                    """
                    INSERT INTO f09_forward_cycles (
                        cycle_id, account_id, spec_id, spec_hash, commit_sha,
                        data_source_hash, bar_timestamp_ms, mode, status,
                        signal_source, execution_venue, risk_equity_usdc,
                        open_positions_count, quarantined_locked_count,
                        candidates_count, executed_count, trailing_edits_count,
                        is_pre_clock, payload_json
                    ) VALUES (
                        %s, %s, %s, %s, %s,
                        %s, %s, %s, %s,
                        %s, %s, %s,
                        %s, %s,
                        %s, %s, %s,
                        %s, %s
                    )
                    """,
                    (
                        cycle_id,
                        str(account_id),
                        str(spec_id),
                        str(spec_hash),
                        str(commit_sha),
                        str(data_source_hash),
                        bar_timestamp_ms,
                        str(mode),
                        str(result.get("status", "UNKNOWN")),
                        str(result.get("signal_source", "DERIBIT_MAINNET_PUBLIC")),
                        str(result.get("execution_venue", "DERIBIT_TESTNET")),
                        float(result["risk_equity_usdc"]) if result.get("risk_equity_usdc") is not None else None,
                        int(result.get("open_positions_count", 0)),
                        int(result.get("quarantined_locked_count", 0)),
                        int(result.get("candidates_evaluated", 0)),
                        len(result.get("executed_entries") or []),
                        len(result.get("trailing_updates") or []),
                        bool(is_pre_clock),
                        json.dumps(result, sort_keys=True, default=str),
                    ),
                )
                for dec in symbol_decisions:
                    cur.execute(
                        """
                        INSERT INTO f09_forward_symbol_decisions (
                            cycle_id, account_id, spec_id, spec_hash, commit_sha,
                            data_source_hash, bar_timestamp_ms, symbol, instrument_name,
                            liq_rank, coin_age_days, mainnet_close, testnet_mark,
                            basis_drift_pct, donchian_high, donchian_low,
                            price_vs_ema200, btc_ema200, atr, funding_zscore_72h,
                            shadow_meta_prob, decision, reason_code, payload_json
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s
                        )
                        """,
                        (
                            cycle_id,
                            str(account_id),
                            str(spec_id),
                            str(spec_hash),
                            str(commit_sha),
                            str(data_source_hash),
                            bar_timestamp_ms,
                            str(dec.get("symbol", "")),
                            str(dec.get("instrument_name", "")),
                            int(dec["liq_rank"]) if dec.get("liq_rank") is not None else None,
                            float(dec["coin_age_days"]) if dec.get("coin_age_days") is not None else None,
                            float(dec["mainnet_close"]) if dec.get("mainnet_close") is not None else None,
                            float(dec["testnet_mark"]) if dec.get("testnet_mark") is not None else None,
                            float(dec["basis_drift_pct"]) if dec.get("basis_drift_pct") is not None else None,
                            float(dec["donchian_high"]) if dec.get("donchian_high") is not None else None,
                            float(dec["donchian_low"]) if dec.get("donchian_low") is not None else None,
                            float(dec["price_vs_ema200"]) if dec.get("price_vs_ema200") is not None else None,
                            float(dec["btc_ema200"]) if dec.get("btc_ema200") is not None else None,
                            float(dec["atr"]) if dec.get("atr") is not None else None,
                            float(dec["funding_zscore_72h"]) if dec.get("funding_zscore_72h") is not None else None,
                            float(dec["shadow_meta_prob"]) if dec.get("shadow_meta_prob") is not None else None,
                            str(dec.get("decision", "SKIP")),
                            str(dec.get("reason_code", "")),
                            json.dumps(dec, sort_keys=True, default=str),
                        ),
                    )
                    cur.execute(
                        """
                        INSERT INTO f09_decision_audit (
                            cycle_id, account_id, spec_id, spec_hash, commit_sha,
                            data_source_hash, bar_timestamp_ms, symbol, instrument_name,
                            decision, reason_code, mainnet_close, testnet_fill_price,
                            stop_atr_distance, entry_delay_s, payload_json
                        ) VALUES (
                            %s, %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s, %s,
                            %s, %s, %s
                        )
                        """,
                        (
                            cycle_id,
                            str(account_id),
                            str(spec_id),
                            str(spec_hash),
                            str(commit_sha),
                            str(data_source_hash),
                            bar_timestamp_ms,
                            str(dec.get("symbol", "")),
                            str(dec.get("instrument_name", "")),
                            str(dec.get("decision", "SKIP")),
                            str(dec.get("reason_code", "")),
                            float(dec["mainnet_close"]) if dec.get("mainnet_close") is not None else None,
                            float(dec["testnet_fill_price"]) if dec.get("testnet_fill_price") is not None else None,
                            float(dec["stop_atr_distance"]) if dec.get("stop_atr_distance") is not None else None,
                            float(dec["entry_delay_s"]) if dec.get("entry_delay_s") is not None else None,
                            json.dumps(dec, sort_keys=True, default=str),
                        ),
                    )
            conn.commit()
        return True, f"NEON_COMMITTED:{cycle_id}"
    except Exception as exc:
        pgcode = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
        code_part = f":{pgcode}" if pgcode else ""
        return False, f"NEON_WRITE_FAILED:{type(exc).__name__}{code_part}"
