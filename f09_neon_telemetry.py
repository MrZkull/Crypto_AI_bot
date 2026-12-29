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


def _connect_neon_pg(dsn: str, sslmode: str = "verify-full", connect_timeout: int = 15):
    import socket
    from urllib.parse import urlparse
    import psycopg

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
    conn_kwargs: dict[str, Any] = {"sslmode": effective_sslmode, "connect_timeout": connect_timeout}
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
    return psycopg.connect(dsn, **conn_kwargs)


def load_latest_f09_slippage_drift_state_postgres(
    *,
    dsn: str,
    account_id: str,
    sslmode: str = "verify-full",
) -> dict[str, Any] | None:
    """Restore durable Page-Hinkley slippage drift state from the latest Neon cycle row."""
    if not dsn:
        return None
    try:
        with _connect_neon_pg(dsn, sslmode=sslmode) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT payload_json
                    FROM f09_forward_cycles
                    WHERE account_id = %s AND payload_json IS NOT NULL
                    ORDER BY created_at_utc DESC
                    LIMIT 1
                    """,
                    (str(account_id),),
                )
                row = cur.fetchone()
        if not row or not row[0]:
            return None
        pj = json.loads(row[0]) if isinstance(row[0], str) else dict(row[0])
        sd = pj.get("slippage_drift_detector")
        return dict(sd) if isinstance(sd, Mapping) else None
    except Exception:
        return None


def persist_f09_funnel_shadow_entries_postgres(
    *,
    dsn: str,
    account_id: str,
    bar_timestamp_ms: int | None,
    entries: Sequence[Mapping[str, Any]],
    sslmode: str = "verify-full",
) -> tuple[bool, int, str]:
    """Append SIGNAL_* / infra-blocked F09 shadow entries idempotently into f09_funnel_shadow_book."""
    if not dsn:
        return False, 0, "SKIPPED_NO_DSN"
    if not entries or bar_timestamp_ms is None:
        return True, 0, "NO_ENTRIES"
    inserted = 0
    try:
        with _connect_neon_pg(dsn, sslmode=sslmode) as conn:
            with conn.cursor() as cur:
                for ent in entries:
                    sym = str(ent.get("symbol") or "").upper()
                    side = str(ent.get("side") or ent.get("decision") or "").replace("SIGNAL_", "").upper()
                    if not sym or side not in {"BUY", "SELL"}:
                        continue
                    blocker = str(ent.get("post_signal_blocker") or ent.get("reason_code") or "NONE")
                    rec_id = hashlib.sha256(
                        f"{account_id}|{int(bar_timestamp_ms)}|{sym}|{side}|{blocker}".encode("utf-8")
                    ).hexdigest()[:32]
                    payload = dict(ent)
                    payload_json = json.dumps(payload, sort_keys=True, default=str)
                    rec_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
                    cur.execute(
                        """
                        INSERT INTO f09_funnel_shadow_book (
                            record_id, record_hash, account_id, gate_e_label,
                            bar_timestamp_ms, cluster_id, symbol, side,
                            entry_assumption, post_signal_blocker,
                            counterfactual_r, portfolio_admitted, payload_json
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (record_id) DO NOTHING
                        """,
                        (
                            rec_id,
                            rec_hash,
                            str(account_id),
                            str(ent.get("gate_e_label") or "SHADOW_ELIGIBLE_NOT_EXECUTED"),
                            int(bar_timestamp_ms),
                            int(bar_timestamp_ms),
                            sym,
                            side,
                            str(ent.get("entry_assumption") or "NEXT_BAR_OPEN"),
                            blocker,
                            ent.get("counterfactual_r"),
                            bool(ent.get("portfolio_admitted", True)),
                            payload_json,
                        ),
                    )
                    if cur.rowcount:
                        inserted += int(cur.rowcount)
            conn.commit()
        return True, inserted, f"SHADOW_BOOK_COMMITTED:{inserted}"
    except Exception as exc:
        return False, 0, f"SHADOW_BOOK_WRITE_FAILED:{type(exc).__name__}"
