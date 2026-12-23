#!/usr/bin/env python3
"""Isolated A01 Forward Shadow Runner (Zero Orders, Separate DB & Workflow).

- Evaluates latest closed 4H Donchian breakout candidates on live Deribit Mainnet bars
  plus live Mainnet spread_bps and passive options-surface telemetry (DVOL / RR25 / slope).
- Scores each blinded packet with LogisticBaseRateBaseline + free-tier LLMs ($0 cap).
- Resolves prior open shadow decisions with true future Mainnet bar outcomes (+1R vs -1R
  and F09 trailing R) and generates a weekly Markdown scorecard (no UI tab yet).
- Fails closed against writing to `neondb` or `f10db`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import socket
import sqlite3
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from a01_llm_shadow import (
    A01_PROMPT_HASH,
    A01_PROMPT_VERSION,
    LogisticBaseRateBaseline,
    available_free_models,
    build_blinded_candidate_packet,
    call_free_llm_model_safe,
    compute_brier_score,
    load_and_verify_a01_spec,
    run_behavioral_drift_canary,
    score_replay_predictions,
)
from config import SYMBOLS
from scripts.archive_alt_data import extract_alt_data_features
from scripts.f09_counterfactual_outcomes import simulate_trade
from scripts.run_a01_replay_bakeoff import fetch_deribit_mainnet_4h_bars, first_hit_1r_label


def _resolve_ipv4_doh(hostname: str) -> str | None:
    try:
        import requests
        r = requests.get(
            "https://1.1.1.1/dns-query",
            params={"name": hostname, "type": "A"},
            headers={"accept": "application/dns-json"},
            timeout=10,
        ).json()
        for ans in (r.get("Answer") or []):
            if ans.get("type") == 1 and ans.get("data"):
                return str(ans["data"]).strip()
    except Exception:
        return None
    return None


def verify_a01_postgres_isolation(conn: Any) -> dict[str, Any]:
    row = conn.execute("SELECT current_database() AS db_name, current_user AS db_user").fetchone()
    db_name = str((row[0] if isinstance(row, tuple) else row["db_name"]) or "").lower()
    db_user = str((row[1] if isinstance(row, tuple) else row["db_user"]) or "")
    if db_name in {"neondb", "f10db"}:
        raise RuntimeError(
            f"A01_ISOLATION_PREFLIGHT_FAILED: A01_NEON_DSN must not share F09/F10 database '{db_name}'; use dedicated '/a01db'."
        )
    return {"isolated": True, "db_name": db_name, "db_user": db_user}


class A01ShadowStore:
    def __init__(self, *, dsn: str = "", sqlite_path: str = "artifacts/a01_shadow.sqlite3") -> None:
        self.is_pg = bool(dsn.strip())
        self.dsn = dsn.strip()
        if self.is_pg:
            import psycopg
            from psycopg.rows import dict_row

            sslmode = os.getenv("EXECUTION_LEDGER_SSLMODE", "verify-full").strip().lower()
            kwargs: dict[str, Any] = {"sslmode": sslmode, "row_factory": dict_row, "connect_timeout": 15}
            if sslmode in {"verify-ca", "verify-full"} and "sslrootcert=" not in self.dsn.lower():
                try:
                    import certifi
                    kwargs["sslrootcert"] = certifi.where()
                except Exception:
                    pass
            host = urlsplit(self.dsn).hostname or ""
            if host:
                try:
                    socket.getaddrinfo(host, 5432)
                except OSError:
                    ip = _resolve_ipv4_doh(host)
                    if ip:
                        kwargs["hostaddr"] = ip
            self._conn = psycopg.connect(self.dsn, **kwargs)
            verify_a01_postgres_isolation(self._conn)
            ddl = (REPO_ROOT / "migrations" / "013_a01_shadow_tables.sql").read_text(encoding="utf-8")
            self._conn.execute(ddl)
            self._conn.commit()
        else:
            p = Path(sqlite_path)
            if str(p) == ":memory:":
                raise ValueError("Refusing :memory: store for A01 shadow")
            p.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(p))
            self._conn.row_factory = sqlite3.Row
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS a01_shadow_cycles (
                    cycle_id TEXT PRIMARY KEY,
                    prompt_version TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    models_json TEXT NOT NULL,
                    candidates_scored INTEGER NOT NULL DEFAULT 0,
                    outcomes_resolved INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS a01_shadow_decisions (
                    decision_id TEXT PRIMARY KEY,
                    cycle_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    side TEXT NOT NULL,
                    bar_ts_ms INTEGER NOT NULL,
                    decision_ts_ms INTEGER NOT NULL DEFAULT 0,
                    entry_price REAL NOT NULL,
                    atr REAL NOT NULL,
                    model_key TEXT NOT NULL,
                    family TEXT NOT NULL,
                    cutoff_pre_2026_07_01 INTEGER NOT NULL DEFAULT 1,
                    p_win REAL NOT NULL,
                    action TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    returned_model TEXT NOT NULL DEFAULT '',
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    features_json TEXT NOT NULL,
                    resolved INTEGER NOT NULL DEFAULT 0,
                    y_win INTEGER,
                    realized_r REAL,
                    resolved_reason TEXT,
                    resolved_bar_ts_ms INTEGER,
                    resolved_at REAL,
                    created_at REAL NOT NULL,
                    UNIQUE (candidate_id, model_key)
                );
                CREATE TABLE IF NOT EXISTS a01_call_logs (
                    log_id TEXT PRIMARY KEY,
                    cycle_id TEXT NOT NULL,
                    candidate_id TEXT NOT NULL,
                    model_key TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    returned_model TEXT NOT NULL DEFAULT '',
                    input_hash TEXT NOT NULL,
                    raw_output TEXT NOT NULL DEFAULT '',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    throttled INTEGER NOT NULL DEFAULT 0,
                    parse_failed INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL
                );
                CREATE VIEW IF NOT EXISTS a01_clean_trades_view AS
                SELECT *
                FROM a01_shadow_decisions
                WHERE resolved = 1
                  AND y_win IS NOT NULL
                  AND realized_r IS NOT NULL
                  AND COALESCE(resolved_reason, '') NOT IN ('OPERATOR_RECONCILED', 'OOB_FLATTENED', 'PRICE_UNKNOWN', 'INVALID')
                  AND (resolved_bar_ts_ms IS NULL OR resolved_bar_ts_ms > bar_ts_ms);
                """
            )
            self._conn.commit()

    def _q(self, query: str) -> str:
        return query.replace("?", "%s") if self.is_pg else query

    def fetchall(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        cur = self._conn.execute(self._q(query), params)
        return [dict(r) for r in cur.fetchall()]

    def execute(self, query: str, params: tuple[Any, ...] = ()) -> None:
        self._conn.execute(self._q(query), params)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


def _latest_archived_options_surface() -> dict[str, float]:
    arch_dir = REPO_ROOT / "data" / "archives"
    if not arch_dir.exists():
        return {}
    files = sorted(arch_dir.glob("*.json.gz"), reverse=True)
    for p in files[:3]:
        try:
            with gzip.open(p, "rt", encoding="utf-8") as gz:
                snap = json.load(gz)
            return extract_alt_data_features(snap)
        except Exception:
            continue
    return {}


def resolve_open_a01_decisions(
    store: A01ShadowStore,
    bars_by_symbol: Mapping[str, pd.DataFrame],
    *,
    f09_spec: Mapping[str, Any],
    now_ts: float,
) -> int:
    """Resolve previously logged A01 forward shadow decisions using strictly future Mainnet bars."""
    unresolved = store.fetchall("SELECT * FROM a01_shadow_decisions WHERE resolved = ?", (False if store.is_pg else 0,))
    if not unresolved:
        return 0
    horizon_bars = int((spec_horizon := 20))
    stop_mult = float(f09_spec.get("exit_rule", {}).get("initial_stop_atr_mult", 2.0))
    resolved_cnt = 0
    for row in unresolved:
        sym = str(row["symbol"])
        df = bars_by_symbol.get(sym)
        if df is None or df.empty:
            continue
        bar_ts = int(row["bar_ts_ms"])
        fut = df[df["timestamp_ms"].astype("int64") > bar_ts].sort_values("timestamp_ms")
        if fut.empty:
            continue
        fut_recs = fut[["open", "high", "low", "close"]].to_dict("records")
        # Entry executes on the next closed 4H bar open (per pre-registered labeling rule)
        entry_px = float(fut_recs[0].get("open") or row["entry_price"])
        y_win, y_tag = first_hit_1r_label(
            side=str(row["side"]),
            entry=entry_px,
            atr=float(row["atr"]),
            bars=fut_recs,
            stop_mult=stop_mult,
            max_bars=horizon_bars,
            round_trip_cost_bps=21.0,
        )
        sim = simulate_trade(
            side=str(row["side"]),
            entry=entry_px,
            atr=float(row["atr"]),
            bars=fut_recs,
            spec=f09_spec,
            max_bars=horizon_bars,
            round_trip_cost_bps=21.0,
        )
        bars_held = int(sim.get("bars_held") or 0)
        resolved_bar_ts = int(fut["timestamp_ms"].iloc[max(0, min(len(fut) - 1, bars_held - 1))]) if bars_held > 0 else bar_ts
        if resolved_bar_ts <= bar_ts or sim.get("r") is None:
            continue
        hit_stop = sim.get("reason") == "STOP"
        hit_horizon = len(fut_recs) >= horizon_bars
        if hit_stop or hit_horizon:
            res_reason = "STOP" if hit_stop else f"TIME_STOP_{horizon_bars}BAR_CENSORED"
            final_y = int(y_win) if y_tag in {"TP_1R_FIRST", "SL_FIRST"} else (1 if float(sim["r"]) > 0.0 else 0)
            store.execute(
                """
                UPDATE a01_shadow_decisions
                SET resolved = ?, y_win = ?, realized_r = ?, resolved_reason = ?, resolved_bar_ts_ms = ?, resolved_at = ?
                WHERE decision_id = ?
                """,
                (True if store.is_pg else 1, final_y, float(sim["r"]), res_reason, resolved_bar_ts, float(now_ts), str(row["decision_id"])),
            )
            resolved_cnt += 1
    return resolved_cnt


def detect_latest_mainnet_breakouts(
    bars_by_symbol: Mapping[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    """Detect latest closed-bar raw 4H Donchian(40) breakouts across all 26 symbols."""
    btc_df = bars_by_symbol.get("BTCUSDT")
    btc_dist = 0.0
    if btc_df is not None and len(btc_df) >= 50:
        bc = btc_df["close"].astype(float)
        bh = btc_df["high"].astype(float)
        bl = btc_df["low"].astype(float)
        b_atr = pd.concat([bh - bl, (bh - bc.shift(1)).abs(), (bl - bc.shift(1)).abs()], axis=1).max(axis=1).rolling(14).mean()
        b_ema = bc.ewm(span=200, adjust=False).mean()
        if float(b_atr.iloc[-1] or 0.0) > 0:
            btc_dist = float((bc.iloc[-1] - b_ema.iloc[-1]) / b_atr.iloc[-1])

    alt_feats = _latest_archived_options_surface()
    cands: list[dict[str, Any]] = []
    for idx_s, (sym, df) in enumerate(sorted(bars_by_symbol.items()), start=1):
        if df is None or len(df) < 50:
            continue
        d = df.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").reset_index(drop=True)
        h = d["high"].astype(float)
        l = d["low"].astype(float)
        c = d["close"].astype(float)
        v = d["volume"].astype(float)
        atr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1).rolling(14).mean()
        ema = c.ewm(span=200, adjust=False).mean()
        dh40 = h.rolling(40).max().shift(1)
        dl40 = l.rolling(40).min().shift(1)
        vmed = v.rolling(30, min_periods=1).median()

        close_i = float(c.iloc[-1])
        atr_i = float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else 0.0
        dh_i = float(dh40.iloc[-1]) if pd.notna(dh40.iloc[-1]) else math.nan
        dl_i = float(dl40.iloc[-1]) if pd.notna(dl40.iloc[-1]) else math.nan
        if atr_i <= 0 or not math.isfinite(dh_i) or not math.isfinite(dl_i):
            continue
        if close_i > dh_i:
            side = "BUY"
            ex_atr = (close_i - dh_i) / atr_i
        elif close_i < dl_i:
            side = "SELL"
            ex_atr = (dl_i - close_i) / atr_i
        else:
            continue

        bar_ts_ms = int(d["timestamp_ms"].iloc[-1])
        records = d[["open", "high", "low", "close", "volume"]].tail(12).to_dict("records")
        cands.append({
            "candidate_id": f"{sym}_{bar_ts_ms}_{side}",
            "symbol": sym,
            "asset_index": idx_s,
            "timestamp_ms": bar_ts_ms,
            "timeframe": "4H",
            "side": side,
            "entry_price": close_i,
            "atr": atr_i,
            "atr_pct": atr_i / max(close_i, 1e-9),
            "breakout_exceedance_atr": ex_atr,
            "dist_ema200_atr": float((close_i - ema.iloc[-1]) / atr_i),
            "btc_dist_ema200_atr": btc_dist,
            "funding_z72h": 0.0,
            "vol_ratio_30d": float(v.iloc[-1] / max(float(vmed.iloc[-1]), 1e-9)),
            "recent_bars": records,
            "options_surface": {
                k: alt_feats[k]
                for k in ("btc_dvol", "btc_rr25_7d", "btc_iv_term_slope_7d_30d")
                if k in alt_feats
            },
        })
    return cands


def generate_weekly_markdown_report(store: A01ShadowStore) -> str:
    clean_rows = store.fetchall("SELECT * FROM a01_clean_trades_view ORDER BY bar_ts_ms ASC")
    all_rows = store.fetchall("SELECT model_key, family, resolved FROM a01_shadow_decisions")
    call_logs = store.fetchall("SELECT model_key, throttled, parse_failed FROM a01_call_logs")

    by_model_clean: dict[str, list[dict[str, Any]]] = {}
    fam_by_model: dict[str, str] = {}
    total_counts: dict[str, int] = {}
    for r in all_rows:
        mk = str(r["model_key"])
        fam_by_model[mk] = str(r["family"])
        total_counts[mk] = total_counts.get(mk, 0) + 1
    for r in clean_rows:
        by_model_clean.setdefault(str(r["model_key"]), []).append(r)

    call_stats: dict[str, dict[str, int]] = {}
    for cl in call_logs:
        mk = str(cl["model_key"])
        st = call_stats.setdefault(mk, {"calls": 0, "throttled": 0, "parse_failed": 0})
        st["calls"] += 1
        st["throttled"] += 1 if cl.get("throttled") else 0
        st["parse_failed"] += 1 if cl.get("parse_failed") else 0

    clean_clusters = len({int(r["bar_ts_ms"]) for r in clean_rows if r.get("bar_ts_ms") is not None})
    efficacy_blinded = clean_clusters < 125
    lines = [
        "# A01 Forward Shadow Weekly Summary (Zero Orders / Real Mainnet Telemetry)",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Prompt Hash:** `{A01_PROMPT_HASH}`",
        f"- **Effective Bar Clusters (`a01_clean_trades_view`):** `{clean_clusters} / 125` interim (`250` target; `{len(clean_rows)}` total resolved rows; non-rejection = `INCONCLUSIVE`)",
        f"- **Pre-Interim Operational Mode:** `{'BLINDED_OPS_ONLY (efficacy hidden until N=125 clusters)' if efficacy_blinded else 'INTERIM_UNBLINDED'}`",
        "",
        "| Model | Family | Total | Clean Resolved | ParseFail% | Throttled | Avg Latency | Cost | Brier | BSS vs Logistic | ECE | Accepted R | Vetoed R | Delta R |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    call_lat: dict[str, list[float]] = {}
    for cl in store.fetchall("SELECT model_key, latency_ms FROM a01_call_logs"):
        call_lat.setdefault(str(cl["model_key"]), []).append(float(cl.get("latency_ms") or 0.0))
    base_rows = by_model_clean.get("logistic_baseline") or []
    base_bs = compute_brier_score([int(r["y_win"]) for r in base_rows], [float(r["p_win"]) for r in base_rows]) if base_rows else float("nan")
    for mkey in sorted(total_counts):
        res_rows = by_model_clean.get(mkey) or []
        cs = call_stats.get(mkey, {"calls": 0, "throttled": 0, "parse_failed": 0})
        pf_pct = f"{(100.0 * cs['parse_failed'] / cs['calls']):.1f}%" if cs["calls"] else "0.0%"
        lats = call_lat.get(mkey) or []
        avg_lat = f"{(sum(lats) / len(lats)):.0f}ms" if lats else "—"
        fam = fam_by_model.get(mkey, "")
        tot_n = total_counts[mkey]
        if (not efficacy_blinded) and res_rows and math.isfinite(base_bs):
            sc = score_replay_predictions(res_rows, res_rows, baseline_brier=base_bs)
            lines.append(
                f"| `{mkey}` | `{fam}` | {tot_n} | {len(res_rows)} | {pf_pct} | {cs['throttled']} | {avg_lat} | $0.00 | "
                f"{sc['brier_score']} | {sc['brier_skill_vs_logistic']} | {sc['ece']} | "
                f"{sc['paired_accepted_mean_r']} | {sc['paired_vetoed_mean_r']} | {sc['paired_delta_mean_r']} |"
            )
        else:
            lines.append(f"| `{mkey}` | `{fam}` | {tot_n} | {len(res_rows)} | {pf_pct} | {cs['throttled']} | {avg_lat} | $0.00 | BLINDED | BLINDED | BLINDED | BLINDED | BLINDED | BLINDED |")
    return "\n".join(lines) + "\n"


def run_a01_shadow_cycle(
    store: A01ShadowStore,
    *,
    bars_by_symbol: Mapping[str, pd.DataFrame] | None = None,
    model_caller: Any = call_free_llm_model_safe,
    now_utc: datetime | None = None,
    report_dir: Path | None = None,
    run_behavioral_canary: bool | None = None,
) -> dict[str, Any]:
    spec_cfg = load_and_verify_a01_spec()
    inv = spec_cfg.get("invariants") or {}
    if str(os.getenv(str(inv.get("kill_switch_env") or "A01_KILL_SWITCH")) or "").strip().lower() in {"1", "true", "yes"}:
        raise RuntimeError("A01_KILL_SWITCH_ACTIVE: A01 forward shadow halted by kill switch")

    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_ts = now_dt.timestamp()
    now_ms = int(now_ts * 1000)
    f09_spec = json.loads((REPO_ROOT / "config" / "f09_spec_v1.json").read_text(encoding="utf-8"))
    daily_cap = int(inv.get("daily_call_cap") or 150)
    recent_calls_rows = store.fetchall("SELECT COUNT(*) AS cnt FROM a01_call_logs WHERE created_at >= ?", (now_ts - 86400.0,))
    calls_used_24h = int((recent_calls_rows[0] or {}).get("cnt") or 0) if recent_calls_rows else 0

    if bars_by_symbol is None:
        start_ms = now_ms - 60 * 86_400_000
        fetched: dict[str, pd.DataFrame] = {}
        for sym in SYMBOLS:
            try:
                df = fetch_deribit_mainnet_4h_bars(sym, start_ms=start_ms, end_ms=now_ms)
                if not df.empty:
                    fetched[sym] = df
            except Exception:
                continue
        bars_by_symbol = fetched

    resolved_cnt = resolve_open_a01_decisions(store, bars_by_symbol, f09_spec=f09_spec, now_ts=now_ts)
    candidates = detect_latest_mainnet_breakouts(bars_by_symbol)
    models = available_free_models()
    cycle_id = f"a01_{int(now_ts)}_{uuid.uuid4().hex[:8]}"
    model_names = ["logistic_baseline"] + [m.model_key for m in models]

    store.execute(
        """
        INSERT INTO a01_shadow_cycles
        (cycle_id, prompt_version, prompt_hash, models_json, candidates_scored, outcomes_resolved, payload_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (cycle_id, A01_PROMPT_VERSION, A01_PROMPT_HASH, json.dumps(model_names), len(candidates), resolved_cnt, "{}", now_ts),
    )

    logged = 0
    for cand in candidates:
        pkt = build_blinded_candidate_packet(cand, asset_index=int(cand["asset_index"]))
        base_pred = LogisticBaseRateBaseline(min_train_samples=15).predict_walk_forward([{**cand, "y_win": 0}])[0]
        preds: list[tuple[str, str, bool, dict[str, Any]]] = [
            ("logistic_baseline", "statistical", True, {**base_pred, "cost_usd": 0.0, "latency_ms": 0.0})
        ]
        for spec in models:
            if calls_used_24h >= daily_cap:
                out = {
                    "p_win": 0.5,
                    "action": "PASS",
                    "reason_code": "DAILY_CALL_CAP_DEFAULT_PASS",
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                    "returned_model": spec.model_id,
                    "input_hash": "",
                    "raw_output": "DAILY_CALL_CAP_REACHED",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "throttled": False,
                    "parse_failed": True,
                }
            else:
                try:
                    out = model_caller(spec, pkt)
                except Exception as exc:
                    # Mentor invariant: parse/API errors count as PASS (never dropped)
                    out = {
                        "p_win": 0.5,
                        "action": "PASS",
                        "reason_code": f"ERR_{type(exc).__name__}_DEFAULT_PASS"[:48],
                        "cost_usd": 0.0,
                        "latency_ms": 0.0,
                        "returned_model": spec.model_id,
                        "input_hash": "",
                        "raw_output": f"{type(exc).__name__}: {str(exc)[:300]}",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "throttled": "429" in str(exc) or "503" in str(exc),
                        "parse_failed": True,
                    }
                calls_used_24h += 1
                store.execute(
                    """
                    INSERT INTO a01_call_logs
                    (log_id, cycle_id, candidate_id, model_key, requested_model, returned_model, input_hash,
                     raw_output, prompt_tokens, completion_tokens, latency_ms, throttled, parse_failed, cost_usd, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        f"{cycle_id}__{cand['candidate_id']}__{spec.model_key}__{uuid.uuid4().hex[:6]}",
                        cycle_id,
                        cand["candidate_id"],
                        spec.model_key,
                        spec.model_id,
                        str(out.get("returned_model") or spec.model_id),
                        str(out.get("input_hash") or ""),
                        str(out.get("raw_output") or "")[:4000],
                        int(out.get("prompt_tokens") or 0),
                        int(out.get("completion_tokens") or 0),
                        float(out.get("latency_ms") or 0.0),
                        (bool(out.get("throttled")) if store.is_pg else int(bool(out.get("throttled")))),
                        (bool(out.get("parse_failed")) if store.is_pg else int(bool(out.get("parse_failed")))),
                        0.0,
                        now_ts,
                    ),
                )
            preds.append((spec.model_key, spec.family, spec.cutoff_pre_2026_07_01, out))

        # Primary Hypothesis Arm: equal-weight 2-family ensemble (gemini_flash_lite + groq_gpt_oss)
        by_mk = {mk: p for mk, _, _, p in preds}
        if "gemini_flash_lite" in by_mk and "groq_gpt_oss" in by_mk:
            p_gem = 0.50 if by_mk["gemini_flash_lite"].get("parse_failed") else float(by_mk["gemini_flash_lite"]["p_win"])
            p_groq = 0.50 if by_mk["groq_gpt_oss"].get("parse_failed") else float(by_mk["groq_gpt_oss"]["p_win"])
            p_ens = round(0.5 * (p_gem + p_groq), 4)
            ens_act = "VETO" if p_ens < 0.42 else ("HALF" if p_ens < 0.50 else "PASS")
            preds.append((
                "ensemble_primary_v1",
                "primary_2fam_ensemble",
                False,
                {
                    "p_win": p_ens,
                    "action": ens_act,
                    "reason_code": "PRIMARY_2FAM_EQUAL_AVG",
                    "returned_model": f"{by_mk['gemini_flash_lite'].get('returned_model','')}+{by_mk['groq_gpt_oss'].get('returned_model','')}",
                    "cost_usd": 0.0,
                    "latency_ms": round(float(by_mk["gemini_flash_lite"].get("latency_ms") or 0.0) + float(by_mk["groq_gpt_oss"].get("latency_ms") or 0.0), 1),
                },
            ))

        feats_json = json.dumps({"options_surface": cand.get("options_surface", {}), "btc_dist_ema200_atr": cand["btc_dist_ema200_atr"]})
        for mkey, fam, pre_cut, pred in preds:
            did = f"{cand['candidate_id']}__{mkey}"
            existing = store.fetchall("SELECT 1 FROM a01_shadow_decisions WHERE candidate_id = ? AND model_key = ?", (cand["candidate_id"], mkey))
            if existing:
                continue
            store.execute(
                """
                INSERT INTO a01_shadow_decisions
                (decision_id, cycle_id, candidate_id, symbol, timeframe, side, bar_ts_ms, decision_ts_ms, entry_price, atr,
                 model_key, family, cutoff_pre_2026_07_01, p_win, action, reason_code, returned_model, cost_usd, latency_ms,
                 features_json, resolved, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    did, cycle_id, cand["candidate_id"], cand["symbol"], cand["timeframe"], cand["side"],
                    int(cand["timestamp_ms"]), now_ms, float(cand["entry_price"]), float(cand["atr"]),
                    mkey, fam, (bool(pre_cut) if store.is_pg else int(bool(pre_cut))),
                    float(pred["p_win"]), str(pred["action"]), str(pred["reason_code"]),
                    str(pred.get("returned_model") or mkey),
                    float(pred.get("cost_usd") or 0.0), float(pred.get("latency_ms") or 0.0),
                    feats_json, (False if store.is_pg else 0), now_ts,
                ),
            )
            logged += 1

    weekly_md = generate_weekly_markdown_report(store)
    out_root = Path(report_dir) if report_dir is not None else (REPO_ROOT / "reports")
    rep_path = out_root / "a01_weekly_report.md"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(weekly_md, encoding="utf-8")

    behavioral_canary: dict[str, Any] | None = None
    # Run B2 daily behavioral drift canary explicitly or once per UTC day in live runs when cap permits
    should_canary = (
        bool(run_behavioral_canary)
        if run_behavioral_canary is not None
        else (bars_by_symbol is None and (daily_cap - calls_used_24h) >= max(1, len(models)) * 5)
    )
    if should_canary:
        canary_day_ok = True
        try:
            recent_cyc = store.fetchall(
                "SELECT payload_json FROM a01_shadow_cycles WHERE created_at >= ? ORDER BY created_at DESC LIMIT 12",
                (now_ts - 86400.0,),
            )
            for rc in recent_cyc:
                if "behavioral_canary" in str(rc.get("payload_json") or ""):
                    canary_day_ok = False
                    break
        except Exception:
            canary_day_ok = True
        if canary_day_ok or bool(run_behavioral_canary):
            behavioral_canary = run_behavioral_drift_canary(models, caller=model_caller)

    return {
        "cycle_id": cycle_id,
        "prompt_hash": A01_PROMPT_HASH,
        "models": model_names,
        "candidates_detected": len(candidates),
        "decisions_logged": logged,
        "outcomes_resolved": resolved_cnt,
        "behavioral_drift_canary": behavioral_canary,
        "weekly_report_path": str(rep_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated A01 shadow cycle (zero live/testnet orders).")
    parser.add_argument("--sqlite-path", default="artifacts/a01_shadow.sqlite3")
    args = parser.parse_args(argv)

    dsn = (os.getenv("A01_NEON_DSN") or "").strip()
    store = A01ShadowStore(dsn=dsn, sqlite_path=args.sqlite_path)
    try:
        res = run_a01_shadow_cycle(store)
        print(json.dumps(res, indent=2))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
