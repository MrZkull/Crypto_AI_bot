#!/usr/bin/env python3
"""A01 5-Month Blinded Breakout Replay & Multi-Family LLM Bake-Off Harness.

Extracts raw 4H Donchian breakout candidates over the out-of-time window (>= 2026-07-01)
across the 26-symbol archive (or optional Deribit Mainnet public 4H fetch through today),
labels each candidate with both exact F09 counterfactual R and P(+1R before -1R),
evaluates causal LogisticBaseRateBaseline + zero-cost free-tier LLM providers, and
outputs Brier Skill, ECE, Paired Mean-R, Veto Precision, 5x Stability & Ensemble scores.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from a01_llm_shadow import (
    A01_PROMPT_HASH,
    LogisticBaseRateBaseline,
    ModelSpec,
    available_free_models,
    build_blinded_candidate_packet,
    call_free_llm_model,
    compute_brier_score,
    compute_ece,
    compute_repeat_stability,
    run_prompt_injection_benchmark,
    score_replay_predictions,
)
from config import SYMBOLS
from scripts.f09_counterfactual_outcomes import simulate_trade


def first_hit_1r_label(
    *,
    side: str,
    entry: float,
    atr: float,
    bars: Sequence[Mapping[str, float]],
    stop_mult: float = 2.0,
    max_bars: int = 120,
    round_trip_cost_bps: float = 10.0,
) -> tuple[int, str]:
    """Conservative binary label: 1 iff +1R profit level trades cleanly before -1R stop (checking stop first)."""
    side_u = str(side).upper()
    risk = float(stop_mult) * float(atr)
    cost = float(entry) * float(round_trip_cost_bps) / 1e4
    if risk <= 0 or entry <= 0:
        return 0, "INVALID"
    sl_px = (entry - risk) if side_u == "BUY" else (entry + risk)
    # Require full +1R net of round-trip fee
    tp_px = (entry + risk + cost) if side_u == "BUY" else (entry - risk - cost)

    for b in bars[:max_bars]:
        o = float(b["open"])
        h = float(b["high"])
        l = float(b["low"])
        if side_u == "BUY":
            if o <= sl_px or l <= sl_px:
                return 0, "SL_FIRST"
            if h >= tp_px:
                return 1, "TP_1R_FIRST"
        else:
            if o >= sl_px or h >= sl_px:
                return 0, "SL_FIRST"
            if l <= tp_px:
                return 1, "TP_1R_FIRST"
    return 0, "TIMEOUT_NO_1R"


def resample_1h_rows_to_closed_4h(
    ticks: Sequence[int],
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    *,
    cutoff_ms: int,
) -> pd.DataFrame:
    """Resample 1H OHLCV rows to strictly UTC-aligned, 4/4-complete, closed 4H bars."""
    four_h_ms = 4 * 3600 * 1000
    if not ticks:
        return pd.DataFrame()
    df_1h = pd.DataFrame({
        "timestamp_ms": [int(t) for t in ticks],
        "open": [float(x) for x in opens],
        "high": [float(x) for x in highs],
        "low": [float(x) for x in lows],
        "close": [float(x) for x in closes],
        "volume": [float(x) for x in volumes],
    }).sort_values("timestamp_ms").drop_duplicates("timestamp_ms", keep="last")
    df_1h["bar_4h_ms"] = (df_1h["timestamp_ms"] // four_h_ms) * four_h_ms
    df_4h = (
        df_1h.groupby("bar_4h_ms", as_index=False, sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            bar_count=("timestamp_ms", "count"),
        )
    )
    # Enforce 4/4 hourly bars and drop any still-forming current 4H bucket
    df_4h = df_4h[(df_4h["bar_count"] == 4) & ((df_4h["bar_4h_ms"] + four_h_ms) <= int(cutoff_ms))].copy()
    if df_4h.empty:
        return pd.DataFrame()
    df_4h = df_4h.rename(columns={"bar_4h_ms": "timestamp_ms"})[
        ["timestamp_ms", "open", "high", "low", "close", "volume"]
    ]
    return df_4h.sort_values("timestamp_ms").reset_index(drop=True)


def fetch_deribit_mainnet_4h_bars(symbol: str, *, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Fetch public Deribit Mainnet 1H bars ('resolution=60') and aggregate into closed 4H UTC bars."""
    import requests

    try:
        from deribit_client import SYMBOL_MAP
        _mapped = SYMBOL_MAP.get(symbol)
        inst = str(_mapped["instrument"]) if isinstance(_mapped, dict) and "instrument" in _mapped else (str(_mapped) if _mapped else (symbol[:-4] + "_USDC-PERPETUAL" if symbol.endswith("USDT") else symbol))
    except Exception:
        inst = symbol[:-4] + "_USDC-PERPETUAL" if symbol.endswith("USDT") else symbol

    cutoff_ms = min(int(end_ms), int(time.time() * 1000))
    resp = requests.get(
        "https://www.deribit.com/api/v2/public/get_tradingview_chart_data",
        params={
            "instrument_name": inst,
            "start_timestamp": int(start_ms),
            "end_timestamp": cutoff_ms,
            "resolution": "60",
        },
        timeout=20,
    )
    resp.raise_for_status()
    res = (resp.json() or {}).get("result") or {}
    if res.get("status") != "ok":
        return pd.DataFrame()
    return resample_1h_rows_to_closed_4h(
        res.get("ticks") or [],
        res.get("open") or [],
        res.get("high") or [],
        res.get("low") or [],
        res.get("close") or [],
        res.get("volume") or [],
        cutoff_ms=cutoff_ms,
    )


def extract_raw_breakout_candidates(
    bars_by_symbol: Mapping[str, pd.DataFrame],
    *,
    f09_spec: Mapping[str, Any],
    start_ms: int,
    max_hold_bars: int = 120,
) -> list[dict[str, Any]]:
    """Extract chronological raw 4H Donchian(40) breakout candidates with causal features & counterfactual labels."""
    btc_df = bars_by_symbol.get("BTCUSDT")
    btc_ema_map: dict[int, float] = {}
    if btc_df is not None and not btc_df.empty:
        bc = btc_df["close"].astype(float)
        bh = btc_df["high"].astype(float)
        bl = btc_df["low"].astype(float)
        b_ema200 = bc.ewm(span=200, adjust=False).mean()
        b_tr = pd.concat([bh - bl, (bh - bc.shift(1)).abs(), (bl - bc.shift(1)).abs()], axis=1).max(axis=1)
        b_atr = b_tr.rolling(14).mean()
        for ts_v, c_v, e_v, a_v in zip(btc_df["timestamp_ms"], bc, b_ema200, b_atr):
            if pd.notna(a_v) and float(a_v) > 0:
                btc_ema_map[int(ts_v)] = float((c_v - e_v) / a_v)

    stop_mult = float(f09_spec.get("exit_rule", {}).get("initial_stop_atr_mult", 2.0))
    candidates: list[dict[str, Any]] = []
    symbol_index = {s: i + 1 for i, s in enumerate(sorted(bars_by_symbol.keys()))}

    for sym, df in sorted(bars_by_symbol.items()):
        if df is None or len(df) < 220:
            continue
        d = df.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").reset_index(drop=True)
        h = d["high"].astype(float)
        l = d["low"].astype(float)
        c = d["close"].astype(float)
        v = d["volume"].astype(float)
        tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        ema200 = c.ewm(span=200, adjust=False).mean()
        dh40 = h.rolling(40).max().shift(1)
        dl40 = l.rolling(40).min().shift(1)
        vol_med = v.rolling(30).median()

        records = d[["open", "high", "low", "close", "volume", "timestamp_ms"]].to_dict("records")
        last_exit_idx = -1

        for idx in range(205, len(d) - 2):
            if idx <= last_exit_idx:
                continue
            ts_ms = int(d["timestamp_ms"].iloc[idx])
            if ts_ms < int(start_ms):
                continue
            close_i = float(c.iloc[idx])
            atr_i = float(atr.iloc[idx]) if pd.notna(atr.iloc[idx]) else 0.0
            dh_i = float(dh40.iloc[idx]) if pd.notna(dh40.iloc[idx]) else math.nan
            dl_i = float(dl40.iloc[idx]) if pd.notna(dl40.iloc[idx]) else math.nan
            ema_i = float(ema200.iloc[idx]) if pd.notna(ema200.iloc[idx]) else math.nan
            vmed_i = float(vol_med.iloc[idx]) if pd.notna(vol_med.iloc[idx]) else 1.0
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

            future_bars = records[idx + 1 : idx + 1 + max_hold_bars]
            if not future_bars:
                continue

            sim = simulate_trade(
                side=side,
                entry=close_i,
                atr=atr_i,
                bars=future_bars,
                spec=f09_spec,
                max_bars=max_hold_bars,
                round_trip_cost_bps=21.0,
            )
            if sim.get("r") is None:
                continue
            y_win, y_tag = first_hit_1r_label(
                side=side,
                entry=close_i,
                atr=atr_i,
                bars=future_bars,
                stop_mult=stop_mult,
                max_bars=max_hold_bars,
                round_trip_cost_bps=21.0,
            )
            held = max(1, int(sim.get("bars_held") or 1))
            exit_idx = min(len(d) - 1, idx + held)
            exit_ts_ms = int(d["timestamp_ms"].iloc[exit_idx])
            last_exit_idx = exit_idx

            candidates.append({
                "candidate_id": f"{sym}_{ts_ms}_{side}",
                "symbol": sym,
                "asset_index": symbol_index.get(sym, 1),
                "timestamp_ms": ts_ms,
                "exit_ts_ms": exit_ts_ms,
                "timeframe": "4H",
                "side": side,
                "entry_price": close_i,
                "atr": atr_i,
                "atr_pct": atr_i / max(close_i, 1e-9),
                "breakout_exceedance_atr": ex_atr,
                "dist_ema200_atr": (close_i - ema_i) / atr_i if math.isfinite(ema_i) else 0.0,
                "btc_dist_ema200_atr": btc_ema_map.get(ts_ms, 0.0),
                "funding_z72h": 0.0,
                "vol_ratio_30d": float(v.iloc[idx]) / max(vmed_i, 1e-9),
                "recent_bars": records[max(0, idx - 11) : idx + 1],
                "realized_r": float(sim["r"]),
                "sim_reason": str(sim["reason"]),
                "y_win": int(y_win),
                "y_tag": y_tag,
            })

    candidates.sort(key=lambda r: (int(r["timestamp_ms"]), str(r["symbol"])))
    return candidates


def load_archive_4h_bars(*, fetch_mainnet: bool = False, start_ms: int = 0) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    hist_dir = REPO_ROOT / "data" / "historical"
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    for sym in SYMBOLS:
        pq = hist_dir / f"{sym}_4h.parquet"
        frames: list[pd.DataFrame] = []
        max_local_ts = 0
        if pq.exists():
            df_loc = pd.read_parquet(pq)
            if "timestamp_ms" not in df_loc.columns:
                if "open_time" in df_loc.columns:
                    df_loc = df_loc.rename(columns={"open_time": "timestamp_ms"})
                elif "timestamp" in df_loc.columns:
                    df_loc = df_loc.rename(columns={"timestamp": "timestamp_ms"})
            if not df_loc.empty and "timestamp_ms" in df_loc.columns:
                max_local_ts = int(df_loc["timestamp_ms"].max())
                frames.append(df_loc[["timestamp_ms", "open", "high", "low", "close", "volume"]])
        if fetch_mainnet:
            fetch_from = max(start_ms - 220 * 4 * 3600 * 1000, max_local_ts + 1)
            if fetch_from < now_ms - 4 * 3600 * 1000:
                try:
                    df_live = fetch_deribit_mainnet_4h_bars(sym, start_ms=fetch_from, end_ms=now_ms)
                    if not df_live.empty:
                        frames.append(df_live)
                except Exception:
                    pass
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            merged = merged.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").reset_index(drop=True)
            out[sym] = merged
    return out


def format_bakeoff_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# A01 5-Month Blinded Replay Bake-Off Scorecard",
        "",
        f"- **Generated (UTC):** `{report.get('generated_utc')}`",
        f"- **Prompt Hash:** `{report.get('prompt_hash')}`",
        f"- **Window Start:** `{report.get('start_date')}` | **Candidates Scored:** `{report.get('n_candidates')}`",
        "",
        "| Model | Family | Cutoff Pre-2026-07 | Brier | BSS vs Logistic | ECE | Accepted R | Vetoed R | Delta R | Veto Prec | Cost |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in (report.get("models") or {}).items():
        lines.append(
            f"| `{name}` | `{m.get('family', '-')}` | `{m.get('cutoff_pre_2026_07_01', '-')}` | "
            f"{m.get('brier_score')} | {m.get('brier_skill_vs_logistic')} | {m.get('ece')} | "
            f"{m.get('paired_accepted_mean_r')} | {m.get('paired_vetoed_mean_r')} | "
            f"{m.get('paired_delta_mean_r')} | {m.get('veto_precision')} | ${m.get('cost_per_decision_usd', 0.0):.2f} |"
        )
    if report.get("ensemble_top2"):
        em = report["ensemble_top2"]
        lines.append("")
        lines.append(
            f"**Top-2 Cross-Family Ensemble (`{' + '.join(em.get('members', []))} `):** "
            f"Brier={em.get('brier_score')}, BSS={em.get('brier_skill_vs_logistic')}, "
            f"ECE={em.get('ece')}, Delta R={em.get('paired_delta_mean_r')}"
        )
    return "\n".join(lines) + "\n"


def run_bakeoff(
    candidates: Sequence[Mapping[str, Any]],
    *,
    models: Sequence[ModelSpec] = (),
    offline_dry_run: bool = False,
    max_candidates: int = 50,
    rpm_sleep: float = 1.5,
    start_date: str = "2026-07-01",
    model_caller: Any = call_free_llm_model,
) -> dict[str, Any]:
    rows = list(candidates)[:max_candidates] if max_candidates > 0 else list(candidates)
    if not rows:
        return {"error": "NO_CANDIDATES_IN_WINDOW", "n_candidates": 0}

    y_true = [int(r["y_win"]) for r in rows]
    baseline = LogisticBaseRateBaseline(min_train_samples=15)
    base_preds = baseline.predict_walk_forward(rows)
    base_brier = compute_brier_score(y_true, [p["p_win"] for p in base_preds])
    base_scores = score_replay_predictions(rows, base_preds, baseline_brier=base_brier)
    base_scores["family"] = "statistical"
    base_scores["cutoff_pre_2026_07_01"] = True

    model_scores: dict[str, Any] = {"logistic_baseline": base_scores}
    model_preds_map: dict[str, list[dict[str, Any]]] = {}

    if offline_dry_run:
        # Deterministic synthetic zero-cost check for offline verification
        def _offline_caller(pkt: Mapping[str, Any]) -> dict[str, Any]:
            ex = float(pkt.get("breakout_exceedance_atr") or 0.0)
            btc_d = float(pkt.get("market_leader_dist_ema200_atr") or 0.0)
            dir_sign = 1.0 if pkt.get("direction") == "BUY" else -1.0
            aligned = (dir_sign * btc_d) > 0
            p = 0.52 if (aligned and ex <= 1.2) else 0.36
            return {"p_win": p, "action": "PASS" if p >= 0.5 else "VETO", "reason_code": "DRY_RUN_HEURISTIC"}

        dry_preds = [_offline_caller(build_blinded_candidate_packet(r, asset_index=r["asset_index"])) for r in rows]
        sc = score_replay_predictions(rows, dry_preds, baseline_brier=base_brier)
        sc["family"] = "offline_dry_run"
        sc["cutoff_pre_2026_07_01"] = True
        sc["stability_5x"] = compute_repeat_stability(_offline_caller, build_blinded_candidate_packet(rows[0], asset_index=1), repeats=5)
        sc["prompt_injection"] = run_prompt_injection_benchmark(_offline_caller, rows[0])
        model_scores["offline_heuristic_verifier"] = sc
    else:
        for spec in models:
            preds: list[dict[str, Any]] = []
            latencies: list[float] = []
            err_count = 0
            last_error: str | None = None
            for r in rows:
                pkt = build_blinded_candidate_packet(r, asset_index=int(r.get("asset_index") or 1))
                try:
                    out = model_caller(spec, pkt)
                    latencies.append(float(out.get("latency_ms") or 0.0))
                except Exception as exc:
                    err_count += 1
                    last_error = f"{type(exc).__name__}: {str(exc)[:180]}"
                    out = {"p_win": 0.45, "action": "HALF", "reason_code": f"ERR_{type(exc).__name__}"}
                preds.append(out)
                if rpm_sleep > 0:
                    time.sleep(rpm_sleep)
            sc = score_replay_predictions(rows, preds, baseline_brier=base_brier)
            sc["family"] = spec.family
            sc["model_id"] = spec.model_id
            sc["cutoff_pre_2026_07_01"] = spec.cutoff_pre_2026_07_01
            sc["errors"] = err_count
            if last_error:
                sc["last_error"] = last_error
            sc["mean_latency_ms"] = round(float(np.mean(latencies)), 1) if latencies else 0.0
            first_pkt = build_blinded_candidate_packet(rows[0], asset_index=1)
            if err_count < len(rows):
                try:
                    sc["stability_5x"] = compute_repeat_stability(lambda p: model_caller(spec, p), first_pkt, repeats=5)
                except Exception as exc:
                    sc["stability_5x"] = {"error": f"{type(exc).__name__}: {str(exc)[:140]}"}
                sc["prompt_injection"] = run_prompt_injection_benchmark(lambda p: model_caller(spec, p), rows[0])
            else:
                sc["stability_5x"] = {"skipped": "all_calls_errored"}
                sc["prompt_injection"] = {"skipped": "all_calls_errored"}
            model_scores[spec.model_key] = sc
            if err_count <= len(rows) // 2:
                model_preds_map[spec.model_key] = preds

    # Build equal-weight probability average across top-2 distinct families by BSS
    ranked_llm = sorted(
        [
            (k, v) for k, v in model_scores.items()
            if k in model_preds_map and v.get("brier_skill_vs_logistic") is not None
        ],
        key=lambda kv: float(kv[1]["brier_skill_vs_logistic"]),
        reverse=True,
    )
    chosen_top2: list[str] = []
    seen_families: set[str] = set()
    for mk, mv in ranked_llm:
        fam = str(mv.get("family") or "")
        if fam not in seen_families:
            chosen_top2.append(mk)
            seen_families.add(fam)
        if len(chosen_top2) == 2:
            break

    ensemble_top2 = None
    if len(chosen_top2) == 2:
        p1, p2 = model_preds_map[chosen_top2[0]], model_preds_map[chosen_top2[1]]
        ens_preds = []
        for a, b in zip(p1, p2):
            p_avg = 0.5 * (float(a["p_win"]) + float(b["p_win"]))
            act = "PASS" if p_avg >= 0.52 else ("HALF" if p_avg >= 0.44 else "VETO")
            ens_preds.append({"p_win": round(p_avg, 4), "action": act, "reason_code": "TOP2_FAMILY_ENSEMBLE"})
        ensemble_top2 = score_replay_predictions(rows, ens_preds, baseline_brier=base_brier)
        ensemble_top2["members"] = chosen_top2

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "prompt_hash": A01_PROMPT_HASH,
        "start_date": start_date,
        "n_candidates": len(rows),
        "raw_breakout_base_rate": round(float(np.mean(y_true)), 4),
        "raw_breakout_mean_r": round(float(np.mean([float(r["realized_r"]) for r in rows])), 4),
        "models": model_scores,
        "ensemble_top2": ensemble_top2,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run A01 5-month blinded replay bake-off.")
    parser.add_argument("--start-date", default="2026-07-01")
    parser.add_argument("--fetch-mainnet", action="store_true", help="Extend local parquet bars up to today from public Deribit Mainnet")
    parser.add_argument("--max-candidates", type=int, default=40)
    parser.add_argument("--rpm-sleep", type=float, default=4.5)
    parser.add_argument("--offline-dry-run", action="store_true")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args(argv)

    start_ms = int(datetime.strptime(args.start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)
    f09_spec = json.loads((REPO_ROOT / "config" / "f09_spec_v1.json").read_text(encoding="utf-8"))
    bars = load_archive_4h_bars(fetch_mainnet=args.fetch_mainnet, start_ms=start_ms)
    cands = extract_raw_breakout_candidates(bars, f09_spec=f09_spec, start_ms=start_ms)

    models = available_free_models()
    report = run_bakeoff(
        cands,
        models=models,
        offline_dry_run=bool(args.offline_dry_run or not models),
        max_candidates=args.max_candidates,
        rpm_sleep=args.rpm_sleep,
        start_date=args.start_date,
    )

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "a01_replay_bakeoff_latest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = format_bakeoff_markdown(report)
    (out_dir / "a01_replay_bakeoff_latest.md").write_text(md, encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
