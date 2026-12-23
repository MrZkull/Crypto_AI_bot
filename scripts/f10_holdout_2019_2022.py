#!/usr/bin/env python3
"""2019-2022 Frozen F10 Holdout Check (True Out-of-Sample Pre-Archive Window).

Downloads free Binance public daily (1d) OHLCV candles from data-api.binance.vision
for major perpetual/spot pairs across 2019-01-01 to 2022-12-31 (strictly before the
existing 2023-2026 archive) and evaluates the FROZEN config/f10_spec_v1.json variants
with ZERO parameter changes or re-selection.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from f10_daily_ensemble import load_f10_spec, verify_f10_spec_freeze
from research.f10_strategy_audit import (
    VariantSpec,
    portfolio_capped_filter,
    summarize_trades,
    simulate_variant_trades,
)

DEFAULT_MAJORS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "LTCUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "LINKUSDT",
    "BNBUSDT",
    "SOLUSDT",
)
START_ISO = "2019-01-01T00:00:00+00:00"
END_ISO = "2022-12-31T23:59:59+00:00"


def fetch_binance_daily_window(
    symbol: str,
    *,
    start_ms: int,
    end_ms: int,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Fetch public Binance 1D klines cleanly chunked by 1000-bar pages (data-api.binance.vision)."""
    sess = session or requests.Session()
    rows: list[list[Any]] = []
    cur = int(start_ms)
    while cur <= end_ms:
        r = sess.get(
            "https://data-api.binance.vision/api/v3/klines",
            params={
                "symbol": symbol.upper(),
                "interval": "1d",
                "startTime": cur,
                "endTime": int(end_ms),
                "limit": 1000,
            },
            timeout=20,
        )
        if r.status_code != 200:
            raise RuntimeError(f"{symbol} HTTP {r.status_code}: {r.text[:160]}")
        batch = r.json() or []
        if not batch:
            break
        rows.extend(batch)
        last_open_ms = int(batch[-1][0])
        if last_open_ms <= cur or len(batch) < 1000:
            break
        cur = last_open_ms + 86_400_000
        time.sleep(0.05)

    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(
        [
            {
                "open_time": int(k[0]),
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            }
            for k in rows
        ]
    )
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.drop_duplicates("open_time").set_index("open_time").sort_index()
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def _spec_from_frozen_variant(v: dict[str, Any]) -> VariantSpec:
    return VariantSpec(
        name=str(v["variant_id"]),
        timeframe="1D",
        lookbacks=tuple(int(x) for x in v["lookbacks_days"]),
        ema_len=int(v["ema_days"]),
        atr_mult=float(v["trailing_atr_mult"]),
        only_trailing=True,
        counter_btc_weight=float(v["counter_btc_weight"]),
        min_age_days=float(v["min_listing_age_days"]),
    )


def evaluate_frozen_f10_holdout(
    bars_1d: dict[str, pd.DataFrame],
    *,
    fee_bps: float = 21.0,
) -> dict[str, Any]:
    spec = load_f10_spec()
    verify_f10_spec_freeze(spec)
    risk_rule = spec["execution_and_risk_rule"]
    max_open = int(risk_rule.get("max_concurrent_positions", 6))
    max_heat_pct = float(risk_rule.get("max_portfolio_heat_fraction", 0.03)) * 100.0
    risk_per_unit_pct = float(risk_rule.get("risk_per_trade_fraction", 0.005)) * 100.0

    results: dict[str, Any] = {}
    for raw_v in spec["shadow_variants"]:
        vspec = _spec_from_frozen_variant(raw_v)
        uncapped = simulate_variant_trades(bars_1d, vspec, fee_bps=fee_bps)
        capped = portfolio_capped_filter(
            uncapped,
            max_open=max_open,
            max_heat_pct=max_heat_pct,
            risk_per_unit_pct=risk_per_unit_pct,
        )
        by_year: dict[str, Any] = {}
        for yr in ("2019", "2020", "2021", "2022"):
            sub = [t for t in capped if t["exit_ts"].strftime("%Y") == yr]
            by_year[yr] = summarize_trades(sub, risk_per_unit=risk_per_unit_pct / 100.0) if sub else {"trades": 0}
        results[vspec.name] = {
            "role": raw_v["role"],
            "uncapped": summarize_trades(uncapped, risk_per_unit=risk_per_unit_pct / 100.0),
            "capped_3pct_heat": summarize_trades(capped, risk_per_unit=risk_per_unit_pct / 100.0),
            "capped_by_year": by_year,
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window": {"start": START_ISO, "end": END_ISO},
        "spec_id": spec["spec_id"],
        "live_variant_id": spec["live_variant_id"],
        "symbols_loaded": {s: {"bars": len(d), "start": str(d.index[0].date()), "end": str(d.index[-1].date())} for s, d in sorted(bars_1d.items()) if len(d)},
        "variants": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run frozen F10 spec on 2019-2022 Binance public daily holdout.")
    ap.add_argument("--symbols", nargs="*", default=list(DEFAULT_MAJORS))
    ap.add_argument("--out", default="research_outputs/f10_holdout_2019_2022.json")
    ap.add_argument("--cache-dir", default="data/holdout_2019_2022")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    start_ms = int(datetime.fromisoformat(START_ISO).timestamp() * 1000)
    end_ms = int(datetime.fromisoformat(END_ISO).timestamp() * 1000)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()

    bars_1d: dict[str, pd.DataFrame] = {}
    for sym in args.symbols:
        sym_u = sym.strip().upper()
        pq_path = cache_dir / f"{sym_u}_1d.parquet"
        if pq_path.exists() and not args.refresh:
            df = pd.read_parquet(pq_path)
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index, utc=True)
        else:
            df = fetch_binance_daily_window(sym_u, start_ms=start_ms, end_ms=end_ms, session=sess)
            if not df.empty:
                df.to_parquet(pq_path)
        if not df.empty:
            bars_1d[sym_u] = df

    report = evaluate_frozen_f10_holdout(bars_1d)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print(f"F10 2019-2022 Holdout Complete (symbols={len(bars_1d)} -> {out_p}):")
    for vname, vdata in report["variants"].items():
        u = vdata["uncapped"]
        c = vdata["capped_3pct_heat"]
        print(
            f"  {vname} [{vdata['role']}]: uncapped n={u.get('trades', 0)} mean={u.get('mean_r', 0)}R PF={u.get('pf', 0)} "
            f"| capped(0.5% risk/3% heat) n={c.get('trades', 0)} mean={c.get('mean_r', 0)}R total={c.get('total_r', 0)}R PF={c.get('pf', 0)} DD={c.get('max_dd_pct', 0)}%"
        )
        for yr, yres in vdata["capped_by_year"].items():
            if yres.get("trades", 0) > 0:
                print(
                    f"     {yr}: trades={yres['trades']} WR={yres.get('wr_pct')}% mean={yres.get('mean_r')}R total={yres.get('total_r')}R PF={yres.get('pf')} DD={yres.get('max_dd_pct')}%"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
