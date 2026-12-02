#!/usr/bin/env python3
"""Off-ledger Phase 2B diagnostic: Binance-vs-Deribit candidate scoring.

This diagnostic does NOT modify Phase 2D/F08 state, ledgers, or experiment
artifacts. It quantifies whether source-domain differences can change the
locked candidate model's 15m decision at the same logical symbol/open_time.

Design contract:
- Candidate artifact must be the locked F08 candidate (SHA verified).
- Candidate feature code is loaded from the immutable candidate Git ref and
  its SHA is verified against the candidate manifest.
- Binance Spot is the canonical training/observation source.
- Deribit is diagnostic-only; its taker_buy_base_vol is modeled exactly as the
  F08 validator does (volume * 0.5).
- Binance and Deribit candles are normalized to Binance-style close_time:
  open_time + duration_ms - 1.
- Signals are scored with the candidate artifact's own thresholds and feature
  order.
- A Deribit counterfactual replaces only taker_buy_ratio with the aligned
  Binance value, isolating the ratio's decision impact from other candle
  differences.

Usage example (PowerShell)::
    python phase2b_deribit_binance_diagnostic.py `
      --candidate-zip .\\htf-removal-candidate.zip `
      --symbols ETHUSDT,SOLUSDT `
      --limit 400

Output is written to research_outputs/phase2b_deribit_binance_diagnostic.json
unless --output is provided.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests


LOCKED_F08_CANDIDATE_SHA = (
    "7213987874543e5d6e18b0bac32556647d40080b3e4222532e40a225a1bf08a3"
)
LOCKED_F08_CANDIDATE_REF = "phase2d-htf-removal-candidate-20260921"
ENTRY_MS = 15 * 60 * 1000
REQUEST_TIMEOUT = 20
DEFAULT_LIMIT = 400
DEFAULT_MIN_PAIRS = 100

BINANCE_SPOT_ENDPOINTS = (
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
)
DERIBIT_ENDPOINT = "https://www.deribit.com/api/v2/public/get_tradingview_chart_data"

DEFAULT_SYMBOLS = (
    "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "NEARUSDT",
    "LTCUSDT", "UNIUSDT", "BCHUSDT", "DOTUSDT", "ALGOUSDT",
    "ENAUSDT", "DOGEUSDT", "TRUMPUSDT", "PUMPUSDT", "AAVEUSDT",
    "LINKUSDT", "SUIUSDT", "AVAXUSDT", "ADAUSDT", "TRXUSDT",
    "XLMUSDT", "ZECUSDT", "HBARUSDT", "CRVUSDT", "FILUSDT",
)


@dataclass(frozen=True)
class SourceSpec:
    exchange: str
    market_type: str
    instrument: str


BINANCE_SOURCE = SourceSpec("binance", "spot", "spot")


def deribit_instrument(symbol: str) -> str:
    logical = str(symbol).upper().replace("USDT", "")
    if not logical:
        raise ValueError(f"Invalid logical symbol: {symbol!r}")
    return f"{logical}_USDC-PERPETUAL"


def normalized_close_time(open_time: int) -> int:
    return int(open_time) + ENTRY_MS - 1


def validate_ohlcv_frame(
    df: pd.DataFrame,
    source: SourceSpec,
    observation_time_ms: int | None = None,
) -> pd.DataFrame:
    required = {"open_time", "close_time", "open", "high", "low", "close", "volume", "taker_buy_base_vol"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{source.exchange}/{source.market_type}: missing columns {missing}")

    out = df.copy()
    for c in ["open_time", "close_time"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ["open", "high", "low", "close", "volume", "taker_buy_base_vol"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.dropna(subset=["open_time", "close_time", "open", "high", "low", "close", "volume", "taker_buy_base_vol"])
    out["open_time"] = out["open_time"].astype("int64")
    out["close_time"] = out["close_time"].astype("int64")
    out = out.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    if observation_time_ms is not None:
        out = out[out["close_time"] <= int(observation_time_ms)].copy()

    bad = (
        (out["close_time"] != out["open_time"] + ENTRY_MS - 1)
        | ~np.isfinite(out[["open", "high", "low", "close", "volume", "taker_buy_base_vol"]]).all(axis=1)
        | (out[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (out["volume"] < 0)
        | (out["taker_buy_base_vol"] < 0)
        | (out["high"] < out[["open", "close"]].max(axis=1))
        | (out["low"] > out[["open", "close"]].min(axis=1))
    )
    if bad.any():
        out = out.loc[~bad].copy()
    return out.reset_index(drop=True)


def fetch_binance_spot(symbol: str, limit: int) -> pd.DataFrame:
    params = {"symbol": symbol, "interval": "15m", "limit": int(limit)}
    headers = {"User-Agent": "CryptoBot-Phase2B-Diagnostic/1.0"}
    last_error = None

    for endpoint in BINANCE_SPOT_ENDPOINTS:
        try:
            response = requests.get(endpoint, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            raw = response.json()
            rows = []
            for k in raw:
                if len(k) < 10:
                    continue
                rows.append(
                    {
                        "open_time": int(k[0]),
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                        "close_time": int(k[6]),
                        "taker_buy_base_vol": float(k[9]),
                    }
                )
            frame = validate_ohlcv_frame(pd.DataFrame(rows), BINANCE_SOURCE, observation_time_ms=int(time.time() * 1000))
            if frame.empty:
                raise RuntimeError("empty validated Binance frame")
            return frame
        except Exception as exc:  # noqa: BLE001 - diagnostic records source failures
            last_error = exc

    raise RuntimeError(f"Binance Spot fetch failed for {symbol}: {last_error}")


def fetch_deribit_15m(symbol: str, limit: int) -> pd.DataFrame:
    now_ms = int(time.time() * 1000)
    start_ms = now_ms - ENTRY_MS * (int(limit) + 20)
    params = {
        "instrument_name": deribit_instrument(symbol),
        "resolution": "15",
        "start_timestamp": start_ms,
        "end_timestamp": now_ms,
    }
    response = requests.get(DERIBIT_ENDPOINT, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    result = response.json().get("result", {})
    ticks = result.get("ticks", [])
    if not ticks:
        return pd.DataFrame(columns=[
            "open_time", "close_time", "open", "high", "low", "close",
            "volume", "taker_buy_base_vol"
        ])

    rows = []
    opens = result.get("open", [])
    highs = result.get("high", [])
    lows = result.get("low", [])
    closes = result.get("close", [])
    volumes = result.get("volume", [])
    n = min(len(ticks), len(opens), len(highs), len(lows), len(closes), len(volumes))

    for i in range(n):
        open_time = int(ticks[i])
        volume = float(volumes[i])
        rows.append(
            {
                "open_time": open_time,
                "close_time": normalized_close_time(open_time),
                "open": float(opens[i]),
                "high": float(highs[i]),
                "low": float(lows[i]),
                "close": float(closes[i]),
                "volume": volume,
                "taker_buy_base_vol": volume * 0.5,
            }
        )

    return validate_ohlcv_frame(
        pd.DataFrame(rows),
        SourceSpec("deribit", "linear_usdc_perpetual", deribit_instrument(symbol)),
        observation_time_ms=now_ms,
    )


def load_candidate_feature_module(repo_root: Path, candidate_ref: str, expected_sha: str):
    try:
        content = subprocess.check_output(
            ["git", "show", f"{candidate_ref}:feature_engineering.py"],
            cwd=repo_root,
            stderr=subprocess.STDOUT,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Cannot read feature_engineering.py from Git ref {candidate_ref!r}. "
            "Fetch the candidate tag/ref first."
        ) from exc

    actual_sha = hashlib.sha256(content).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            "Candidate feature-code SHA mismatch: "
            f"expected {expected_sha}, got {actual_sha}"
        )

    temp_dir = Path(tempfile.mkdtemp(prefix="phase2b_candidate_features_"))
    feature_path = temp_dir / "feature_engineering.py"
    feature_path.write_bytes(content)

    spec = importlib.util.spec_from_file_location("feature_engineering", feature_path)
    if spec is None or spec.loader is None:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError("Unable to create candidate feature-engineering module")

    module = importlib.util.module_from_spec(spec)
    sys.modules["feature_engineering"] = module
    spec.loader.exec_module(module)
    return module, temp_dir, actual_sha


def load_candidate_package(zip_path: Path) -> tuple[Path, dict]:
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    temp_dir = Path(tempfile.mkdtemp(prefix="phase2b_candidate_pkg_"))
    with zipfile.ZipFile(zip_path) as archive:
        names = {Path(n.replace("\\", "/")).name: n for n in archive.namelist()}
        for required in ("candidate_model.pkl", "candidate_manifest.json"):
            if required not in names:
                shutil.rmtree(temp_dir, ignore_errors=True)
                raise RuntimeError(f"Candidate package missing {required}")
            target = temp_dir / required
            with archive.open(names[required]) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    manifest = json.loads((temp_dir / "candidate_manifest.json").read_text(encoding="utf-8-sig"))
    actual_sha = hashlib.sha256((temp_dir / "candidate_model.pkl").read_bytes()).hexdigest()
    expected_manifest_sha = str(manifest.get("model_sha256", ""))
    if actual_sha != expected_manifest_sha:
        raise RuntimeError(
            f"Candidate model SHA mismatch inside package: manifest={expected_manifest_sha}, actual={actual_sha}"
        )
    if actual_sha != LOCKED_F08_CANDIDATE_SHA:
        raise RuntimeError(
            "Refusing non-F08 candidate artifact: "
            f"expected locked SHA {LOCKED_F08_CANDIDATE_SHA}, got {actual_sha}"
        )
    return temp_dir, manifest


def classify_signal(model: dict, row: pd.Series) -> dict:
    active = [str(x) for x in model["best_features"]]
    missing = [f for f in active if f not in row.index]
    if missing:
        raise RuntimeError(f"Candidate feature frame missing {missing}")

    x = np.asarray([[float(row[f]) for f in active]], dtype=float)
    if not np.isfinite(x).all():
        raise RuntimeError("non-finite candidate feature row")

    probabilities = model["ensemble"].predict_proba(x)[0]
    label_map = {int(k): str(v).upper() for k, v in model["label_map"].items()}
    p_buy = float(probabilities[next(k for k, v in label_map.items() if v == "BUY")])
    p_sell = float(probabilities[next(k for k, v in label_map.items() if v == "SELL")])
    p_no_trade = float(
        probabilities[next(k for k, v in label_map.items() if v == "NO_TRADE")]
    ) if "NO_TRADE" in label_map.values() else 0.0

    buy_threshold = float(model.get("recommended_threshold_buy", model.get("recommended_threshold", 0.40)))
    sell_threshold = float(model.get("recommended_threshold_sell", 1.01))

    if p_buy >= buy_threshold and p_buy > p_sell:
        signal = "BUY"
    elif p_sell >= sell_threshold and p_sell > p_buy:
        signal = "SELL"
    else:
        signal = "NO_TRADE"

    return {
        "signal": signal,
        "p_buy": p_buy,
        "p_sell": p_sell,
        "p_no_trade": p_no_trade,
        "confidence": max(p_buy, p_sell, p_no_trade),
    }


def classify_signal_batch(model: dict, frame: pd.DataFrame) -> list[dict]:
    """Classify many candidate observations in one model call.

    Batch inference preserves the fitted artifact, feature order, label map,
    and thresholds while avoiding repeated joblib orchestration for every
    individual candle on Windows.
    """
    active = [str(x) for x in model["best_features"]]
    missing = [f for f in active if f not in frame.columns]
    if missing:
        raise RuntimeError(f"Candidate feature frame missing {missing}")

    x = frame[active].astype(float).to_numpy()
    if not np.isfinite(x).all():
        raise RuntimeError("non-finite candidate feature row")

    probabilities = np.asarray(model["ensemble"].predict_proba(x), dtype=float)
    label_map = {int(k): str(v).upper() for k, v in model["label_map"].items()}
    buy_idx = next(k for k, v in label_map.items() if v == "BUY")
    sell_idx = next(k for k, v in label_map.items() if v == "SELL")
    no_trade_idx = next((k for k, v in label_map.items() if v == "NO_TRADE"), None)

    p_buy = probabilities[:, buy_idx]
    p_sell = probabilities[:, sell_idx]
    p_no_trade = probabilities[:, no_trade_idx] if no_trade_idx is not None else np.zeros(len(frame))

    buy_threshold = float(model.get("recommended_threshold_buy", model.get("recommended_threshold", 0.40)))
    sell_threshold = float(model.get("recommended_threshold_sell", 1.01))

    signals = np.where(
        (p_buy >= buy_threshold) & (p_buy > p_sell), "BUY",
        np.where((p_sell >= sell_threshold) & (p_sell > p_buy), "SELL", "NO_TRADE"),
    )

    return [
        {
            "signal": str(signals[i]),
            "p_buy": float(p_buy[i]),
            "p_sell": float(p_sell[i]),
            "p_no_trade": float(p_no_trade[i]),
            "confidence": float(max(p_buy[i], p_sell[i], p_no_trade[i])),
        }
        for i in range(len(frame))
    ]


def numeric_feature_deltas(binance_features: pd.Series, deribit_features: pd.Series, features: list[str]) -> dict:
    out = {}
    for feature in features:
        a = float(binance_features[feature])
        b = float(deribit_features[feature])
        out[feature] = abs(a - b)
    return out


def quantiles(values: Iterable[float]) -> dict:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if not vals:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    s = pd.Series(vals)
    return {
        "count": len(vals),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
    }


def aggregate_counts(signals: Iterable[str]) -> dict:
    values = list(signals)
    return {k: int(values.count(k)) for k in ("BUY", "SELL", "NO_TRADE")}


def one_feature_attribution(
    model: dict,
    binance_features: pd.DataFrame,
    deribit_features: pd.DataFrame,
    binance_signals: list[dict],
    deribit_signals: list[dict],
    features: list[str],
) -> dict:
    """One-feature-at-a-time counterfactual attribution on decision mismatches.

    This is diagnostic-only. It does not modify F08 state, ledgers, or model
    artifacts. For each mismatched observation, one Deribit feature is replaced
    with the aligned Binance value and the locked candidate is rescored.
    """
    if len(binance_features) != len(deribit_features):
        raise ValueError("Binance/Deribit feature-frame length mismatch")
    if len(binance_features) != len(binance_signals):
        raise ValueError("Feature-frame/Binance-signal length mismatch")
    if len(binance_features) != len(deribit_signals):
        raise ValueError("Feature-frame/Deribit-signal length mismatch")

    b_labels = [str(x["signal"]) for x in binance_signals]
    d_labels = [str(x["signal"]) for x in deribit_signals]

    mismatch_mask = np.asarray(
        [b != d for b, d in zip(b_labels, d_labels)],
        dtype=bool,
    )
    mismatch_indices = np.flatnonzero(mismatch_mask)
    mismatch_count = int(len(mismatch_indices))

    if mismatch_count == 0:
        return {
            "mismatch_count": 0,
            "mismatch_direction_counts": {},
            "features": {},
            "sanity_full_feature_swap": {
                "tested": False,
                "exact_match": True,
                "mismatch_after_swap": 0,
            },
        }

    b = binance_features.iloc[mismatch_indices].reset_index(drop=True).copy()
    d = deribit_features.iloc[mismatch_indices].reset_index(drop=True).copy()
    target_b = [binance_signals[i] for i in mismatch_indices]
    target_d = [deribit_signals[i] for i in mismatch_indices]

    b_labels_m = [str(x["signal"]) for x in target_b]
    d_labels_m = [str(x["signal"]) for x in target_d]

    feature_results = {}

    for feature in features:
        counterfactual = d.copy()
        counterfactual[feature] = b[feature].to_numpy()

        cf_signals = classify_signal_batch(model, counterfactual)
        cf_labels = [str(x["signal"]) for x in cf_signals]

        restored = np.asarray(
            [cf == b_sig for cf, b_sig in zip(cf_labels, b_labels_m)],
            dtype=bool,
        )
        changed = np.asarray(
            [cf != d_sig for cf, d_sig in zip(cf_labels, d_labels_m)],
            dtype=bool,
        )

        nt_to_buy = np.asarray(
            [(b_sig == "NO_TRADE" and d_sig == "BUY")
             for b_sig, d_sig in zip(b_labels_m, d_labels_m)],
            dtype=bool,
        )
        buy_to_nt = np.asarray(
            [(b_sig == "BUY" and d_sig == "NO_TRADE")
             for b_sig, d_sig in zip(b_labels_m, d_labels_m)],
            dtype=bool,
        )

        feature_results[feature] = {
            "tested_mismatches": mismatch_count,
            "restored_to_binance_signal_count": int(restored.sum()),
            "restored_to_binance_signal_rate": float(restored.mean()),
            "counterfactual_changed_deribit_signal_count": int(changed.sum()),
            "counterfactual_changed_deribit_signal_rate": float(changed.mean()),
            "direction_breakdown": {
                "NO_TRADE_to_BUY": {
                    "tested": int(nt_to_buy.sum()),
                    "restored": int((restored & nt_to_buy).sum()),
                },
                "BUY_to_NO_TRADE": {
                    "tested": int(buy_to_nt.sum()),
                    "restored": int((restored & buy_to_nt).sum()),
                },
                "other": {
                    "tested": int(mismatch_count - nt_to_buy.sum() - buy_to_nt.sum()),
                    "restored": int(
                        (restored & ~(nt_to_buy | buy_to_nt)).sum()
                    ),
                },
            },
        }

    full_swap = classify_signal_batch(model, b)
    full_labels = [str(x["signal"]) for x in full_swap]
    exact_match = full_labels == b_labels_m

    direction_counts = {}
    for b_sig, d_sig in sorted(set(zip(b_labels_m, d_labels_m))):
        key = f"{b_sig}__TO__{d_sig}"
        direction_counts[key] = int(
            sum(
                1
                for x, y in zip(b_labels_m, d_labels_m)
                if x == b_sig and y == d_sig
            )
        )

    return {
        "mismatch_count": mismatch_count,
        "mismatch_direction_counts": direction_counts,
        "features": feature_results,
        "sanity_full_feature_swap": {
            "tested": True,
            "exact_match": bool(exact_match),
            "mismatch_after_swap": int(
                sum(a != b for a, b in zip(full_labels, b_labels_m))
            ),
        },
    }


def run_source_attribution(
    *,
    repo_root: Path,
    candidate_zip: Path,
    symbols: list[str],
    limit: int,
    min_pairs: int,
    output: Path,
) -> dict:
    """Run the one-feature source attribution pass completely off-ledger."""
    import joblib

    package_dir, manifest = load_candidate_package(candidate_zip)
    feature_temp_dir = None
    started = time.time()

    try:
        feature_module, feature_temp_dir, feature_sha = load_candidate_feature_module(
            repo_root,
            LOCKED_F08_CANDIDATE_REF,
            str(manifest.get("feature_code_hash", "")),
        )

        model = joblib.load(package_dir / "candidate_model.pkl")
        best_features = [str(x) for x in model.get("best_features", [])]

        if len(best_features) != 25:
            raise RuntimeError(
                f"Locked F08 candidate must have 25 selected features, got {len(best_features)}"
            )
        if "taker_buy_ratio" not in best_features:
            raise RuntimeError(
                "Locked F08 candidate selected-feature list does not contain taker_buy_ratio"
            )

        all_b_frames = []
        all_d_frames = []
        all_b_signals = []
        all_d_signals = []
        mismatch_records = []
        symbol_reports = []

        for symbol in symbols:
            binance = fetch_binance_spot(symbol, limit)
            deribit = fetch_deribit_15m(symbol, limit)

            merged = binance.merge(
                deribit,
                on="open_time",
                suffixes=("_binance", "_deribit"),
                how="inner",
            ).sort_values("open_time").reset_index(drop=True)

            if len(merged) < min_pairs:
                symbol_reports.append(
                    {
                        "symbol": symbol,
                        "status": "INSUFFICIENT_PAIRS",
                        "pairs": int(len(merged)),
                    }
                )
                continue

            bfeat = (
                feature_module.add_indicators(binance.copy())
                .set_index("open_time", drop=False)
            )
            dfeat = (
                feature_module.add_indicators(deribit.copy())
                .set_index("open_time", drop=False)
            )

            common_times = [
                int(t)
                for t in merged["open_time"].astype("int64").tolist()
                if t in bfeat.index and t in dfeat.index
            ]

            if not common_times:
                symbol_reports.append(
                    {
                        "symbol": symbol,
                        "status": "NO_COMMON_TIMESTAMPS",
                        "pairs": 0,
                    }
                )
                continue

            bmatched = bfeat.loc[common_times, best_features].copy()
            dmatched = dfeat.loc[common_times, best_features].copy()

            sig_b = classify_signal_batch(model, bmatched)
            sig_d = classify_signal_batch(model, dmatched)

            all_b_frames.append(bmatched.reset_index(drop=True))
            all_d_frames.append(dmatched.reset_index(drop=True))
            all_b_signals.extend(sig_b)
            all_d_signals.extend(sig_d)

            mismatches = [
                i
                for i, (b_sig, d_sig) in enumerate(zip(sig_b, sig_d))
                if b_sig["signal"] != d_sig["signal"]
            ]

            for i in mismatches:
                mismatch_records.append(
                    {
                        "symbol": symbol,
                        "open_time": int(common_times[i]),
                        "binance_signal": str(sig_b[i]["signal"]),
                        "deribit_signal": str(sig_d[i]["signal"]),
                        "binance_p_buy": float(sig_b[i]["p_buy"]),
                        "deribit_p_buy": float(sig_d[i]["p_buy"]),
                    }
                )

            symbol_reports.append(
                {
                    "symbol": symbol,
                    "status": "OK",
                    "pairs": int(len(common_times)),
                    "mismatch_count": int(len(mismatches)),
                    "binance_signal_counts": aggregate_counts(
                        x["signal"] for x in sig_b
                    ),
                    "deribit_signal_counts": aggregate_counts(
                        x["signal"] for x in sig_d
                    ),
                }
            )

        if not all_b_frames:
            raise RuntimeError(
                "No symbol produced a usable paired feature frame for attribution"
            )

        b_all = pd.concat(all_b_frames, ignore_index=True)
        d_all = pd.concat(all_d_frames, ignore_index=True)

        attribution = one_feature_attribution(
            model,
            b_all,
            d_all,
            all_b_signals,
            all_d_signals,
            best_features,
        )

        ranked = sorted(
            (
                {"feature": feature, **payload}
                for feature, payload in attribution["features"].items()
            ),
            key=lambda row: (
                row["restored_to_binance_signal_count"],
                row["restored_to_binance_signal_rate"],
            ),
            reverse=True,
        )

        result = {
            "diagnostic_version": 1,
            "attribution_type": "one_feature_at_a_time_counterfactual",
            "off_ledger": True,
            "f08_ledger_modified": False,
            "f08_experiment_id_touched": False,
            "started_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "duration_seconds": round(time.time() - started, 3),
            "candidate_identity": {
                "candidate_id": manifest.get("candidate_id"),
                "model_sha256": manifest.get("model_sha256"),
                "model_sha256_verified": True,
                "candidate_ref": LOCKED_F08_CANDIDATE_REF,
                "feature_code_hash": manifest.get("feature_code_hash"),
                "feature_code_hash_verified": (
                    feature_sha == manifest.get("feature_code_hash")
                ),
                "selected_feature_count": len(best_features),
                "selected_features": best_features,
            },
            "source_contract": {
                "canonical": {
                    "exchange": "binance",
                    "market_type": "spot",
                    "interval": "15m",
                },
                "diagnostic": {
                    "exchange": "deribit",
                    "market_type": "linear_usdc_perpetual",
                    "interval": "15m",
                },
                "matched_on": ["logical_symbol", "open_time"],
                "close_time_convention": "open_time + duration_ms - 1",
                "deribit_taker_buy_base_vol_rule": "volume * 0.5",
            },
            "aggregate": {
                "symbols_requested": int(len(symbols)),
                "symbols_scored": int(
                    sum(r.get("status") == "OK" for r in symbol_reports)
                ),
                "pairs_scored": int(len(all_b_signals)),
                "mismatch_count": int(attribution["mismatch_count"]),
                "mismatch_rate": (
                    float(attribution["mismatch_count"] / len(all_b_signals))
                    if all_b_signals
                    else None
                ),
                "mismatch_direction_counts": attribution[
                    "mismatch_direction_counts"
                ],
            },
            "feature_results_ranked": ranked,
            "feature_results": attribution["features"],
            "sanity": attribution["sanity_full_feature_swap"],
            "symbols": symbol_reports,
            "mismatch_records": mismatch_records,
            "interpretation_notes": [
                "This pass is off-ledger and does not modify or reinterpret F08 evidence.",
                "A feature restoring a mismatch is decision-relevant under this counterfactual, not proof of independent causality.",
                "Correlated features can restore the same mismatch, so restoration counts are not additive causal contributions.",
                "Replacing all selected features with Binance values should reproduce Binance decisions exactly.",
                "No production activation or trading decision is implied by this diagnostic.",
            ],
        }

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return result

    finally:
        if feature_temp_dir:
            shutil.rmtree(feature_temp_dir, ignore_errors=True)
        shutil.rmtree(package_dir, ignore_errors=True)

def run_diagnostic(
    *,
    repo_root: Path,
    candidate_zip: Path,
    symbols: list[str],
    limit: int,
    min_pairs: int,
    output: Path,
) -> dict:
    import joblib

    package_dir, manifest = load_candidate_package(candidate_zip)
    feature_module = None
    feature_temp_dir = None

    try:
        feature_module, feature_temp_dir, feature_sha = load_candidate_feature_module(
            repo_root,
            LOCKED_F08_CANDIDATE_REF,
            str(manifest.get("feature_code_hash", "")),
        )
        model = joblib.load(package_dir / "candidate_model.pkl")

        best_features = [str(x) for x in model.get("best_features", [])]
        if len(best_features) != 25:
            raise RuntimeError(f"Locked candidate must have 25 selected features, got {len(best_features)}")
        if "taker_buy_ratio" not in best_features:
            raise RuntimeError("Locked candidate selected-feature list does not contain taker_buy_ratio")

        run_started = time.time()
        symbol_reports = []
        overall_signal_binance = []
        overall_signal_deribit = []
        overall_signal_deribit_ratio_swap = []
        overall_feature_delta_values: dict[str, list[float]] = {f: [] for f in best_features}
        overall_ratio_changed = []
        overall_probability_deltas = {"p_buy": [], "p_sell": [], "p_no_trade": []}
        mismatch_examples = []

        for symbol in symbols:
            binance = fetch_binance_spot(symbol, limit)
            deribit = fetch_deribit_15m(symbol, limit)

            merged = binance.merge(
                deribit,
                on="open_time",
                suffixes=("_binance", "_deribit"),
                how="inner",
            ).sort_values("open_time").reset_index(drop=True)

            if len(merged) < min_pairs:
                symbol_reports.append(
                    {
                        "symbol": symbol,
                        "pairs": int(len(merged)),
                        "status": "INSUFFICIENT_PAIRS",
                        "binance_rows": int(len(binance)),
                        "deribit_rows": int(len(deribit)),
                    }
                )
                continue

            binance_feat = feature_module.add_indicators(binance.copy()).reset_index(drop=True)
            deribit_feat = feature_module.add_indicators(deribit.copy()).reset_index(drop=True)

            bfeat = binance_feat.set_index("open_time", drop=False)
            dfeat = deribit_feat.set_index("open_time", drop=False)

            matched_times = [
                int(t) for t in merged["open_time"].astype("int64").tolist()
                if t in bfeat.index and t in dfeat.index
            ]

            if not matched_times:
                symbol_reports.append(
                    {
                        "symbol": symbol,
                        "pairs": 0,
                        "status": "NO_COMMON_TIMESTAMPS",
                        "binance_rows": int(len(binance)),
                        "deribit_rows": int(len(deribit)),
                    }
                )
                continue

            bmatched = bfeat.loc[matched_times, best_features].copy()
            dmatched = dfeat.loc[matched_times, best_features].copy()
            ratio_swapped = dmatched.copy()
            ratio_swapped["taker_buy_ratio"] = bmatched["taker_buy_ratio"].to_numpy()

            sig_b_list = classify_signal_batch(model, bmatched)
            sig_d_list = classify_signal_batch(model, dmatched)
            sig_ds_list = classify_signal_batch(model, ratio_swapped)

            matched = []
            for i, open_time in enumerate(matched_times):
                br = bfeat.loc[open_time].copy()
                dr = dfeat.loc[open_time].copy()
                sig_b = sig_b_list[i]
                sig_d = sig_d_list[i]
                sig_ds = sig_ds_list[i]

                feature_d = numeric_feature_deltas(br, dr, best_features)
                for feature, delta in feature_d.items():
                    overall_feature_delta_values[feature].append(delta)

                for key in overall_probability_deltas:
                    overall_probability_deltas[key].append(abs(sig_b[key] - sig_d[key]))

                ratio_changed = sig_d["signal"] != sig_ds["signal"]
                overall_ratio_changed.append(ratio_changed)
                overall_signal_binance.append(sig_b["signal"])
                overall_signal_deribit.append(sig_d["signal"])
                overall_signal_deribit_ratio_swap.append(sig_ds["signal"])

                if sig_b["signal"] != sig_d["signal"] and len(mismatch_examples) < 100:
                    mismatch_examples.append(
                        {
                            "symbol": symbol,
                            "open_time": int(open_time),
                            "binance_signal": sig_b["signal"],
                            "deribit_signal": sig_d["signal"],
                            "deribit_ratio_swap_signal": sig_ds["signal"],
                            "binance_p_buy": round(sig_b["p_buy"], 8),
                            "deribit_p_buy": round(sig_d["p_buy"], 8),
                            "deribit_ratio_swap_p_buy": round(sig_ds["p_buy"], 8),
                            "binance_taker_buy_ratio": round(float(br["taker_buy_ratio"]), 8),
                            "deribit_taker_buy_ratio": round(float(dr["taker_buy_ratio"]), 8),
                            "ratio_swap_changed_signal": bool(ratio_changed),
                            "feature_deltas": {k: round(v, 8) for k, v in feature_d.items()},
                        }
                    )

                matched.append(
                    {
                        "open_time": int(open_time),
                        "binance_signal": sig_b["signal"],
                        "deribit_signal": sig_d["signal"],
                        "deribit_ratio_swap_signal": sig_ds["signal"],
                        "ratio_swap_changed_signal": bool(ratio_changed),
                    }
                )

            bin_ratio = bfeat.loc[bfeat.index.intersection(dfeat.index), "taker_buy_ratio"].astype(float).tolist()
            symbol_ratio = quantiles([abs(x - 0.5) for x in bin_ratio])
            symbol_reports.append(
                {
                    "symbol": symbol,
                    "status": "OK",
                    "pairs": int(len(matched)),
                    "binance_rows": int(len(binance)),
                    "deribit_rows": int(len(deribit)),
                    "signal_counts_binance": aggregate_counts(m["binance_signal"] for m in matched),
                    "signal_counts_deribit": aggregate_counts(m["deribit_signal"] for m in matched),
                    "signal_counts_deribit_ratio_swap": aggregate_counts(m["deribit_ratio_swap_signal"] for m in matched),
                    "signal_agreement_count": int(sum(m["binance_signal"] == m["deribit_signal"] for m in matched)),
                    "signal_disagreement_count": int(sum(m["binance_signal"] != m["deribit_signal"] for m in matched)),
                    "ratio_swap_signal_change_count": int(sum(m["ratio_swap_changed_signal"] for m in matched)),
                    "binance_taker_buy_ratio_deviation_from_0_5": symbol_ratio,
                }
            )

        total_pairs = len(overall_signal_binance)
        agreement = sum(a == b for a, b in zip(overall_signal_binance, overall_signal_deribit))
        ratio_changed_count = sum(overall_ratio_changed)
        ratio_deviation_values = []
        # Recover aggregated Binance taker ratios directly from per-symbol live feature frames is unnecessary;
        # the per-symbol report already carries their deviation distribution.

        result = {
            "diagnostic_version": 1,
            "off_ledger": True,
            "f08_ledger_modified": False,
            "f08_experiment_id_touched": False,
            "started_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "duration_seconds": round(time.time() - run_started, 3),
            "candidate_identity": {
                "candidate_id": manifest.get("candidate_id"),
                "model_sha256": manifest.get("model_sha256"),
                "model_sha256_verified": True,
                "candidate_ref": LOCKED_F08_CANDIDATE_REF,
                "feature_code_hash": manifest.get("feature_code_hash"),
                "feature_code_hash_verified": feature_sha == manifest.get("feature_code_hash"),
                "selected_feature_count": len(best_features),
                "selected_features": best_features,
                "taker_buy_ratio_selected": True,
                "recommended_threshold_buy": float(model.get("recommended_threshold_buy", 0.40)),
                "recommended_threshold_sell": float(model.get("recommended_threshold_sell", 1.01)),
            },
            "source_contract": {
                "canonical_training_observation": {
                    "exchange": "binance",
                    "market_type": "spot",
                    "interval": "15m",
                },
                "diagnostic_comparison_source": {
                    "exchange": "deribit",
                    "market_type": "linear_usdc_perpetual",
                    "interval": "15m",
                },
                "identity_key": ["logical_symbol", "open_time"],
                "matched_on": ["logical_symbol", "open_time"],
                "close_time_convention": "open_time + duration_ms - 1",
                "deribit_taker_buy_base_vol_rule": "volume * 0.5",
            },
            "aggregate": {
                "symbols_requested": len(symbols),
                "symbols_succeeded": sum(r.get("status") == "OK" for r in symbol_reports),
                "symbols_insufficient_pairs": sum(r.get("status") == "INSUFFICIENT_PAIRS" for r in symbol_reports),
                "pairs_scored": total_pairs,
                "signal_agreement": {
                    "count": int(agreement),
                    "rate": float(agreement / total_pairs) if total_pairs else None,
                },
                "signal_disagreement": {
                    "count": int(total_pairs - agreement),
                    "rate": float((total_pairs - agreement) / total_pairs) if total_pairs else None,
                },
                "signal_counts_binance": aggregate_counts(overall_signal_binance),
                "signal_counts_deribit": aggregate_counts(overall_signal_deribit),
                "signal_counts_deribit_ratio_swap": aggregate_counts(overall_signal_deribit_ratio_swap),
                "ratio_swap_signal_change": {
                    "count": int(ratio_changed_count),
                    "rate": float(ratio_changed_count / total_pairs) if total_pairs else None,
                },
                "absolute_probability_delta_binance_vs_deribit": {
                    key: quantiles(values) for key, values in overall_probability_deltas.items()
                },
                "feature_abs_delta": {
                    feature: quantiles(values)
                    for feature, values in overall_feature_delta_values.items()
                },
            },
            "symbols": symbol_reports,
            "mismatch_examples": mismatch_examples,
            "interpretation_notes": [
                "This diagnostic does not modify or reinterpret F08 evidence.",
                "A Binance-vs-Deribit signal mismatch demonstrates source sensitivity, not causality by itself.",
                "ratio_swap_signal_change isolates cases where replacing only taker_buy_ratio changes the candidate decision.",
                "A source-domain effect can coexist with other candle-derived feature differences; feature deltas are reported separately.",
            ],
        }

        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        return result
    finally:
        if feature_temp_dir:
            shutil.rmtree(feature_temp_dir, ignore_errors=True)
        shutil.rmtree(package_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-zip", type=Path, required=True, help="Exact locked F08 candidate package ZIP")
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS), help="Comma-separated logical symbols")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--min-pairs", type=int, default=DEFAULT_MIN_PAIRS)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("research_outputs/phase2b_deribit_binance_diagnostic.json"),
    )
    parser.add_argument(
        "--attribution",
        action="store_true",
        help="Run one-feature source attribution instead of the standard diagnostic",
    )
    parser.add_argument(
        "--attribution-output",
        type=Path,
        default=Path("research_outputs/phase2b_source_attribution.json"),
        help="Output JSON for --attribution",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.limit < 100:
        raise SystemExit("--limit must be >= 100 for stable indicator warmup")
    if args.min_pairs < 1:
        raise SystemExit("--min-pairs must be >= 1")

    symbols = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()]
    if not symbols:
        raise SystemExit("No symbols supplied")

    if args.attribution:
        result = run_source_attribution(
            repo_root=Path.cwd(),
            candidate_zip=args.candidate_zip.resolve(),
            symbols=symbols,
            limit=args.limit,
            min_pairs=args.min_pairs,
            output=args.attribution_output.resolve(),
        )

        agg = result["aggregate"]
        print("=" * 72)
        print("PHASE 2B — ONE-FEATURE SOURCE ATTRIBUTION (OFF-LEDGER)")
        print("=" * 72)
        print(f"Candidate SHA          : {result['candidate_identity']['model_sha256']}")
        print(f"Candidate features     : {result['candidate_identity']['selected_feature_count']}")
        print(f"Pairs scored            : {agg['pairs_scored']}")
        print(f"Mismatches              : {agg['mismatch_count']}")
        print(f"Mismatch rate           : {agg['mismatch_rate']}")
        print(
            "Full-feature swap exact : "
            f"{result['sanity']['exact_match']}"
        )

        print("\nMismatch directions:")
        for key, value in agg["mismatch_direction_counts"].items():
            print(f"  {key}: {value}")

        print("\nTop 10 restoring features:")
        for row in result["feature_results_ranked"][:10]:
            print(
                f"  {row['feature']:24s} "
                f"{row['restored_to_binance_signal_count']:4d}/"
                f"{row['tested_mismatches']} "
                f"({row['restored_to_binance_signal_rate']:.2%})"
            )

        print(f"\nOutput                  : {args.attribution_output.resolve()}")
        print("F08 ledger modified     : NO")
        print("F08 experiment touched  : NO")
        return 0

    result = run_diagnostic(
        repo_root=Path.cwd(),
        candidate_zip=args.candidate_zip.resolve(),
        symbols=symbols,
        limit=args.limit,
        min_pairs=args.min_pairs,
        output=args.output.resolve(),
    )

    agg = result["aggregate"]
    print("=" * 72)
    print("PHASE 2B â€” OFF-LEDGER BINANCE SPOT vs DERIBIT DIAGNOSTIC")
    print("=" * 72)
    print(f"Candidate SHA          : {result['candidate_identity']['model_sha256']}")
    print(f"Candidate features     : {result['candidate_identity']['selected_feature_count']}")
    print(f"taker_buy_ratio used   : {result['candidate_identity']['taker_buy_ratio_selected']}")
    print(f"Pairs scored            : {agg['pairs_scored']}")
    print(f"Signal agreement        : {agg['signal_agreement']['rate']}")
    print(f"Signal disagreement     : {agg['signal_disagreement']['rate']}")
    print(f"Ratio-swap changes      : {agg['ratio_swap_signal_change']['rate']}")
    print(f"Output                  : {args.output.resolve()}")
    print("F08 ledger modified     : NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



