import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests


MODEL_FILE = "pro_crypto_ai_model.pkl"
EXPECTED_MODEL_SHA = "f55b887c7f624179b3d9fee56d792c29424a589e3d8734edcd78ce1be71f2c21"

# Best available provenance anchor.
TRAINED_AT = pd.Timestamp("2026-08-23T19:30:12.136077Z")
RECENT_ANCHOR_MS = int(TRAINED_AT.timestamp() * 1000)

EXPECTED_N_TRAIN = 266803
EXPECTED_N_CALIB = 63428
EXPECTED_N_TEST = 84614

TEST_SPLIT = 0.20
CALIB_SPLIT = 0.15
EMBARGO_BARS = 24
MIN_BARS = 100
RECENT_CANDLES = 5000

ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]

BEAR_WINDOWS = [
    {"label": "LUNA_crash_May22",   "start_ms": 1651708800000, "end_ms": 1653004800000, "candles": 1440},
    {"label": "FTX_collapse_Nov22", "start_ms": 1667779200000, "end_ms": 1669075200000, "candles": 1440},
    {"label": "Bear_trend_Jun22",   "start_ms": 1654819200000, "end_ms": 1657411200000, "candles": 2880},
    {"label": "Aug2023_dip",        "start_ms": 1690848000000, "end_ms": 1692057600000, "candles": 1440},
    {"label": "Apr2024_halving",    "start_ms": 1713225600000, "end_ms": 1714435200000, "candles": 1440},
    {"label": "Bull_peak_Oct21",    "start_ms": 1633046400000, "end_ms": 1638316800000, "candles": 2880},
    {"label": "Recovery_Jan23",     "start_ms": 1672531200000, "end_ms": 1675209600000, "candles": 2880},
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_to_df(raw):
    if not raw:
        return pd.DataFrame()

    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades",
        "taker_buy_base_vol", "taker_buy_quote_vol", "ignore"
    ]

    df = pd.DataFrame(raw)
    df.columns = cols[:df.shape[1]]

    for c in ["open", "high", "low", "close", "volume", "taker_buy_base_vol"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    keep = [
        c for c in
        ["open_time", "open", "high", "low", "close", "volume", "taker_buy_base_vol"]
        if c in df.columns
    ]

    return df[keep].reset_index(drop=True)


session = requests.Session()
session.headers.update({"User-Agent": "Crypto_AI_bot-Phase2D-Reconstructor/1.0"})


def request_json(params):
    last_error = None

    for url in ENDPOINTS:
        for attempt in range(3):
            try:
                r = session.get(url, params=params, timeout=20)

                if r.status_code == 200:
                    return r.json()

                last_error = f"{url} HTTP {r.status_code}: {r.text[:200]}"

            except Exception as e:
                last_error = f"{url}: {type(e).__name__}: {e}"

            time.sleep(1.0 + attempt)

    raise RuntimeError(last_error or "Binance request failed")


def fetch_recent_asof(symbol, interval, limit, anchor_ms):
    all_data = []
    end_time = anchor_ms

    while len(all_data) < limit:
        params = {
            "symbol": symbol,
            "interval": interval,
            "limit": 1000,
            "endTime": end_time,
        }

        batch = request_json(params)

        if not batch:
            break

        all_data = batch + all_data
        end_time = batch[0][0] - 1

        time.sleep(0.15)

        if len(all_data) >= limit:
            break

    return raw_to_df(all_data[-limit:])


def fetch_window(symbol, interval, start_ms, end_ms, max_candles):
    all_data = []
    cursor = start_ms

    while len(all_data) < max_candles and cursor < end_ms:
        batch_limit = min(1000, max_candles - len(all_data))

        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cursor,
            "endTime": end_ms,
            "limit": batch_limit,
        }

        batch = request_json(params)

        if not batch:
            break

        all_data.extend(batch)
        cursor = batch[-1][0] + 1

        time.sleep(0.15)

        if len(batch) < 1000:
            break

    return raw_to_df(all_data[:max_candles])


def add_exact_regime_columns(df):
    df = df.copy()

    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)

    prev_c = c.shift(1)

    tr = pd.concat(
        [
            h - l,
            (h - prev_c).abs(),
            (l - prev_c).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(span=14, adjust=False).mean()
    atr_pct = atr / c * 100

    dm_pos = h.diff().clip(lower=0)
    dm_neg = (-l.diff()).clip(lower=0)

    dm_pos = dm_pos.where(dm_pos > dm_neg, 0)
    dm_neg = dm_neg.where(dm_neg > dm_pos, 0)

    atr14 = tr.ewm(span=14, adjust=False).mean()

    di_pos = (
        100
        * dm_pos.ewm(span=14, adjust=False).mean()
        / atr14.replace(0, np.nan)
    )

    di_neg = (
        100
        * dm_neg.ewm(span=14, adjust=False).mean()
        / atr14.replace(0, np.nan)
    )

    dx = (
        100
        * (di_pos - di_neg).abs()
        / (di_pos + di_neg + 1e-10)
    )

    adx = dx.ewm(span=14, adjust=False).mean()

    out = pd.DataFrame({
        "open_time": df["open_time"].astype("int64"),
        "atr_pct": atr_pct,
        "adx": adx,
    })

    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out.ffill(inplace=True)
    out.fillna(0, inplace=True)

    return out


def split_counts(n):
    test_size = int(n * TEST_SPLIT)
    calib_size = int(n * CALIB_SPLIT)

    test_start = n - test_size
    calib_end = test_start - EMBARGO_BARS
    calib_start = calib_end - calib_size
    train_end = calib_start - EMBARGO_BARS

    if train_end <= 0:
        return {
            "train": n,
            "calib": 0,
            "test": 0,
            "dropped": 0,
        }

    return {
        "train": train_end,
        "calib": calib_end - calib_start,
        "test": test_size,
        "dropped": n - train_end - (calib_end - calib_start) - test_size,
    }


def main():
    model_path = Path(MODEL_FILE)

    if not model_path.exists():
        raise SystemExit(f"ERROR: missing {MODEL_FILE}")

    model_sha = sha256_file(model_path)
    print(f"MODEL SHA256: {model_sha}")

    if model_sha != EXPECTED_MODEL_SHA:
        raise SystemExit("ERROR: production model SHA mismatch")

    pipeline = joblib.load(model_path)
    symbols = list(pipeline["symbols"])

    print(f"SYMBOL COUNT: {len(symbols)}")
    print(f"RECENT ANCHOR: {TRAINED_AT.isoformat()}")
    print()

    training_frames = []
    segment_report = []

    for symbol_index, symbol in enumerate(symbols, start=1):
        print(f"[{symbol_index:02d}/{len(symbols):02d}] {symbol}")

        # Recent segment.
        try:
            recent = fetch_recent_asof(
                symbol,
                "15m",
                RECENT_CANDLES,
                RECENT_ANCHOR_MS,
            )
        except Exception as e:
            raise SystemExit(f"ERROR fetching recent {symbol}: {e}")

        if len(recent) >= MIN_BARS:
            recent_regime = add_exact_regime_columns(recent)
            recent_regime = recent_regime.iloc[:-24].copy()

            counts = split_counts(len(recent_regime))

            training_frames.append(
                recent_regime.iloc[:counts["train"]]
                .assign(symbol=symbol, regime="recent_bull")
            )

            segment_report.append({
                "symbol": symbol,
                "regime": "recent_bull",
                "raw_rows": len(recent),
                "usable_rows": len(recent_regime),
                **counts,
            })

            print(
                f"  recent: raw={len(recent)} usable={len(recent_regime)} "
                f"train={counts['train']} calib={counts['calib']} test={counts['test']}"
            )
        else:
            raise SystemExit(
                f"ERROR: recent segment for {symbol} has only {len(recent)} rows"
            )

        # Historical regime segments.
        for bw in BEAR_WINDOWS:
            try:
                bear = fetch_window(
                    symbol,
                    "15m",
                    bw["start_ms"],
                    bw["end_ms"],
                    bw["candles"],
                )
            except Exception as e:
                raise SystemExit(
                    f"ERROR fetching {symbol}/{bw['label']}: {e}"
                )

            if len(bear) < MIN_BARS:
                segment_report.append({
                    "symbol": symbol,
                    "regime": bw["label"],
                    "raw_rows": len(bear),
                    "usable_rows": 0,
                    "train": 0,
                    "calib": 0,
                    "test": 0,
                    "dropped": 0,
                    "status": "SKIPPED_LT_MIN_BARS",
                })

                print(
                    f"  {bw['label']}: SKIP raw={len(bear)}"
                )
                continue

            bear_regime = add_exact_regime_columns(bear)
            bear_regime = bear_regime.iloc[:-24].copy()

            counts = split_counts(len(bear_regime))

            training_frames.append(
                bear_regime.iloc[:counts["train"]]
                .assign(symbol=symbol, regime=bw["label"])
            )

            segment_report.append({
                "symbol": symbol,
                "regime": bw["label"],
                "raw_rows": len(bear),
                "usable_rows": len(bear_regime),
                **counts,
                "status": "USED",
            })

            print(
                f"  {bw['label']}: raw={len(bear)} usable={len(bear_regime)} "
                f"train={counts['train']} calib={counts['calib']} test={counts['test']}"
            )

    training = pd.concat(training_frames, ignore_index=True)

    total_train = int(sum(x.get("train", 0) for x in segment_report))
    total_calib = int(sum(x.get("calib", 0) for x in segment_report))
    total_test = int(sum(x.get("test", 0) for x in segment_report))
    total_usable = int(sum(x.get("usable_rows", 0) for x in segment_report))

    print()
    print("=" * 72)
    print("RECONSTRUCTION SUMMARY")
    print("=" * 72)
    print(f"symbols                  : {len(symbols)}")
    print(f"usable dataset rows      : {total_usable:,}")
    print(f"reconstructed train rows : {total_train:,}")
    print(f"reconstructed calib rows : {total_calib:,}")
    print(f"reconstructed test rows  : {total_test:,}")
    print()
    print(f"expected train           : {EXPECTED_N_TRAIN:,}")
    print(f"expected calib           : {EXPECTED_N_CALIB:,}")
    print(f"expected test            : {EXPECTED_N_TEST:,}")

    train_match = total_train == EXPECTED_N_TRAIN
    calib_match = total_calib == EXPECTED_N_CALIB
    test_match = total_test == EXPECTED_N_TEST

    print()
    print(f"TRAIN MATCH: {train_match}")
    print(f"CALIB MATCH: {calib_match}")
    print(f"TEST MATCH : {test_match}")

    reference_stats = {
        "atr_pct_q33": float(training["atr_pct"].quantile(1 / 3)),
        "atr_pct_q66": float(training["atr_pct"].quantile(2 / 3)),
        "adx_q33": float(training["adx"].quantile(1 / 3)),
        "adx_q66": float(training["adx"].quantile(2 / 3)),
        "atr_pct_min": float(training["atr_pct"].min()),
        "atr_pct_max": float(training["atr_pct"].max()),
        "adx_min": float(training["adx"].min()),
        "adx_max": float(training["adx"].max()),
        "training_rows": len(training),
    }

    print()
    print("RECONSTRUCTED TRAINING DISTRIBUTION")
    print(f"ATR% Q33 : {reference_stats['atr_pct_q33']:.12f}")
    print(f"ATR% Q66 : {reference_stats['atr_pct_q66']:.12f}")
    print(f"ADX  Q33 : {reference_stats['adx_q33']:.12f}")
    print(f"ADX  Q66 : {reference_stats['adx_q66']:.12f}")

    out_dir = Path("research_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "status": "MATCHED" if (train_match and calib_match and test_match) else "MISMATCH",
        "model_sha256": model_sha,
        "training_commit": "893a79e554029d4a62a0cbeafa17dac2d8ca6257",
        "github_training_run": 32660128586,
        "trained_at": TRAINED_AT.isoformat(),
        "recent_anchor_type": "trained_at",
        "symbols": symbols,
        "expected": {
            "n_train": EXPECTED_N_TRAIN,
            "n_calib": EXPECTED_N_CALIB,
            "n_test": EXPECTED_N_TEST,
        },
        "reconstructed": {
            "n_train": total_train,
            "n_calib": total_calib,
            "n_test": total_test,
            "n_usable": total_usable,
        },
        "reference_stats": reference_stats,
        "segments": segment_report,
    }

    report_path = out_dir / "phase2d_prod_reference_reconstruction.json"

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print()
    print(f"REPORT: {report_path}")

    if train_match and calib_match and test_match:
        candidate_path = out_dir / "phase2d_regime_reference_candidate.json"

        candidate = {
            "reference_type": "RECONSTRUCTED_PRODUCTION_TRAINING_REGIME",
            "status": "CANDIDATE_NOT_FROZEN",
            "model_sha256": model_sha,
            "training_commit": "893a79e554029d4a62a0cbeafa17dac2d8ca6257",
            "github_training_run": 32660128586,
            "trained_at": TRAINED_AT.isoformat(),
            "data_reconstruction_note": (
                "Recent 15m data is anchored at model trained_at because the "
                "original fetch-time logs/raw dataset were not preserved."
            ),
            "quantile_method": "pandas_default_linear",
            "training_rows_verified": total_train,
            "atr_pct_terciles": [
                reference_stats["atr_pct_q33"],
                reference_stats["atr_pct_q66"],
            ],
            "adx_terciles": [
                reference_stats["adx_q33"],
                reference_stats["adx_q66"],
            ],
            "symbols": symbols,
        }

        with candidate_path.open("w", encoding="utf-8") as f:
            json.dump(candidate, f, indent=2)

        print(f"CANDIDATE REFERENCE: {candidate_path}")
        print()
        print("RESULT: Row-accounting matches all three recorded production splits.")
        print("The reference is a candidate only; do NOT freeze it yet.")
    else:
        print()
        print("RESULT: RECONSTRUCTION DID NOT FULLY MATCH.")
        print("No regime reference was frozen or generated as authoritative.")


if __name__ == "__main__":
    main()
