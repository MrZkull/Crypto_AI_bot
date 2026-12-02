import json
from pathlib import Path

import numpy as np
import pandas as pd
import ta

TRAINED_AT = pd.Timestamp(
    "2026-08-23T19:30:12.136077Z"
)
TRAINED_AT_MS = int(
    TRAINED_AT.timestamp() * 1000
)

TEST_SPLIT = 0.20
CALIB_SPLIT = 0.15
EMBARGO_BARS = 24

MODEL_FILE = Path("pro_crypto_ai_model.pkl")
DATA_DIR = Path("data/historical")

BEAR_WINDOWS = [
    ("LUNA_crash_May22",   1651708800000, 1653004800000, 1440),
    ("FTX_collapse_Nov22", 1667779200000, 1669075200000, 1440),
    ("Bear_trend_Jun22",   1654819200000, 1657411200000, 2880),
    ("Aug2023_dip",        1690848000000, 1692057600000, 1440),
    ("Apr2024_halving",    1713225600000, 1714435200000, 1440),
    ("Bull_peak_Oct21",    1633046400000, 1638316800000, 2880),
    ("Recovery_Jan23",     1672531200000, 1675209600000, 2880),
]

import joblib

model = joblib.load(MODEL_FILE)
symbols = list(model["symbols"])

print("=" * 78)
print("PHASE 2D PRODUCTION TRAINING-ERA RECONSTRUCTION")
print("=" * 78)
print(f"Model trained_at : {model.get('trained_at')}")
print(f"Symbols          : {len(symbols)}")
print(f"Training cutoff  : {TRAINED_AT.isoformat()}")
print()

segments = []
missing = []
coverage = []

def add_indicators_15m(df):
    df = df.copy()

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    h = df["high"]
    l = df["low"]
    c = df["close"]

    df["atr"] = ta.volatility.average_true_range(
        h,
        l,
        c,
        window=14,
    )

    df["atr_pct"] = (
        df["atr"] / c
    )

    df["adx"] = ta.trend.adx(
        h,
        l,
        c,
        window=14,
    )

    return df


for symbol in symbols:
    path = (
        DATA_DIR
        / f"{symbol}_15m.parquet"
    )

    if not path.exists():
        missing.append(symbol)
        continue

    df = pd.read_parquet(path)

    required = {
        "open_time",
        "high",
        "low",
        "close",
    }

    if not required.issubset(df.columns):
        print(
            f"INVALID {symbol}: "
            f"missing {sorted(required - set(df.columns))}"
        )
        missing.append(symbol)
        continue

    df["open_time"] = pd.to_numeric(
        df["open_time"],
        errors="coerce",
    )

    df = (
        df[
            np.isfinite(df["open_time"])
        ]
        .sort_values("open_time")
        .reset_index(drop=True)
    )

    # ----------------------------------------------------------
    # Recent-bull segment: last 5000 15m candles available at
    # the production model training timestamp.
    # ----------------------------------------------------------
    recent = df[
        df["open_time"] <= TRAINED_AT_MS
    ].tail(5000).copy()

    if len(recent) < 100:
        print(
            f"INSUFFICIENT recent data: "
            f"{symbol} n={len(recent)}"
        )
        missing.append(symbol)
        continue

    recent = add_indicators_15m(recent)
    recent = recent.iloc[:-24].copy()
    recent["symbol"] = symbol
    recent["regime"] = "recent_bull"
    segments.append(recent)

    coverage.append(
        (
            symbol,
            "recent_bull",
            len(recent),
            int(recent["open_time"].min()),
            int(recent["open_time"].max()),
        )
    )

    # ----------------------------------------------------------
    # Fixed bear-regime segments from the 893-era training code.
    # ----------------------------------------------------------
    for label, start_ms, end_ms, candles in BEAR_WINDOWS:
        seg = df[
            (df["open_time"] >= start_ms)
            & (df["open_time"] < end_ms)
        ].head(candles).copy()

        if len(seg) < 100:
            print(
                f"SKIP {symbol}/{label}: "
                f"n={len(seg)}"
            )
            continue

        seg = add_indicators_15m(seg)
        seg = seg.iloc[:-24].copy()
        seg["symbol"] = symbol
        seg["regime"] = label
        segments.append(seg)

        coverage.append(
            (
                symbol,
                label,
                len(seg),
                int(seg["open_time"].min()),
                int(seg["open_time"].max()),
            )
        )

if missing:
    print()
    print(
        "MISSING / INVALID SYMBOLS:",
        ", ".join(sorted(set(missing))),
    )

if not segments:
    raise SystemExit(
        "No training segments reconstructed."
    )

ds = pd.concat(
    segments,
    ignore_index=True,
)

# --------------------------------------------------------------
# Reproduce train/calibration/test splitting exactly as the
# Aug-23-era train_model.py did: per (symbol, regime).
# --------------------------------------------------------------
train_parts = []

for (symbol, regime), grp in ds.groupby(
    ["symbol", "regime"],
    sort=False,
):
    grp = (
        grp.sort_values("open_time")
        .reset_index(drop=True)
    )

    n_r = len(grp)

    test_size_r = int(
        n_r * TEST_SPLIT
    )

    calib_size_r = int(
        n_r * CALIB_SPLIT
    )

    test_start_r = (
        n_r - test_size_r
    )

    calib_end_r = (
        test_start_r
        - EMBARGO_BARS
    )

    calib_start_r = (
        calib_end_r
        - calib_size_r
    )

    train_end_r = (
        calib_start_r
        - EMBARGO_BARS
    )

    if train_end_r <= 0:
        train_parts.append(grp)
    else:
        train_parts.append(
            grp.iloc[:train_end_r]
        )

train_df = pd.concat(
    train_parts,
    ignore_index=True,
)

atr = pd.to_numeric(
    train_df["atr_pct"],
    errors="coerce",
)

adx = pd.to_numeric(
    train_df["adx"],
    errors="coerce",
)

atr = atr.replace(
    [np.inf, -np.inf],
    np.nan,
).dropna()

adx = adx.replace(
    [np.inf, -np.inf],
    np.nan,
).dropna()

atr_q = atr.quantile(
    [1 / 3, 2 / 3]
)

adx_q = adx.quantile(
    [1 / 3, 2 / 3]
)

print()
print("=" * 78)
print("RECONSTRUCTION RESULTS")
print("=" * 78)

print(
    f"Reconstructed full dataset rows : {len(ds):,}"
)

print(
    f"Reconstructed training rows     : {len(train_df):,}"
)

print(
    f"Recorded Aug-23 training rows   : 266,803"
)

print(
    f"Training-row difference          : "
    f"{len(train_df) - 266803:+,}"
)

print()
print(
    "ATR% terciles:"
)
print(
    f"  LOW/MID cutoff  = {atr_q.iloc[0]:.10f}"
)
print(
    f"  MID/HIGH cutoff = {atr_q.iloc[1]:.10f}"
)

print()
print(
    "ADX terciles (diagnostic only):"
)
print(
    f"  LOW/MID cutoff  = {adx_q.iloc[0]:.10f}"
)
print(
    f"  MID/HIGH cutoff = {adx_q.iloc[1]:.10f}"
)

print()
print(
    f"ATR% observations = {len(atr):,}"
)
print(
    f"ADX observations  = {len(adx):,}"
)

print()
print(
    "Training date range:"
)
print(
    pd.to_datetime(
        train_df["open_time"],
        unit="ms",
        utc=True,
    ).agg(["min", "max"])
)

print()
print(
    f"Missing/invalid symbols = "
    f"{len(set(missing))}"
)

print()
print(
    "Result: DO NOT FREEZE THE REFERENCE YET."
)
print(
    "Use the row-count comparison first. A near/exact match "
    "supports the reconstruction; a material mismatch means "
    "the training-era source cannot yet be reproduced exactly."
)
