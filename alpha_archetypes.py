"""Stage P-B.4.2 / P-D: Strictly causal, low-frequency Deribit derivatives alpha archetypes.

Every archetype uses only information available at or before bar `t` close
(entry occurs at bar `t+1` open) and skips zero-volume flat bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_archetype_auxiliary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal Donchian, BB-squeeze, and same-timestamp cross-sectional ranks."""
    out_frames: list[pd.DataFrame] = []
    for _, grp in df.groupby("instrument_name", sort=False):
        g = grp.sort_values("timestamp_ms").reset_index(drop=True).copy()
        h = g["high"].astype(float)
        l = g["low"].astype(float)
        # Prior 20-bar high/low (shifted by 1 so bar t breakout compares close[t] vs prior 20 bars)
        g["donchian_high_20"] = h.rolling(20, min_periods=20).max().shift(1)
        g["donchian_low_20"] = l.rolling(20, min_periods=20).min().shift(1)
        g["bb_width_pct_rank_100"] = (
            g["bb_width_20"]
            .rolling(100, min_periods=30)
            .rank(pct=True)
            .fillna(0.5)
        )
        out_frames.append(g)

    full = pd.concat(out_frames, ignore_index=True)

    # Strictly same-timestamp cross-sectional rank (zero future leakage)
    counts = full.groupby("timestamp_ms")["ret_12"].transform("count")
    full["cs_active_count"] = counts.fillna(0).astype(int)
    full["cs_ret12_rank"] = (
        full.groupby("timestamp_ms")["ret_12"]
        .rank(pct=True, method="average")
        .fillna(0.5)
    )
    return full


def signal_funding_extreme_fade(df: pd.DataFrame) -> np.ndarray:
    """Fade overcrowded perpetual funding extremes with momentum exhaustion (earns funding)."""
    fz = df["funding_zscore_72h"].to_numpy(dtype=float)
    f8 = df["funding_8h"].to_numpy(dtype=float)
    rsi = df["rsi_14"].to_numpy(dtype=float)
    bb = df["bb_pos_20"].to_numpy(dtype=float)
    atr_pct = df["atr_pct"].to_numpy(dtype=float)
    zv = df["is_zero_volume"].to_numpy(dtype=int)

    valid = (atr_pct > 0.0020) & (zv == 0)
    # Short crowded longs paying high positive funding into overbought stretch
    short_cond = valid & (fz >= 2.0) & (f8 >= 0.00025) & (rsi >= 64.0) & (bb >= 0.85)
    # Long crowded shorts paying negative funding into oversold stretch
    long_cond = valid & (fz <= -2.0) & (f8 <= -0.00025) & (rsi <= 36.0) & (bb <= 0.15)
    return np.where(long_cond, 1, np.where(short_cond, -1, 0))


def signal_vol_squeeze_breakout(df: pd.DataFrame) -> np.ndarray:
    """Donchian 20-bar breakout emerging from Bollinger volatility compression with volume."""
    c = df["close"].to_numpy(dtype=float)
    dh = df["donchian_high_20"].to_numpy(dtype=float)
    dl = df["donchian_low_20"].to_numpy(dtype=float)
    bb_rk = df["bb_width_pct_rank_100"].to_numpy(dtype=float)
    vr = df["vol_ratio_20"].to_numpy(dtype=float)
    p200 = df["price_vs_ema200"].to_numpy(dtype=float)
    atr_pct = df["atr_pct"].to_numpy(dtype=float)
    zv = df["is_zero_volume"].to_numpy(dtype=int)

    valid = np.isfinite(dh) & np.isfinite(dl) & (atr_pct > 0.0020) & (zv == 0) & (bb_rk <= 0.45) & (vr >= 1.4)
    long_cond = valid & (c > dh) & (p200 > 0.0)
    short_cond = valid & (c < dl) & (p200 < 0.0)
    return np.where(long_cond, 1, np.where(short_cond, -1, 0))


def signal_cross_sectional_momentum(df: pd.DataFrame) -> np.ndarray:
    """Trade top/bottom 10% cross-sectional leaders aligned with trend and non-crowded funding."""
    rk = df["cs_ret12_rank"].to_numpy(dtype=float)
    cnt = df["cs_active_count"].to_numpy(dtype=int)
    ema_fs = df["ema_fast_vs_slow"].to_numpy(dtype=float)
    fz = df["funding_zscore_72h"].to_numpy(dtype=float)
    btc_r6 = df["btc_ret_6"].to_numpy(dtype=float)
    atr_pct = df["atr_pct"].to_numpy(dtype=float)
    zv = df["is_zero_volume"].to_numpy(dtype=int)

    valid = (cnt >= 6) & (atr_pct > 0.0025) & (zv == 0)
    long_cond = valid & (rk >= 0.90) & (ema_fs > 0.002) & (btc_r6 > 0.0) & (fz < 2.0)
    short_cond = valid & (rk <= 0.10) & (ema_fs < -0.002) & (btc_r6 < 0.0) & (fz > -2.0)
    return np.where(long_cond, 1, np.where(short_cond, -1, 0))


def signal_pullback_trend_continuation(df: pd.DataFrame) -> np.ndarray:
    """Enter established EMA50/200 trends only on counter-trend pullbacks (avoids chasing)."""
    p50 = df["price_vs_ema50"].to_numpy(dtype=float)
    p200 = df["price_vs_ema200"].to_numpy(dtype=float)
    ema_fs = df["ema_fast_vs_slow"].to_numpy(dtype=float)
    rsi = df["rsi_14"].to_numpy(dtype=float)
    bb = df["bb_pos_20"].to_numpy(dtype=float)
    fz = df["funding_zscore_72h"].to_numpy(dtype=float)
    atr_pct = df["atr_pct"].to_numpy(dtype=float)
    zv = df["is_zero_volume"].to_numpy(dtype=int)

    valid = (atr_pct > 0.0025) & (zv == 0)
    # Uptrend pullback into lower band / oversold RSI without extreme long crowding
    long_cond = valid & (p200 > 0.01) & (ema_fs > 0.0) & (p50 <= 0.005) & (rsi <= 42.0) & (bb <= 0.25) & (fz < 1.8)
    # Downtrend rally into upper band / overbought RSI without extreme short crowding
    short_cond = valid & (p200 < -0.01) & (ema_fs < 0.0) & (p50 >= -0.005) & (rsi >= 58.0) & (bb >= 0.75) & (fz > -1.8)
    return np.where(long_cond, 1, np.where(short_cond, -1, 0))


ARCHETYPE_REGISTRY = {
    "FUNDING_EXTREME_FADE": signal_funding_extreme_fade,
    "VOL_SQUEEZE_BREAKOUT": signal_vol_squeeze_breakout,
    "CROSS_SECTIONAL_MOMENTUM": signal_cross_sectional_momentum,
    "PULLBACK_TREND_CONTINUATION": signal_pullback_trend_continuation,
}
