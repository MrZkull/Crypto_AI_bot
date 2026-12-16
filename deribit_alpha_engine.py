"""Stage P-B.4.2: Strictly causal Deribit 1h/4h derivatives feature engine,
fold-isolated unsupervised regime classifier, and conservative triple-barrier labeler.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from feature_schema_registry import DERIBIT_DERIVATIVES_V1_FEATURES


def build_deribit_derivatives_features(
    candles_df: pd.DataFrame,
    funding_df: Optional[pd.DataFrame] = None,
    btc_candles_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build strictly causal Deribit derivatives features for one or more instruments.

    Guarantees:
      - Zero forward lookahead in indicators, funding joins (backward merge_asof), or BTC alignment.
      - Zero-volume flat bars are flagged (`is_zero_volume`) and never produce Inf/NaN explosions.
    """
    required = {"instrument_name", "timestamp_ms", "open", "high", "low", "close", "volume"}
    missing = required - set(candles_df.columns)
    if missing:
        raise ValueError(f"candles_df missing required columns: {sorted(missing)}")

    # Prepare BTC reference series (strictly sorted by timestamp_ms)
    btc_ref = None
    if btc_candles_df is not None and not btc_candles_df.empty:
        b = btc_candles_df[["timestamp_ms", "close"]].sort_values("timestamp_ms").drop_duplicates("timestamp_ms").copy()
        b["btc_close"] = b["close"].astype(float)
        b["btc_ret_1"] = b["btc_close"].pct_change().replace([np.inf, -np.inf], np.nan)
        b["btc_ret_6"] = b["btc_close"].pct_change(6).replace([np.inf, -np.inf], np.nan)
        b["btc_ret_12"] = b["btc_close"].pct_change(12).replace([np.inf, -np.inf], np.nan)
        btc_ref = b[["timestamp_ms", "btc_ret_1", "btc_ret_6", "btc_ret_12"]].reset_index(drop=True)

    funding_by_inst: dict[str, pd.DataFrame] = {}
    if funding_df is not None and not funding_df.empty:
        for inst, grp in funding_df.groupby("instrument_name", sort=False):
            fg = grp[["timestamp_ms", "interest_1h", "interest_8h"]].sort_values("timestamp_ms").drop_duplicates("timestamp_ms").copy()
            fg["interest_1h"] = fg["interest_1h"].astype(float)
            fg["interest_8h"] = fg["interest_8h"].astype(float)
            fg["funding_sum_24h"] = fg["interest_1h"].rolling(24, min_periods=1).sum()
            f_mean = fg["interest_8h"].rolling(72, min_periods=12).mean()
            f_std = fg["interest_8h"].rolling(72, min_periods=12).std().replace(0.0, np.nan)
            fg["funding_zscore_72h"] = ((fg["interest_8h"] - f_mean) / f_std).fillna(0.0).clip(-10.0, 10.0)
            funding_by_inst[str(inst)] = fg.reset_index(drop=True)

    out_frames: list[pd.DataFrame] = []
    for inst, grp in candles_df.groupby("instrument_name", sort=False):
        df = grp.sort_values("timestamp_ms").drop_duplicates("timestamp_ms").reset_index(drop=True).copy()
        c = df["close"].astype(float)
        h = df["high"].astype(float)
        l = df["low"].astype(float)
        v = df["volume"].astype(float)
        safe_c = c.replace(0.0, np.nan)

        df["is_zero_volume"] = (v <= 0.0).astype(int)

        # Returns
        df["ret_1"] = c.pct_change(1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df["ret_3"] = c.pct_change(3).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df["ret_6"] = c.pct_change(6).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df["ret_12"] = c.pct_change(12).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df["ret_24"] = c.pct_change(24).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # Trend EMAs
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        ema50 = c.ewm(span=50, adjust=False).mean()
        ema200 = c.ewm(span=200, min_periods=200, adjust=False).mean()
        df["ema_fast_vs_slow"] = ((ema12 - ema26) / ema26.replace(0.0, np.nan)).fillna(0.0)
        df["price_vs_ema50"] = ((c - ema50) / ema50.replace(0.0, np.nan)).fillna(0.0)
        df["price_vs_ema200"] = ((c - ema200) / ema200.replace(0.0, np.nan)).fillna(0.0)

        # RSI 14
        delta = c.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        df["rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

        # ATR & Normalized MACD
        prev_c = c.shift(1)
        tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.rolling(14, min_periods=14).mean()
        df["atr"] = atr14
        df["atr_pct"] = (atr14 / safe_c).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        macd_line = ema12 - ema26
        macd_sig = macd_line.ewm(span=9, adjust=False).mean()
        df["macd_hist_norm"] = ((macd_line - macd_sig) / safe_c).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # Parkinson range volatility (safe for flat h==l bars)
        hl_ratio = (h / l.replace(0.0, np.nan)).clip(lower=1.0)
        log_hl_sq = np.log(hl_ratio) ** 2
        df["parkinson_vol_20"] = np.sqrt(
            (log_hl_sq.rolling(20, min_periods=5).mean() / (4.0 * np.log(2.0))).clip(lower=0.0)
        ).fillna(0.0)

        # Volume ratio
        vol_sma20 = v.rolling(20, min_periods=5).mean()
        df["vol_ratio_20"] = (v / vol_sma20.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(0.0, 20.0)

        # Bollinger Bands (20)
        sma20 = c.rolling(20, min_periods=5).mean()
        std20 = c.rolling(20, min_periods=5).std().fillna(0.0)
        bb_upper = sma20 + 2.0 * std20
        bb_lower = sma20 - 2.0 * std20
        df["bb_width_20"] = ((bb_upper - bb_lower) / sma20.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        bb_span = (bb_upper - bb_lower).replace(0.0, np.nan)
        df["bb_pos_20"] = ((c - bb_lower) / bb_span).replace([np.inf, -np.inf], np.nan).fillna(0.5).clip(-1.0, 2.0)

        # Cyclical time features
        dt = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
        hour = dt.dt.hour.astype(float)
        dow = dt.dt.dayofweek.astype(float)
        df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
        df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

        # Strictly backward funding merge_asof (zero future leakage)
        fg = funding_by_inst.get(str(inst))
        if fg is not None and not fg.empty:
            merged = pd.merge_asof(
                df[["timestamp_ms"]],
                fg,
                on="timestamp_ms",
                direction="backward",
            )
            df["funding_1h"] = merged["interest_1h"].fillna(0.0).to_numpy()
            df["funding_8h"] = merged["interest_8h"].fillna(0.0).to_numpy()
            df["funding_sum_24h"] = merged["funding_sum_24h"].fillna(0.0).to_numpy()
            df["funding_zscore_72h"] = merged["funding_zscore_72h"].fillna(0.0).to_numpy()
        else:
            df["funding_1h"] = 0.0
            df["funding_8h"] = 0.0
            df["funding_sum_24h"] = 0.0
            df["funding_zscore_72h"] = 0.0

        # Strictly backward BTC relational merge_asof
        if btc_ref is not None and not btc_ref.empty:
            bm = pd.merge_asof(
                df[["timestamp_ms"]],
                btc_ref,
                on="timestamp_ms",
                direction="backward",
            )
            b_r1 = bm["btc_ret_1"].fillna(0.0)
            df["btc_ret_6"] = bm["btc_ret_6"].fillna(0.0).to_numpy()
            df["btc_rel_strength_12"] = (df["ret_12"] - bm["btc_ret_12"].fillna(0.0).to_numpy()).clip(-1.0, 1.0)
            corr = df["ret_1"].rolling(24, min_periods=12).corr(b_r1).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1.0, 1.0)
            cov = df["ret_1"].rolling(24, min_periods=12).cov(b_r1)
            b_var = b_r1.rolling(24, min_periods=12).var().replace(0.0, np.nan)
            beta = (cov / b_var).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(-5.0, 5.0)
            df["btc_corr_24"] = corr.to_numpy()
            df["btc_beta_24"] = beta.to_numpy()
        else:
            df["btc_ret_6"] = 0.0
            df["btc_rel_strength_12"] = 0.0
            df["btc_corr_24"] = 0.0
            df["btc_beta_24"] = 1.0

        out_frames.append(df)

    if not out_frames:
        return candles_df.copy()
    result = pd.concat(out_frames, ignore_index=True)
    # Guarantee finite values for all schema features
    for col in DERIBIT_DERIVATIVES_V1_FEATURES:
        result[col] = result[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return result


class FoldIsolatedRegimeModel:
    """Unsupervised volatility/trend regime classifier fit strictly on training fold data."""

    def __init__(self) -> None:
        self.vol_q33_: float = 0.0
        self.vol_q66_: float = 0.0
        self.vol_q95_: float = 0.0
        self.fitted_: bool = False

    def fit(self, df_train: pd.DataFrame) -> "FoldIsolatedRegimeModel":
        atr = df_train["atr_pct"].replace([np.inf, -np.inf], np.nan).dropna()
        if atr.empty:
            raise ValueError("Cannot fit regime model on empty atr_pct")
        self.vol_q33_ = float(atr.quantile(0.33))
        self.vol_q66_ = float(atr.quantile(0.66))
        self.vol_q95_ = float(atr.quantile(0.95))
        self.fitted_ = True
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        if not self.fitted_:
            raise RuntimeError("FoldIsolatedRegimeModel must be fit before predict")
        atr = df["atr_pct"].to_numpy(dtype=float)
        trend_abs = np.abs(df["ema_fast_vs_slow"].to_numpy(dtype=float))
        labels = np.where(
            atr >= self.vol_q95_,
            "EXTREME_WHIPSAW",
            np.where(
                atr < self.vol_q33_,
                "LOW_VOL_RANGE",
                np.where(
                    (atr >= self.vol_q66_) & (trend_abs >= 0.002),
                    "HIGH_VOL_EXPANSION",
                    "TREND_NORMAL",
                ),
            ),
        )
        return pd.Series(labels, index=df.index, name="regime")


def generate_baseline_directional_signals(df: pd.DataFrame) -> np.ndarray:
    """Deterministic causal trend+momentum primary signal (+1 BUY, -1 SELL, 0 FLAT)."""
    ema_diff = df["ema_fast_vs_slow"].to_numpy(dtype=float)
    p_ema50 = df["price_vs_ema50"].to_numpy(dtype=float)
    rsi = df["rsi_14"].to_numpy(dtype=float)
    atr_pct = df["atr_pct"].to_numpy(dtype=float)
    zero_vol = df["is_zero_volume"].to_numpy(dtype=int)

    long_cond = (ema_diff > 0.001) & (p_ema50 > 0.0) & (rsi >= 50.0) & (rsi <= 74.0) & (atr_pct > 0.0) & (zero_vol == 0)
    short_cond = (ema_diff < -0.001) & (p_ema50 < 0.0) & (rsi <= 50.0) & (rsi >= 26.0) & (atr_pct > 0.0) & (zero_vol == 0)
    return np.where(long_cond, 1, np.where(short_cond, -1, 0))


def apply_cost_adjusted_triple_barrier(
    df: pd.DataFrame,
    side_signals: np.ndarray,
    *,
    horizon_bars: int = 12,
    tp_atr_mult: float = 2.5,
    sl_atr_mult: float = 1.25,
    round_trip_cost_bps: float = 21.0,
    bar_hours: float = 1.0,
) -> pd.DataFrame:
    """Strictly causal triple-barrier simulator (enters at bar t+1 open, SL wins intra-bar ties).

    Deducts exact round-trip fees/slippage plus signed hourly funding over bars held.
    """
    n = len(df)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    atrs = df["atr"].to_numpy(dtype=float)
    fund1h = df["funding_1h"].to_numpy(dtype=float) if "funding_1h" in df.columns else np.zeros(n, dtype=float)
    ts_arr = df["timestamp_ms"].to_numpy(dtype=np.int64)
    inst_arr = df["instrument_name"].astype(str).to_numpy()

    rt_cost_frac = float(round_trip_cost_bps) / 10000.0
    rows = []

    for i in range(n - 1):
        side = int(side_signals[i])
        if side == 0:
            continue
        atr_val = atrs[i]
        entry = opens[i + 1]
        if not np.isfinite(atr_val) or atr_val <= 0.0 or not np.isfinite(entry) or entry <= 0.0:
            continue
        if inst_arr[i] != inst_arr[i + 1]:
            continue

        if side == 1:
            tp_px = entry + tp_atr_mult * atr_val
            sl_px = entry - sl_atr_mult * atr_val
        else:
            tp_px = entry - tp_atr_mult * atr_val
            sl_px = entry + sl_atr_mult * atr_val

        end_k = min(n - 1, i + horizon_bars)
        exit_px = closes[i + 1]
        exit_reason = "TIME"
        bars_held = 0
        cum_funding_cost = 0.0

        for k in range(i + 1, end_k + 1):
            if inst_arr[k] != inst_arr[i]:
                break
            bars_held += 1
            # BUY pays positive funding; SELL receives positive funding
            cum_funding_cost += float(fund1h[k]) * bar_hours * (1.0 if side == 1 else -1.0)
            if side == 1:
                sl_hit = lows[k] <= sl_px
                tp_hit = highs[k] >= tp_px
            else:
                sl_hit = highs[k] >= sl_px
                tp_hit = lows[k] <= tp_px

            # Conservative tie-break: SL always wins if both touched in the same bar
            if sl_hit:
                exit_px = sl_px
                exit_reason = "SL"
                break
            if tp_hit:
                exit_px = tp_px
                exit_reason = "TP"
                break
            exit_px = closes[k]

        if bars_held == 0:
            continue

        gross_ret = ((exit_px - entry) / entry) * (1.0 if side == 1 else -1.0)
        net_ret = gross_ret - rt_cost_frac - cum_funding_cost
        rows.append({
            "signal_idx": i,
            "timestamp_ms": int(ts_arr[i]),
            "instrument_name": inst_arr[i],
            "side": side,
            "entry_price": entry,
            "exit_price": exit_px,
            "exit_reason": exit_reason,
            "bars_held": bars_held,
            "gross_ret": gross_ret,
            "funding_drag": cum_funding_cost,
            "cost_drag": rt_cost_frac,
            "net_ret": net_ret,
            "meta_label": 1 if net_ret > 0.0 else 0,
        })

    return pd.DataFrame(rows)
