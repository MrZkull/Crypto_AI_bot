"""Stage P-A5: Versioned feature schema & unit contracts (Legacy 35 vs Canonical 33 vs Deribit Derivatives v1)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from feature_engineering import ALL_FEATURES as CANONICAL_33_FEATURES
from legacy_production_features import LOCKED_PRODUCTION_SELECTED_FEATURES


class FeatureSchemaError(ValueError):
    """Raised when a feature frame violates its declared schema or unit contract."""


@dataclass(frozen=True)
class FeatureSchemaContract:
    name: str
    version: str
    atr_pct_unit: str  # "FRACTION" (e.g., 0.0065) or "PERCENT_POINTS" (e.g., 0.65)
    features: tuple[str, ...]
    description: str

    @property
    def contract_sha256(self) -> str:
        payload = json.dumps({
            "name": self.name,
            "version": self.version,
            "atr_pct_unit": self.atr_pct_unit,
            "features": list(self.features),
        }, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


DERIBIT_DERIVATIVES_V1_FEATURES: tuple[str, ...] = (
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_12",
    "ret_24",
    "ema_fast_vs_slow",
    "price_vs_ema50",
    "price_vs_ema200",
    "rsi_14",
    "macd_hist_norm",
    "atr_pct",
    "parkinson_vol_20",
    "vol_ratio_20",
    "bb_width_20",
    "bb_pos_20",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "funding_1h",
    "funding_8h",
    "funding_sum_24h",
    "funding_zscore_72h",
    "btc_ret_6",
    "btc_rel_strength_12",
    "btc_corr_24",
    "btc_beta_24",
)

SCHEMA_REGISTRY: dict[str, FeatureSchemaContract] = {
    "LEGACY_PROD_V2_35": FeatureSchemaContract(
        name="LEGACY_PROD_V2_35",
        version="2.0.0",
        atr_pct_unit="PERCENT_POINTS",
        features=tuple(LOCKED_PRODUCTION_SELECTED_FEATURES),
        description="Frozen legacy 35-feature production contract (percentage-point atr_pct).",
    ),
    "CANONICAL_V1_33": FeatureSchemaContract(
        name="CANONICAL_V1_33",
        version="1.0.0",
        atr_pct_unit="FRACTION",
        features=tuple(CANONICAL_33_FEATURES),
        description="Canonical 33-feature contract (fractional atr_pct).",
    ),
    "DERIBIT_DERIVATIVES_V1": FeatureSchemaContract(
        name="DERIBIT_DERIVATIVES_V1",
        version="1.0.0",
        atr_pct_unit="FRACTION",
        features=DERIBIT_DERIVATIVES_V1_FEATURES,
        description="Causal Deribit 1h/4h derivatives contract with hourly funding and BTC relational features.",
    ),
}


def get_schema_contract(name: str) -> FeatureSchemaContract:
    key = str(name or "").strip().upper()
    if key not in SCHEMA_REGISTRY:
        raise FeatureSchemaError(f"Unknown feature schema contract: {name!r}")
    return SCHEMA_REGISTRY[key]


def validate_feature_frame(
    df: pd.DataFrame,
    contract: FeatureSchemaContract,
    *,
    check_tail_rows: int = 1,
) -> dict:
    """Fail-closed validation of feature columns, finiteness, and atr_pct unit scale."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise FeatureSchemaError("Feature frame is empty or not a DataFrame")
    missing = [col for col in contract.features if col not in df.columns]
    if missing:
        raise FeatureSchemaError(f"Missing required features for {contract.name}: {missing[:8]}")

    tail_n = max(1, min(int(check_tail_rows), len(df)))
    tail = df.iloc[-tail_n:][list(contract.features)]
    arr = tail.to_numpy(dtype=float, copy=False)
    if not np.isfinite(arr).all():
        raise FeatureSchemaError(f"Non-finite (NaN/Inf) values detected in last {tail_n} row(s) of {contract.name}")

    if "atr_pct" in contract.features:
        atr_vals = df["atr_pct"].dropna().to_numpy(dtype=float)
        if atr_vals.size > 0:
            if (atr_vals < 0).any():
                raise FeatureSchemaError("Negative atr_pct values detected")
            median_atr = float(np.median(atr_vals))
            if contract.atr_pct_unit == "FRACTION" and median_atr > 0.25:
                raise FeatureSchemaError(
                    f"Unit mismatch for {contract.name}: median atr_pct={median_atr:.4f} looks like PERCENT_POINTS, expected FRACTION"
                )
            if contract.atr_pct_unit == "PERCENT_POINTS" and 0.0 < median_atr < 0.05:
                raise FeatureSchemaError(
                    f"Unit mismatch for {contract.name}: median atr_pct={median_atr:.6f} looks like FRACTION, expected PERCENT_POINTS"
                )

    return {
        "contract": contract.name,
        "version": contract.version,
        "contract_sha256": contract.contract_sha256,
        "feature_count": len(contract.features),
        "rows_checked": len(df),
        "valid": True,
    }
