#!/usr/bin/env python3
"""Verify configured zero-cost A01 LLM API keys & exact active model slugs end-to-end."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from a01_llm_shadow import (
    DEFAULT_FREE_MODEL_REGISTRY,
    available_free_models,
    build_blinded_candidate_packet,
    call_free_llm_model,
    fetch_provider_free_model_ids,
)


def verify_all_free_apis() -> dict[str, Any]:
    sample_cand = {
        "side": "BUY",
        "entry_price": 100.0,
        "atr": 2.0,
        "atr_pct": 0.02,
        "breakout_exceedance_atr": 0.65,
        "dist_ema200_atr": 1.4,
        "btc_dist_ema200_atr": 0.9,
        "funding_z72h": 0.1,
        "vol_ratio_30d": 1.35,
        "recent_bars": [
            {"open": 99.0, "high": 101.0, "low": 98.5, "close": 100.0, "volume": 1000.0}
            for _ in range(6)
        ],
    }
    pkt = build_blinded_candidate_packet(sample_cand, asset_index=1)

    key_status = {
        "GEMINI_API_KEY": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "GROQ_API_KEY": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "OPENROUTER_API_KEY": bool(os.getenv("OPENROUTER_API_KEY", "").strip()),
    }

    catalogs: dict[str, list[str]] = {}
    for prov in ("gemini", "groq", "openrouter"):
        try:
            catalogs[prov] = fetch_provider_free_model_ids(prov)[:25]
        except Exception as exc:
            catalogs[prov] = [f"ERROR:{type(exc).__name__}:{str(exc)[:140]}"]

    models = available_free_models(DEFAULT_FREE_MODEL_REGISTRY)
    results: list[dict[str, Any]] = []
    for spec in models:
        try:
            out = call_free_llm_model(spec, pkt)
            results.append({
                "model_key": spec.model_key,
                "provider": spec.provider,
                "model_id": spec.model_id,
                "family": spec.family,
                "status": "OK",
                "p_win": out["p_win"],
                "action": out["action"],
                "latency_ms": out["latency_ms"],
                "cost_usd": out["cost_usd"],
            })
        except Exception as exc:
            results.append({
                "model_key": spec.model_key,
                "provider": spec.provider,
                "model_id": spec.model_id,
                "family": spec.family,
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            })

    ok_cnt = sum(1 for r in results if r["status"] == "OK")
    return {
        "keys_present": key_status,
        "tested_count": len(results),
        "ok_count": ok_cnt,
        "results": results,
        "live_catalog_sample": catalogs,
    }


def main() -> int:
    rep = verify_all_free_apis()
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok_count"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
