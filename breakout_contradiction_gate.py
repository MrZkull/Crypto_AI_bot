"""
FinAbstain-Style Dialectical Contradiction Gate for 4H Breakout Candidates (Phase 5).

Invoked exclusively on active F09 breakout candidate bars so zero latency is added
to idle scans. Evaluates bull breakout momentum against cross-venue bear/crowding
contradictions (Deribit 25d skew, IV term-structure backwardation, Hyperliquid funding
crowding, Polymarket macro shock, and mainnet-testnet basis drift), optionally blended
with an LLM Bull-vs-Bear contradiction critic.

Maps composite uncertainty U in [0, 1] to concrete risk actions:
  - U >= abstain_threshold (default 0.70): ABSTAIN (size_multiplier = 0.0)
  - scale_threshold <= U < abstain_threshold (default 0.35): SCALE_SIZE (size_multiplier = 1 - U)
  - U < scale_threshold: FULL_SIZE (size_multiplier = 1.0)
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ContradictionVerdict:
    action: str  # "FULL_SIZE" | "SCALE_SIZE" | "ABSTAIN"
    size_multiplier: float
    uncertainty_u: float
    bull_score: float
    bear_contradiction_score: float
    reasons: tuple[str, ...]
    critic_source: str


def _optional_llm_contradiction_score(context: Mapping[str, Any], api_key: str) -> float | None:
    if not api_key:
        return None
    model = os.getenv("GEMINI_CONTRADICTION_MODEL", "gemini-3.5-flash-lite").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={urllib.parse.quote(api_key)}"
    prompt = (
        "You are a dialectical risk critic evaluating a 4H crypto perpetual breakout.\n"
        "Compare bull breakout strength against cross-venue bear/crowding contradictions.\n"
        'Return ONLY JSON: {"contradiction_u": 0.0}\n'
        "where contradiction_u is in [0.0, 1.0] (0=clean consensus, 1=extreme contradiction).\n"
        f"CONTEXT:\n{json.dumps(dict(context), default=str)}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            parsed = json.loads(body["candidates"][0]["content"]["parts"][0]["text"])
            val = float(parsed["contradiction_u"])
            return min(1.0, max(0.0, val))
    except Exception:
        return None


def evaluate_breakout_contradiction(
    *,
    side: str,
    breakout_strength_atr: float,
    alt_features: Mapping[str, float] | None = None,
    basis_drift_pct: float = 0.0,
    abstain_threshold: float = 0.70,
    scale_threshold: float = 0.35,
    use_llm_critic: bool = False,
) -> ContradictionVerdict:
    """Compute composite uncertainty U and position size multiplier for a breakout bar."""
    feats = dict(alt_features or {})
    is_long = str(side).upper() == "BUY"
    reasons: list[str] = []

    bull_score = min(1.0, max(0.0, float(breakout_strength_atr) / 2.0))
    bear_penalties = 0.0

    rr25 = feats.get("btc_rr25_7d")
    if isinstance(rr25, (int, float)):
        if is_long and rr25 < -3.0:
            pen = min(0.35, abs(rr25 + 3.0) * 0.06)
            bear_penalties += pen
            reasons.append(f"PUT_SKEW_CONTRADICTION(rr25={rr25:.2f})")
        elif (not is_long) and rr25 > 3.0:
            pen = min(0.35, abs(rr25 - 3.0) * 0.06)
            bear_penalties += pen
            reasons.append(f"CALL_SKEW_CONTRADICTION(rr25={rr25:.2f})")

    term_slope = feats.get("btc_iv_term_slope_7d_30d")
    if isinstance(term_slope, (int, float)) and term_slope > 2.5:
        pen = min(0.35, (term_slope - 2.5) * 0.07)
        bear_penalties += pen
        reasons.append(f"IV_TERM_BACKWARDATION(slope={term_slope:.2f})")

    hl_funding = feats.get("hl_btc_funding")
    if isinstance(hl_funding, (int, float)):
        if is_long and hl_funding > 0.0003:
            pen = min(0.30, (hl_funding - 0.0003) * 400.0)
            bear_penalties += pen
            reasons.append(f"CROWDED_LONG_FUNDING({hl_funding:.5f})")
        elif (not is_long) and hl_funding < -0.0003:
            pen = min(0.30, (abs(hl_funding) - 0.0003) * 400.0)
            bear_penalties += pen
            reasons.append(f"CROWDED_SHORT_FUNDING({hl_funding:.5f})")

    pm_macro = feats.get("polymarket_macro_conviction")
    if isinstance(pm_macro, (int, float)) and pm_macro > 0.65:
        pen = min(0.25, (pm_macro - 0.65) * 0.7)
        bear_penalties += pen
        reasons.append(f"POLYMARKET_MACRO_SHOCK({pm_macro:.2f})")

    if abs(float(basis_drift_pct)) > 0.005:
        pen = min(0.25, (abs(float(basis_drift_pct)) - 0.005) * 25.0)
        bear_penalties += pen
        reasons.append(f"BASIS_DRIFT({basis_drift_pct:.4f})")

    det_u = min(1.0, max(0.0, bear_penalties * (1.15 - 0.30 * bull_score)))
    critic_source = "deterministic_cross_venue"
    u = det_u

    if use_llm_critic:
        llm_u = _optional_llm_contradiction_score(
            {
                "side": side,
                "breakout_strength_atr": breakout_strength_atr,
                "alt_features": feats,
                "basis_drift_pct": basis_drift_pct,
                "deterministic_u": round(det_u, 4),
            },
            os.getenv("GEMINI_API_KEY", "").strip(),
        )
        if llm_u is not None:
            u = 0.65 * det_u + 0.35 * llm_u
            critic_source = "hybrid_deterministic_plus_llm"

    u = round(min(1.0, max(0.0, u)), 4)
    if u >= abstain_threshold:
        return ContradictionVerdict(
            action="ABSTAIN",
            size_multiplier=0.0,
            uncertainty_u=u,
            bull_score=round(bull_score, 4),
            bear_contradiction_score=round(min(1.0, bear_penalties), 4),
            reasons=tuple(reasons) or ("HIGH_UNCERTAINTY_ABSTAIN",),
            critic_source=critic_source,
        )
    if u >= scale_threshold:
        return ContradictionVerdict(
            action="SCALE_SIZE",
            size_multiplier=round(max(0.10, 1.0 - u), 4),
            uncertainty_u=u,
            bull_score=round(bull_score, 4),
            bear_contradiction_score=round(min(1.0, bear_penalties), 4),
            reasons=tuple(reasons) or ("MODERATE_CONTRADICTION_SCALE",),
            critic_source=critic_source,
        )
    return ContradictionVerdict(
        action="FULL_SIZE",
        size_multiplier=1.0,
        uncertainty_u=u,
        bull_score=round(bull_score, 4),
        bear_contradiction_score=round(min(1.0, bear_penalties), 4),
        reasons=tuple(reasons) or ("CONSENSUS_CLEAR",),
        critic_source=critic_source,
    )
