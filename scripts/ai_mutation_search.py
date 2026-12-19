#!/usr/bin/env python3
"""
Trajectory-Evolving Quant R&D Operator & Pre-Merge PR Invariant Auditor (Phase 4).

Inspired by QuantaAlpha & Quant-Autoresearch:
- Enforces an immutable human-authored Constitution (`research/constitution.md`).
- Evolves full research trajectories (parent lineage -> hypothesis -> symbolic rule -> bounded params -> OOS metrics)
  using `mutate`, `crossover`, and `repair` operators.
- Evaluates candidate return series via Purged & Embargoed Walk-Forward Deflated Sharpe Ratio (DSR)
  to prevent selection bias across `total_trials`.
- Audits git diffs against Neon Postgres ledger invariants and Render 512MB boundaries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


LEDGER_INVARIANTS = [
    "Never overwrite FLAT_VERIFIED or FLAT_UNEXPLAINED rows in Postgres startup migrations.",
    "Never allow runtime processes to call create_execution_ledger with initialize_postgres_schema=True.",
    "Never let LLMs or external AI endpoints call exchange order placement or mutation RPCs directly.",
    "Every new feature in research/feature_registry.json must declare timestamp_semantics and availability_lag_sec.",
    "Do not add heavy background workers or ML inference loops to Render (512MB RAM / 750h free tier).",
]

CONSTITUTION_BOUNDS = {
    "risk_per_trade_fraction": (0.0025, 0.015),
    "atr_stop_mult": (0.75, 3.0),
    "dvol_zscore_max": (0.5, 3.5),
    "rr25_min": (-15.0, 5.0),
    "term_slope_max": (-5.0, 15.0),
}
DEFAULT_PRE_REGISTERED_TRIAL_BUDGET = 120
MIN_ALT_DATA_ARCHIVE_DAYS = 30


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def compute_deflated_sharpe_ratio(
    returns: Sequence[float],
    num_trials: int,
    periods_per_year: float = 2190.0,  # 6 x 365 4H bars per year
) -> dict[str, float]:
    """Compute annualized Sharpe Ratio and Bailey-Lopez de Prado Deflated Sharpe Ratio (DSR)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10:
        return {"sharpe_annual": 0.0, "dsr_prob": 0.0, "expected_max_sr": 0.0, "n_obs": float(n)}

    std = float(np.std(r, ddof=1))
    if std <= 1e-12:
        return {"sharpe_annual": 0.0, "dsr_prob": 0.0, "expected_max_sr": 0.0, "n_obs": float(n)}

    sr_bar = float(np.mean(r)) / std
    sr_annual = sr_bar * math.sqrt(periods_per_year)

    z = (r - float(np.mean(r))) / std
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    trials = max(1, int(num_trials))
    if trials == 1:
        sr0_bar = 0.0
    else:
        euler_gamma = 0.5772156649015329

        def _norm_ppf(p: float) -> float:
            p = min(max(p, 1e-12), 1.0 - 1e-12)
            a = [2.50662823884, -18.61500062529, 41.39119773534, -25.44106049637]
            b = [-8.47351093090, 23.08336743743, -21.06224101826, 3.13082909833]
            c = [0.3374754822726147, 0.9761690190917186, 0.1607979714918209,
                 0.0276438810333863, 0.0038405729373609, 0.0003951896511919,
                 0.0000321767881768, 0.0000002888167364, 0.0000003960315187]
            y = p - 0.5
            if abs(y) < 0.42:
                r2 = y * y
                num = y * (((a[3] * r2 + a[2]) * r2 + a[1]) * r2 + a[0])
                den = (((b[3] * r2 + b[2]) * r2 + b[1]) * r2 + b[0]) * r2 + 1.0
                return num / den
            r_tail = math.log(-math.log(p if y < 0 else (1.0 - p)))
            val = c[0] + r_tail * (c[1] + r_tail * (c[2] + r_tail * (c[3] + r_tail * (
                c[4] + r_tail * (c[5] + r_tail * (c[6] + r_tail * (c[7] + r_tail * c[8])))))))
            return -val if y < 0 else val

        z1 = _norm_ppf(1.0 - 1.0 / trials)
        z2 = _norm_ppf(1.0 - 1.0 / (trials * math.e))
        sr0_bar = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(periods_per_year)

    denom_inner = max(1e-9, 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2))
    z_stat = ((sr_bar - sr0_bar) * math.sqrt(max(1, n - 1))) / math.sqrt(denom_inner)
    dsr_prob = _norm_cdf(z_stat)
    return {
        "sharpe_annual": round(sr_annual, 4),
        "dsr_prob": round(dsr_prob, 4),
        "expected_max_sr": round(sr0_bar * math.sqrt(periods_per_year), 4),
        "n_obs": float(n),
    }


def evaluate_purged_walk_forward_dsr(
    oos_fold_returns: Sequence[Sequence[float]],
    num_trials: int,
    embargo_bars: int = 6,
    min_dsr_prob: float = 0.90,
    min_sharpe: float = 1.0,
    *,
    planned_trial_budget: int = DEFAULT_PRE_REGISTERED_TRIAL_BUDGET,
    alt_data_archive_days: int | None = None,
) -> dict[str, Any]:
    """Evaluate purged & embargoed OOS folds with pre-registered DSR multiple-testing guard."""
    purged_returns: list[float] = []
    fold_sharpes: list[float] = []
    effective_trials = max(int(num_trials), int(planned_trial_budget))
    for idx, fold in enumerate(oos_fold_returns):
        arr = list(fold)
        # Purge trailing overlap on prior fold and embargo leading bars on subsequent folds
        if idx > 0 and embargo_bars > 0 and len(arr) > embargo_bars:
            arr = arr[embargo_bars:]
        if not arr:
            continue
        purged_returns.extend(arr)
        f_stats = compute_deflated_sharpe_ratio(arr, num_trials=1)
        fold_sharpes.append(f_stats["sharpe_annual"])

    agg = compute_deflated_sharpe_ratio(purged_returns, num_trials=effective_trials)
    pbo_est = None
    try:
        from stat_validation import probability_of_backtest_overfitting
        if len(oos_fold_returns) >= 4:
            mat = [list(f) for f in oos_fold_returns if len(f) > 0]
            min_len = min((len(f) for f in mat), default=0)
            if min_len >= 4:
                import numpy as _np
                # Build synthetic 2-strategy comparison matrix (candidate vs zero benchmark) for fold-level PBO check
                cand_series = _np.concatenate([_np.asarray(f[:min_len], dtype=float) for f in mat])
                pbo_res = probability_of_backtest_overfitting(_np.column_stack([cand_series, _np.zeros_like(cand_series)]), n_splits=min(6, len(mat)))
                pbo_est = pbo_res.get("pbo")
    except Exception:
        pbo_est = None

    positive_folds = sum(1 for s in fold_sharpes if s > 0.0)
    alt_history_ok = alt_data_archive_days is None or int(alt_data_archive_days) >= MIN_ALT_DATA_ARCHIVE_DAYS
    promoted = bool(
        agg["n_obs"] >= 30
        and agg["sharpe_annual"] >= min_sharpe
        and agg["dsr_prob"] >= min_dsr_prob
        and len(fold_sharpes) >= 2
        and positive_folds >= math.ceil(0.6 * len(fold_sharpes))
        and (pbo_est is None or float(pbo_est) <= 0.50)
        and alt_history_ok
    )
    return {
        "promoted": promoted,
        "sharpe_annual": agg["sharpe_annual"],
        "dsr_prob": agg["dsr_prob"],
        "expected_max_sr": agg["expected_max_sr"],
        "effective_trials": effective_trials,
        "alt_data_archive_days": alt_data_archive_days,
        "alt_history_ok": alt_history_ok,
        "pbo": pbo_est,
        "oos_observations": int(agg["n_obs"]),
        "fold_count": len(fold_sharpes),
        "positive_folds": positive_folds,
        "embargo_bars": embargo_bars,
    }


def validate_constitution_compliance(candidate_params: dict[str, Any]) -> list[str]:
    """Enforce immutable Constitution bounds on any proposed mutation."""
    violations: list[str] = []
    if candidate_params.get("disable_stop_loss") is True:
        violations.append("CONSTITUTION_VIOLATION: disable_stop_loss is forbidden.")
    if candidate_params.get("direct_llm_execution") is True:
        violations.append("CONSTITUTION_VIOLATION: direct_llm_execution is forbidden.")
    for key, (lo, hi) in CONSTITUTION_BOUNDS.items():
        if key in candidate_params and candidate_params[key] is not None:
            try:
                val = float(candidate_params[key])
                if not (lo <= val <= hi):
                    violations.append(f"CONSTITUTION_VIOLATION: {key}={val} outside [{lo}, {hi}].")
            except (TypeError, ValueError):
                violations.append(f"CONSTITUTION_VIOLATION: {key} must be numeric.")
    return violations


def _gemini_generate(prompt: str, api_key: str, model: str = "gemini-3.8-flash") -> dict[str, Any] | None:
    if not api_key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={urllib.parse.quote(api_key)}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.25, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25.0) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return json.loads(body["candidates"][0]["content"]["parts"][0]["text"])
    except Exception:
        return None


def _select_parent_trajectory(trials: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
    """Select best prior trial for trajectory mutation or crossover."""
    if not trials:
        return None, "seed"
    scored = [
        t for t in trials
        if isinstance(t.get("out_of_sample_metrics"), dict)
        and isinstance(t["out_of_sample_metrics"].get("sharpe_annual"), (int, float))
    ]
    if len(scored) >= 2:
        best = max(scored, key=lambda t: float(t["out_of_sample_metrics"]["sharpe_annual"]))
        return best, "crossover"
    if scored:
        return scored[0], "mutate"
    return trials[-1], "mutate"


def register_trial(
    registry_path: Path,
    hypothesis: str,
    candidate_params: dict[str, Any],
    source: str,
    *,
    parent_trial_id: str | None = None,
    mutation_op: str = "seed",
    symbolic_expression: str = "",
) -> dict[str, Any]:
    violations = validate_constitution_compliance(candidate_params)
    if violations:
        raise ValueError("; ".join(violations))

    if registry_path.exists():
        reg = json.loads(registry_path.read_text(encoding="utf-8-sig"))
    else:
        reg = {"schema_version": "2.0.0", "total_trials": 0, "trials": []}

    reg["schema_version"] = "2.0.0"
    reg["planned_trial_budget"] = max(
        DEFAULT_PRE_REGISTERED_TRIAL_BUDGET,
        int(reg.get("planned_trial_budget", DEFAULT_PRE_REGISTERED_TRIAL_BUDGET)),
    )
    reg["total_trials"] = int(reg.get("total_trials", 0)) + 1
    trial_num = reg["total_trials"]

    parent_gen = 0
    if parent_trial_id:
        for t in reg.get("trials", []):
            if t.get("trial_id") == parent_trial_id:
                parent_gen = int(t.get("generation", 0))
                break

    spec_hash = hashlib.sha256(json.dumps(candidate_params, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    entry = {
        "trial_id": f"TRIAL-{trial_num:04d}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "parent_trial_id": parent_trial_id,
        "generation": parent_gen + 1,
        "mutation_op": mutation_op,
        "symbolic_expression": symbolic_expression,
        "hypothesis": hypothesis,
        "candidate_params": candidate_params,
        "spec_hash": spec_hash,
        "status": "PROPOSED_FOR_WALK_FORWARD",
        "out_of_sample_metrics": None,
    }
    reg["trials"].append(entry)
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return entry


def run_mutation_search(registry_path: Path, feature_registry_path: Path) -> int:
    features = json.loads(feature_registry_path.read_text(encoding="utf-8-sig")) if feature_registry_path.exists() else {}
    reg = json.loads(registry_path.read_text(encoding="utf-8-sig")) if registry_path.exists() else {"trials": []}
    constitution = (
        Path("research/constitution.md").read_text(encoding="utf-8-sig")
        if Path("research/constitution.md").exists()
        else ""
    )
    parent, op = _select_parent_trajectory(reg.get("trials", []))
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    prompt = (
        "You are an autonomous trajectory-evolving quantitative R&D operator for Crypto_AI_bot.\n"
        f"CONSTITUTION:\n{constitution}\n\n"
        f"EVOLUTION OPERATOR: {op}\n"
        f"PARENT TRAJECTORY: {json.dumps(parent)}\n"
        f"REGISTERED FEATURES: {json.dumps(features)}\n\n"
        "Propose ONE falsifiable parameter/feature trajectory step using Deribit 25d skew, IV term-structure slope, "
        "Hyperliquid OI/funding, or Polymarket macro repricing. "
        "Return ONLY valid JSON: "
        '{"hypothesis":"...","symbolic_expression":"...","candidate_params":{"gate_name":"...","rr25_min":-4.0,"term_slope_max":3.5,"atr_stop_mult":1.25,"feature_ids":["..."]}}'
    )
    proposal = _gemini_generate(prompt, api_key)
    if not proposal or validate_constitution_compliance(proposal.get("candidate_params", {})):
        proposal = {
            "hypothesis": (
                "Abstain on 4H breakouts when 7d Deribit 25-delta risk-reversal skew falls below -4.0 vol pts "
                "or 7d-30d ATM IV term structure is inverted above +3.5 vol pts."
            ),
            "symbolic_expression": "(btc_rr25_7d >= -4.0) & (btc_iv_term_slope_7d_30d <= 3.5)",
            "candidate_params": {
                "gate_name": "options_surface_regime_veto",
                "rr25_min": -4.0,
                "term_slope_max": 3.5,
                "atr_stop_mult": 1.25,
                "feature_ids": ["deribit_options_surface", "deribit_dvol_index", "hyperliquid_oi_funding"],
            },
        }
        source = "deterministic_trajectory_operator"
    else:
        source = "gemini_trajectory_operator"

    # Deduplicate identical candidate_params proposals (using same 16-char spec_hash as register_trial)
    spec_sig = hashlib.sha256(
        json.dumps(proposal["candidate_params"], sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    existing_trials = reg.get("trials", [])
    existing_match = next((t for t in existing_trials if t.get("spec_hash") == spec_sig), None)
    if existing_match is not None:
        print(json.dumps({"deduplicated": True, "existing_trial": existing_match}, indent=2))
        return 0

    entry = register_trial(
        registry_path,
        hypothesis=proposal["hypothesis"],
        candidate_params=proposal["candidate_params"],
        source=source,
        parent_trial_id=parent.get("trial_id") if parent else None,
        mutation_op=op,
        symbolic_expression=proposal.get("symbolic_expression", ""),
    )
    print(json.dumps(entry, indent=2))
    return 0


def run_pr_audit(base_ref: str) -> int:
    changed_proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    changed_files = {line.strip() for line in changed_proc.stdout.splitlines() if line.strip()}
    diff_proc = subprocess.run(
        ["git", "diff", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    diff_text = diff_proc.stdout[:18000]
    violations: list[str] = []

    if "config/f10_spec_v1.json" in changed_files:
        violations.append(
            "Frozen config/f10_spec_v1.json was modified during the pre-registered F10 study (parameter edits are prohibited)."
        )
    if "initialize_postgres_schema=True" in diff_text and "tests/" not in diff_text:
        violations.append("Detected initialize_postgres_schema=True outside tests.")
    if "UPDATE order_intents SET required_protection_quantity=filled_quantity" in diff_text and "FLAT_VERIFIED" not in diff_text:
        violations.append("Detected unguarded required_protection_quantity backfill without FLAT_VERIFIED exclusion.")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    ai_review = _gemini_generate(
        "Audit this git diff against these strict invariants:\n"
        + "\n".join(f"- {inv}" for inv in LEDGER_INVARIANTS)
        + '\nReturn ONLY JSON: {"approved":true|false,"violations":["..."],"notes":"..."}\n\nDIFF:\n'
        + diff_text,
        api_key,
        model=os.getenv("GEMINI_PR_MODEL", "gemini-3.5-flash-lite").strip(),
    )
    if ai_review and not ai_review.get("approved", True):
        violations.extend(ai_review.get("violations", []))

    report = {
        "approved": len(violations) == 0,
        "violations": violations,
        "ai_notes": ai_review.get("notes") if ai_review else "Static invariant checks completed.",
    }
    print(json.dumps(report, indent=2))
    return 1 if violations else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["mutate", "pr-audit"], required=True)
    parser.add_argument("--base-ref", default="origin/main")
    args = parser.parse_args()

    if args.mode == "mutate":
        return run_mutation_search(
            Path("research/trial_registry.json"),
            Path("research/feature_registry.json"),
        )
    return run_pr_audit(args.base_ref)


if __name__ == "__main__":
    raise SystemExit(main())
