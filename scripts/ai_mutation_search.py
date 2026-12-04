#!/usr/bin/env python3
"""
Offline AI Evolutionary Search Operator & Pre-Merge PR Invariant Auditor.

Modes:
  - --mode mutate: Uses Gemini free tier to propose bounded risk/feature mutations
    (e.g., DVOL vol-repricing gates, Hyperliquid liquidation proximity filters) and
    logs every candidate in research/trial_registry.json for false-discovery control.
    NEVER modifies live trading code or holds live execution authority.
  - --mode pr-audit: Audits git diff against Neon Postgres ledger invariants and
    Render 512MB memory boundaries before merging to main.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LEDGER_INVARIANTS = [
    "Never overwrite FLAT_VERIFIED or FLAT_UNEXPLAINED rows in Postgres startup migrations.",
    "Never allow runtime processes to call create_execution_ledger with initialize_postgres_schema=True.",
    "Never let LLMs or external AI endpoints call exchange order placement or mutation RPCs directly.",
    "Every new feature in research/feature_registry.json must declare timestamp_semantics and availability_lag_sec.",
    "Do not add heavy background workers or ML inference loops to Render (512MB RAM / 750h free tier).",
]


def _gemini_generate(prompt: str, api_key: str, model: str = "gemini-3.8-flash") -> dict[str, Any] | None:
    if not api_key:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={urllib.parse.quote(api_key)}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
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


def register_trial(
    registry_path: Path,
    hypothesis: str,
    candidate_params: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    if registry_path.exists():
        reg = json.loads(registry_path.read_text(encoding="utf-8-sig"))
    else:
        reg = {"schema_version": "1.0.0", "total_trials": 0, "trials": []}

    reg["total_trials"] = int(reg.get("total_trials", 0)) + 1
    trial_num = reg["total_trials"]
    spec_hash = hashlib.sha256(json.dumps(candidate_params, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    entry = {
        "trial_id": f"TRIAL-{trial_num:04d}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "hypothesis": hypothesis,
        "candidate_params": candidate_params,
        "spec_hash": spec_hash,
        "status": "PROPOSED_FOR_WALK_FORWARD",
        "out_of_sample_metrics": None,
    }
    reg["trials"].append(entry)
    registry_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    return entry


def run_mutation_search(registry_path: Path, feature_registry_path: Path) -> int:
    features = json.loads(feature_registry_path.read_text(encoding="utf-8-sig")) if feature_registry_path.exists() else {}
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    prompt = (
        "You are an offline quantitative research mutation operator for Crypto_AI_bot.\n"
        "Propose ONE falsifiable, risk-first parameter/feature mutation targeting volatility-repricing gates, "
        "Hyperliquid liquidation proximity, or small-account low-spread execution windows.\n"
        "Return ONLY valid JSON: "
        '{"hypothesis":"...","candidate_params":{"gate_name":"...","threshold":0.0,"atr_stop_mult":1.0,"feature_ids":["..."]}}\n\n'
        f"REGISTERED FEATURES:\n{json.dumps(features)}"
    )
    proposal = _gemini_generate(prompt, api_key)
    if not proposal:
        proposal = {
            "hypothesis": "Abstain from new entries when Deribit DVOL 24h repricing exceeds 90th percentile to cut tail drawdown.",
            "candidate_params": {
                "gate_name": "dvol_repricing_veto",
                "dvol_zscore_max": 1.75,
                "atr_stop_mult": 1.25,
                "feature_ids": ["deribit_dvol_index", "hyperliquid_oi_funding"],
            },
        }
        source = "deterministic_template"
    else:
        source = "gemini_evolutionary_operator"

    entry = register_trial(
        registry_path,
        hypothesis=proposal["hypothesis"],
        candidate_params=proposal["candidate_params"],
        source=source,
    )
    print(json.dumps(entry, indent=2))
    return 0


def run_pr_audit(base_ref: str) -> int:
    diff_proc = subprocess.run(
        ["git", "diff", f"{base_ref}...HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    diff_text = diff_proc.stdout[:18000]
    violations: list[str] = []

    # Deterministic static invariant checks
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
