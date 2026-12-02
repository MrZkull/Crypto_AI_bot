"""Safe worktree & PR-convergence helper for Crypto_AI_bot.

Defaults to --dry-run (zero filesystem or git deletions). Always protects the
primary repo (Crypto_AI_bot) and active clean Testnet release worktree
(Crypto_AI_Bot_testnet_release_clean).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PROTECTED_PATHS = {
    Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot").resolve(),
    Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_Bot_testnet_release_clean").resolve(),
}

STALE_SCRATCH_PATHS = [
    Path(r"C:\Users\abhis\AppData\Local\Temp\CryptoBot_Deribit_HMAC_PR_20261102"),
    Path(r"C:\Users\abhis\AppData\Local\Temp\CryptoBot_Telegram_Main_Release"),
    Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Crypto_AI_bot_f08_pinned_resolver_e592728"),
    Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Crypto_AI_bot_f08_schema7_integration"),
    Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Crypto_AI_bot_phase2d_firewall_integration"),
    Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot\.worktrees\f08_schema7_current_main"),
    Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot\.worktrees\f08_schema7_release_candidate_20261111"),
    Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot\_local_artifacts\phase2d_f08_review_worktree_20261104"),
    Path(r"D:\ABHI\Crypto_AI_bot_F08_recovery_20261104"),
]

PR_GROUPS = {
    "PR1_security_auth_redaction": [
        "deribit_client.py",
        "exchange_environment_guard.py",
        "sensitive_log_redaction.py",
        "scripts/verify_log_redaction.py",
        "scripts/verify_key_revocation_proof.py",
        "tests/test_deribit_hmac_auth.py",
        "tests/test_pre_testnet_batch3_harness_and_revocation.py",
    ],
    "PR2_durable_gateway_and_executor": [
        "execution_runtime.py",
        "deribit_execution_gateway.py",
        "execution_coordinator.py",
        "postgres_execution_ledger.py",
        "fill_lifecycle.py",
        "venue_execution_protocol.py",
        "trade_executor.py",
        "scripts/deribit_testnet_attended_harness.py",
        "tests/test_deribit_execution_integration.py",
        "tests/test_stage6b_entry_integration.py",
        "tests/test_stage6c_fill_lifecycle.py",
        "tests/test_stage6d_6e_protection_and_fault_matrix.py",
        "tests/test_deribit_testnet_attended_harness.py",
    ],
    "PR3_f09_swing_admission_and_render": [
        "config/f09_spec_v1.json",
        "pre_trade_admission_pipeline.py",
        "adaptive_capital_and_cost_gate.py",
        "dust_residual_policy.py",
        "capital_feasibility.py",
        "scripts/run_f09_testnet_live.py",
        "scripts/cleanup_worktrees_and_prepare_prs.py",
        "render.yaml",
        "tests/test_f09_testnet_live_runner.py",
        "tests/test_pre_testnet_release_and_f09_spec.py",
    ],
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-stale-cleanup", action="store_true")
    parser.add_argument("--show-pr-plan", action="store_true")
    args = parser.parse_args(argv)

    actions = []
    for p in STALE_SCRATCH_PATHS:
        rp = p.resolve()
        if rp in PROTECTED_PATHS:
            continue
        exists = p.exists()
        dirty = 0
        if exists and (p / ".git").exists():
            st = subprocess.check_output(
                ["git", "-C", str(p), "status", "--porcelain"],
                text=True, encoding="utf-8", errors="replace",
            ).splitlines()
            dirty = len(st)
        # Only auto-remove clean or scratch temp worktrees when --apply-stale-cleanup is passed
        safe_to_remove = exists and (dirty == 0 or "Temp" in str(p) or "_local_artifacts" in str(p))
        if args.apply_stale_cleanup and safe_to_remove:
            shutil.rmtree(p, ignore_errors=False)
            subprocess.check_call(["git", "-C", str(REPO), "worktree", "prune"])
            actions.append({"path": str(p), "action": "REMOVED_AND_PRUNED", "dirty_before": dirty})
        else:
            actions.append({
                "path": str(p),
                "exists": exists,
                "dirty_count": dirty,
                "action": "DRY_RUN_OR_PROTECTED_DIRTY",
            })

    out = {"stale_worktree_candidates": actions}
    if args.show_pr_plan:
        out["three_pr_convergence_plan"] = PR_GROUPS
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
