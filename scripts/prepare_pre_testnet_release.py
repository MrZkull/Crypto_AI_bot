"""Create a clean, isolated git worktree & tag plan for attended Testnet harness runs.

Never mutates the primary research workspace or its status entries in place;
creates an external worktree directory outside the repository so evidence maps to
an explicit commit SHA and file hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

MAIN_REPO = Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot")
DEFAULT_WORKTREE_DIR = Path(r"D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_Bot_testnet_release_clean")

HARNESS_CORE_FILES = [
    "deribit_client.py",
    "deribit_execution_gateway.py",
    "exchange_environment_guard.py",
    "exchange_reliability.py",
    "postgres_execution_ledger.py",
    "adaptive_capital_and_cost_gate.py",
    "dust_residual_policy.py",
    "pre_trade_admission_pipeline.py",
    "DECISIONS.md",
    ".gitleaksignore",
    "scripts/deribit_testnet_attended_harness.py",
    "scripts/verify_key_revocation_proof.py",
    "scripts/verify_log_redaction.py",
    "config/macro_calendar_2026_2027.json",
    "config/f09_spec_v1.json",
]


def _git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True, encoding="utf-8", errors="replace").strip()


def manifest_for_files(repo_root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in HARNESS_CORE_FILES:
        p = repo_root / rel
        if p.is_file():
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def prepare_clean_worktree(*, worktree_dir: Path, tag_name: str, create_tag: bool = False) -> dict:
    if worktree_dir.exists():
        raise FileExistsError(f"Worktree destination already exists: {worktree_dir}")
    head_sha = _git(MAIN_REPO, "rev-parse", "HEAD")
    branch = f"release/testnet-harness-{datetime.now(timezone.utc).strftime('%Y%m%d')}"
    subprocess.check_call(["git", "-C", str(MAIN_REPO), "worktree", "add", "-b", branch, str(worktree_dir), head_sha])

    copied = 0
    for rel in HARNESS_CORE_FILES:
        src = MAIN_REPO / rel
        dst = worktree_dir / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
            copied += 1

    tag_created = False
    commit_sha = head_sha
    if create_tag:
        subprocess.check_call(["git", "-C", str(worktree_dir), "add", "--", *HARNESS_CORE_FILES])
        subprocess.check_call([
            "git", "-C", str(worktree_dir), "commit", "-m",
            f"chore(testnet): pin verified pre-testnet harness & safety core ({tag_name})",
        ])
        commit_sha = _git(worktree_dir, "rev-parse", "HEAD")
        subprocess.check_call(["git", "-C", str(worktree_dir), "tag", "-a", tag_name, "-m", f"Pre-Testnet harness snapshot {tag_name}"])
        tag_created = True

    return {
        "base_head_sha": head_sha,
        "release_branch": branch,
        "worktree_dir": str(worktree_dir),
        "files_copied": copied,
        "commit_sha": commit_sha,
        "tag_name": tag_name,
        "tag_created": tag_created,
        "file_sha256": manifest_for_files(worktree_dir),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree-dir", default=str(DEFAULT_WORKTREE_DIR))
    parser.add_argument("--tag", default=f"testnet-pre-run-{datetime.now(timezone.utc).strftime('%Y%m%d')}")
    parser.add_argument("--commit-and-tag", action="store_true", help="Stage, commit, and annotate tag inside the new worktree only.")
    args = parser.parse_args(argv)
    info = prepare_clean_worktree(
        worktree_dir=Path(args.worktree_dir),
        tag_name=args.tag,
        create_tag=bool(args.commit_and_tag),
    )
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
