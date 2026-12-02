"""Verify log redaction across test strings and scan log files for exposed secrets."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.deribit_testnet_attended_harness import redact_text

SECRET_PATTERNS = [
    re.compile(r"(?:client_secret|access_token|refresh_token|api_key|secret_key|password|passphrase|dsn)\s*[=:]\s*[^\s&\x22\x27<>]{8,}", re.IGNORECASE),
    re.compile(r"postgres(?:ql)?://[^:\s]+:[^@\s]+@[^\s]+", re.IGNORECASE),
]


def scan_lines_for_leaks(lines: Iterable[str]) -> list[dict]:
    findings: list[dict] = []
    for idx, line in enumerate(lines, start=1):
        for pat in SECRET_PATTERNS:
            for m in pat.finditer(line):
                matched = m.group(0)
                if "[REDACTED" in matched.upper():
                    continue
                findings.append({
                    "line_number": idx,
                    "rule": pat.pattern[:40],
                    "matched_length": len(matched),
                })
    return findings


def run_self_test() -> dict:
    sample = (
        "2026-12-02T00:00:00Z INFO auth "
        "client_secret=SuperSecretTestValue999 access_token=BearerTokenXYZ123 "
        "https://test.deribit.com/api/v2/public/auth?signature=deadbeef12345678"
    )
    redacted = redact_text(sample)
    leaks_after = scan_lines_for_leaks([redacted])
    dsn_detected = len(scan_lines_for_leaks(["postgres://cryptobot_writer:PgPassSecret456@ep-host.neon.tech/neondb"])) == 1
    refresh_detected = len(scan_lines_for_leaks(["refresh_token=RefreshSecretToken789"])) == 1
    ok = (
        "SuperSecretTestValue999" not in redacted
        and "BearerTokenXYZ123" not in redacted
        and "deadbeef12345678" not in redacted
        and len(leaks_after) == 0
        and dsn_detected
        and refresh_detected
    )
    return {
        "self_test_passed": ok,
        "leaks_after_redaction": len(leaks_after),
        "dsn_leak_rule_active": dsn_detected,
        "refresh_token_rule_active": refresh_detected,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", action="append", default=[], help="Log file to scan (no raw secrets emitted).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    report: dict = {"self_test": run_self_test(), "files_scanned": []}
    all_ok = bool(report["self_test"]["self_test_passed"])

    for raw_p in args.log_file:
        p = Path(raw_p)
        if not p.is_file():
            report["files_scanned"].append({"path": str(p), "status": "MISSING"})
            all_ok = False
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        leaks = scan_lines_for_leaks(lines)
        file_ok = len(leaks) == 0
        all_ok = all_ok and file_ok
        report["files_scanned"].append({
            "path": str(p),
            "lines": len(lines),
            "potential_leaks": len(leaks),
            "status": "PASS_CLEAN" if file_ok else "FAIL_LEAK_DETECTED",
        })

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
