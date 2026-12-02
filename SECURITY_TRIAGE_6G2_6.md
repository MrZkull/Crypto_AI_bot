# Batch 6G.2.6 — Security remediation and narrow Gitleaks suppressions

This file records evidence-based, line-specific Gitleaks suppressions. It does not suppress `bot.log` or any broad directory/rule.

## F08 identifier records

The attributed fields are `experiment_id` and `observation_key`. The experiment ID is the fixed public experiment label `PHASE2D-HARDENED-20260924-F08`. The source `phase2d_observation_ledger.py` constructs observation keys as `experiment_id:model:symbol:open_time`. The installer validates the exact records and, when the source fields exist, recomputes the key before adding a path/line/rule exception. F08 files themselves are not edited.

## Preimage manifest and installer hashes

The four manifest findings are 64-character SHA-256 preimage digests in `modified_file_preimage_sha256` fields. The installer finding is a 64-character SHA-256 checksum in its `$files` source map. These are integrity hashes, not authentication credentials. Their exact files and lines are allowlisted only after validating the field/assignment and digest shape.

## Runtime logging protection

Deribit log records and propagated exception tracebacks now redact credential-bearing URL query parameters, JSON fields, bearer/basic authorization values, and Telegram bot-token URL paths. The Deribit transport continues to raise sanitized transport errors without preserving raw Requests exceptions.

## Explicitly not cleared

- Git history has not been scanned or rewritten.
- The old Testnet credential exposure must be handled by revoking all affected Deribit Testnet API keys in the provider console. This installer cannot revoke them.
- F08 authoritative/superset evidence hashes are preserved and the 16,208-record candidate remains unauthorized for promotion.
- Real PostgreSQL integration remains gated on an isolated hosted database and separate least-privilege roles.

## Exact research worktree ignore entries

- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie0/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:11397`
- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie0/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:14566`
- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie0/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:5593`
- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie1/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:11397`
- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie1/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:14566`
- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie1/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:5593`
- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie2/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:11397`
- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie2/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:14566`
- `.tmp/pytest_f08_full_90645a1973fe4de09124d74ae2824740/test_historical_bundle_verifie2/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:5593`
- `.worktrees/f08_schema7_current_main/research_outputs/F08_AUDIT_ARCHIVE/reconciliation_artifact/phase2d_observations.jsonl:generic-api-key:1111`
- `.worktrees/f08_schema7_current_main/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:10796`
- `.worktrees/f08_schema7_current_main/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:1111`
- `.worktrees/f08_schema7_current_main/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:13783`
- `.worktrees/f08_schema7_current_main/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:16000`
- `.worktrees/f08_schema7_release_candidate_20261111/research_outputs/F08_AUDIT_ARCHIVE/reconciliation_artifact/phase2d_observations.jsonl:generic-api-key:1111`
- `.worktrees/f08_schema7_release_candidate_20261111/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:10796`
- `.worktrees/f08_schema7_release_candidate_20261111/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:1111`
- `.worktrees/f08_schema7_release_candidate_20261111/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:13783`
- `.worktrees/f08_schema7_release_candidate_20261111/research_outputs/f08_historical_backfill/evidence/ledger.jsonl:generic-api-key:16000`
- `CryptoBot_Batch4A_Preimage_Manifest.json:generic-api-key:22`
- `CryptoBot_Batch4A_Preimage_Manifest.json:generic-api-key:24`
- `CryptoBot_Batch4A_Preimage_Manifest_v2.json:generic-api-key:21`
- `CryptoBot_Batch4A_Preimage_Manifest_v2.json:generic-api-key:23`
- `Install_Batch5C_B1_ReadOnlyDashboard.ps1:generic-api-key:39`
- `_f08_recovery/phase2d_observations_recovered.jsonl:generic-api-key:1111`
- `_f08_restore_test/phase2d_observations.jsonl:generic-api-key:1111`
- `_local_artifacts/phase2d-state-run-41720710702/research_outputs/phase2d_observations.jsonl:generic-api-key:10796`
- `_local_artifacts/phase2d-state-run-41720710702/research_outputs/phase2d_observations.jsonl:generic-api-key:1111`
- `_local_artifacts/phase2d-state-run-41720710702/research_outputs/phase2d_observations.jsonl:generic-api-key:13783`
- `_local_artifacts/phase2d-state-run-41720710702/research_outputs/phase2d_observations.jsonl:generic-api-key:16000`
- `_local_artifacts/phase2d_f08_review_worktree_20261104/research_outputs/F08_AUDIT_ARCHIVE/reconciliation_artifact/phase2d_observations.jsonl:generic-api-key:1111`
- `evidence/phase2d/run360/phase2d_observations.jsonl:generic-api-key:10796`
- `evidence/phase2d/run360/phase2d_observations.jsonl:generic-api-key:1111`
- `evidence/phase2d/run360/phase2d_observations.jsonl:generic-api-key:13783`
