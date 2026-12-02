# Crypto_AI_bot — next actions under mentor review

**Audit basis:** GitHub `main` commit `102d18187cf35c9989009a1029cc9e07b7aa3b3e`; Phase 2D Run #360 (`38560693801`); Stage 2E paper Run #65 (`38558324742`); scanner Run #3485 (`38563671892`).

## Operating constraints

- Keep production execution `PREDICT_ONLY`.
- Keep Stage 2E execution `PAPER_ONLY`.
- Do not enable `FULL`, live orders, or loosen stale-entry/provenance/reconciliation rules.
- Treat F08 observation and experiment ledgers, official checkpoint events, model SHAs, thresholds, frozen regime reference, and statistical gate as read-only evidence.
- Do not stage broad paths; stage named files only. Never use `git add .` or `git add -A`.
- The repository is public temporarily by user's choice because of the monthly Actions limit. Do not change visibility; avoid publishing secrets or research artifacts in new commits and make it private again when planned.

## Why start with economics and reporting

The ledger's historical `net_r` values are ATR multiples, not true risk-R. The frozen Phase 2D stop is 2.5 ATR, so reporting uses `net_atr` and `true_R = net_atr / 2.5`. Estimated dynamic cost in ATR units is `round_trip_cost_pct / (atr / entry)`. These calculations are descriptive and must not write back to either F08 ledger or alter the promotion gate.

Against Run #360's immutable observation ledger (SHA-256 `96de62dc3afe400f73455aeb02f80a4554ab8f2d5e61cd984b0211cfb7e87909`):

| Model | n | Existing mean net ATR | Fee-only mean net ATR | Fee-only true R | Fee + 5 bps/side net ATR | True R |
|---|---:|---:|---:|---:|---:|---:|
| Candidate | 2,864 | +0.6221 | -2.3696 | -0.9478 | -4.9627 | -1.9851 |
| Production | 11,858 | +0.2391 | -0.6557 | -0.2623 | -1.5013 | -0.6005 |

Assumptions: 0.06% fee each side; optional 5 bps slippage each side. These are sensitivity estimates, not actual venue fees or fills. Very low ATR% makes this transform extreme, so the report also includes a frozen-reference regime breakdown, cost distribution, and production BUY-only common-day summary. Do not interpret these estimates as official F08 gate results.

## Official fixed checkpoints — do not recompute

The authoritative `F08_CHECKPOINT_EVALUATED` events are in `research_outputs/experiment_ledger.jsonl` (Run #360 SHA-256 `9aff6b5f07aa4bdfef6d257c77dfbe0d66ef9f2f3597f77bcd7c1c55e2f01446`). The downloaded observation ledger is the wrong place to find checkpoint records; it contains observation and reconciliation events.

- Checkpoint 15: `CHECKPOINT_CONTINUE`; cutoff `2026-10-08T20:04:51.898909+00:00`; 15 paired blocks; candidate CI `[-0.778989, +0.405071]` net ATR; production CI `[+0.067385, +0.831327]`; difference CI `[-1.392915, +0.078151]`; coverage false; seed 57.
- Checkpoint 20: `CHECKPOINT_CONTINUE`; cutoff `2026-10-13T12:05:32.897747+00:00`; 20 paired blocks; candidate CI `[-0.519210, +0.742452]`; production CI `[+0.006225, +0.633818]`; difference CI `[-0.877193, +0.523127]`; coverage false; seed 62.
- Current F08 status: `NOT_READY`, 21 common days, no new fixed checkpoint in Run #360. Do not repeat a checkpoint or spend alpha again. Next fixed checkpoint is 25 paired blocks.

Q6's `>=20 clean candidate observations per day` analysis is a descriptive sensitivity only; it does not enter the gate. It used common matched UTC days and the same resampled day indices. The interval for candidate-minus-production crosses zero, so this sensitivity does not flip the interpretation.

## Stage 2E and live path evidence

- Scanner #3485 succeeded in `PREDICT_ONLY`, completed around `12:27:09Z`, scored and persisted 25 predictions and reported 9 signals. Current `scan_status.json` confirms `scan_ran=true`, `symbols_attempted=25`, `symbols_scored=25`, `predictions_saved=25`.
- Paper Run #65 happened earlier (`11:41:15Z`–`11:41:51Z`): `PAPER_ONLY`, 7,200 loaded, 41 valid, 7,159 rejected, zero opened positions, one missed entry window, 40 already processed. Reconciliation says `ok=true`, but `checked=0`; this is not evidence of a position/fill lifecycle.
- Paper state has 41 `MISSED_ENTRY_WINDOW` decisions and no open/closed positions. No later paper run is confirmed to have consumed scanner #3485's fresh predictions.
- The locked production live feature path now validates selected model features and fails closed on missing selected fields, but its legacy builder still `.ffill().fillna(0.0)`s derived data while separately marking `_had_missing_inputs`. Strict selected-feature validation does not by itself block that flag. This is a follow-up feature-contract issue; do not silently change the locked feature formulas.
- No committed Stage 2E preregistration, formal policy hash freeze, accepted 10% drawdown bound, or `stage2e_acceptance_report.py` is present in current `main`. The Stage 2E clock must not be reported as formally started yet.

## Recommended action order

### 1. Add reporting-only tooling

Use `Crypto_AI_bot_phase2d_offledger_reporting_patch.diff`. It adds the cost-sensitivity reporter, a reader for already-recorded fixed checkpoint events, and tests. Apply in a local fresh `main` checkout with `git apply --check`, then `git apply`. Run:

```powershell
python -m pytest tests/test_phase2d_cost_sensitivity_report.py tests/test_phase2d_checkpoint_evidence_report.py -q
python phase2d_cost_sensitivity_report.py research_outputs/phase2d_observations.jsonl --regime-reference phase2d_regime_reference.json --json-out reports/phase2d_cost_sensitivity.json --markdown-out reports/phase2d_cost_sensitivity.md --csv-out reports/phase2d_cost_sensitivity_per_observation.csv
python phase2d_checkpoint_evidence_report.py research_outputs/experiment_ledger.jsonl --json-out reports/phase2d_official_checkpoint_events.json --markdown-out reports/phase2d_official_checkpoint_events.md
```

The included scripts are read-only; keep generated reports under `reports/`, not `research_outputs/`.

### 2. Remove the competing hourly F08 writer

Use the safe helper from `Crypto_AI_bot_Hourly_NonF08_Prepare_Tool_2026-10-14.zip` on a **fresh current-main checkout**. Dry-run first:

```powershell
python prepare_hourly_pipeline_non_f08_patch.py --repo-root . --diff-out hourly_pipeline_non_f08.diff
```

Inspect that the diff removes Phase 2D model restore/download/validator, all `research_outputs/` reads/writes/staging/artifact publishing, but retains `prediction_auditor.py`, `failure_taxonomy.py`, and non-F08 state syncing. The helper is dry-run by default and never stages/commits/pushes. Test the transformation before applying. Do not use the stale historic `hourly_pipeline_non_f08_patch.diff` in this bundle; only use the helper-generated diff after validating current files.

### 3. Fix Stage 2E handoff timing

Use `Crypto_AI_bot_stage2e_scanner_handoff_patch.diff` on a separate branch from PR #4. It triggers the paper workflow after a successful `main` scanner completion while retaining the hourly watchdog and manual dispatch. It changes only `.github/workflows/paper_execution.yml` and its workflow-contract test. It does not change `paper_execution.py`, paper eligibility, exact-candle checks, or execution modes. Verify the event then consumes fresh persisted predictions; do not infer that from a green workflow result alone.

The current YAML schedules do not explain why actual runs are hours apart, so keep investigating missed schedule invocations after handoff is added. The trigger patch should improve event-driven freshness, but it does not prove the root cause is fixed.

### 4. Pin the successful model runtime and prepare golden vectors

Run #360's successful dependency install log records: Python 3.11; `numpy==2.4.6`; `pandas==3.0.6`; `scikit-learn==1.9.0`; `xgboost==2.0.3`; and also `scipy==1.17.1`, `joblib==1.6.0`. `requirements.txt` currently leaves pandas/numpy unpinned (but sklearn and XGBoost pinned). Pin the four mentor-named dependencies and record model SHA/runtime versions in a manifest. A golden-vector test still needs a reproducibly fixed input vector and expected probabilities produced by the exact locked candidate and production artifacts under those pins. Do not invent expected probabilities from the current observation ledger (it stores probability summaries, not the complete selected feature vector). Keep this as a gated item until expected vectors are generated from actual artifacts.

### 5. Keep testnet preparation separate from live execution

Do not start the testnet order trial until the Stage 2E stream is protected and `reliability.json` / `adaptation_overrides.json` are frozen for its window or the testnet run uses isolated state. The mentor-directed `DOGEUSDT` testnet orphan must be manually flattened in the testnet UI and logged as `Manual flatten (archive)` before root-cause work; no automated exchange-order command has been executed here.

### 6. Pre-register, then start the Stage 2E clock

Commit the policy hash, eligibility/staleness rules, evidence criteria, and a 10% mark-to-market peak-to-trough equity drawdown bound before the first counted bar. The 10% value is not approved until it is included in that preregistration. Include mentor testnet exit criteria: at least 7 calendar days including a weekend; >=15 closed round trips covering entry/SL/TP1/TP2/expiry; partial fills/cancel-replace/restart-mid-position without duplicates; orphan detection/flatten; two kill-switch drills including exchange unavailable; and zero unexplained reconciliation exposure. Testnet P&L/fills are integration-only evidence.

Build `stage2e_acceptance_report.py` from ledgers, emit PASS/FAIL per criterion with hashes, and record final sign-off in `DECISIONS.md` after 24 hours cooling-off. Until preregistration and policy hash are committed, do not claim the Stage 2E clock is running.

### 7. Snapshot, restore, and security

Run the weekly canonical snapshot refresh only with the encrypted archive/passphrase workflow, new manifest and SHA. Restore into a clean directory and verify all baseline counts/hashes. Review Actions artifact retention because current state artifacts expire after 20 days. Since the repo is currently public temporarily by user choice, run secret scanning across the full git history and check artifacts/logs for credentials before republishing or reusing them; keep `.enc` passphrase long, random and offline-backed-up. Return the repository to private next month as planned.

## Validation already performed for this pack

- Reporting package: 5 tests passed; both scripts compile; re-run against Run #360 source SHA values above.
- Stage 2E workflow-contract test: 1 test passed against the exact current-main workflow/test blob base. The full focused Stage 2E test set had previously reported 16 passed. YAML parse passed.
- Hourly helper transformation tests: 4 passed against its frozen fixture. The helper still needs a fresh current-main dry run before apply.
- GitHub integration branch creation returned HTTP 403. No new branch, commit, or PR was created. PR #4 is untouched and remains open; latest metadata says mergeable.

## Do not do yet

- Do not promote candidate or treat cost sensitivity as a gate result.
- Do not start testnet orders or any live orders.
- Do not modify the frozen F08 ledger, thresholds, model artifacts, feature formulas, or coverage gate.
- Do not claim a formal Stage 2E start until preregistration and policy hash are committed.
