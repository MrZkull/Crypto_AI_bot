# GitHub Actions Workflow Directory

> **Note:** GitHub Actions requires active workflow YAML files to reside at the top level of `.github/workflows/`. Active workflows are organized below by category prefix (`ci_`, `testnet_`, `pipeline_`, `ops_`), while retired workflows are archived under `.github/workflows/disabled/`.

## Active Workflows

### CI & Security Gates
- `ci_research_validation.yml`
- `ci_security_dashboard_auth.yml`
- `ci_pull_request_regression.yml`
- `ci_postgres_execution_ledger.yml`

### Testnet Qualification & Risk
- `testnet_deribit_readonly_preflight.yml`
- `testnet_deribit_daily_risk_baseline.yml`

### Trading & Research Pipelines
- `crypto_bot.yml`
- `paper_execution.yml`
- `hourly_research_pipeline.yml`

### Archive & Maintenance Ops
- `ops_canonical_archive_integrity.yml`
- `ops_cleanup_old_runs.yml`

## Disabled / Archived Workflows

- `promote_candidate.yml` (disabled in Actions UI; retained at root for `test_promotion_firewall.py`)
- `run_phase2d.yml` (disabled in Actions UI; retained at root for `test_promotion_firewall.py`)
- `disabled/Diagnose_Funding.yml`
- `disabled/Weekly_exit_report.yml`
- `disabled/archive_phase2d_candidate_release.yml`
- `disabled/audit_workflow.yml`
- `disabled/backtest_workflow.yml`
- `disabled/candidate_scanner.yml`
- `disabled/model_build_release.yml`
- `disabled/phase2b_ablation.yml`
- `disabled/phase2c_stability.yml`
- `disabled/phase2d_schema_probe.yml`
- `disabled/run_ablation.yml`
- `disabled/run_calibration.yml`
- `disabled/run_htf_removal_candidate.yml`
- `disabled/run_screener.yml`
- `disabled/train_model.yml`
