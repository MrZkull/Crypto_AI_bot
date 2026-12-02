# Phase 2D Run #360 — Local Evidence Comparison

**Prepared:** 2026-10-14  
**Scope:** Read-only evidence verification. No project files, ledgers, models, workflow files, Git refs, or execution modes were modified.

## Source-of-truth decision

Use the paired files from GitHub Actions **Run #360** as the authoritative snapshot for reporting as of `2026-10-14T12:06:35.632961Z`:

- Workflow run: [#360](https://github.com/MrZkull/Crypto_AI_bot/actions/runs/38560693801)
- Run ID: `38560693801`
- Artifact: `phase2d-state`, artifact ID `11892495626`
- Run checkout commit: `b7c15d579e9471e4eb3a4fa633c24ad2b99596cb`
- Run status: `success`; research status: `ACCUMULATING` (not promotion approval)

The downloaded standalone files match the expected hashes and the corresponding entries inside the original artifact ZIP **byte-for-byte**:

| File | Bytes | SHA-256 | Records |
|---|---:|---|---:|
| Run #360 observations | 9,749,499 | `96de62dc3afe400f73455aeb02f80a4554ab8f2d5e61cd984b0211cfb7e87909` | 14,746 observations + 3 event records (14,749 JSONL lines) |
| Run #360 experiment ledger | 33,165 | `9aff6b5f07aa4bdfef6d257c77dfbe0d66ef9f2f3597f77bcd7c1c55e2f01446` | 72 records: 70 `PHASE2D_RUN` + 2 `F08_CHECKPOINT_EVALUATED` |

Original artifact archive size: 1,289,418 bytes. ZIP integrity check and pairwise byte comparisons passed.

## Observation summary

- Models: candidate 2,868; production 11,878.
- Statuses: `TP` 6,549; `SL` 6,615; `EXPIRED` 1,558; `AMBIGUOUS` 24.
- Resolved clean (`TP`, `SL`, `EXPIRED`) counts: candidate 2,864; production 11,858.
- All lines parsed as JSON; no malformed records were observed.

## Official checkpoint events (read from the experiment ledger; not recomputed)

### C15 — CHECKPOINT_CONTINUE

- Resolved cutoff: `2026-10-08T20:04:51.898909+00:00`
- Candidate clean n: 1,800; production clean n: 7,950
- Bootstrap: 10,000 rounds; seed 57; confidence 0.9875; alpha spent this look 0.0125
- Candidate net-ATR CI: `[-0.7789888599383139, 0.40507101254663896]`
- Production net-ATR CI: `[0.06738521931879266, 0.8313265820836837]`
- Candidate minus production CI: `[-1.3929147741741688, 0.0781513416485157]`
- Coverage ready: `False`; weekend blocks 4, weekday blocks 11
- Candidate beats production: `False`; candidate profitable: `False`; early harm: `False`

### C20 — CHECKPOINT_CONTINUE

- Resolved cutoff: `2026-10-13T12:05:32.897747+00:00`
- Candidate clean n: 2,813; production clean n: 10,912
- Bootstrap: 10,000 rounds; seed 62; confidence 0.9875; alpha spent this look 0.0125
- Candidate net-ATR CI: `[-0.5192098002625977, 0.7424521766382779]`
- Production net-ATR CI: `[0.0062250184697512385, 0.6338182443672424]`
- Candidate minus production CI: `[-0.8771928288576544, 0.5231270095913574]`
- Coverage ready: `False`; weekend blocks 4, weekday blocks 11
- Candidate beats production: `False`; candidate profitable: `False`; early harm: `False`

## Latest recorded Phase 2D run event

- Run ID: `38560693801`
- Commit: `b7c15d579e9471e4eb3a4fa633c24ad2b99596cb`
- Timestamp: `2026-10-14T12:06:35.632961+00:00`
- Overall status: `ACCUMULATING`
- Candidate blocks / clean n / mean net R: 21 / 2864 / 0.6221438547486031
- Production blocks / clean n / mean net R: 21 / 11858 / 0.23912464159217384

## Comparison with repository-local and recovery candidates

| Candidate | SHA-256 (observations if applicable) | Finding |
|---|---|---|
| Top-level local `research_outputs/phase2d_observations.jsonl` | `504a8b7a18c24b9086024d87de61721e8bc8996bd83154cee8619bb32d043e27` | 10,066 bytes; 16 observations plus event records. Not Run #360. |
| Top-level local `research_outputs/experiment_ledger.jsonl` | `534484127307ec9880b70b4179c0f93a8a4bd197a205fdeac59d6c8ddb291a7a` | 18,121 bytes; 10 records, no official checkpoint events. Not Run #360. |
| `_f08_recovery/phase2d_observations_recovered.jsonl` and `_f08_restore_test/phase2d_observations.jsonl` | `493b9353f0d0ac69a4e8d518636bae8e2f8fc5185e580efe5757c8534833c165` | 6,390,923 bytes; 9,750 observations + 3 events. Older recovery candidate; not Run #360. |
| `_f08_count_verify/run243/research_outputs/phase2d_observations.jsonl` | `2333d5af0be4ab9c7aaade46bbf7fc076d735e2d86d001008cf50610c0e0c8df` | 5,234,533 bytes; 8,044 observations + 3 events. Different historical snapshot. |
| `_f08_count_verify/run287/research_outputs/phase2d_observations.jsonl` | `2a36957b2e8ef02020e5757536b4ea45f07c0959640ae2d036dd24ff13c8a60d` | 4,090,297 bytes; 6,341 observations + 3 events. Different historical snapshot. |
| Committed `research_outputs/F08_AUDIT_ARCHIVE/reconciliation_artifact/` | See prior handover | Historical Run #149 reconciliation, 2,229 observations; not Run #360. |

The top-level ledgers, recovery files, and older backups remain separate recovery candidates. They were **not** concatenated, overwritten, or adopted as the latest source.

## GitHub read-only state checked for this comparison

- Repository default branch: `main`; visibility at the time of check: `public` (the user has stated this is temporary/intended).
- Run #360 artifact ID `11892495626` was listed as unexpired with expiry `2026-10-28T12:06:36Z`.
- The connector’s open PR listing returned PR #1, “Dashboard: balance reporting, UI/risk tuning, deployment updates, and diagnostic compile.” No PR operation was performed. This read-only listing is not a local branch-status check.

## Recommended next action

Implement the two reporting scripts and tests **against explicit Run #360 evidence file paths**, writing reports only beneath `reports/`. The code should reject a source file whose SHA-256 does not match the supplied expected Run #360 digest, and should not write to `research_outputs/`. Keep Run #360 originals read-only; do not replace local F08 working files. Do not change F08 gates, model features/thresholds, workflows, or execution modes in this first scoped change.

**Safety remains unchanged:** production `PREDICT_ONLY`; Stage 2E `PAPER_ONLY`; no GitHub push, workflow dispatch, or live trading performed as part of this comparison.
