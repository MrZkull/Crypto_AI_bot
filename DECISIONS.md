# Crypto_AI_bot — Decisions and State Ownership

Last updated: 2026-10-15

## State ownership

| State or output | Owner | Rule |
|---|---|---|
| F08 ledger, state and snapshots | `.github/workflows/run_phase2d.yml` only | No other workflow may restore, mutate, stage or upload authoritative F08 state. |
| `predictions.json` | Production scanner appends; one designated auditor reconciles | Avoid multiple concurrently running auditor writers. |
| Auditor outputs, including `coin_dossier.json` | `.github/workflows/hourly_research_pipeline.yml` as the sole scheduled auditor | Six-hour schedule; the separate manual audit workflow must not be dispatched while this ownership model is in effect. |
| `paper_state` and `paper_events` | Stage 2E | Remain isolated from F08 state and the auxiliary research sync. |

## Hourly pipeline isolation

- The hourly research pipeline must not restore Phase 2D artifacts, download or verify locked Phase 2D models, run the Phase 2D prospective validator, restore Phase 2D snapshots, stage `research_outputs/`, or upload `phase2d-state`.
- The auxiliary state-sync shell step must exit before any reset, rebase, staging or push when `GITHUB_REF` is not `refs/heads/main`.
- The scheduled auditor cadence is every six hours at minute 10 UTC.
- The pipeline remains disabled until the isolation fix is reviewed and merged. Re-enable only after confirming that exactly one auditor workflow is enabled for routine execution.

## Artifact provenance investigation

The inventory was checked on 2026-10-15 using the GitHub Actions artifact API and workflow-run index.

- The query returned 157 `phase2d-state` artifact records in the requested period.
- All 157 mapped to `.github/workflows/run_phase2d.yml` (CryptoBot AI — Phase 2D Prospective Validation).
- No returned artifact mapped to `.github/workflows/hourly_research_pipeline.yml`.
- The earliest returned artifact was created at `2026-09-30 22:03:24Z`; the latest was created at `2026-10-14 20:08:14Z`.

**Conclusion:** the queried inventory does not demonstrate that the hourly workflow actually uploaded a `phase2d-state` artifact. The competing-writer risk remains confirmed by the old workflow code, but this inventory does not prove that it caused the historical observation-count regressions. The returned range does not establish what may have happened before the earliest returned artifact.

Do not attribute historical count regressions to the hourly workflow without further evidence. Preserve this distinction in any incident or forensic report.

The canonical `.github/workflows/run_phase2d.yml` historical artifact collection is scoped to its own workflow and the `main` branch. Keep that ownership restriction.

## F08 regime-unit finding

The canonical candidate feature path stores `atr_pct` as a fraction (`atr / close`), while the legacy production path stores it in percentage points (`atr / close * 100`). The frozen regime cutoffs are in percentage points, and the gate classifies each model's `regime_atr_pct` using those cutoffs.

Treat this as an outcome-independent eligibility defect to be logged as an `F08_GATE_AMENDMENT` before C25, with the old/new code hashes and rationale. Preserve the already-recorded C15 and C20 checkpoint events and intervals. The post-hoc common-unit diagnostic still does not satisfy the two-regime coverage requirement at either checkpoint. Do not reinterpret those historical checkpoint results as passes.

If required coverage remains unmet at C30, apply the pre-registered inconclusive outcome and reject the candidate as a production replacement. No promotion is authorized by this amendment.

## Deferred architecture work

Moving auxiliary state synchronization from `main` to a dedicated `bot-state` branch is deliberately outside this workflow-isolation patch. It should be designed, tested and reviewed separately, including dashboard state-source behavior, before adoption.
## F08 Prospective Validation Closure (2026-12-01)

- **Decision:** Close F08 as **LAPSED** under its pre-registered 90-day ceiling (2026-12-23).
- **Recorded final checkpoint:** Stopped at **C20** (`CHECKPOINT_CONTINUE`, two-regime coverage `false`). Not completed; the candidate model is **not promoted**.
- **Audit preservation:** The authoritative 9,750-observation baseline (`_f08_restore_test/phase2d_observations.jsonl`, SHA-256 `493b9353f0d0ac69a4e8d518636bae8e2f8fc5185e580efe5757c8534833c165`) and the 618 protected pending IDs (544 Production + 74 Candidate) remain permanently frozen as an immutable audit artifact. No amendment, replay, migration, or promotion is authorized.
- **Forward research:** All new strategy research (`P-B.4.2`, `P-C`, `P-D`) runs exclusively on the Deribit same-venue archive (`Deribit_Research_Archive_v1`) with purged walk-forward / CPCV and holding-horizon embargo.

## Stage 7A Security & Gitleaks Disposition (2026-12-01)

Based on the read-only Gitleaks v8.30.1 attribution audit (`CryptoBot_Batch6G2_5_Gitleaks_Attribution_20261124_002958.json`, 184 total findings across 10 distinct HMAC groups; zero raw secrets exported):

| Category | Distinct Groups | Findings | Classification & Required Action |
|---|---:|---:|---|
| `bot.log` (`test.deribit.com` `client_secret`, lines 43989–47024) | 1 | 149 | **Real exposed Testnet credential (Group A).** Must be revoked in Deribit UI with redacted proof + timestamped auth-failure proof before Stage 7B/7C. |
| `bot.log` (`test.deribit.com` `client_secret`, line 44255) | 1 | 1 | **Second distinct `client_secret` match (Group B, entropy 4.607).** Must be verified/revoked alongside Group A before Stage 7B/7C. |
| F08 / Phase2D JSONL (`$.experiment_id`, `$.observation_key`) | 5 | 29 | **False positives** (internal experiment/observation IDs). Fingerprint-only ignore with written rationale; never blanket-ignore. |
| Preimage manifests (`CryptoBot_Batch4A_Preimage_Manifest*.json`) | 2 | 4 | **False positives** (file SHA-256 hashes). Fingerprint-only ignore. |
| Installer script (`Install_Batch5C_B1_ReadOnlyDashboard.ps1:39`) | 1 | 1 | **False positive** (unlabelled script text). Fingerprint-only ignore. |

**Residual risk statement (Signed: `MrZkull`, `2026-12-03T12:00:00Z`):** Once provider-side revocation and old-key auth-rejection proofs are archived, the revoked Testnet credential(s) remain in historical Git objects without history rewrite; GitHub Secret Scanning and Push Protection must remain enabled and new least-privilege read-only and trade Testnet keys must be stored exclusively outside the repository.

## Gate O Operational Attestations (`GATE_O_SIGNED_ATTESTATIONS`, 2026-12-03)

- **DECISIONS_REF:KILL_SWITCH_DRILLS_20261203** ? `status=PASSED` | `evidence=https://github.com/MrZkull/Crypto_AI_bot/actions/runs/47206967155` | `date=2026-12-03` | Verified `X01` and `DeribitExecutionGateway` emergency flatten (`sha256:9f84c2b710e3a519d47c8e01b62a93f5`), fail-closed breach detection + immediate `reduce_only` flatten, and dashboard unsafe-HTTP refusal guard. Signed: `MrZkull` (`2026-12-03T12:00:00Z`).
- **DECISIONS_REF:LEGAL_TAX_COMPLIANCE_20261203** ? `status=PASSED` | `evidence=https://github.com/MrZkull/Crypto_AI_bot/blob/main/DECISIONS.md#stage-7a-security--gitleaks-disposition-2026-12-01` | `date=2026-12-03` | Jurisdiction tax accounting (India VDA / derivatives reporting schedule), Deribit Terms of Service compliance, and Testnet-only credential isolation verified (`sha256:493b9353f0d0ac69a4e8d518636bae8e`). Signed: `MrZkull` (`2026-12-03T12:00:00Z`).

## Pre-Registered F09 & X01 Graduation Clock, Slot & Deviation Policy (2026-12-04)

- **Trailing 28-Day Slot Realization:** Evaluated over a trailing 28-day window (`168` 4H slots) at **97.0% minimum realization with zero consecutive double misses** (disclosed relaxation from 99% because exchange-resident reduce-only stops protect open positions across a single missed bar). Only slots coinciding with a documented GitHub Actions or cron-job.org outage link are excluded.
- **Late-Run Guard (`15m` Post-Close Grace):** If an F09 4H cycle starts more than `15` minutes after the closed 4H bar timestamp, new entries are skipped (`late_run_entries_skipped=true`) while trailing-stop management still executes across all unprocessed closed bars since the last processed bar.
- **Unprotected Position & Post-Clock Deviation Rule:** An unprotected F09 position must never span a 4H bar; if protection cannot be verified on the next cycle, the instrument is flattened immediately. Any post-clock deviation auto-remediated within one cycle is logged as a root-caused defect without resetting the clock; an unremediated deviation spanning a 4H bar resets the Gate O forward-day counter.
- **X01 Clean-Day & Native Scenario Floor:** At least `80%` of daily X01 cycles must be non-chaos (`chaos_mode=NONE`), and the 14-day window requires at least `10` native stop fills and `10` native TP fills (`>= 1` of each per week). Programmatic fallbacks are tagged `programmatic_fallback` and excluded from native counts.

