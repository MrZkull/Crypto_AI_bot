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

## Operational Incidents, Model Drift & Pre-Registration Notes (2026-12-23)

- **Protocol Deviation — `INFRA_OUTAGE_DB_QUOTA` (2026-12-21T13:31Z):** Legacy shared Neon Free project `cryptobot-x01-exercise` (`ep-delicate-union-biy0gvjn`) hit its 5 GB/month network-transfer ceiling (resets ~2027-01-01). All F09 4H / F10 1D bars missed during this outage are explicitly tagged **`INFRA_OUTAGE_DB_QUOTA`** (excluded from strategy signal-rate denominators; retained in infrastructure uptime denominators). Resolved same day by provisioning 3 additional isolated `$0` Neon Free projects (`cryptobot-f09_New`, `cryptobot-f10_New`, `cryptobot-x01_New`), leaving `a01db` untouched (`20 GB/mo` combined free transfer). On reset day (~Jan 1), execute one final read-only `pg_dump` from `cryptobot-x01-exercise` for archival.
- **A01 Pre-Interim Blinding & Model Drift Tag (2026-12-22):**
  - Pre-interim (`effective_clusters < 125`), dashboard endpoints (`/api/a01/shadow`, `/api/trades/history?lane=A01_SHADOW`) and UI (`a01ResolvedTable`) redact all outcome-paired fields (`y_win`, `realized_r`, `close_price`, `RAW WIN`/`RAW LOSS`, `AVOIDED LOSS`). Operational metrics only (`ParseFail%`, `Throttled`, `AvgLat`, `ReturnedModel`, `action`, `decision_ts`).
  - `gemini_flash` (`EXPLORATORY_ONLY`, **NOT** in `ensemble_primary_v1`) is operationally tagged **`MODEL_DRIFT_OBSERVED`** (`2026-12-22`): Google returned `gemini-3.5-flash,gemini-3.6-flash` (`ParseFail=63.64%`, `Throttled=4`). Excluded from comparative analysis post-drift date. Primary arm remains strictly `gemini_flash_lite` (`gemini-3.5-flash-lite`) + `groq_gpt_oss` (`openai/gpt-oss-120b`), both `0%` parse fail.
  - OpenRouter `:free` models (`openrouter_nemotron_free`, `openrouter_glm_free`, `openrouter_gemma_free`) are operationally tagged **`EXPLORATORY_DEGRADED`** (`max_retries=1`, no alert spam).
- **`NEARUSDT` Execution Audit (`run 51006722763`, `2026-12-22T08:06Z`) & Duplicate Bar (`run 51040939340`, `11:04Z`):**
  - **Sizing root cause (`$5.00` risk = `0.062%` of `$8,031.06` equity):** `scripts/run_f09_testnet_live.py:944` defaults `tier_cap_usdc=Decimal("500")`, and `exchange_reliability.py:494` computes `sizing_equity = min(equity, tier_cap) = $500.00`. `1% × $500 = $5.00` risk → `40.1 units` (`$83.71` notional). Separately, `resolve_default_tier_name()` (`scripts/run_f09_testnet_live.py:96-114`) matches `T0_MICRO` first when iterating `DEFAULT_EQUITY_TIERS`. Left untouched to preserve frozen `exec_code_hash=5cc3e0a9ab514e03d0a2a375405c1e7b8964a8777cd0559a8a1bf2900d6a28fe`; tracked via `intended_risk_usdc` / `actual_risk_usdc` telemetry in `scripts/f09_funnel_report.py`.
  - **Run `51040939340` (`11:04Z`) skip confirmation:** Exact logged reason was **`MISSED_ENTRY_WINDOW`** (`late_run_entries_skipped: true`), **not** idempotency (run arrived ~3h after `08:00Z` close).
  - **Spread & Cost Pre-Registration Note:** `NEARUSDT` entered with `spread_bps=34.917` (vs `21.0 bps` assumed round-trip cost budget including `7 bps` taker fees). Any future max-spread admission rule must be pre-registered as a new spec version alongside paired Mainnet-vs-Testnet bar-close spread logging; frozen F09 is not altered mid-study.
- **Gate E Minimum Sample Confirmation:** `f09_graduation_gates.py:39` requires `min_prospective_trades = 80` for **all** tiers (`Tier 1: 0.80`, `Tier 2: 0.90`, `Tier 3: 0.95`). Parallel all-pairs shadow remains the honest path to avoid loosening F09.
- **Q-A Funding Counterfactual Trial Registration (`OBS_FUNDING_SIGN_SPLIT_V1`):** Observation-only sign-split tracking (`CROWD_WITH_TRADE` vs `CROWD_AGAINST_TRADE`) for `|funding_zscore_72h| >= 2.20`, reporting eligible base rate and bar-clustered effective sample size (registered as 1 exploratory trial).
- **Weekly Encrypted Backup & Restore-Test Runbook (Zero Cost):**
  - Run **weekly** (not nightly, to conserve 5 GB/mo egress per project) from a trusted operator machine or private encrypted artifact workflow: `pg_dump --format=custom --no-owner --no-acl "$DSN" | gpg --symmetric --cipher-algo AES256 -o "backup_${LANE}_$(date -u +%Y%m%d).dump.gpg"`.
  - Keep the decryption passphrase **offline** (never in GitHub secrets alongside DB DSNs).
  - Perform a **quarterly restore test** into a disposable local Postgres container (`pg_restore --list` + table row counts + `scripts/check_schema_parity.py --strict`).
- **Security Reminder:** Rotate least-privilege Neon role passwords via `scripts/setup_lane_neon_db.py --reset-passwords` (without pasting terminal output into chat) if any generated passwords were ever shared in logs or transcripts.

## Mentor Feedback & Pre-Registration Clarifications (2026-12-23)

- **`NEARUSDT` Trade Status & Cost Clarification (`run 51318109797`):** Confirmed **CLOSED** (`open_positions_count=0`, settled `Equity=8029.0 USDC`). Note on R-cost: `$500` tier cap shrinks notional and risk together, so cost in R equals `cost_bps / stop_distance_pct`. With a `5.97%` stop (`2.2107` vs `2.0861`), `41.9 bps` (`34.9 bps` spread + `7 bps` taker fee) equals **`~0.070R`** vs **`~0.035R`** at `21 bps` — the extra drag is from the wide spread, not small size.
- **B1 Strict A01 Pre-Interim Blinding (`N < 125`):** Raw rows remain stored in `a01db`, while dashboard/API responses pre-interim expose operational metrics only (`models_tracked`, `open/resolved` counts, `ParseFail%`, `Throttled`, `AvgLat`, `ReturnedModel`, `Cost`) and redact all per-trade symbols, dates, entries, stops, and outcomes.
- **B2 Material Behavioral Drift Threshold (`A01`):** Trivial `returned_model` string alias changes alone do not force a 6-month clock reset unless accompanied by **material behavioral drift** (`canary_parse_failure_rate > 0.20` OR `canary_action_agreement < 1.0` across `A01_BEHAVIORAL_CANARY_PACKETS`).
- **B4 Counterfactual Entry Superseded (`SIGNAL_BAR_CLOSE` -> `NEXT_BAR_OPEN`):** All prior counterfactual reports using signal-bar close (including the earlier `-0.70R` and `-0.4447R` summaries in `artifacts/f09_funnel_shadow_book.json`) are **SUPERSEDED** by `NEXT_BAR_OPEN` entry simulation in `scripts/f09_funnel_report.py`.
- **B5 Decision-Time Spread & `±10 bps` Depth Archive:** Captured passively (`0` orders) via `scripts/log_bar_close_spreads.py` and `.github/workflows/f09_spread_snapshot.yml` (`workflow_run` on F09 execution start so `.github/workflows/pipeline_f09_4h_testnet.yml` and `exec_code_hash` stay frozen) into compressed weekly files (`data/spread_archives/YYYY-Www.json.gz`).
- **Part C Trial & Dump Policy:** `OBS_FUNDING_SIGN_SPLIT_V1` (`TRIAL-0006` in `research/trial_registry.json`) requires **`>= 40` effective bar clusters per bucket** before inference. On `cryptobot-x01-exercise` reset day (confirm exact UTC reset in Neon Console / Consumption API first), run one read-only `pg_dump` and complete a local `pg_restore` verification once.




## 2026-12-29 — Full Audit Batched Maintenance Window (`exec_code_hash` `5cc3e0a9...` → `44c9bf2f...`)
- **Reason (single batched hash transition; all 3 frozen strategy specs untouched):**
  1. `deribit_execution_gateway.py`: Fixed reconcile blind spot where a `CANCELLED` partial-fill `PROTECTED` parent (`NEARUSDT` `d4d3e396` / `USDC-SLMB-279335`) stayed silently `PROTECTED` when `client.get_order(child_oid)` returned `None`; now attempts immediate label lookup before Testnet's ~7-day history purge, and if verified flat across 2 snapshots with zero open orders, cancels the orphan zero-fill child, deactivates protection links, and escalates parent to `FLAT_UNEXPLAINED`. Also logs warnings instead of silently swallowing `protected_entry_intents` / `active_protection_links` errors.
  2. `scripts/run_f09_testnet_live.py`: Fixed missing `import time` (latent `NameError` in canary fallback flatten), fixed `PageHinkleyDriftDetector` persistence bug (`min_cum_sum` → `ext_sum`), fixed `SYMBOL_MAP` dict-vs-str bug (`max_sector=3` was silently dead), fixed `client.gateway` → `client.execution_gateway` (`stuck_blocker_alert_2h` / `reconcile_still_blocking` were always empty), surfaced `candle_fetch_errors` and failed closed on new entries (`HOLD_MARKET_DATA_INCOMPLETE`) when BTC or >20% of coins fail to fetch (still ratchets open stops), persisted `slippage_drift_detector` state & `mainnet_shadow_record` to Neon + wrote `SIGNAL_*`/blocked entries to `f09_funnel_shadow_book`, and logged diagnostic `funding_8h_bps` / `funding_low_base_flag` telemetry without altering frozen F09 signal rules.
  3. `f09_neon_telemetry.py`: Added `load_latest_f09_slippage_drift_state_postgres()` and idempotent `persist_f09_funnel_shadow_entries_postgres()`.
  4. `.github/workflows/pipeline_f09_4h_testnet.yml`: Added shadow artifact upload + `if: failure() || cancelled()` Telegram alert step.
- **Non-hashed fixes in same PR:** Watchtower F09/F10 DB routing (`scripts/ai_system_eye.py` + `pipeline_ai_watcher.yml`), F10 pre-lease candle fetch + `(5,10)` timeouts + `fetch_errors` + snapshot-while-halted (`scripts/run_f10_testnet_live.py`), Telegram alerts on F10/X01/A01 workflows, `email_tracker.json` untracked + `/api/email_tracker` PII masking (`dashboard.py`), and History tab dashed red/green `EST · LOSS`/`EST · WIN` display (`dashboard_static/index.html`, still excluded from verified KPIs).
- **Frozen specs verified untouched:** `config/f09_spec_v1.json`, `config/f10_spec_v1.json`, `config/a01_spec_v1.json`.

## 2026-12-30 — PR #52 Post-Audit Patch (`exec_code_hash` `44c9bf2f...` → `c576583b...`)
- **Reason (all 3 frozen strategy specs untouched):**
  1. `dashboard.py` & `email_tracker.json`: Removed `gh_push(EMAIL_TRACKER_FILE, logs)` (GitHub Contents API bypassed `.gitignore` and re-created `email_tracker.json` publicly on `main` in `b0dc43a9`), masked recipient emails before writing locally in `_log_email_attempt()`, and untracked `email_tracker.json`.
  2. `scripts/run_f09_testnet_live.py`: Wired `gateway.reconcile_unresolved_intents(client, lane="F09", dry_run=not allow_live_orders)` inside `execute_f09_testnet_cycle()` before trailing-stop ratchets (matching F10) and surfaced any runtime reconcile exception in `reconcile_skipped_errors` so stuck `CANCELLED` partial-fill `PROTECTED` parents (e.g., `NEARUSDT` `d4d3e396`) auto-reconcile instead of remaining silently unexamined.
  3. `scripts/run_f09_testnet_live.py`: Added explicit `TESTNET_BOOK_EMPTY` (for sentinel `spread_pct >= 999` or non-positive `best_bid`/`best_ask`) and `TESTNET_WIDE_SPREAD` (`spread_pct >= 0.01`, i.e., `>= 100 bps`) skip codes so empty/broken Testnet order books are never misreported as `COST_GATE:COST_TO_ATR_EXCEEDED:SKIP_LOW_ATR_EDGE` (`9990000.0 bps`), while keeping those signals captured in `mainnet_shadow_record` and `f09_funnel_shadow_book`.
- **Frozen specs verified untouched:** `config/f09_spec_v1.json`, `config/f10_spec_v1.json`, `config/a01_spec_v1.json`.
