# F10 Pre-Registration & Mentor Sign-Off Record

**Spec ID:** `F10_DAILY_ZARATTINI_ENSEMBLE_SHADOW_AND_TESTNET`  
**Status:** `FROZEN_FOR_FORWARD_STUDY` (parameter edits prohibited until study closes)  
**Pre-Registration Commit Anchor (Audit Baseline):** `82b415eb` (PR #28 merge on `main`)  

---

## 1. Frozen Cryptographic Hashes & Trial Count (`N`)

| Artifact | Value / SHA-256 | Notes |
| :--- | :--- | :--- |
| `f10_spec_hash` (`config/f10_spec_v1.json`) | `4c0d92f77c856946d20f0876b39f5a07b03462d9d22dc3ffd64acecee99bea92` | Enforced fail-closed at startup in `f10_daily_ensemble.verify_f10_spec_freeze()` and `scripts/run_f10_testnet_live.py`; written to every `f10_forward_cycles.spec_hash` row; CI fails on any edit to `config/f10_spec_v1.json`. |
| `audit_script_sha256` (`research/f10_strategy_audit.py`) | `3cae6ebb315de7f096f53d49675904eba2ea484c344feb2c1c971956f0c321f9` | Updated to print `sum_m2` ($\sum m_c^2$) explicitly alongside Kish `eff_n_kish`. Original commit baseline `2bd19db1` / `0156e8b7`. |
| `data_hash` (26 `data/historical/*_4h.parquet` files) | `da8a9fa101103529bc1f0497d689db5ffecd68491df42c6c613d3d608db9d292` | SHA-256 over sorted `(filename + NUL + bytes)` of all 26 `*_4h.parquet` files (`2023-01-22` to `2026-09-16`). |
| `exec_code_hash` (`f09_run_contract.py`) | `44c9bf2f7a01672118c7187da8fa93a1add6c2bc917a2e629e9b1b1c4f423f2d` | Updated once in 2026-12-29 batched maintenance window from `5cc3e0a9...` (F09/gateway fixes only; F10 spec unchanged). |
| Honest Cumulative Trial Count (`N`) | `120` | Encompasses all 10 F10 variants audited plus prior F09 / 4H / mutation variants evaluated on the archive. Fixed permanently for forward DSR evaluation. |

---

## 2. Explicit Role Split & Selection-Bias Disclosure

1. **Testnet Lane (`deribit_testnet_f10` / `f10db`):** Validates **execution mechanics only** (order lifecycle, native stop placement, 4H ATR stop ratchets, reconciliation, halt guards, `allow_silent_min_lot_clipping: false`, `counts_toward_f09_strategy: false`). Live variant is frozen as `1D_ENS_20_40_60_ALIGNED`.
2. **Mainnet Shadow Book (All 3 `1D_ENS_*` Variants):** Carries **all edge evidence**, running identically over all 26+ Mainnet symbols with live Deribit funding (`interest_1h`), 21 bps round-trip fees, gap-through-stop fills, and `max_concurrent_positions = 6` / `max_portfolio_heat_fraction = 0.03` (0.5% risk per trade).
3. **Selection-Bias Disclosure:** Choosing `1D_ENS_20_40_60_ALIGNED` for the Testnet live lane after inspecting archive bootstrap confidence intervals (`PBO = 0.357`, `mean_oos_rank = 0.474`, archive `DSR@N=120 = 0.849 < 0.95`) is a post-hoc tie-break and **not** evidence of edge. Variant comparison stays unconfounded in the 3-variant shadow book.

---

## 3. Baseline Expectations & Backtest Reconciliation

Setting expectations in advance so ordinary flat periods or drawdowns do not trigger mid-study tuning:

- **Expected Trade Cadence (Capped 6 slots, 0.5% risk, 3.65-year archive median):** ~64 trades/year (`234` trades over `3.65` years). The `20/40/60` aligned variant may sit **flat for multiple weeks** during choppy or counter-trend regimes; do not switch variants or relax filters on impatience.
- **Expected Return / Risk Baseline (1,000-draw random tie-break Monte Carlo):**
  - `1D_ENS_20_40_60_ALIGNED`: `mean_r_p5 = +0.306R`, `mean_r_median = +0.383R`, `mean_r_p95 = +0.461R`, `pf_median = 2.01`, `max_dd_median = 11.07%`.
  - At `~64` trades/year and `0.5%` risk per trade, median expectancy implies roughly **~+12%/year** with **~11% drawdown** (`Calmar ~ 1.0`) **before** any unmodeled live survivorship haircut or Testnet/live liquidity impact.
  - The deterministic volume-ranked capped draw (`+0.468R`, `PF = 2.24`, `max_dd = 11.45%`) sits above the 95th MC percentile (`+0.461R`) and is explicitly treated as **one favorable tie-break draw**, not the expected mean.
- **Archive `0.167R` vs `0.468R` Clarification:** The earlier audit capped open heat at `4R` (4 concurrent slots at 1% risk), whereas `config/f10_spec_v1.json` freezes `max_concurrent_positions = 6` at `0.5%` risk (`3.0%` heat = `6R`). Different slot cap, not a contradiction.
- **Kish `eff_n_kish = 131.6` Clarification:** `research/f10_strategy_audit.py` now outputs `sum_m2` directly:
  - `1D_ENS_20_40_60_ALIGNED` (capped): `trades = 234`, `exit_days = 161`, `sum_m2 = 416` -> `234^2 / 416 = 131.6`.
  - `1D_ENS_10_20_40_COUNTER05` (capped): `trades = 249`, `exit_days = 173`, `sum_m2 = 471` -> `249^2 / 471 = 131.6`.
- **Archive Regime & Last-180-Day Check (`1%` uncapped / `0.5%` capped):**
  - `1D_ENS_20_40_60_ALIGNED`: `2023: +0.163R`, `2024: +0.560R`, `2025: +0.117R`, `2026: +0.119R`; last 180d capped `-0.072R` (`39` trades, `sum_m2 = 59`, `eff_n_kish = 25.8`).
  - `MinTRL` vs `SR > 0` on the archive: `307.8` days (`0.84` years, `1D_ENS_20_40_60_ALIGNED`) to `366.6` days (`1D_ENS_10_20_40_COUNTER05`); if forward Sharpe is half backtest, MinTRL scales ~4x (~3+ years).

---

## 4. Hard Risk Limits, Halt Rules & Promotion Criteria

- **Drawdown Halt (`require_manual_restart_after_halt: true`):** Trips if live/shadow drawdown breaches `-10.0R` (`DRAWDOWN_R_LIMIT_BREACHED`) or `-5.0%` equity (`DRAWDOWN_EQUITY_LIMIT_BREACHED`), or on any ledger/gateway `protection_breach` (`PROTECTION_INVARIANT_BREACH`) or emergency unprotected-fill flatten (`UNPROTECTED_FILL_EMERGENCY_FLATTEN`). Once tripped, `f10_halt_state.halted` persists across runs until an operator runs `python scripts/run_f10_testnet_live.py --clear-halt --ack I_ACKNOWLEDGE_F10_MANUAL_RESTART --actor <operator>`.
- **Forward Promotion Criteria:** Requires **forward-only** (post-`82b415eb`) completion of `min_effective_trades_clustered >= 60`, full `MinTRL` window, live funding accrued (`require_live_funding_accrued_in_shadow: true`), and forward-only `DSR >= 0.95` evaluated at fixed `N = 120`.
- **Database Isolation Proof:** Verified in CI (`pytest-full-suite`) against live PostgreSQL via `test_real_postgres_verify_f10_isolation_rejects_excess_privileges_and_accepts_least_privilege` (confirms a role holding `DELETE` on `order_intents` or `UPDATE` on `order_events` is rejected with `RuntimeError`, while a least-privilege writer passes).

---

## 5. Companion Baseline Note: X01 `2026-12-18` Change (`#27` / `#28`)

On `2026-12-18` (PR `#27` / `#28`, `82b415eb`), `scripts/run_x01_testnet_exercise.py` updated scenario selection (`coverage_aware_least_covered` prioritizing 0-count scenarios, plus `attempt` tracking) and `_safe_reduce_only_exit` (`IOC` limit exit first, fallback to `place_reduce_only_market_order`). Both changes affect **X01** scenario scheduling/cleanup accounting (`x01_` only, never F09 or F10).
