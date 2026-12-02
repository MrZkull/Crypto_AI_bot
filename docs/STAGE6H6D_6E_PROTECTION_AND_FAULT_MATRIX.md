# Stage 6H.6D + 6H.6E — Protection Integration, Venue-Halt Guard & Unified Offline Fault Matrix (v1.0.1)

## Scope

This consolidated offline batch closes Stage 6H.6D (position-aware protection, stop repair, deterministic reduce-only exit labeling, and guarded emergency close) and Stage 6H.6E (unified offline fault-injection matrix) on Main Research, adds a 2026 Deribit venue-halt / locked-book pre-check, and fixes a SQLite `BEGIN IMMEDIATE` write-lock leak on stale-writer fence rejection discovered by the fault matrix.

## What Changed

1. **`exchange_reliability.py`**:
   - Added `FailureClass.VENUE_HALTED` and `FailureClass.BOOK_LOCKED` mapped to `FailurePolicy.HOLD`.
   - Moved `self._assert_writer_fence(...)` inside `try:` after `BEGIN IMMEDIATE` across all 9 SQLite ledger methods (`claim_submission`, `begin_mutation`, `finish_mutation`, `resolve_mutation`, `link_exit_order`, `apply_exit_fill`, `mark_flat_verified`, `link_protection_order`, `deactivate_protection_links`) so `StaleWriterFence` always rolls back and never deadlocks active writers.
2. **`trade_executor.py`**:
   - Wired `_confirm_execution_gateway_stop()` into initial stop placement (`execute_trade`) and missing-stop repair (`_replace_missing_orders`) when `deribit.require_execution_gateway is True`.
   - Added deterministic `client_label` (`TP1_LEFTOVER`) to leftover reduce-only market closes in `check_open_trades()`.
   - Added `_venue_allows_order_mutations(deribit, currency="USDC")` fail-closed venue-lock guard.
   - Kept `ORDER_LIFECYCLE_COORDINATOR_INTEGRATED = False`.
3. **`deribit_client.py`**:
   - Added `get_platform_status()` (`/public/status`) and fail-closed `is_venue_locked(currency="USDC")`.
4. **`execution_coordinator.py`**:
   - Removed the duplicate `mark_protected(...)` stub in `ExecutionLedgerProtocol`.
5. **`tests/test_stage6d_6e_protection_and_fault_matrix.py`**:
   - Unified offline fault-injection matrix covering stop placement/repair linkage, under-protected residual latching, stale-generation `WriterFence` rejection without SQLite lock leakage, venue-lock handling, guarded emergency flatten, and fresh-runner recovery.

## Non-Authorization

`ORDER_LIFECYCLE_COORDINATOR_INTEGRATED` remains `False`. Testnet remains read-only. Mainnet remains disabled. No hosted Neon DB calls, migrations, grants, exchange calls, Git writes, workflows, Render, or Docker actions were executed.
