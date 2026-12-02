# Stage 6H.6C — Fill Lifecycle and Restart Recovery

## Scope

This batch extends the installed Stage 6A–6F and 6H.6B Main Research implementation. It adds order-scoped trade-detail verification and persistence for cumulative fills, fee accounting in native currencies, idempotent trade IDs, and read-only restart reconciliation. All state mutations continue to require the active immutable `WriterFence` and transaction-boundary revalidation.

This is an offline source implementation and qualification only. It does not authorize exchange mutations, Testnet orders, unattended execution, Mainnet, hosted PostgreSQL access, migrations, grants, workflow dispatch, Render changes, Docker, or deployment. `ORDER_LIFECYCLE_COORDINATOR_INTEGRATED` remains `False`.

## Fill snapshot contract

`fill_lifecycle.py` normalizes order-scoped trade rows and validates:

- the exact order ID, instrument and direction match the durable intent;
- each trade has a stable trade ID, positive amount and price;
- each trade includes a finite fee and native fee currency (including an explicit zero fee);
- duplicate trade IDs with identical values collapse to one observation; conflicting duplicate IDs fail closed;
- the sum of unique trade amounts must equal the durable cumulative filled quantity for a complete snapshot;
- fees are aggregated by native currency and never netted or converted across currencies;
- the weighted average price is calculated from individual trade quantities and prices.

Deribit exposes a recent trade window and a separate indexed historical store. The gateway queries recent trades first. If those rows do not cover the durable cumulative quantity, it retrieves historical rows and merges both sets by trade ID. This supports orders whose fills straddle the recent/historical boundary. A missing, malformed, delayed or contradictory snapshot blocks further mutation; it is not treated as zero fills or zero fees.

## Durable persistence

Both `exchange_reliability.ExecutionLedger` and `PostgresExecutionLedger` add `record_fill_details`:

- lock the durable parent intent row (SQLite `BEGIN IMMEDIATE`; PostgreSQL `SELECT ... FOR UPDATE`);
- validate exchange order identity against the existing intent;
- compare incoming trade IDs and payloads to the append-only `order_events` history;
- reject changed payload for an already-recorded trade ID;
- persist only newly observed trade IDs in `FILL_TRADE_DETAILS` events;
- require exact cumulative quantity equality when `complete_snapshot=True`;
- recheck `WriterFence` before commit.

No new migration is introduced by this batch. The implementation uses the existing `order_events` table. The Main Research migrations 008/009 remain review-only and are not executed.

## Gateway and recovery integration

`DeribitExecutionGateway` binds to the explicitly write-enabled Deribit Testnet client only for read-only trade lookup. `execution_runtime.bind_durable_testnet_gateway` now explicitly invokes `gateway.bind_exchange_client(client)` after constructing the ledger/gateway and before exposing the gateway through `client.bind_execution_gateway(gateway)`. This gives the gateway its exact-order read-only fill lookup source without adding another exchange mutation path. The gateway validates the client scope and the exact-order history method during binding. For acknowledged fills and exact-label reconciliation, it obtains an order-scoped trade snapshot, validates it, and persists the details with the same writer fence before returning a reconciled outcome. Incomplete fee/fill evidence leaves the account blocked/unknown.

The restart path merges exchange cumulative fill state with durable trade-ID details, deduplicates repeated observations, and applies incremental reduce-only exit allocations idempotently. A fresh SQLite process/ledger test demonstrates recovery from the durable ledger alone; it does not substitute for hosted PostgreSQL fresh-runner proof.

## Offline tests

The focused Stage 6 regression selects the prior 17 modules plus:

- `tests/test_stage6b_entry_integration.py`
- `tests/test_stage6c_fill_lifecycle.py`

Coverage includes normalizing fees/VWAP, required native fee currency, incomplete/mismatched trade snapshots, duplicate trade IDs, changed trade payload rejection, recent/historical store merge, incremental fills, partial exits, parent-child linkage, duplicate replay, and fresh-process recovery.

Expected focused regression result for the package build: **248 passed, 2 skipped**. The two skips are DSN-gated PostgreSQL integration checks intentionally excluded from offline execution. No hosted DB was contacted.

## Deribit API behavior reference

- `private/get_user_trades_by_order` is the order-specific source for all trades associated with an order, including partial fills: https://docs.deribit.com/api-reference/trading/private-get_user_trades_by_order
- Deribit's historical-trades guidance states that `historical=false` returns recent trades (last 24 hours), while `historical=true` returns indexed historical records and excludes the recent window: https://deribit1692970334.zendesk.com/hc/en-us/articles/33675289041821-1-April-2025

The gateway therefore merges recent and historical result sets when the recent set alone does not sum to the durable cumulative fill. Any incomplete or conflicting result fails closed.

## Remaining qualification gates

1. Install this package against the exact Main Research branch/HEAD using the guarded installer.
2. Review the user's result ZIP and backup evidence.
3. Separately qualify the same record-fill-details transaction behavior with actual PostgreSQL after migrations/roles are approved and verified. The current Neon read-only preflight remains incomplete; no retry or migration is implied here.
4. Complete 6H.6D protection/cancel/replace/amend/emergency exit integration.
5. Run 6H.6E unified lifecycle fault matrix and independent review.
6. Keep the coordinator gate False until 6H.6B–6H.6E are complete and independently reviewed.
