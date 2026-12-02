# Stage 6H.6B — Entry submission, acknowledgement and UNKNOWN integration

## Scope

This batch connects the existing trade executor's entry-attempt record to the durable, fenced Deribit Testnet execution gateway. It closes the missing runtime construction/binding seam and creates an explicit correlation between the local trade snapshot and the canonical ledger intent. It does not change the top-level authorization gate.

## What changed

1. `execution_runtime.py` provides one explicit runtime constructor. It refuses to bind unless the client is write-enabled and points at the Deribit Testnet base, the Testnet mutation gate is explicitly true, the selected backend is PostgreSQL, shared storage is required, writer fencing is required, runtime schema initialization is false, and TLS mode is `verify-full`. It requires account and owner identifiers plus a DSN from a secret-managed environment variable. It never prompts for or prints the DSN, never falls back to SQLite, never applies migrations, and suppresses database-driver exception text that might contain connection details.
2. The scanner's already-gated mutation-client construction now invokes the runtime binder before `test_connection()`. The binder is reached only if `_execution_allows_management()` returns true. `ORDER_LIFECYCLE_COORDINATOR_INTEGRATED` remains `False`, so this path remains unreachable in this release.
3. `DeribitClient.place_market_order()` now propagates an explicit `DeribitRPCError` when a durable gateway is bound. The gateway records the intent as `REJECTED` before the exception reaches `trade_executor`. Without a gateway, the previous empty-response behavior remains unchanged.
4. The gateway now treats nonterminal acknowledgements for IOC requests as `UNKNOWN`. If a partial fill is present, it is recorded first; the order is then latched `UNKNOWN` so an IOC order that remains open or nonterminal cannot be mistaken for a completed disposition.
5. The local trade snapshot records the canonical ledger `intent_id`, state and exchange order ID. If a durable row cannot be found after an entry dispatch/rejection, local state is held as `UNKNOWN`; no retry is enabled.

## Persistence and event order

For an entry request, the gateway sequence is:

`validate client label/instrument/quantity -> INSERT durable intent -> claim submission (SUBMITTING) -> call Deribit -> persist REJECTED / ACKNOWLEDGED / PARTIALLY_FILLED / FILLED / UNKNOWN -> link canonical intent ID into local trade snapshot`.

An ambiguous transport/response or a failed lifecycle commit remains `UNKNOWN`. A duplicate client label is rejected before a second exchange callback. No blind retry is introduced.

## Runtime prerequisites (not enabled by this installer)

When a separately reviewed release eventually changes the top-level coordinator gate, the runtime must provide all of the following through its secret/configuration manager:

- `DERIBIT_TESTNET_MUTATIONS_ENABLED=true`
- `EXECUTION_LEDGER_BACKEND=postgresql`
- `EXECUTION_LEDGER_SHARED_REQUIRED=true`
- `EXECUTION_LEDGER_REQUIRE_WRITER_FENCE=true`
- `EXECUTION_LEDGER_INITIALIZE_SCHEMA=false`
- `EXECUTION_LEDGER_SSLMODE=verify-full`
- `EXECUTION_LEDGER_DSN` (secret; do not place in logs, arguments, reports or chat)
- `DERIBIT_EXECUTION_ACCOUNT_ID`
- `EXECUTION_OWNER_ID`

The code uses a shared PostgreSQL backend only. Migrations 008/009 must be separately reviewed/applied by the migration owner before this runtime can initialize. This batch performs no DB connection during installation or tests.

## Qualification performed

- Focused regression: **236 passed, 2 skipped**.
- New Stage 6H.6B tests: **9 passed**.
- The two skips are the same DSN-gated PostgreSQL integration tests; no live PostgreSQL test was executed.
- Tests use a temporary SQLite ledger, fake Deribit callbacks, mocked runtime factories and synthetic failure responses only.
- Tests prove intent committed as `SUBMITTING` before the fake exchange callback, fill/rejection persisted after callback, transport ambiguity becomes `UNKNOWN`, duplicate labels do not dispatch twice, nonterminal IOC acknowledgement becomes `UNKNOWN`, runtime refuses SQLite or unsafe TLS/schema settings, and runtime binding uses required shared PostgreSQL/fencing configuration.
- Python compilation passed for all changed Python files.

## Explicit non-authorization

`ORDER_LIFECYCLE_COORDINATOR_INTEGRATED` remains `False`. No exchange credentials are loaded by the installer. No exchange call, hosted database connection, migration, grant, workflow dispatch, Render action, Docker invocation, deployment, Git mutation or Mainnet action was performed. Testnet remains read-only and Mainnet remains disabled.

## Remaining exit gates

- Review and successfully complete the Neon read-only preflight; the user's latest v1.0.1 run remains `READ_ONLY_INSPECTION_INCOMPLETE` until its result ZIP is inspected.
- Review the live schema/permissions for migrations 008/009, including `run_leases.generation` and all new tables/sequences.
- Apply owner migrations only in a separately approved window with verified backup/restore and explicit owner authorization.
- Execute the PostgreSQL-specific integration suite with zero failures/skips after migration; prove two independent connections contend on the same lease and stale generations are rejected at commit.
- Prove fresh-runner recovery from canonical shared database state only.
- Complete combined entry/fill/protection/cancel/edit fault matrix and independent review.
- Keep the coordinator gate false until all gates are independently satisfied and a separate authorization decision is made.
