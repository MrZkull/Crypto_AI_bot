# Stage 6A–6F — Consolidated Execution Lifecycle Implementation

**Target:** Main Research `feat/hourly-non-f08-research-isolation` at
`bd11f70c2762094c919a77a2458b062bc684a133`.

**Qualification mode:** Offline SQLite ledger and deterministic fake exchange.
No live database, exchange, Testnet, Mainnet, GitHub workflow, Render service,
Docker daemon, or deployment is used by the installer or its focused tests.

## Implementation scope

- **6A — Mutation gateway and coordinator boundary:** Deribit private mutation
  endpoints are classified centrally. A write-enabled client refuses every
  mutation unless a durable `DeribitExecutionGateway` is bound. The gateway
  creates/claims durable intent before invoking the exchange callback; duplicate
  client labels do not submit twice. Explicit rejections are recorded. Missing,
  malformed, or transport-lost outcomes remain `UNKNOWN` and are never retried.
- **6B — Restart/recovery:** Recovery uses complete read-only signed-position and
  account open-order snapshots, durable ledger state, and a fresh
  `WriterFence` generation. Missing/incomplete snapshots or unexplained state
  block readiness. No runner-local cache is required for the tests.
- **6C — Fills/exits:** Incremental and cumulative fill handling is idempotent;
  duplicate cumulative observations do not double-allocate. Parent/child exit
  links track applied reduce-only fills and prevent over-allocation.
- **6D — Residual exposure/protection:** Required protection is based on the
  entry's cumulative fills less confirmed reduce-only exit allocations. Signed
  exchange position, parent identity, protective order identity, remaining stop
  quantity, instrument, direction and order trigger semantics are checked
  before protection is marked verified. A mismatch fails closed.
- **6E — Break-even/trailing replacement:** Existing stop is amended in place;
  the old order ID, label, amount and fill remain invariant. The old
  cancel-and-resubmit pattern is not used for the two stop-adjustment paths.
- **6F — In-place stop edit:** The edit intent is persisted before the edit,
  exact pre-edit order contract is checked, only trigger price is changed, and
  the same order ID is read back. An ambiguous edit is `UNKNOWN`; there is no
  blind retry, cancellation, or replacement submission.

## Persistence and schema

- SQLite and PostgreSQL implement mutation journal, mutation events, active
  protection links, parent/exit allocations, and `required_protection_quantity`.
- All new state-changing ledger calls carry the Main Research `WriterFence` and
  assert the fence inside the same transaction, including at the write/commit
  boundary.
- PostgreSQL runtime storage defaults to read-only schema verification and
  requires generation fencing. Runtime factory configuration refuses to run
  DDL. PostgreSQL migrations `008_run_lease_generation.sql` and
  `009_execution_lifecycle.sql` are supplied for a separate migration-owner
  review/application window only. The installer does not execute either file.
- Migration 009 depends on 008. Do not run 009 before 008 is reviewed and
  successfully applied by an authorized owner.

## Qualification

The consolidated offline suite contains deterministic tests for gateway
submission, duplicate intent, explicit rejection, unknown submit/cancel/edit,
read-only recovery, new-runner state reconstruction, stale-generation rejection,
partial fills, cumulative replay, exit overfill, long/short protection, stop
replacement, stop edit readback, PostgreSQL SQL schema contracts, and runtime
read-only schema verification.

The package-level run was **227 passed, 2 skipped**. The two skips are real
PostgreSQL integration tests gated by `EXECUTION_LEDGER_TEST_DSN`. The installer
removes PostgreSQL test/runtime DSNs from the test subprocess; it makes no DB
connection. This is focused offline qualification, not a full repository suite
or hosted Neon qualification.

## Activation boundary

`ORDER_LIFECYCLE_COORDINATOR_INTEGRATED` remains `False`. The Testnet mutation
permission and all Mainnet controls remain disabled. Building and qualifying the
components does not authorize exchange mutations. Before any future Testnet
activation, the whole order lifecycle must be reviewed together, migrations
must be separately handled by an authorized database owner, and a distinct
approval must be granted. Broad Stage 7A security and operational remediation
remains deferred as directed; required in-code execution-safety invariants are
not deferred.
