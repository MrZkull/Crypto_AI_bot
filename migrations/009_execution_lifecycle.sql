-- CryptoBot execution-ledger schema migration 009
-- OWNER-APPLIED ONLY. Do not run from the application runtime.
-- Requires migration 008_run_lease_generation.sql (run_leases.generation).
-- Additive lifecycle tables for durable mutation outcomes, protection links,
-- and parent/child reduce-only exit allocation.

BEGIN;

ALTER TABLE order_intents
    ADD COLUMN IF NOT EXISTS required_protection_quantity TEXT NOT NULL DEFAULT '0';

-- Backfill legacy non-reduce-only entry fills as required protection.
-- Existing non-zero values and FLAT_VERIFIED / FLAT_UNEXPLAINED rows are preserved.
UPDATE order_intents
SET required_protection_quantity = filled_quantity
WHERE reduce_only = FALSE
  AND CAST(filled_quantity AS NUMERIC) > 0
  AND CAST(required_protection_quantity AS NUMERIC) = 0
  AND protection_state NOT IN ('FLAT_VERIFIED', 'FLAT_UNEXPLAINED');

CREATE TABLE IF NOT EXISTS execution_mutations (
    mutation_id TEXT PRIMARY KEY,
    exchange TEXT NOT NULL,
    environment TEXT NOT NULL,
    account_id TEXT NOT NULL,
    operation TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    state TEXT NOT NULL,
    response_id TEXT,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_execution_mutations_scope
    ON execution_mutations(exchange, environment, account_id, created_at);
CREATE INDEX IF NOT EXISTS idx_execution_mutations_unresolved
    ON execution_mutations(exchange, environment, account_id, state)
    WHERE state IN ('SUBMITTING', 'UNKNOWN');

CREATE TABLE IF NOT EXISTS execution_mutation_events (
    event_id BIGSERIAL PRIMARY KEY,
    mutation_id TEXT NOT NULL REFERENCES execution_mutations(mutation_id),
    event_type TEXT NOT NULL,
    state TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_execution_mutation_events_mutation
    ON execution_mutation_events(mutation_id, event_id);

CREATE TABLE IF NOT EXISTS execution_protection_links (
    parent_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
    protective_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
    active BOOLEAN NOT NULL DEFAULT TRUE,
    payload_json TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY(parent_intent_id, protective_intent_id)
);

CREATE INDEX IF NOT EXISTS idx_execution_protection_active
    ON execution_protection_links(protective_intent_id, active);

CREATE TABLE IF NOT EXISTS execution_exit_links (
    parent_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
    exit_intent_id TEXT NOT NULL REFERENCES order_intents(intent_id),
    applied_filled_quantity TEXT NOT NULL DEFAULT '0',
    payload_json TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY(parent_intent_id, exit_intent_id),
    UNIQUE(exit_intent_id)
);

CREATE INDEX IF NOT EXISTS idx_execution_exit_parent
    ON execution_exit_links(parent_intent_id, updated_at);

INSERT INTO execution_ledger_schema(version, applied_at)
VALUES (2, EXTRACT(EPOCH FROM clock_timestamp()))
ON CONFLICT (version) DO NOTHING;

COMMIT;
