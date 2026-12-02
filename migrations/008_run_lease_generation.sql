-- Batch 6H.6A: generation-fenced writer lease migration.
-- Execute once using the Neon/PostgreSQL migration-owner role, not the DML-only runtime role.
-- This migration adds a monotonic fencing generation; it does not touch order intents,
-- trade history, F08 evidence, exchange state, or any user/account credentials.

BEGIN;

ALTER TABLE run_leases
    ADD COLUMN IF NOT EXISTS generation BIGINT NOT NULL DEFAULT 1;

-- Existing lease rows start at generation 1. New ownership after expiry advances it.
UPDATE run_leases
SET generation = 1
WHERE generation IS NULL OR generation < 1;

COMMIT;
