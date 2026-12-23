-- Migration 016: Durable X01 Exercise Runs Table (isolated cryptobot-x01_New neondb).
-- Owner-applied only via setup_lane_neon_db.py --lane x01 (never DDL from x01_writer runtime).

CREATE TABLE IF NOT EXISTS x01_exercise_runs (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT UNIQUE,
    account_id TEXT NOT NULL,
    cycle_index BIGINT NOT NULL,
    mode TEXT NOT NULL,
    chaos_mode TEXT NOT NULL DEFAULT 'NONE',
    status TEXT NOT NULL,
    halt_required BOOLEAN NOT NULL DEFAULT FALSE,
    commit_sha TEXT NOT NULL DEFAULT 'unknown',
    spec_hash TEXT NOT NULL DEFAULT 'unknown',
    ledger_backend TEXT NOT NULL DEFAULT 'postgres',
    scenarios_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    breaches_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    timestamp_utc TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_x01_exercise_runs_created
    ON x01_exercise_runs (account_id, created_at_utc DESC, id DESC);

CREATE UNIQUE INDEX IF NOT EXISTS idx_x01_runs_unique_completed_cycle
    ON x01_exercise_runs (account_id, cycle_index)
    WHERE status IN ('LIVE_TESTNET_EXERCISED', 'DRILL_PASSED')
      AND cycle_index > 0;
