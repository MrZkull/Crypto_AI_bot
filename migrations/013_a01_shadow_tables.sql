-- A01 Isolated Shadow Book Schema (never shared with neondb or f10db).
-- Zero exchange order tables; strictly shadow counterfactual & calibration tracking.

CREATE TABLE IF NOT EXISTS a01_shadow_cycles (
    cycle_id TEXT PRIMARY KEY,
    prompt_version TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    models_json TEXT NOT NULL,
    candidates_scored INTEGER NOT NULL DEFAULT 0,
    outcomes_resolved INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS a01_shadow_decisions (
    decision_id TEXT PRIMARY KEY,
    cycle_id TEXT NOT NULL REFERENCES a01_shadow_cycles(cycle_id),
    candidate_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    bar_ts_ms BIGINT NOT NULL,
    decision_ts_ms BIGINT NOT NULL DEFAULT 0,
    entry_price DOUBLE PRECISION NOT NULL,
    atr DOUBLE PRECISION NOT NULL,
    model_key TEXT NOT NULL,
    family TEXT NOT NULL,
    cutoff_pre_2026_07_01 BOOLEAN NOT NULL DEFAULT TRUE,
    p_win DOUBLE PRECISION NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('PASS', 'HALF', 'VETO')),
    reason_code TEXT NOT NULL,
    returned_model TEXT NOT NULL DEFAULT '',
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    features_json TEXT NOT NULL,
    resolved BOOLEAN NOT NULL DEFAULT FALSE,
    y_win INTEGER,
    realized_r DOUBLE PRECISION,
    resolved_reason TEXT,
    resolved_bar_ts_ms BIGINT,
    resolved_at DOUBLE PRECISION,
    created_at DOUBLE PRECISION NOT NULL,
    UNIQUE (candidate_id, model_key)
);

ALTER TABLE a01_shadow_decisions ADD COLUMN IF NOT EXISTS decision_ts_ms BIGINT NOT NULL DEFAULT 0;
ALTER TABLE a01_shadow_decisions ADD COLUMN IF NOT EXISTS returned_model TEXT NOT NULL DEFAULT '';
ALTER TABLE a01_shadow_decisions ADD COLUMN IF NOT EXISTS resolved_bar_ts_ms BIGINT;

CREATE TABLE IF NOT EXISTS a01_call_logs (
    log_id TEXT PRIMARY KEY,
    cycle_id TEXT NOT NULL REFERENCES a01_shadow_cycles(cycle_id),
    candidate_id TEXT NOT NULL,
    model_key TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    returned_model TEXT NOT NULL DEFAULT '',
    input_hash TEXT NOT NULL,
    raw_output TEXT NOT NULL DEFAULT '',
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    throttled BOOLEAN NOT NULL DEFAULT FALSE,
    parse_failed BOOLEAN NOT NULL DEFAULT FALSE,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_a01_shadow_decisions_open
    ON a01_shadow_decisions (resolved, model_key, bar_ts_ms DESC);

CREATE INDEX IF NOT EXISTS idx_a01_call_logs_cycle
    ON a01_call_logs (cycle_id, model_key, created_at DESC);

CREATE OR REPLACE VIEW a01_clean_trades_view AS
SELECT *
FROM a01_shadow_decisions
WHERE resolved = TRUE
  AND y_win IS NOT NULL
  AND realized_r IS NOT NULL
  AND COALESCE(resolved_reason, '') NOT IN ('OPERATOR_RECONCILED', 'OOB_FLATTENED', 'PRICE_UNKNOWN', 'INVALID')
  AND (resolved_bar_ts_ms IS NULL OR resolved_bar_ts_ms > bar_ts_ms);
