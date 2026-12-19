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
    entry_price DOUBLE PRECISION NOT NULL,
    atr DOUBLE PRECISION NOT NULL,
    model_key TEXT NOT NULL,
    family TEXT NOT NULL,
    cutoff_pre_2026_07_01 BOOLEAN NOT NULL DEFAULT TRUE,
    p_win DOUBLE PRECISION NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('PASS', 'HALF', 'VETO')),
    reason_code TEXT NOT NULL,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    features_json TEXT NOT NULL,
    resolved BOOLEAN NOT NULL DEFAULT FALSE,
    y_win INTEGER,
    realized_r DOUBLE PRECISION,
    resolved_reason TEXT,
    resolved_at DOUBLE PRECISION,
    created_at DOUBLE PRECISION NOT NULL,
    UNIQUE (candidate_id, model_key)
);

CREATE INDEX IF NOT EXISTS idx_a01_shadow_decisions_open
    ON a01_shadow_decisions (resolved, model_key, bar_ts_ms DESC);
