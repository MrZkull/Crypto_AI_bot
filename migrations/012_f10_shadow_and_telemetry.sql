-- F10 Isolated Shadow Book, Counterfactual Decisions, Cycle Telemetry & Manual-Restart Halt State.
-- Applied inside the isolated f10db database (never shared with F09/X01 neondb tables).

CREATE TABLE IF NOT EXISTS f10_forward_cycles (
    cycle_id TEXT PRIMARY KEY,
    exchange TEXT NOT NULL,
    environment TEXT NOT NULL,
    account_id TEXT NOT NULL,
    spec_id TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    mode TEXT NOT NULL,
    day_bar_ms BIGINT NOT NULL,
    bar_4h_ms BIGINT NOT NULL,
    halted BOOLEAN NOT NULL DEFAULT FALSE,
    halt_reason TEXT,
    payload_json TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_f10_forward_cycles_scope
    ON f10_forward_cycles (exchange, environment, account_id, created_at DESC);

CREATE TABLE IF NOT EXISTS f10_shadow_positions (
    shadow_id TEXT PRIMARY KEY,
    variant_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    entry_day_ms BIGINT NOT NULL,
    entry_price TEXT NOT NULL,
    initial_stop_price TEXT NOT NULL,
    current_stop_price TEXT NOT NULL,
    risk_distance TEXT NOT NULL,
    weight TEXT NOT NULL DEFAULT '1.0',
    state TEXT NOT NULL CHECK (state IN ('OPEN', 'CLOSED')),
    accrued_funding_r TEXT NOT NULL DEFAULT '0',
    last_funding_ms BIGINT NOT NULL DEFAULT 0,
    exit_ts_ms BIGINT,
    exit_price TEXT,
    exit_reason TEXT,
    gross_r TEXT,
    fee_r TEXT,
    net_r TEXT,
    weighted_r TEXT,
    payload_json TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    UNIQUE (variant_id, symbol, entry_day_ms)
);

CREATE INDEX IF NOT EXISTS idx_f10_shadow_positions_open
    ON f10_shadow_positions (variant_id, state, updated_at DESC);

CREATE TABLE IF NOT EXISTS f10_shadow_decisions (
    decision_id BIGSERIAL PRIMARY KEY,
    cycle_id TEXT NOT NULL REFERENCES f10_forward_cycles(cycle_id),
    variant_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    day_bar_ms BIGINT NOT NULL,
    action TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    counterfactual_eligible BOOLEAN NOT NULL DEFAULT FALSE,
    usd_vol_30d DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    payload_json TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_f10_shadow_decisions_scope
    ON f10_shadow_decisions (variant_id, day_bar_ms DESC, action);

CREATE TABLE IF NOT EXISTS f10_halt_state (
    account_id TEXT PRIMARY KEY,
    halted BOOLEAN NOT NULL DEFAULT FALSE,
    halt_reason TEXT,
    drawdown_r TEXT NOT NULL DEFAULT '0',
    drawdown_pct TEXT NOT NULL DEFAULT '0',
    halted_at DOUBLE PRECISION,
    cleared_by TEXT,
    cleared_at DOUBLE PRECISION,
    updated_at DOUBLE PRECISION NOT NULL
);
