-- Durable UTC-day risk baseline snapshots, sticky daily halts, and risk-capture leases.
CREATE TABLE IF NOT EXISTS risk_capture_leases (
    lease_key TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    expires_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL,
    fencing_token BIGINT NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS account_risk_snapshots (
    exchange TEXT NOT NULL,
    environment TEXT NOT NULL,
    account_id TEXT NOT NULL,
    currency TEXT NOT NULL,
    observed_at DOUBLE PRECISION NOT NULL,
    equity TEXT NOT NULL,
    source TEXT NOT NULL,
    PRIMARY KEY (exchange, environment, account_id, currency, observed_at)
);

CREATE INDEX IF NOT EXISTS idx_account_risk_snapshots_lookup
    ON account_risk_snapshots (exchange, environment, account_id, currency, observed_at);

CREATE TABLE IF NOT EXISTS daily_risk_halts (
    exchange TEXT NOT NULL,
    environment TEXT NOT NULL,
    account_id TEXT NOT NULL,
    utc_day TEXT NOT NULL,
    reason TEXT NOT NULL,
    baseline_equity TEXT NOT NULL,
    current_equity TEXT NOT NULL,
    loss_fraction TEXT NOT NULL,
    observed_at DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (exchange, environment, account_id, utc_day)
);
