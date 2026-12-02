CREATE TABLE IF NOT EXISTS f09_forward_cycles (
    cycle_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    spec_id TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    data_source_hash TEXT NOT NULL,
    bar_timestamp_ms BIGINT,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    signal_source TEXT NOT NULL,
    execution_venue TEXT NOT NULL,
    risk_equity_usdc DOUBLE PRECISION,
    open_positions_count INTEGER NOT NULL DEFAULT 0,
    quarantined_locked_count INTEGER NOT NULL DEFAULT 0,
    candidates_count INTEGER NOT NULL DEFAULT 0,
    executed_count INTEGER NOT NULL DEFAULT 0,
    trailing_edits_count INTEGER NOT NULL DEFAULT 0,
    is_pre_clock BOOLEAN NOT NULL DEFAULT FALSE,
    payload_json TEXT NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_f09_forward_cycles_scope
    ON f09_forward_cycles(account_id, spec_id, bar_timestamp_ms DESC);

CREATE TABLE IF NOT EXISTS f09_forward_symbol_decisions (
    decision_id BIGSERIAL PRIMARY KEY,
    cycle_id TEXT NOT NULL REFERENCES f09_forward_cycles(cycle_id),
    account_id TEXT NOT NULL,
    spec_id TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    data_source_hash TEXT NOT NULL,
    bar_timestamp_ms BIGINT,
    symbol TEXT NOT NULL,
    instrument_name TEXT NOT NULL,
    liq_rank INTEGER,
    coin_age_days DOUBLE PRECISION,
    mainnet_close DOUBLE PRECISION,
    testnet_mark DOUBLE PRECISION,
    basis_drift_pct DOUBLE PRECISION,
    donchian_high DOUBLE PRECISION,
    donchian_low DOUBLE PRECISION,
    price_vs_ema200 DOUBLE PRECISION,
    btc_ema200 DOUBLE PRECISION,
    atr DOUBLE PRECISION,
    funding_zscore_72h DOUBLE PRECISION,
    shadow_meta_prob DOUBLE PRECISION,
    decision TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_f09_forward_decisions_cycle
    ON f09_forward_symbol_decisions(cycle_id, symbol);

CREATE INDEX IF NOT EXISTS idx_f09_forward_decisions_scope_bar
    ON f09_forward_symbol_decisions(account_id, spec_id, bar_timestamp_ms DESC);

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cryptobot_writer') THEN
        GRANT SELECT, INSERT ON TABLE f09_forward_cycles TO cryptobot_writer;
        GRANT SELECT, INSERT ON TABLE f09_forward_symbol_decisions TO cryptobot_writer;
        GRANT USAGE, SELECT ON SEQUENCE f09_forward_symbol_decisions_decision_id_seq TO cryptobot_writer;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cryptobot_risk_capture_writer') THEN
        GRANT SELECT ON TABLE f09_forward_cycles TO cryptobot_risk_capture_writer;
        GRANT SELECT ON TABLE f09_forward_symbol_decisions TO cryptobot_risk_capture_writer;
    END IF;
END
$$;

