-- F09 per-symbol decision audit log (matches f09_neon_telemetry.py and scripts/neon_query.py).
CREATE TABLE IF NOT EXISTS f09_decision_audit (
    audit_id BIGSERIAL PRIMARY KEY,
    cycle_id TEXT NOT NULL REFERENCES f09_forward_cycles(cycle_id),
    account_id TEXT NOT NULL,
    spec_id TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    commit_sha TEXT NOT NULL,
    data_source_hash TEXT NOT NULL,
    bar_timestamp_ms BIGINT,
    symbol TEXT NOT NULL,
    instrument_name TEXT NOT NULL,
    decision TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    mainnet_close DOUBLE PRECISION,
    testnet_mark DOUBLE PRECISION,
    basis_drift_pct DOUBLE PRECISION,
    testnet_fill_price DOUBLE PRECISION,
    stop_atr_distance DOUBLE PRECISION,
    entry_delay_s DOUBLE PRECISION,
    payload_json TEXT NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_f09_decision_audit_scope
    ON f09_decision_audit(account_id, spec_id, bar_timestamp_ms DESC);

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cryptobot_writer') THEN
        GRANT SELECT, INSERT ON TABLE f09_decision_audit TO cryptobot_writer;
        GRANT USAGE, SELECT ON SEQUENCE f09_decision_audit_audit_id_seq TO cryptobot_writer;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cryptobot_ledger_reader') THEN
        GRANT SELECT ON TABLE f09_decision_audit TO cryptobot_ledger_reader;
    END IF;
END
$$;
