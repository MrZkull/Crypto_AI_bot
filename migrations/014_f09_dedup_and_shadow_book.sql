-- Deduplicated F09 telemetry view + immutable Gate E shadow-book ledger table.

CREATE OR REPLACE VIEW f09_forward_symbol_decisions_dedup AS
SELECT DISTINCT ON (account_id, instrument_name, bar_timestamp_ms)
    *
FROM f09_forward_symbol_decisions
WHERE bar_timestamp_ms IS NOT NULL
ORDER BY account_id, instrument_name, bar_timestamp_ms, decision_id ASC;

CREATE TABLE IF NOT EXISTS f09_funnel_shadow_book (
    record_id TEXT PRIMARY KEY,
    record_hash TEXT NOT NULL,
    account_id TEXT NOT NULL,
    gate_e_label TEXT NOT NULL DEFAULT 'SHADOW_ELIGIBLE_NOT_EXECUTED',
    bar_timestamp_ms BIGINT NOT NULL,
    cluster_id BIGINT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    entry_assumption TEXT NOT NULL,
    post_signal_blocker TEXT NOT NULL,
    counterfactual_r DOUBLE PRECISION,
    portfolio_admitted BOOLEAN NOT NULL DEFAULT TRUE,
    payload_json TEXT NOT NULL,
    created_at_utc TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_f09_funnel_shadow_scope
    ON f09_funnel_shadow_book (account_id, bar_timestamp_ms DESC);

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cryptobot_ledger_reader') THEN
        GRANT SELECT ON f09_forward_symbol_decisions_dedup TO cryptobot_ledger_reader;
        GRANT SELECT ON f09_funnel_shadow_book TO cryptobot_ledger_reader;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'cryptobot_writer') THEN
        GRANT SELECT, INSERT ON f09_funnel_shadow_book TO cryptobot_writer;
    END IF;
END
$$;
