-- Enforce invariant: FLAT_VERIFIED entry intents must have required_protection_quantity = 0.
-- Added NOT VALID first so existing historical rows can be inspected & repaired before VALIDATE CONSTRAINT.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'chk_flat_verified_zero_required_qty'
    ) THEN
        ALTER TABLE order_intents
            ADD CONSTRAINT chk_flat_verified_zero_required_qty
            CHECK (protection_state <> 'FLAT_VERIFIED' OR CAST(required_protection_quantity AS NUMERIC) = 0)
            NOT VALID;
    END IF;
END
$$;
