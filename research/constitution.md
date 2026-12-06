# Crypto_AI_bot Immutable Quantitative Research Constitution

Every automated hypothesis, feature mutation, and candidate parameter set proposed by `scripts/ai_mutation_search.py` MUST obey these hard operational and statistical invariants:

1. **Zero Direct Execution Authority:** AI agents and research scripts may only write proposals to `research/trial_registry.json` or open draft PRs. They must NEVER invoke exchange order placement, stop-edit, or live ledger mutation RPCs.
2. **Hard Capital & Risk Bounds:**
   - Risk per trade fraction must remain within `[0.0025, 0.015]` (default `0.01`).
   - Max concurrent positions must not exceed `8`.
   - Max UTC daily equity loss must remain fail-closed at `<= 0.03` (default `0.02`).
   - Native exchange-side stop-loss protection is mandatory on every live entry.
3. **Strict Anti-Lookahead & Lag Discipline:**
   - Every candidate feature must declare `timestamp_semantics` (`bar_close_utc` or `point_in_time_snapshot`) and `availability_lag_sec >= 0`.
   - Signals must execute with a mandatory 1-bar lag (`t+1` open/mark) in walk-forward evaluation.
4. **Multiple-Testing & Overfitting Control:**
   - No candidate trial may be promoted unless it clears **Purged & Embargoed Walk-Forward Validation** with:
     - Out-of-sample trade count `>= 30`
     - Purged Walk-Forward Sharpe `>= 1.0`
     - **Deflated Sharpe Ratio (DSR) probability `>= 0.90`** adjusted for `total_trials` in `research/trial_registry.json`.
5. **Infrastructure Memory Boundary:**
   - Render web service must stay within the 512MB free-tier memory envelope; heavy training, walk-forward backtests, and evolutionary search run strictly offline or inside scheduled GitHub Actions jobs.
