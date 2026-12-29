# A01 Pre-Registration — Zero-Cost Multi-Family LLM Shadow Meta-Filter

**Lane ID:** `a01_llm_shadow`  
**Execution Status:** `SHADOW_ONLY` (0 Testnet orders, 0 Mainnet orders; no Testnet/Mainnet execution until forward + replay gates pass)  
**Cost Ceiling:** `$0.00 / month` (Free-tier / no-credit-card API endpoints only)  
**Budgeted Engineering Time-Box:** `<= 2 hours / week` (never starves F09 / F10 / X01 monitoring)  
**Parent Contract Safety:** Does **not** modify `F09`, `F10`, or `EXECUTION_HASH_FILES` (current batched `exec_code_hash` after 2026-12-30 PR #52 maintenance update: `c576583b5376eb868d22b13d3b45fac7e6c29524a78cf1f327538ac24d708dd8`, updated from `44c9bf2f7a01672118c7187da8fa93a1add6c2bc917a2e629e9b1b1c4f423f2d` strictly by F09 reconcile wiring and empty/wide Testnet book reason codes). Any `A01` failure is isolated and cannot fail `F09`, `F10`, or `X01`.

---

## 1. Registered Hypothesis

- **H1 (Meta-Filter Value-Add):** On raw 4H and 1D Donchian breakout candidates across the 26-symbol Deribit Mainnet universe, an ensemble of **2 distinct LLM families** prompting strictly blinded, scale-normalized numeric packets predicts `P(reaches +1R before -1R)` with **positive Brier Skill Score (`BSS > 0`)** relative to a causal `LogisticRegression` base-rate baseline, and improves **paired `mean_r`** of accepted (`PASS`/`HALF`) vs. rejected (`VETO`) candidates.
- **No Unconstrained Entries:** In Phase 1, `A01` operates strictly as a bounded classifier (`p_win in [0, 1]`, `action in {PASS, HALF, VETO}`), with **no external tools / web search** and **no autonomous order placement**.

---

## 2. Pinned Zero-Cost Candidate Models (Bake-Off Registry)

Every model evaluated in replay or shadow counts toward the cumulative `A01` trial count (`N_a01`):

| Registry Key | Provider | Pinned Model ID | Family | Tier / Cost | Notes & Cutoff Audit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `logistic_baseline` | Local (`sklearn`) | `LogisticBaseRateBaseline_v1` | Statistical | `$0` local | Strict causal expanding window; Brier skill denominator |
| `gemini_flash` | Google AI Studio (`GEMINI_API_KEY`) | `gemini-3.5-flash` | Google Gemini | `$0` Free Tier (no card) | Forward-only replacement for retired `gemini-2.5-flash` |
| `gemini_flash_lite` | Google AI Studio (`GEMINI_API_KEY`) | `gemini-3.5-flash-lite` | Google Gemini | `$0` Free Tier (no card) | Primary Google family member (verified live OK `$0`; forward-only) |
| `groq_qwen3` | Groq (`GROQ_API_KEY`) | `qwen/qwen3.8-27b` | Alibaba Qwen | `$0` Free Tier (no card) | Forward-only (unverified pre-July-2026 cutoff) |
| `groq_gpt_oss` | Groq (`GROQ_API_KEY`) | `openai/gpt-oss-120b` | Open-Weight GPT-OSS | `$0` Free Tier (no card) | OpenAI `gpt-oss-120b` Aug 2025 release (`< 2026-07-01`) |
| `openrouter_nemotron_free` | OpenRouter (`OPENROUTER_API_KEY`) | `nvidia/nemotron-3-ultra-550b-a55b:free` | NVIDIA Nemotron | `$0` `:free` endpoint (no card) | Forward-only pinned `:free` slug (router `openrouter/free` excluded) |
| `openrouter_glm_free` | OpenRouter (`OPENROUTER_API_KEY`) | `z-ai/glm-5.3:free` | Zhipu GLM | `$0` `:free` endpoint (no card) | Forward-only pinned `:free` slug |
| `openrouter_gemma_free` | OpenRouter (`OPENROUTER_API_KEY`) | `google/gemma-4-31b-it:free` | Google Gemma | `$0` `:free` endpoint (no card) | Forward-only pinned `:free` slug |

> **Pre-Clock Invariants (`config/a01_spec_v1.json`, Spec Hash `a2f7fbe1245a84a6bec55e0e2ddf015f4a8c8be747bf338bc8cf4e10bff74bf1`):**
> - **One Primary Hypothesis Arm & Exact Failure Fallback (All Others Exploratory):** Primary evaluation arm is the **2-family equal-weight ensemble `gemini_flash_lite` (`gemini-3.5-flash-lite`) + `groq_gpt_oss` (`openai/gpt-oss-120b`)**, averaging `(p_gemini_flash_lite + p_groq_gpt_oss) / 2.0` (`VETO < 0.42`, `0.42 <= HALF < 0.50`, `PASS >= 0.50`). If either member fails after `max_retries=1` (API/timeout/parse failure), it substitutes **`PASS` (`p_win = 0.50`, `weight = 1.0`)** before averaging. All other registered models (`gemini_flash`, `groq_qwen3`, `openrouter_nemotron_free`, `openrouter_glm_free`, `openrouter_gemma_free`, `logistic_baseline`) are strictly tagged `EXPLORATORY_ONLY`.
> - **Model Retirement & Change Policy:** Models use pinned IDs (`gemini-3.5-flash-lite` & `openai/gpt-oss-120b`, both verified OK before Candidate #1 after `gemini-2.5-flash` returned HTTP 404) verified daily via `returned_model` canary (`run_model_drift_canary`). If any primary member is retired, deprecated, or swapped by its vendor, **no silent swap is allowed — the clock restarts and the restart is logged publicly in this document.**
> - **Operational Blinding Before Interim (`N < 125` Clusters):** Until `N = 125` effective clusters are reached, dashboards and weekly reports show **operational metrics only** (candidate coverage, `ParseFail%`, throttled calls, `returned_model`, cost `$0.00`, latency). Cumulative R, Brier, and Accepted-vs-Vetoed splits remain hidden (`EFFICACY_BLINDED_UNTIL_125_CLUSTERS`) so no informal peeking occurs before the O'Brien-Fleming interim boundary.
> - **Exact Paired Statistic:** Per candidate $i$, $\Delta_i = (w_i - 1.0) \cdot R_i$ with $w_i = 1.0$ (`PASS`), $0.5$ (`HALF`), $0.0$ (`VETO`). Average $\Delta_i$ within each 4H bar cluster (`bar_ts_ms`) and run a one-sample two-sided $z$-test against $H_0: E[\bar{\Delta}_c] = 0$.
> - **Confirmed Candidate Set, Entry Price, Fixed 20-Bar Horizon & Censoring Rule:** Intentionally evaluates **all raw 4H Donchian(40) breakouts** across the 26-symbol Deribit Mainnet universe (testing improvement over raw breakouts directly, not conditioned on F09's aligned subset), using **`NEXT_4H_BAR_OPEN`** entry fill and a fixed **`horizon_bars = 20`** (80 hours) exit rule: resolve on protective ATR stop if triggered before bar 20, otherwise censor mark-to-market at bar 20 close less 21 bps (`TIME_STOP_20BAR_CENSORED`). At ~1.5 effective raw-breakout clusters/day starting `2026-12-20`, projected completion for `250` clusters is **`2027-06-05`** (`2027-04-20` to `2027-08-25`, regime-dependent).
> - **Routers Excluded & Frozen Strict JSON Parser:** `openrouter/free` is rejected; calls parse strictly primary `message.content` (`max_retries=1`), log `parse_failed=True` to append-only `a01_call_logs`, default to `action="PASS"`, and report `ParseFail%` per model.
> - **Cluster-Adjusted Target & O'Brien-Fleming Interim Bound:** Primary study target is **`target_paired_effective_clusters = 250`**, with **1 interim look at `N = 125` effective clusters** (`alpha_interim = 0.0031`, `|z| >= 2.96`; final at `250`: `alpha = 0.049`, `|z| >= 1.97`). Failing to reject the null at `N = 250` is recorded as **`INCONCLUSIVE`** (never `"no value"`).
> - **Free-Tier Data Terms Audit:** Free-tier endpoints (Google AI Studio unpaid tier, OpenRouter `:free`, Groq free tier) may log/retain prompts per vendor policy; all `A01` packets are strictly blinded (`ASSET_01..ASSET_26`, relative bar index `T-k..T0`, ATR-normalized ratios), and `returned_model` is logged verbatim on every call.

> **Important Cutoff Rule:** For the **July 1 – Dec 19, 2026** blinded replay, any model checkpoint published after `2026-07-01` (or with an unverified post-July-2026 cutoff) is explicitly tagged `CUTOFF_UNVERIFIED_FOR_OOT` and **cannot** claim uncontaminated out-of-time replay validity without subsequent forward-only shadow confirmation.

---

## 3. Prompt Integrity, Scoring Metrics & Promotion / Stop Rules

- **Prompt Hash (`A01_PROMPT_HASH`):** Verified dynamically by `a01_llm_shadow.compute_a01_prompt_hash()` and logged on every replay & shadow decision row. Inputs are blinded (`ASSET_01..ASSET_26`, relative bar index `T-k..T0`, ATR-normalized price trajectories so absolute dollar levels never leak ticker/date).
- **Mandatory Evaluation Metrics (Never Ranked by Win Rate):**
  1. **Brier Score (`BS`)** and **Brier Skill Score (`BSS = 1 - BS_model / BS_logistic_baseline`)**.
  2. **Expected Calibration Error (`ECE`)** across probability bins.
  3. **Paired Mean R** (`PASS=1.0`, `HALF=0.5` weighted vs. `VETO` counterfactual outcomes via `scripts/f09_counterfactual_outcomes.py`).
  4. **Veto Precision** (`P(outcome <= 0R | VETO)`).
  5. **Repeat-Run Stability** (`stdev(p_win)` and action flip rate over `5` identical runs).
  6. **Cost / Latency per Decision** (`$0.00` strict cap) and **Prompt-Injection Resistance** (adversarial benchmark pass rate).
- **Ensemble Rule:** Default promotion candidate is an **equal-weight probability average of the top 2 distinct model families** by `BSS`, verified to beat or match the best single model.
- **Minimum Sample & Hard Stop Rule:**
  - **5-Month Replay Gate:** Must beat `LogisticBaseRateBaseline_v1` (`BSS > 0`), maintain `ECE <= 0.12`, and pass `100%` of prompt-injection checks before promoting an ensemble to forward tracking priority.
  - **Forward Shadow Gate (Real Mainnet Prices/Funding/Spread):** Minimum **`N >= 60` cluster-adjusted forward breakout evaluations** (minimum 30 calendar days) with positive forward `BSS > 0` and positive paired `mean_r` spread (`accepted > vetoed`) before proposing an isolated Testnet plumbing lane (`deribit_testnet_a01` + `a01db`).
  - **Stop Rule:** If forward `BSS <= 0`, `ECE > 0.12`, or `paired_mean_r(accepted) <= paired_mean_r(vetoed)` after `N >= 60` clustered evaluations, **archive/stop `A01`** without promoting to Testnet or Mainnet.
- **UI Rule:** Weekly auto-generated Markdown report (`a01_weekly_report.md` artifact / log); **no dashboard tab** until forward shadow justifies UI investment.
