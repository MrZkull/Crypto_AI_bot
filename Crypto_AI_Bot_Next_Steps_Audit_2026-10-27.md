# Crypto_AI_bot — Next Steps Audit

**Review date:** 2026-10-27  
**Repository:** `MrZkull/Crypto_AI_bot`  
**Scope:** Security triage, F08 evidence recovery, stale-pending assessment, and next operational actions.

## 1. Confirmed facts

### Stage 2E

- Persistence fix commit: `bc6d5aa88993a33f03e7cd374ad95429c126653a`.
- First initialization persistence run: [workflow run #141 / run ID 40527383461](https://github.com/MrZkull/Crypto_AI_bot/actions/runs/40527383461).
- State persistence commit: [`9adb7b9172747e4c0ace944f8a8d512aaa659424`](https://github.com/MrZkull/Crypto_AI_bot/commit/9adb7b9172747e4c0ace944f8a8d512aaa659424).
- `paper_state_v2.json` and `paper_events_v2.jsonl` exist on `main`; the state is schema v2 / `stage2e-v2` / `PAPER_ONLY`, and the ledger is currently empty.
- Run #141 admitted no positions. That run verifies first-run persistence, not post-baseline entry processing or catch-up across a later gap. Re-run validation must check baseline stability and eligible post-baseline processing.

### Authoritative F08 artifact recovered

- Latest successful authoritative Phase 2D state artifact found: workflow run [#38912374977](https://github.com/MrZkull/Crypto_AI_bot/actions/runs/38912374977), completed `2026-10-16T14:08:44Z`.
- Artifact ID: `12051242003`; artifact digest and downloaded ZIP SHA-256 both equal:
  `e84575e9ad95afd96509c07eaafbf59c15ddbcf20cb26e4a5f54452981a6fa59`.
- Extracted `research_outputs/phase2d_state.json` SHA-256:
  `4dd39ee1eefb0866dc5060719d69babf2b31f0d73ee814be5418322ac1d262e5`.
- Extracted `research_outputs/experiment_ledger.jsonl` SHA-256:
  `689459dbb7e27ac2249745924894a062cacf9c69e71eac467d17a693f74653f5`.
- The artifact contains 95 `PHASE2D_RUN` ledger events and exactly two `F08_CHECKPOINT_EVALUATED` events (C15 and C20). There is no `F08_GATE_AMENDMENT` event and no C25/C30 event in this artifact.
- C15 and C20 must remain immutable. The amendment must not recompute or rewrite their historical outcomes.

### Stale pending inventory

Using `2026-10-27T15:05:24Z` as the review time (the Stage 2E initial baseline run time), the 75-hour cutoff is `2026-10-24T12:05:24Z`.

| Model | Pending in the authoritative artifact | Older than 75 hours | Oldest prediction open time | Newest prediction open time |
|---|---:|---:|---|---|
| Candidate | 74 | 74 | 2026-10-04 19:30 UTC | 2026-10-16 13:45 UTC |
| Production | 544 | 544 | 2026-10-04 18:00 UTC | 2026-10-16 13:45 UTC |
| **Total** | **618** | **618** | | |

All 618 pending entries contain an `open_time`. This is the count in the latest successful artifact located, not a claim that their outcomes are known. They remain pending/stale until a reviewed gap disposition is applied. The operational gap record should describe them as `UNRESOLVABLE_DATA_GAP` after the approved disposition procedure; do not fabricate prices, substitute other candles, or silently rewrite historic rows.

The checked-in research state under `research_outputs/` is an older copy and is not suitable as the source for this count. The authoritative artifact recovered here is run #38912374977; check for any newer successful artifact before actually changing F08 state.

### F08 amendment gate

- Current `phase2d_promotion_gate.py` SHA-256 (canonical UTF-8 source with LF newlines) was verified as:
  `f787bc3caa810c9f82f56b44d2d8624637693e47eb4613e86a4c30f461c2faab`, matching the `NEW_GATE_SHA256` expected by `phase2d_gate_amendment.py`.
- Latest inspected failed F08 run: [#39299024379](https://github.com/MrZkull/Crypto_AI_bot/actions/runs/39299024379), on 2026-10-19. Its amendment/validator step failed because explicit owner/mentor approval was required before appending `F08_GATE_AMENDMENT`.
- The source-code hash check matching does **not** constitute owner approval or prove that the fresh differential artifact and its hash are recorded in the amendment. Do not dispatch the amendment or resume checkpoints until owner approval exists, fresh differential provenance is captured, and preflight passes.

## 2. Security scan status — incomplete, exposure still treated as active

- Current `bot.log` on `main` is empty. Several historical snapshots were inspected through GitHub's API; the sampled snapshots did not match the obvious token/private-key/client-secret patterns checked. The `.env` path showed no direct commits in GitHub's file-history endpoint.
- Those checks are **not a full all-branches Git-history secret scan**. A full clone could not be obtained from this execution environment because external GitHub DNS/network access failed. Prior project notes reported a Deribit testnet credential appearing in public `bot.log` history. Treat that credential as potentially compromised until it has been revoked/rotated and provider-side activity checked.
- No Git history rewrite has been performed. Do not force-push or rewrite history as a first response; revoke/rotate the credential first and coordinate history cleanup separately if needed. GitHub recommends treating committed credentials as compromised and revoking them; simply removing a line from the latest commit is insufficient.

## 3. Next actions — in order

1. **Rotate the potentially exposed Deribit testnet credential.** Create a replacement credential, update the repository Actions secrets `DERIBIT_CLIENT_ID` and `DERIBIT_CLIENT_SECRET` (and any other actual runtime consumer), test authentication using the new credential, then revoke the old one. Review Deribit testnet account activity. Do not paste credential values into chat or logs.
2. **Run a complete Gitleaks history scan from a local clone.** Scan all refs with `--log-opts="--all"` and `--redact`. Review findings locally; never push or paste an unredacted report.
3. **Append a gap record to `DECISIONS.md`.** Include this artifact's source run ID, artifact digest, 618 stale-pending count split by model, cutoff timestamp, C15/C20 immutability, and the explicit statement that no F08 amendment or new checkpoint is authorized yet. The attempted connector-side update did not complete because its write required approval that was declined; the repository has not been changed by this audit note.
4. **Recheck the latest Phase 2D workflow artifact and F08 failure logs.** If no newer successful artifact exists, use the verified artifact above as the evidence snapshot for the review. Then pre-register and implement the gap disposition through the approved amendment/state path—never edit checkpoint history directly.
5. **Only after the owner decision and preflight pass**, append the F08 amendment once. Include the fresh differential result hash and required disclosure. Resume F08 only after this succeeds.
6. In parallel after security triage, implement scanner dead-man alerting / slot-idempotent dispatch and Stage 2E repeat-run evidence controls. Keep production scanner `PREDICT_ONLY`, Stage 2E `PAPER_ONLY`; no model promotion or live entries.

## 4. Local PowerShell commands for the full-history scan

Use a **new audit clone** so the scan cannot disturb the user's dirty worktree or other registered worktrees:

```powershell
winget install -e --id Gitleaks.Gitleaks

$audit = 'D:\ABHI\Crypto_AI_bot_security_audit'
if (Test-Path $audit) { throw "Audit folder already exists; choose a new folder: $audit" }

git clone https://github.com/MrZkull/Crypto_AI_bot.git $audit
if ($LASTEXITCODE -ne 0) { throw 'Clone failed; do not call the scan complete.' }
Set-Location $audit

git fetch --all --tags
if ($LASTEXITCODE -ne 0) { throw 'Git fetch failed; do not call the scan complete.' }

gitleaks version
if ($LASTEXITCODE -ne 0) { throw 'Gitleaks is not available in PATH.' }

git branch -a
# Full history of all fetched refs. Output is redacted. Review findings locally.
gitleaks git --redact --log-opts='--all' .
$scanExit = $LASTEXITCODE
if ($scanExit -eq 0) {
    Write-Host 'Gitleaks reported no findings in the refs scanned. Still review GitHub Secret Scanning alerts and the prior known exposure.'
} elseif ($scanExit -eq 1) {
    Write-Host 'Potential secrets found. Do not paste unredacted values; review findings locally and rotate every confirmed credential.'
} else {
    throw "Gitleaks failed with exit code $scanExit; the scan is incomplete."
}
```

Do not push the audit clone. Do not rewrite Git history or push cleanup until exposed credentials are rotated and history cleanup has a separate plan.
