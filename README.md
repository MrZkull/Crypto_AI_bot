# CryptoBot Batch 4A — Read-only control plane and Testnet soak preparation (V2)

**Target branch:** `feat/testnet-readonly-dashboard`  
**Expected HEAD:** `a30c8084445a41e9dd220513bfb089d2cbe47587`  
**Patch SHA-256:** `07920465e6ac308d48b2ea90c24e8c02df334ec4cc89e2893004d2eadffa901e`  
**Changed paths:** 30 (21 existing files, 9 new files).

## Why V2 exists

The previous preflight found that `.github/workflows/audit_workflow.yml` already had the desired `cryptobot-state-writers` concurrency group and `queue: max`. Its SHA-256 is `7bcf47cf586126e1f6b26fb6918f4d42fe5018a0cbd7296112a6278e58940120`. V2 deliberately does not edit that file. The manifest verifies it as an already-satisfied precondition. All other preimage checks remain strict.

## What this patch does

- Hard-disables dashboard mutation routes at middleware and route-handler level; retains only the two in-memory PDF export POST endpoints. Removes browser mutation controls and removes dashboard GitHub write access.
- Replaces Render's dashboard GitHub token declaration with `GH_READ_TOKEN` (Contents:read only).
- Serialises scanner, hourly research auditor and manual auditor under `cryptobot-state-writers` with `queue: max`, `cancel-in-progress: false`; removes automatic auditor dispatch from the scanner. The manual auditor is already under the shared group in your worktree and is left unchanged.
- Strengthens unknown-order recovery with recent and historical order/trade evidence, explicit query success/completeness, exact label/instrument/order matching and fail-closed UNKNOWN handling.
- Adds a strict Deribit Testnet environment guard; does not enable it for execution.
- Adds read-only Testnet preflight workflow, instrument/order-book checks, three-sample server-clock offset/uncertainty check, redacted evidence schema and 24–48 hour manual soak runbook.
- Adds the F08 path firewall, signal-helper source-lock test, reliability/state-writer documentation, and research-only F09 preregistration.
- Keeps PostgreSQL optional/deferred; it is not wired into the trading path.

## Safety boundary

`ORDER_LIFECYCLE_COORDINATOR_INTEGRATED = False` remains unchanged. `DERIBIT_TESTNET_MUTATIONS_ENABLED` remains false in the scanner. Deribit production mutation remains blocked. Dashboard, read-only workflow and Render are not order writers. Delta and Binance order execution remain deferred. No F08 source or evidence files are edited.

## Apply on Windows

Save the patch and JSON manifest in your main project folder. Review both. Then run:

```powershell
$ErrorActionPreference = "Stop"
$TargetRepo = "D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot_testnet"
$Patch = "D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot\CryptoBot_Batch4A_ReadOnly_ControlPlane_v2.patch"
$ManifestPath = "D:\ABHI\Ai_Crypto_Bot_brain\Github_clone_Repo\Crypto_AI_bot\CryptoBot_Batch4A_Preimage_Manifest_v2.json"
$Manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
$Branch = (git -C $TargetRepo branch --show-current).Trim()
$Head = (git -C $TargetRepo rev-parse HEAD).Trim()
if ($Branch -ne $Manifest.target_branch) { throw "Wrong branch: $Branch" }
if ($Head -ne $Manifest.expected_base_commit) { throw "Wrong HEAD: $Head" }
foreach ($Entry in $Manifest.modified_file_preimage_sha256.PSObject.Properties) {
    $Path = Join-Path $TargetRepo $Entry.Name
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Missing preimage: $($Entry.Name)" }
    $Actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Actual -ne $Entry.Value.ToLowerInvariant()) { throw "Preimage mismatch: $($Entry.Name)" }
}
foreach ($Entry in $Manifest.already_satisfied_file_sha256.PSObject.Properties) {
    $Path = Join-Path $TargetRepo $Entry.Name
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Missing already-satisfied file: $($Entry.Name)" }
    $Actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($Actual -ne $Entry.Value.ToLowerInvariant()) { throw "Already-satisfied precondition mismatch: $($Entry.Name)" }
}
foreach ($Relative in $Manifest.new_files_must_be_absent) {
    if (Test-Path -LiteralPath (Join-Path $TargetRepo $Relative)) { throw "New file already exists: $Relative" }
}
git -C $TargetRepo apply --check $Patch
if ($LASTEXITCODE -ne 0) { throw "Patch check failed" }
git -C $TargetRepo apply $Patch
if ($LASTEXITCODE -ne 0) { throw "Patch application failed" }
Write-Host "Batch 4A V2 patch applied; audit_workflow.yml was preserved." -ForegroundColor Green
```

## Important

The V2 patch must still be reviewed. If any preimage differs, stop; do not bypass the hash check. No commit, tag, push, workflow dispatch, Render deployment or exchange action is part of this patch.
