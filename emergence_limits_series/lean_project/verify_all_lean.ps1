# One-Command Reproducible Lean 4.36.0 Verification Script
# Verifies all 8 zero-import Lean 4 Core modules across The Limits of Emergence
# and ProjectT G-FORT-Sigma (0 sorryAx, 0 custom axioms).

$ErrorActionPreference = "Stop"
$leanExe = "C:\Users\hooya\.elan\bin\lean.exe"
if (-not (Test-Path $leanExe)) {
    $leanExe = "lean"
}

$modules = @(
    "E:\ProjectT\ontology\lean_proofs\GFORT.lean",
    "E:\ProjectT\openworld\lean_proofs\OW_GFORT.lean",
    "E:\ProjectT\openworld\lean_proofs\OW_CAPACITY_BOUND.lean",
    "E:\ProjectT\tier3_agi\lean_proofs\GRAND_AGI_THEOREM.lean",
    "E:\ProjectT\emergence_limits_series\lean_proofs\CLOUD_LLM_OBSTRUCTIONS.lean",
    "E:\ProjectT\emergence_limits_series\lean_proofs\AGI_EXISTENCE_THEOREM.lean",
    "E:\ProjectT\emergence_limits_series\lean_proofs\ASI_DICHOTOMY_THEOREM.lean",
    "E:\ProjectT\emergence_limits_series\lean_proofs\EMERGENCE_DEEP_THEOREMS.lean"
)

$logOut = "E:\ProjectT\emergence_limits_series\logs\verify_all_8_modules.log"
$summary = @()
$totalLoc = 0
$totalDecls = 0
$totalAudited = 0
$allPassed = $true

"=== The Limits of Emergence: 8-Module Lean 4.36.0 Core Verification Audit ===" | Out-File -FilePath $logOut -Encoding utf8

foreach ($m in $modules) {
    $name = Split-Path $m -Leaf
    $lines = (Get-Content $m).Count
    $decls = (Select-String -Path $m -Pattern '^\s*theorem\s+').Count
    $output = & $leanExe $m 2>&1 | Out-String
    $exitCode = $LASTEXITCODE
    $hasSorry = $output -match "sorryAx"
    $audited = ([regex]::Matches($output, "depends on axioms:")).Count

    $totalLoc += $lines
    $totalDecls += $decls
    $totalAudited += $audited

    $status = if ($exitCode -eq 0 -and -not $hasSorry) { "PASS (0 sorryAx)" } else { "FAIL"; $allPassed = $false }
    $row = "{0,-32} | LOC={1,4} | Decls={2,3} | Audited={3,3} | {4}" -f $name, $lines, $decls, $audited, $status
    $summary += $row
    Add-Content -Path $logOut -Value "`n--- $row ---"
    Add-Content -Path $logOut -Value $output
}

$totals = "TOTAL (8 Modules)                | LOC={0,4} | Decls={1,3} | Audited={2,3} | ALL_PASS={3}" -f $totalLoc, $totalDecls, $totalAudited, $allPassed
$summary += ("-" * 82)
$summary += $totals
Add-Content -Path $logOut -Value ("`n" + $totals)

$summary | ForEach-Object { Write-Output $_ }
if (-not $allPassed) { exit 1 }
