param(
    [int[]]$TargetYears = @()
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DistRoot = Join-Path $ScriptDir "dist"
$ReleaseBinRoot = Join-Path $ScriptDir "src\AV.Shift.RevitAddin\bin\Release"

Write-Host "======================================================================"
Write-Host "             AV TOOLS - AV SHIFT (REVIT 2024 - CURRENT)"
Write-Host "         Shared AV Tools Ribbon Installer (No pyRevit Required)"
Write-Host "======================================================================"
Write-Host ""

function Resolve-BinaryRoot {
    $required = @("net48", "net8.0-windows", "net10.0-windows")
    foreach ($candidate in @($DistRoot, $ReleaseBinRoot)) {
        $allFound = $true
        foreach ($tfm in $required) {
            if (-not (Test-Path (Join-Path $candidate "$tfm\AVTools_Shift.dll"))) {
                $allFound = $false
                break
            }
        }
        if ($allFound) { return $candidate }
    }
    return $null
}

$SourceBinRoot = Resolve-BinaryRoot
if (-not $SourceBinRoot) {
    $dotnet = Get-Command dotnet -ErrorAction SilentlyContinue
    if ($dotnet) {
        Write-Host "[0/3] Compiled binaries not found yet — building AV Shift Revit add-in..."
        & (Join-Path $ScriptDir "build_revit_addin.ps1")
        $SourceBinRoot = Resolve-BinaryRoot
    }
}

if (-not $SourceBinRoot) {
    Write-Error "Could not locate compiled AVTools_Shift.dll binaries for net48, net8.0-windows, and net10.0-windows."
    exit 1
}

$RoamingAddinsRoot = Join-Path $env:APPDATA "Autodesk\Revit\Addins"
$PyRevitExtRoot = Join-Path $env:APPDATA "pyRevit\Extensions"
$InstallCoreDir = Join-Path $RoamingAddinsRoot "AVTools\AVShift"

# 1. Remove any legacy pyRevit AV Shift extension so there are no duplicate buttons
foreach ($legacyExt in @("AV Shift.extension", "AVShift.extension", "AV_Shift.extension", "AV-Shift.extension")) {
    $extPath = Join-Path $PyRevitExtRoot $legacyExt
    if (Test-Path $extPath) {
        Remove-Item -Path $extPath -Recurse -Force -ErrorAction SilentlyContinue
        Write-Host "  - Removed legacy pyRevit extension: $extPath"
    }
}

# 2. Copy compiled binaries and bundled Python engine into %APPDATA%\Autodesk\Revit\Addins\AVTools\AVShift
if (Test-Path $InstallCoreDir) { Remove-Item -Path $InstallCoreDir -Recurse -Force }
foreach ($tfm in @("net48", "net8.0-windows", "net10.0-windows")) {
    $dst = Join-Path $InstallCoreDir $tfm
    New-Item -ItemType Directory -Path $dst -Force | Out-Null
    Copy-Item -Path (Join-Path $SourceBinRoot "$tfm\*") -Destination $dst -Recurse -Force
}

$EngineSrc = Join-Path $ScriptDir "engine"
if (-not (Test-Path $EngineSrc)) {
    $RepoParent = Split-Path -Parent $ScriptDir
    if (Test-Path (Join-Path $RepoParent "scripts\process_scan_bundle.py")) {
        $EngineSrc = $RepoParent
    }
}
if (Test-Path (Join-Path $EngineSrc "scripts\process_scan_bundle.py")) {
    $EngineDst = Join-Path $InstallCoreDir "engine"
    New-Item -ItemType Directory -Path "$EngineDst\core","$EngineDst\scripts","$EngineDst\data" -Force | Out-Null
    Copy-Item -Path (Join-Path $EngineSrc "core\*.py") -Destination "$EngineDst\core\" -Force
    Copy-Item -Path (Join-Path $EngineSrc "scripts\*.py") -Destination "$EngineDst\scripts\" -Force
    if (Test-Path (Join-Path $EngineSrc "data\learned_priors_corpus.json")) {
        Copy-Item -Path (Join-Path $EngineSrc "data\learned_priors_corpus.json") -Destination "$EngineDst\data\" -Force
    }
    Write-Host "  [+] Installed bundled Scan-to-BIM engine -> $EngineDst"
}

# 3. Write AVTools_Shift.addin for Revit 2024, 2025, 2026, 2027 (and any detected newer year)
if ($TargetYears.Count -eq 0) {
    $TargetYears = @(2024, 2025, 2026, 2027)
}

foreach ($yr in $TargetYears) {
    $tfm = if ($yr -le 2024) { "net48" } elseif ($yr -le 2026) { "net8.0-windows" } else { "net10.0-windows" }
    $dllPath = Join-Path $InstallCoreDir "$tfm\AVTools_Shift.dll"
    $yearDir = Join-Path $RoamingAddinsRoot "$yr"
    New-Item -ItemType Directory -Path $yearDir -Force | Out-Null
    $addinPath = Join-Path $yearDir "AVTools_Shift.addin"
    $xml = @"
<?xml version="1.0" encoding="utf-8" standalone="no"?>
<RevitAddIns>
  <AddIn Type="Application">
    <Name>AV Tools - AV Shift</Name>
    <Assembly>$dllPath</Assembly>
    <AddInId>B4E8A21D-9C3F-4E7A-8A12-5D6F0E1B2C3D</AddInId>
    <FullClassName>AV.Shift.RevitAddin.App</FullClassName>
    <VendorId>ARTV</VendorId>
    <VendorDescription>Artificial Vision, Inc. - https://artificialvision.ai</VendorDescription>
  </AddIn>
</RevitAddIns>
"@
    Set-Content -Path $addinPath -Value $xml -Encoding UTF8
    Write-Host "  [+] Installed Revit $yr manifest -> $addinPath ($tfm)"
}

Write-Host ""
Write-Host "[SUCCESS] AV Shift native C# Revit add-in installed (no pyRevit required)."
Write-Host "          Open Revit 2024-2027 to see AV Shift on the shared 'AV Tools' ribbon tab."
