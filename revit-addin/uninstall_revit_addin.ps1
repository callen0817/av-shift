$ErrorActionPreference = "Stop"
$RoamingAddinsRoot = Join-Path $env:APPDATA "Autodesk\Revit\Addins"
$InstallCoreDir = Join-Path $RoamingAddinsRoot "AVTools\AVShift"

foreach ($yr in @(2024, 2025, 2026, 2027, 2028)) {
    $addinPath = Join-Path $RoamingAddinsRoot "$yr\AVTools_Shift.addin"
    if (Test-Path $addinPath) {
        Remove-Item -Path $addinPath -Force
        Write-Host "  [-] Removed $addinPath"
    }
}
if (Test-Path $InstallCoreDir) {
    Remove-Item -Path $InstallCoreDir -Recurse -Force
    Write-Host "  [-] Removed $InstallCoreDir"
}
Write-Host "[SUCCESS] AV Shift Revit add-in uninstalled. Other AV Tools add-ins were not affected."
