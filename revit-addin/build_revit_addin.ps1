$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$SlnPath = Join-Path $ScriptDir "AV.Shift.Revit.sln"
$AddinBinRoot = Join-Path $ScriptDir "src\AV.Shift.RevitAddin\bin\Release"
$DistRoot = Join-Path $ScriptDir "dist"

Write-Host "======================================================================"
Write-Host "        AV TOOLS - AV SHIFT REVIT ADD-IN BUILD (2024 - Current)"
Write-Host "======================================================================"

dotnet build $SlnPath -c Release --nologo
if ($LASTEXITCODE -ne 0) { throw "dotnet build failed with exit code $LASTEXITCODE" }

if (Test-Path $DistRoot) {
    Remove-Item -Path $DistRoot -Recurse -Force
}

$Tfms = @("net48", "net8.0-windows", "net10.0-windows")
foreach ($tfm in $Tfms) {
    $srcDir = Join-Path $AddinBinRoot $tfm
    $dstDir = Join-Path $DistRoot $tfm
    if (-not (Test-Path (Join-Path $srcDir "AVTools_Shift.dll"))) {
        throw "Expected compiled add-in not found: $srcDir\AVTools_Shift.dll"
    }
    New-Item -ItemType Directory -Path $dstDir -Force | Out-Null
    Copy-Item -Path (Join-Path $srcDir "AVTools_Shift.dll") -Destination $dstDir -Force
    foreach ($extra in @("AVTools_Shift.deps.json", "System.Text.Json.dll", "System.Memory.dll", "System.Buffers.dll", "System.Runtime.CompilerServices.Unsafe.dll", "System.Text.Encodings.Web.dll", "Microsoft.Bcl.AsyncInterfaces.dll", "System.Threading.Tasks.Extensions.dll", "System.Numerics.Vectors.dll")) {
        $f = Join-Path $srcDir $extra
        if (Test-Path $f) { Copy-Item -Path $f -Destination $dstDir -Force }
    }
    Write-Host "  [+] Staged $tfm -> $dstDir"
}

Write-Host ""
Write-Host "[SUCCESS] AV Shift native Revit add-in built for Revit 2024 (net48), 2025-2026 (net8.0-windows), and 2027+ (net10.0-windows)."
