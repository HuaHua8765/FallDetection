<#
.SYNOPSIS
    Package and deploy Code/ to an isolated directory (~/kneo-fall-guard) on KNEO Pi.
.DESCRIPTION
    Supports dynamic KNEO Pi IP via -PiIp parameter or local .env (KNEO_PI_IP / KNEO_PI_USER).
    Never hardcodes credentials or overwrites unrelated directories on KNEO Pi.
    Excludes .venv, calib, snapshots, caches, and build outputs.
.EXAMPLE
    .\deploy\deploy_to_pi.ps1 -PiIp 192.168.x.x
#>
param(
    [string]$PiIp = "",
    [string]$PiUser = "",
    [string]$RemoteDir = "~/kneo-fall-guard",
    [switch]$IncludeEnv
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

# Read fallback values from local .env (git-ignored)
$EnvFile = Join-Path $ProjectRoot ".env"
if (Test-Path $EnvFile) {
    foreach ($line in Get-Content $EnvFile) {
        $trim = $line.Trim()
        if (-not $trim -or $trim.StartsWith("#") -or -not $trim.Contains("=")) { continue }
        $parts = $trim.Split("=", 2)
        $k = $parts[0].Trim()
        $v = $parts[1].Trim().Trim('"').Trim("'")
        if ($k -eq "KNEO_PI_IP" -and -not $PiIp) { $PiIp = $v }
        if ($k -eq "KNEO_PI_USER" -and -not $PiUser) { $PiUser = $v }
    }
}

if (-not $PiUser) { $PiUser = "root" }
if (-not $PiIp -or $PiIp -like "*x.x*") {
    $PiIp = Read-Host "Enter current KNEO Pi IP address (e.g. 192.168.x.x)"
}

$ArchivePath = Join-Path (Split-Path -Parent $ProjectRoot) "kneo_fall_guard.tgz"
Write-Host "[deploy] Packing $ProjectRoot -> $ArchivePath"

$tarArgs = @(
    "--exclude=.venv",
    "--exclude=snapshots",
    "--exclude=calib",
    "--exclude=runtime",
    "--exclude=__pycache__",
    "--exclude=.pytest_cache",
    "--exclude=npu/build",
    "--exclude=models/yolov8n-pose.pt",
    "--exclude=models/yolov8n-pose.onnx",
    "--exclude=models/yolov8n_pose_*.onnx"
)
if (-not $IncludeEnv) {
    $tarArgs += "--exclude=.env"
}

Push-Location $ProjectRoot
try {
    & tar @tarArgs -czf $ArchivePath .
    if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }

    Write-Host "[deploy] Uploading to ${PiUser}@${PiIp}:~/"
    & scp $ArchivePath "${PiUser}@${PiIp}:~/kneo_fall_guard.tgz"
    if ($LASTEXITCODE -ne 0) { throw "scp failed with exit code $LASTEXITCODE" }

    Write-Host "[deploy] Extracting into isolated folder $RemoteDir (existing board files untouched)"
    & ssh "${PiUser}@${PiIp}" "mkdir -p $RemoteDir && tar -xzf ~/kneo_fall_guard.tgz -C $RemoteDir && rm -f ~/kneo_fall_guard.tgz"
    if ($LASTEXITCODE -ne 0) { throw "ssh extract failed with exit code $LASTEXITCODE" }

    Write-Host "[deploy] Done! Next on KNEO Pi:"
    Write-Host "  ssh ${PiUser}@${PiIp}"
    Write-Host "  cd $RemoteDir && bash deploy/setup_pi.sh"
} finally {
    Pop-Location
    if (Test-Path $ArchivePath) { Remove-Item $ArchivePath -Force }
}
