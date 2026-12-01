# Build Phone Mapper and package it for download.
#
#   powershell -ExecutionPolicy Bypass -File scripts\package.ps1 -Version 0.1.0
#
# Produces dist\PhoneMapper-<version>-win64.zip containing everything needed
# to run the app (the model itself is fetched by setup.cmd): the executable,
# the phone page, the Python worker, the setup scripts and the licences.
param([Parameter(Mandatory = $true)][string]$Version)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$name = "PhoneMapper-$Version-win64"
$dist = Join-Path $root 'dist'
$stage = Join-Path $dist $name

# A clean build, including the third-party libraries, with the unit tests.
& (Join-Path $root 'app\build.cmd') clean | Out-Null
& (Join-Path $root 'app\build.cmd') test
if ($LASTEXITCODE -ne 0) { throw "The build or its tests failed." }

if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null

# Relative paths to ship. The app expects bin\, app\web\ and scripts\ side by side.
$files = @(
    'bin\PhoneMapper.exe',
    'app\web\index.html', 'app\web\capture.js',
    'worker\geometry.py', 'worker\mapper.py', 'worker\model_loader.py',
    'worker\portable_cache.py', 'worker\protocol.py', 'worker\server.py', 'worker\sources.py',
    'scripts\run-worker.sh', 'scripts\setup-root.sh', 'scripts\setup-worker.sh',
    'scripts\gpu-check.py', 'scripts\scan-log.py', 'scripts\tls-check.sh',
    'setup.cmd', 'start.cmd', 'README.md', 'LICENSE', 'THIRD_PARTY_LICENSES.md'
)
foreach ($file in $files) {
    $source = Join-Path $root $file
    if (-not (Test-Path $source)) { throw "Missing file: $file" }
    $target = Join-Path $stage $file
    New-Item -ItemType Directory -Force (Split-Path -Parent $target) | Out-Null
    Copy-Item $source $target
}

# The shell scripts run inside WSL and must keep Unix line endings.
foreach ($script in Get-ChildItem (Join-Path $stage 'scripts') -Filter *.sh) {
    $bytes = [System.IO.File]::ReadAllBytes($script.FullName)
    if ($bytes -contains 13) { throw "$($script.Name) has Windows line endings." }
}

$zip = Join-Path $dist "$name.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path $stage -DestinationPath $zip
$hash = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
"{0}  ({1:N1} MB)`nSHA-256: {2}" -f $zip, ((Get-Item $zip).Length / 1MB), $hash
