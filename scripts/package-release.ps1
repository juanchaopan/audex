[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    $versionPath = Join-Path $repoRoot 'VERSION'
    if (-not (Test-Path -LiteralPath $versionPath)) {
        throw 'VERSION file not found at repository root.'
    }
    $version = ([System.IO.File]::ReadAllText($versionPath)).Trim()
    if ($version -notmatch '^\d+\.\d+\.\d+') {
        throw "Invalid semantic version in VERSION: '$version'"
    }

    $binPath = Join-Path $repoRoot 'target\release\audex.exe'
    if (-not (Test-Path -LiteralPath $binPath)) {
        Write-Host 'Release binary not found; running cargo build --workspace --release...'
        & cargo build --workspace --release
        if ($LASTEXITCODE -ne 0) {
            throw 'cargo build --workspace --release failed.'
        }
    }

    $distDir = Join-Path $repoRoot 'dist'
    New-Item -ItemType Directory -Force -Path $distDir | Out-Null

    $zipPath = Join-Path $distDir "audex-${version}-windows-x64-portable.zip"
    $msiPath = Join-Path $distDir "audex-${version}-windows-x64.msi"

    $stagingDir = Join-Path ([System.IO.Path]::GetTempPath()) ("audex-pkg-" + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $stagingDir | Out-Null
    try {
        Copy-Item -LiteralPath $binPath -Destination (Join-Path $stagingDir 'audex.exe')
        Copy-Item -LiteralPath (Join-Path $repoRoot 'README.md') -Destination (Join-Path $stagingDir 'README.md')
        Copy-Item -LiteralPath (Join-Path $repoRoot 'CHANGELOG.md') -Destination (Join-Path $stagingDir 'CHANGELOG.md')

        if (Test-Path -LiteralPath $zipPath) {
            Remove-Item -LiteralPath $zipPath -Force
        }
        Compress-Archive -Path (Join-Path $stagingDir '*') -DestinationPath $zipPath -CompressionLevel Optimal
    } finally {
        if (Test-Path -LiteralPath $stagingDir) {
            Remove-Item -LiteralPath $stagingDir -Recurse -Force
        }
    }

    & dotnet tool restore
    if ($LASTEXITCODE -ne 0) {
        throw 'dotnet tool restore failed.'
    }

    if (Test-Path -LiteralPath $msiPath) {
        Remove-Item -LiteralPath $msiPath -Force
    }

    & dotnet wix --acceptEula wix7 build 'installer\audex.wxs' -d "Version=$version" -d 'BinPath=target\release\audex.exe' -o $msiPath
    if ($LASTEXITCODE -ne 0) {
        throw 'WiX MSI build failed.'
    }

    Write-Host "Packaged artifacts for v${version}:"
    Get-Item -LiteralPath $zipPath, $msiPath | ForEach-Object {
        $sizeKb = [Math]::Round($_.Length / 1KB, 1)
        Write-Host ("  - {0} ({1} KB)" -f $_.FullName, $sizeKb)
    }
} finally {
    Pop-Location
}
