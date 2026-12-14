[CmdletBinding()]
param(
    [string]$OutputDir,
    [switch]$Force
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $repoRoot 'target\ort-runtime'
}

Add-Type -AssemblyName System.IO.Compression.FileSystem

$artifacts = @(
    @{
        PackageId      = 'Microsoft.ML.OnnxRuntime.DirectML'
        Version        = '1.24.4'
        Url            = 'https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/1.24.4'
        NupkgSha256    = '57e9f11b73437bef7a309496135d4c1f96b1a8e9ddba60013fa27bfc1d788681'
        ArchiveEntry   = 'runtimes/win-x64/native/onnxruntime.dll'
        OutputFileName = 'onnxruntime.dll'
        DllSha256      = 'e7eedec6a6f26dc39dc948276a75ef6d2bee3fff944d874ceed0bbd3b97bff40'
    },
    @{
        PackageId      = 'Microsoft.AI.DirectML'
        Version        = '1.15.4'
        Url            = 'https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/1.15.4'
        NupkgSha256    = '4e7cb7ddce8cf837a7a75dc029209b520ca0101470fcdf275c1f49736a3615b9'
        ArchiveEntry   = 'bin/x64-win/DirectML.dll'
        OutputFileName = 'DirectML.dll'
        DllSha256      = '9c9e6d822561c6c41b90e6994b3e8857cf1d66dbfb1e0c4c799c7c89b4e92da1'
    }
)

function Get-LowerSha256 {
    param([Parameter(Mandatory)][string]$Path)
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

foreach ($item in $artifacts) {
    $destPath = Join-Path $OutputDir $item.OutputFileName
    if (-not $Force -and (Test-Path -LiteralPath $destPath)) {
        $existingHash = Get-LowerSha256 -Path $destPath
        if ($existingHash -eq $item.DllSha256) {
            Write-Host "Using cached $($item.OutputFileName) (SHA-256 verified: $existingHash)"
            continue
        }
        Write-Warning "Cached $($item.OutputFileName) hash mismatch ($existingHash); re-downloading."
    }

    $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("audex-ort-" + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
    try {
        $nupkgPath = Join-Path $tmpDir "$($item.PackageId).$($item.Version).nupkg"
        Write-Host "Downloading $($item.PackageId) $($item.Version) from NuGet..."
        Invoke-WebRequest -Uri $item.Url -OutFile $nupkgPath -UseBasicParsing

        $actualNupkgHash = Get-LowerSha256 -Path $nupkgPath
        if ($actualNupkgHash -ne $item.NupkgSha256) {
            throw "SHA-256 mismatch for $($item.PackageId) $($item.Version) nupkg: expected $($item.NupkgSha256), got $actualNupkgHash"
        }

        $extractedTmp = Join-Path $tmpDir $item.OutputFileName
        $zip = [System.IO.Compression.ZipFile]::OpenRead($nupkgPath)
        try {
            $entry = $zip.GetEntry($item.ArchiveEntry)
            if ($null -eq $entry) {
                throw "Expected entry '$($item.ArchiveEntry)' not found in $($item.PackageId) $($item.Version)."
            }
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $extractedTmp, $true)
        } finally {
            $zip.Dispose()
        }

        $actualDllHash = Get-LowerSha256 -Path $extractedTmp
        if ($actualDllHash -ne $item.DllSha256) {
            throw "SHA-256 mismatch for extracted $($item.OutputFileName): expected $($item.DllSha256), got $actualDllHash"
        }

        Move-Item -LiteralPath $extractedTmp -Destination $destPath -Force
        Write-Host "Verified and cached $($item.OutputFileName) -> $destPath"
    } finally {
        if (Test-Path -LiteralPath $tmpDir) {
            Remove-Item -LiteralPath $tmpDir -Recurse -Force
        }
    }
}
