[CmdletBinding()]
param(
    [string]$DownloadDir = '',
    [string]$InstallDir = '',
    [switch]$MinimalCudnnOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

if ([string]::IsNullOrWhiteSpace($DownloadDir)) {
    $DownloadDir = Join-Path $PSScriptRoot 'downloads'
}
if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = Join-Path $env:LOCALAPPDATA 'Audex\runtimes\cuda'
}

New-Item -ItemType Directory -Force -Path $DownloadDir | Out-Null
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

$artifacts = @(
    @{
        Name = 'ort-gpu-1.24.4'
        Url = 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.24.4/microsoft.ml.onnxruntime.gpu.windows.1.24.4.nupkg'
        File = 'microsoft.ml.onnxruntime.gpu.windows.1.24.4.nupkg'
        Sha256 = 'e897a13d318483e71e1eef91005634846201ab50bc6a582ae913dc5a6ccc0240'
        ExtractPattern = '^runtimes/win-x64/native/(onnxruntime|onnxruntime_providers_shared|onnxruntime_providers_cuda)\.dll$'
    },
    @{
        Name = 'cuda-cudart-12.8.90'
        Url = 'https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip'
        File = 'cuda_cudart-windows-x86_64-12.8.90-archive.zip'
        Sha256 = '4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b'
        ExtractPattern = '/bin/cudart64_12\.dll$'
    },
    @{
        Name = 'cuda-cublas-12.8.4.1'
        Url = 'https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip'
        File = 'libcublas-windows-x86_64-12.8.4.1-archive.zip'
        Sha256 = '57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa'
        ExtractPattern = '/bin/(cublas64_12|cublasLt64_12)\.dll$'
    },
    @{
        Name = 'cuda-cufft-11.3.3.83'
        Url = 'https://developer.download.nvidia.com/compute/cuda/redist/libcufft/windows-x86_64/libcufft-windows-x86_64-11.3.3.83-archive.zip'
        File = 'libcufft-windows-x86_64-11.3.3.83-archive.zip'
        Sha256 = 'cc6e0ba958cf23387b462017a24464c72bd901549046133f3d1ebcc3d7444c90'
        ExtractPattern = '/bin/cufft64_11\.dll$'
    },
    @{
        Name = 'cudnn-9.10.2.21-cuda12'
        Url = 'https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-9.10.2.21_cuda12-archive.zip'
        File = 'cudnn-windows-x86_64-9.10.2.21_cuda12-archive.zip'
        Sha256 = 'c1a4567d822ebda7373fa1f19255dff4942302de741f830160b6c7d1fb31af23'
        ExtractPattern = '/bin/cudnn.*\.dll$'
    }
)

Add-Type -AssemblyName System.IO.Compression.FileSystem

$totalDownloadBytes = [int64]0
foreach ($a in $artifacts) {
    $dest = Join-Path $DownloadDir $a.File
    if (-not (Test-Path -LiteralPath $dest)) {
        Write-Host "Downloading $($a.Name) from $($a.Url)..."
        Invoke-WebRequest -Uri $a.Url -OutFile $dest -UseBasicParsing
    } else {
        Write-Host "Using cached $($a.File)"
    }

    $actualHash = (Get-FileHash -Algorithm SHA256 -Path $dest).Hash.ToLowerInvariant()
    if ($actualHash -ne $a.Sha256) {
        throw "SHA-256 mismatch for $($a.File): expected $($a.Sha256), got $actualHash"
    }
    $size = (Get-Item -LiteralPath $dest).Length
    $totalDownloadBytes += $size
    Write-Host ("Verified {0}: {1:N2} MiB (sha256={2})" -f $a.Name, ($size / 1MB), $actualHash)

    $zip = [System.IO.Compression.ZipFile]::OpenRead($dest)
    try {
        Write-Host "  All DLL entries in $($a.File):"
        foreach ($entry in ($zip.Entries | Where-Object { $_.FullName -match '\.dll$' } | Sort-Object FullName)) {
            Write-Host ("    {0} | raw={1:N2} MiB | compressed={2:N2} MiB" -f $entry.FullName, ($entry.Length / 1MB), ($entry.CompressedLength / 1MB))
            if ($entry.FullName -match $a.ExtractPattern) {
                $outName = [System.IO.Path]::GetFileName($entry.FullName)
                $outPath = Join-Path $InstallDir $outName
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $outPath, $true)
            }
        }
    } finally {
        $zip.Dispose()
    }
}

Write-Host ""
Write-Host ("=== TOTAL ARCHIVE DOWNLOAD SIZE: {0:N2} MiB ({1} bytes) ===" -f ($totalDownloadBytes / 1MB), $totalDownloadBytes)
Write-Host "=== EXTRACTED RUNTIME FILES IN $InstallDir ==="
$extracted = Get-ChildItem -LiteralPath $InstallDir -Filter '*.dll' | Sort-Object Name
$totalExtractedBytes = [int64]0
foreach ($f in $extracted) {
    $h = (Get-FileHash -Algorithm SHA256 -Path $f.FullName).Hash.ToLowerInvariant()
    $totalExtractedBytes += $f.Length
    Write-Host ("{0,-44} {1,10:N2} MiB  {2,12} bytes  sha256={3}" -f $f.Name, ($f.Length / 1MB), $f.Length, $h)
}
Write-Host ("=== TOTAL EXTRACTED FOOTPRINT: {0:N2} MiB ({1} bytes) ===" -f ($totalExtractedBytes / 1MB), $totalExtractedBytes)
