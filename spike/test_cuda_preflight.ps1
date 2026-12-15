[CmdletBinding()]
param(
    [string]$CacheDir = 'spike\ort-cuda-cache',
    [string]$ProbeBin = 'target\release\whisper-dml-probe.exe',
    [string]$OutDir = 'spike\results'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

Add-Type -AssemblyName System.IO.Compression.FileSystem
New-Item -ItemType Directory -Force -Path $CacheDir, $OutDir | Out-Null

$nupkgUrl = 'https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.Gpu.Windows/1.24.4'
$nupkgPath = Join-Path $CacheDir 'Microsoft.ML.OnnxRuntime.Gpu.Windows.1.24.4.nupkg'

if (-not (Test-Path -LiteralPath (Join-Path $CacheDir 'onnxruntime_providers_cuda.dll'))) {
    if (-not (Test-Path -LiteralPath $nupkgPath)) {
        Write-Host "Downloading Microsoft.ML.OnnxRuntime.Gpu.Windows 1.24.4 from NuGet..."
        Invoke-WebRequest -Uri $nupkgUrl -OutFile $nupkgPath -UseBasicParsing
    }
    $zip = [System.IO.Compression.ZipFile]::OpenRead($nupkgPath)
    try {
        foreach ($entry in $zip.Entries) {
            if ($entry.FullName -like 'runtimes/win-x64/native/*.dll') {
                $dest = Join-Path $CacheDir (Split-Path -Leaf $entry.FullName)
                Write-Host "Extracting $($entry.FullName) ($($entry.Length) bytes)..."
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
            }
        }
    } finally {
        $zip.Dispose()
    }
    Remove-Item -LiteralPath $nupkgPath -Force -ErrorAction SilentlyContinue
}

Write-Host "`n=== Extracted ORT GPU 1.24.4 DLLs ==="
Get-ChildItem -LiteralPath $CacheDir -Filter '*.dll' | Select-Object Name, Length

# Pure-.NET PE64 import table reader to list exact DLL imports of onnxruntime_providers_cuda.dll
function Get-PeImportedDlls {
    param([Parameter(Mandatory)][string]$DllPath)
    $bytes = [System.IO.File]::ReadAllBytes($DllPath)
    $peOff = [BitConverter]::ToInt32($bytes, 0x3C)
    $numSections = [BitConverter]::ToUInt16($bytes, $peOff + 6)
    $optHdrSize = [BitConverter]::ToUInt16($bytes, $peOff + 20)
    $optOff = $peOff + 24
    $magic = [BitConverter]::ToUInt16($bytes, $optOff)
    # Import Directory RVA is at optOff + 120 for PE32+ (0x20b)
    $importRva = if ($magic -eq 0x20B) { [BitConverter]::ToUInt32($bytes, $optOff + 120) } else { [BitConverter]::ToUInt32($bytes, $optOff + 104) }
    $secOff = $optOff + $optHdrSize
    $sections = @()
    for ($s = 0; $s -lt $numSections; $s++) {
        $o = $secOff + $s * 40
        $sections += [pscustomobject]@{
            VA  = [BitConverter]::ToUInt32($bytes, $o + 12)
            Raw = [BitConverter]::ToUInt32($bytes, $o + 20)
            Sz  = [BitConverter]::ToUInt32($bytes, $o + 16)
        }
    }
    function RvaToOff([uint32]$rva) {
        foreach ($sec in $sections) {
            if ($rva -ge $sec.VA -and $rva -lt ($sec.VA + $sec.Sz)) {
                return [int]($sec.Raw + ($rva - $sec.VA))
            }
        }
        return -1
    }
    function ReadCString([int]$off) {
        $end = $off
        while ($end -lt $bytes.Length -and $bytes[$end] -ne 0) { $end++ }
        return [System.Text.Encoding]::ASCII.GetString($bytes, $off, $end - $off)
    }

    $imports = New-Object System.Collections.Generic.List[string]
    $descOff = RvaToOff $importRva
    if ($descOff -lt 0) { return $imports }
    while ($true) {
        $nameRva = [BitConverter]::ToUInt32($bytes, $descOff + 12)
        if ($nameRva -eq 0) { break }
        $nameOff = RvaToOff $nameRva
        if ($nameOff -ge 0) {
            $imports.Add((ReadCString $nameOff))
        }
        $descOff += 20
    }
    return $imports
}

$cudaDll = Join-Path $CacheDir 'onnxruntime_providers_cuda.dll'
$imports = Get-PeImportedDlls -DllPath $cudaDll
Write-Host "`n=== PE Imported DLLs of onnxruntime_providers_cuda.dll (ORT 1.24.4) ==="
$imports | ForEach-Object { Write-Host "  - $_" }

# Also check delay-loaded imports (DataDirectory[13] = optOff + 216 for PE32+)
function Get-PeDelayImportedDlls {
    param([Parameter(Mandatory)][string]$DllPath)
    $bytes = [System.IO.File]::ReadAllBytes($DllPath)
    $peOff = [BitConverter]::ToInt32($bytes, 0x3C)
    $numSections = [BitConverter]::ToUInt16($bytes, $peOff + 6)
    $optHdrSize = [BitConverter]::ToUInt16($bytes, $peOff + 20)
    $optOff = $peOff + 24
    $magic = [BitConverter]::ToUInt16($bytes, $optOff)
    $delayRva = if ($magic -eq 0x20B) { [BitConverter]::ToUInt32($bytes, $optOff + 216) } else { [BitConverter]::ToUInt32($bytes, $optOff + 200) }
    if ($delayRva -eq 0) { return @() }
    $secOff = $optOff + $optHdrSize
    $sections = @()
    for ($s = 0; $s -lt $numSections; $s++) {
        $o = $secOff + $s * 40
        $sections += [pscustomobject]@{
            VA  = [BitConverter]::ToUInt32($bytes, $o + 12)
            Raw = [BitConverter]::ToUInt32($bytes, $o + 20)
            Sz  = [BitConverter]::ToUInt32($bytes, $o + 16)
        }
    }
    function RvaToOff([uint32]$rva) {
        foreach ($sec in $sections) {
            if ($rva -ge $sec.VA -and $rva -lt ($sec.VA + $sec.Sz)) {
                return [int]($sec.Raw + ($rva - $sec.VA))
            }
        }
        return -1
    }
    function ReadCString([int]$off) {
        $end = $off
        while ($end -lt $bytes.Length -and $bytes[$end] -ne 0) { $end++ }
        return [System.Text.Encoding]::ASCII.GetString($bytes, $off, $end - $off)
    }
    $list = New-Object System.Collections.Generic.List[string]
    $off = RvaToOff $delayRva
    if ($off -lt 0) { return $list }
    while ($true) {
        $dllNameRva = [BitConverter]::ToUInt32($bytes, $off + 4)
        if ($dllNameRva -eq 0) { break }
        $nameOff = RvaToOff $dllNameRva
        if ($nameOff -ge 0) { $list.Add((ReadCString $nameOff)) }
        $off += 32
    }
    return $list
}

$delayImports = Get-PeDelayImportedDlls -DllPath $cudaDll
Write-Host "`n=== PE Delay-Loaded DLLs of onnxruntime_providers_cuda.dll (ORT 1.24.4) ==="
$delayImports | ForEach-Object { Write-Host "  - $_" }

Write-Host "`n=== Inspect ORT GPU 1.24.4 with whisper-dml-probe ==="
& $ProbeBin --mode inspect --ort-dll (Join-Path $CacheDir 'onnxruntime.dll') | Tee-Object -FilePath (Join-Path $OutDir 'inspect_cuda_pkg.txt')
