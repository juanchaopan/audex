[CmdletBinding()]
param(
    [string]$ProbeBin = 'target\release\whisper-dml-probe.exe',
    [string]$OrtDll = 'target\ort-runtime\onnxruntime.dll',
    [string]$OutDir = 'spike\results'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Get-VramMiB {
    $raw = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
    if ($null -eq $raw) { return -1 }
    return [int]($raw.Trim())
}

function Read-SharedText {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return '' }
    try {
        $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        try {
            $sr = New-Object System.IO.StreamReader($fs)
            try { return $sr.ReadToEnd() } finally { $sr.Dispose() }
        } finally {
            $fs.Dispose()
        }
    } catch {
        return ''
    }
}

function Invoke-BenchConfig {
    param(
        [Parameter(Mandatory)][string]$Name,
        [Parameter(Mandatory)][string]$EncEp,
        [Parameter(Mandatory)][string]$DecEp,
        [switch]$AutoLang,
        [switch]$NoKvCache,
        [string]$Clip = '',
        [int]$Repeat = 1,
        [int]$HoldMs = 2000
    )

    $jsonPath = Join-Path $OutDir "$Name.json"
    $stdoutPath = Join-Path $OutDir "$Name.stdout.txt"
    $stderrPath = Join-Path $OutDir "$Name.stderr.txt"
    Remove-Item -LiteralPath $jsonPath, $stdoutPath, $stderrPath -ErrorAction SilentlyContinue

    $vramBefore = Get-VramMiB

    $argList = @(
        '--mode', 'bench',
        '--ort-dll', $OrtDll,
        '--enc-ep', $EncEp,
        '--dec-ep', $DecEp,
        '--repeat', "$Repeat",
        '--hold-ms', "$HoldMs",
        '--json-out', $jsonPath
    )
    if ($AutoLang) { $argList += '--auto-lang' }
    if ($NoKvCache) { $argList += '--no-kv-cache' }
    if (-not [string]::IsNullOrWhiteSpace($Clip)) { $argList += @('--clip', $Clip) }

    $proc = Start-Process -FilePath $ProbeBin -ArgumentList $argList -NoNewWindow -PassThru `
        -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
    # Cache Handle so ExitCode is always populated on Windows PowerShell 5.1.
    $null = $proc.Handle

    $peakVram = $vramBefore
    $activeVram = $vramBefore
    while (-not $proc.HasExited) {
        $v = Get-VramMiB
        if ($v -gt $peakVram) { $peakVram = $v }
        $errText = Read-SharedText -Path $stderrPath
        if ($errText -match 'READY_FOR_VRAM_SAMPLE') {
            $activeVram = $v
        }
        Start-Sleep -Milliseconds 150
    }
    $proc.WaitForExit()
    Start-Sleep -Milliseconds 400
    $vramAfterExit = Get-VramMiB

    $summary = [ordered]@{
        name             = $Name
        exit_code        = $proc.ExitCode
        vram_before_mib  = $vramBefore
        vram_peak_mib    = $peakVram
        vram_active_mib  = $activeVram
        vram_delta_mib   = ($peakVram - $vramBefore)
        vram_after_exit  = $vramAfterExit
        stderr           = (Read-SharedText -Path $stderrPath).Trim()
    }
    $summary | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $OutDir "$Name.vram.json") -Encoding UTF8
    Write-Host ("[{0}] exit={1} VRAM before={2}MiB peak={3}MiB active={4}MiB delta=+{5}MiB after_exit={6}MiB" -f `
        $Name, $proc.ExitCode, $vramBefore, $peakVram, $activeVram, ($peakVram - $vramBefore), $vramAfterExit)
    if ($proc.ExitCode -ne 0) {
        Write-Host "  STDERR: $($summary.stderr)"
    }
}

Write-Host "=== 1. HYBRID (DML ENCODER + CPU DECODER) FULL BENCHMARK ==="
Invoke-BenchConfig -Name 'dml_cpu_default' -EncEp 'dml' -DecEp 'cpu' -AutoLang
Invoke-BenchConfig -Name 'dml_cpu_hp' -EncEp 'dml-hp' -DecEp 'cpu' -AutoLang

Write-Host "`n=== 2. MULTI-UTTERANCE STABILITY (HYBRID repeat=3, 21 utterances) ==="
Invoke-BenchConfig -Name 'dml_cpu_hp_repeat3' -EncEp 'dml-hp' -DecEp 'cpu' -AutoLang -Repeat 3 -HoldMs 1500

Write-Host "`n=== 3. DIRECTML DECODER ROOT-CAUSE DIAGNOSTICS (single clip: real_en_1.wav) ==="
Invoke-BenchConfig -Name 'diag_dml_dml_enprompt' -EncEp 'dml-hp' -DecEp 'dml-hp' -Clip 'real_en_1' -HoldMs 1000
Invoke-BenchConfig -Name 'diag_dml_dml_nokv' -EncEp 'dml-hp' -DecEp 'dml-hp' -AutoLang -NoKvCache -Clip 'real_en_1' -HoldMs 1000
Invoke-BenchConfig -Name 'diag_cpu_dml_enprompt' -EncEp 'cpu' -DecEp 'dml-hp' -Clip 'real_en_1' -HoldMs 1000
