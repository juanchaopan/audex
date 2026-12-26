[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$benchExe = Join-Path $PSScriptRoot 'cuda-bench\target\release\cuda-bench.exe'
$audioDir = Join-Path $PSScriptRoot 'audio_cache'
$resultsDir = Join-Path $PSScriptRoot 'results'
$dmlDir = Join-Path $repoRoot 'target\ort-runtime'
$cudaDir = Join-Path $env:LOCALAPPDATA 'Audex\runtimes\cuda'

New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null

function Get-VramMiB {
    $raw = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
    return [int]($raw.Trim())
}

function Invoke-BenchRun {
    param(
        [string]$Label,
        [string]$Profile,
        [string]$Ep,
        [string]$OrtDir,
        [int]$Passes = 2
    )

    Write-Host ""
    Write-Host "================================================================="
    Write-Host "Running $Label ($Profile | ep=$Ep | ort=$OrtDir | passes=$Passes)"
    Write-Host "================================================================="

    $jsonOut = Join-Path $resultsDir "$Label.json"
    $vramOut = Join-Path $resultsDir "$Label.vram.json"
    $vramBefore = Get-VramMiB

    # Clean environment: remove CUDA_PATH and strip any system CUDA Toolkit directories from PATH
    $cleanPath = (($env:PATH -split ';') | Where-Object {
        $lower = $_.ToLowerInvariant()
        -not ($lower.Contains('nvidia gpu computing toolkit') -or $lower.Contains('\cuda\'))
    }) -join ';'

    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $benchExe
    $psi.Arguments = "whisper-bench --profile $Profile --ep $Ep --ort-dir `"$OrtDir`" --audio-dir `"$audioDir`" --passes $Passes --json-out `"$jsonOut`""
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.EnvironmentVariables['PATH'] = $cleanPath
    $psi.EnvironmentVariables.Remove('CUDA_PATH')
    $psi.EnvironmentVariables.Remove('CUDA_PATH_V12_0')
    $psi.EnvironmentVariables.Remove('AUDEX_ORT_DYLIB_PATH')
    $psi.EnvironmentVariables.Remove('ORT_DYLIB_PATH')

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()

    $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
    $stderrTask = $proc.StandardError.ReadToEndAsync()

    $peakVram = $vramBefore
    $samples = 0
    while (-not $proc.HasExited) {
        Start-Sleep -Milliseconds 150
        try {
            $cur = Get-VramMiB
            if ($cur -gt $peakVram) { $peakVram = $cur }
            $samples += 1
        } catch {}
    }

    $proc.WaitForExit()
    $stderrText = $stderrTask.Result
    $stdoutText = $stdoutTask.Result
    if (-not [string]::IsNullOrWhiteSpace($stderrText)) {
        Write-Host $stderrText
    }
    if ($proc.ExitCode -ne 0) {
        Write-Host $stdoutText
        throw "$Label failed with exit code $($proc.ExitCode)"
    }

    Start-Sleep -Milliseconds 300
    $vramAfter = Get-VramMiB

    $vramSummary = [ordered]@{
        label = $Label
        profile = $Profile
        ep = $Ep
        vram_before_mib = $vramBefore
        vram_peak_mib = $peakVram
        vram_delta_mib = ($peakVram - $vramBefore)
        vram_after_exit_mib = $vramAfter
        poll_samples = $samples
    }
    $vramSummary | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $vramOut
    Write-Host ("VRAM Summary [{0}]: before={1} MiB | peak={2} MiB (+{3} MiB) | after_exit={4} MiB (samples={5})" -f $Label, $vramBefore, $peakVram, ($peakVram - $vramBefore), $vramAfter, $samples)
}

Invoke-BenchRun -Label 'whisper_base_dml_cpu' -Profile 'whisper-base-fp32-gpu' -Ep 'directml' -OrtDir $dmlDir -Passes 2
Invoke-BenchRun -Label 'whisper_base_cuda' -Profile 'whisper-base-fp32-gpu' -Ep 'cuda' -OrtDir $cudaDir -Passes 2
Invoke-BenchRun -Label 'whisper_large_v3_dml_cpu' -Profile 'whisper-large-v3-fp32-gpu' -Ep 'directml' -OrtDir $dmlDir -Passes 2
Invoke-BenchRun -Label 'whisper_large_v3_cuda' -Profile 'whisper-large-v3-fp32-gpu' -Ep 'cuda' -OrtDir $cudaDir -Passes 2

Write-Host ""
Write-Host "All 4 benchmark runs complete. Results saved under $resultsDir"
