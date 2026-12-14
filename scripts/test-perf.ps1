[CmdletBinding()]
param(
    [string]$ReportPath = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    Write-Host 'Running Criterion benchmarks...'
    & cargo bench --workspace
    if ($LASTEXITCODE -ne 0) {
        throw 'cargo bench --workspace failed.'
    }

    Write-Host 'Ensuring release binary is built...'
    & cargo build --workspace --release
    if ($LASTEXITCODE -ne 0) {
        throw 'cargo build --workspace --release failed.'
    }

    $binPath = Join-Path $repoRoot 'target\release\audex.exe'
    $tempProfile = Join-Path ([System.IO.Path]::GetTempPath()) ("audex-perf-" + [Guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $tempProfile | Out-Null

    $elapsedMs = 0
    $peakBytes = [int64]0
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $binPath
        $psi.Arguments = "--smoke --config-dir `"$tempProfile`""
        $psi.UseShellExecute = $false
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.CreateNoWindow = $true

        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $proc = [System.Diagnostics.Process]::Start($psi)
        if ($null -eq $proc) {
            throw 'Failed to start audex.exe for smoke performance check.'
        }

        while (-not $proc.HasExited) {
            try {
                $proc.Refresh()
                if ($proc.PeakWorkingSet64 -gt $peakBytes) {
                    $peakBytes = $proc.PeakWorkingSet64
                }
            } catch {
                # Process may exit between checks.
            }
            Start-Sleep -Milliseconds 10
        }
        $proc.WaitForExit()
        $sw.Stop()

        try {
            $proc.Refresh()
            if ($proc.PeakWorkingSet64 -gt $peakBytes) {
                $peakBytes = $proc.PeakWorkingSet64
            }
        } catch {
            # PeakWorkingSet64 already sampled or unavailable after exit.
        }

        $stdout = $proc.StandardOutput.ReadToEnd()
        $stderr = $proc.StandardError.ReadToEnd()
        $exitCode = $proc.ExitCode
        $elapsedMs = [Math]::Round($sw.Elapsed.TotalMilliseconds, 2)

        if ($exitCode -ne 0) {
            throw "audex.exe --smoke exited with code ${exitCode}.`nSTDOUT: ${stdout}`nSTDERR: ${stderr}"
        }
    } finally {
        if (Test-Path -LiteralPath $tempProfile) {
            Remove-Item -LiteralPath $tempProfile -Recurse -Force
        }
    }

    $peakMb = [Math]::Round($peakBytes / 1MB, 2)
    $maxElapsedMs = 5000.0
    $maxPeakMb = 150.0

    $summaryLines = @(
        'Audex Performance Check Summary',
        '-------------------------------',
        "Smoke execution time : $elapsedMs ms (budget < $maxElapsedMs ms)",
        "Peak working set RAM : $peakMb MB (budget <= $maxPeakMb MB)"
    )
    $summaryText = ($summaryLines -join "`n")
    Write-Host $summaryText

    if (-not [string]::IsNullOrWhiteSpace($ReportPath)) {
        $reportDir = Split-Path -Parent $ReportPath
        if (-not [string]::IsNullOrWhiteSpace($reportDir)) {
            New-Item -ItemType Directory -Force -Path $reportDir | Out-Null
        }
        [System.IO.File]::WriteAllText($ReportPath, $summaryText + "`n")
    }

    if ($elapsedMs -ge $maxElapsedMs) {
        throw "Smoke execution time ${elapsedMs} ms exceeded budget (< ${maxElapsedMs} ms)."
    }
    if ($peakMb -gt $maxPeakMb) {
        throw "Peak working set ${peakMb} MB exceeded budget (<= ${maxPeakMb} MB)."
    }
} finally {
    Pop-Location
}
