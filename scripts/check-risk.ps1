[CmdletBinding()]
param(
    [string]$BaseRef = '',

    [string]$HeadRef = 'HEAD',

    [string]$BranchName = '',

    [string]$RulesRef = 'origin/main',

    [string[]]$Files = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Convert-GlobToRegex([string]$Glob) {
    $norm = ($Glob -replace '\\', '/').Trim()
    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append('^')

    $i = 0
    $len = $norm.Length
    while ($i -lt $len) {
        $ch = $norm[$i]
        if ($ch -eq '*') {
            if (($i + 1) -lt $len -and $norm[$i + 1] -eq '*') {
                if (($i + 2) -lt $len -and $norm[$i + 2] -eq '/') {
                    # **/ matches zero or more directory prefixes
                    [void]$sb.Append('(?:.+/)?')
                    $i += 3
                    continue
                }
                [void]$sb.Append('.*')
                $i += 2
                continue
            }
            [void]$sb.Append('[^/]*')
            $i += 1
            continue
        }

        if ($ch -eq '?') {
            [void]$sb.Append('[^/]')
            $i += 1
            continue
        }

        [void]$sb.Append([Regex]::Escape([string]$ch))
        $i += 1
    }

    [void]$sb.Append('$')
    return $sb.ToString()
}

function Test-MatchesAny([string]$Path, [string[]]$Regexes) {
    $norm = (($Path -replace '\\', '/') -replace '^\./', '')
    foreach ($rx in $Regexes) {
        if ($norm -match $rx) {
            return $true
        }
    }
    return $false
}

if ([string]::IsNullOrWhiteSpace($BranchName)) {
    $BranchName = (& git rev-parse --abbrev-ref HEAD).Trim()
}

if ($BranchName -match '^release/') {
    Write-Output 'risk:high'
    exit 0
}

$rulesContent = $null
if (-not [string]::IsNullOrWhiteSpace($RulesRef)) {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $gitShowOutput = & git show "${RulesRef}:risk-rules.txt" 2>$null
    $gitShowExit = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    if ($gitShowExit -eq 0 -and $null -ne $gitShowOutput) {
        $rulesContent = ($gitShowOutput -join "`n")
    }
}

if ($null -eq $rulesContent) {
    $localRulesPath = Join-Path (Split-Path -Parent $PSScriptRoot) 'risk-rules.txt'
    if (-not (Test-Path -LiteralPath $localRulesPath)) {
        [Console]::Error.WriteLine('check-risk: FAIL: risk-rules.txt not found on main or in workspace.')
        exit 1
    }
    $rulesContent = [System.IO.File]::ReadAllText($localRulesPath)
}

$highRegexes = New-Object System.Collections.Generic.List[string]
$lowRegexes = New-Object System.Collections.Generic.List[string]
$section = ''

foreach ($rawLine in ($rulesContent -split "`r?`n")) {
    $line = $rawLine.Trim()
    if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith('#')) {
        continue
    }
    if ($line -eq '[high]') {
        $section = 'high'
        continue
    }
    if ($line -eq '[low]') {
        $section = 'low'
        continue
    }
    if ($section -eq 'high') {
        $highRegexes.Add((Convert-GlobToRegex -Glob $line))
    } elseif ($section -eq 'low') {
        $lowRegexes.Add((Convert-GlobToRegex -Glob $line))
    }
}

$changedFiles = @()
if ($Files.Count -gt 0) {
    $changedFiles = $Files
} else {
    if ([string]::IsNullOrWhiteSpace($BaseRef)) {
        [Console]::Error.WriteLine('check-risk: FAIL: -BaseRef or -Files must be provided.')
        exit 1
    }
    $changedFiles = @(& git diff --name-only "${BaseRef}...${HeadRef}" | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($LASTEXITCODE -ne 0) {
        [Console]::Error.WriteLine("check-risk: FAIL: git diff failed for ${BaseRef}...${HeadRef}.")
        exit 1
    }
}

if ($changedFiles.Count -eq 0) {
    Write-Output 'risk:medium'
    exit 0
}

$highArray = $highRegexes.ToArray()
$lowArray = $lowRegexes.ToArray()

foreach ($file in $changedFiles) {
    if (Test-MatchesAny -Path $file -Regexes $highArray) {
        Write-Output 'risk:high'
        exit 0
    }
}

$allLow = $true
foreach ($file in $changedFiles) {
    if (-not (Test-MatchesAny -Path $file -Regexes $lowArray)) {
        $allLow = $false
        break
    }
}

if ($allLow) {
    Write-Output 'risk:low'
} else {
    Write-Output 'risk:medium'
}
exit 0
