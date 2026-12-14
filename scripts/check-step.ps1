[CmdletBinding()]
param(
    [ValidateSet('staged', 'range')]
    [string]$Mode = 'staged',

    [string]$MessageFile = '',

    [string]$BaseRef = '',

    [string]$HeadRef = 'HEAD',

    [string]$BranchName = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Fail([string]$Reason) {
    [Console]::Error.WriteLine("check-step: FAIL: $Reason")
    exit 1
}

function Get-EffectiveLines([string]$Text) {
    $result = New-Object System.Collections.Generic.List[string]
    foreach ($line in ($Text -split "`r?`n")) {
        if ($line -match '^# ------------------------ >8 ------------------------') {
            break
        }
        if ($line.StartsWith('#')) {
            continue
        }
        $trimmed = $line.TrimEnd()
        if (-not [string]::IsNullOrWhiteSpace($trimmed)) {
            $result.Add($trimmed)
        }
    }
    return $result
}

function Test-PathAllowedForStep([string]$Step, [string]$FilePath) {
    $norm = (($FilePath -replace '\\', '/') -replace '^\./', '')
    switch ($Step) {
        'kickoff' {
            return ($norm -eq '.docs/brief.md') -or ($norm -like '.docs/reference/*')
        }
        'architect' {
            return ($norm -eq '.docs/architecture.md') -or ($norm -like '.docs/decisions/*')
        }
        'design' {
            return ($norm -like '.docs/design/*')
        }
        'scaffold' {
            return -not (($norm -eq '.docs') -or ($norm -like '.docs/*'))
        }
        'implement' {
            return -not (($norm -eq '.docs') -or ($norm -like '.docs/*'))
        }
        '' {
            return -not (($norm -eq '.docs') -or ($norm -like '.docs/*'))
        }
        default {
            return $false
        }
    }
}

function Assert-FilesMatchStep([string]$Step, [string[]]$Files, [string]$Context) {
    $violations = New-Object System.Collections.Generic.List[string]
    foreach ($file in $Files) {
        if ([string]::IsNullOrWhiteSpace($file)) {
            continue
        }
        if (-not (Test-PathAllowedForStep -Step $Step -FilePath $file)) {
            $violations.Add($file)
        }
    }
    if ($violations.Count -gt 0) {
        $stepLabel = if ([string]::IsNullOrEmpty($Step)) { '<none>' } else { $Step }
        $list = ($violations -join ', ')
        Fail "$Context has files outside allowed paths for Step '$stepLabel': $list"
    }
}

if ([string]::IsNullOrWhiteSpace($BranchName)) {
    $BranchName = (& git rev-parse --abbrev-ref HEAD).Trim()
    if ($LASTEXITCODE -ne 0) {
        Fail 'Unable to determine current Git branch name.'
    }
}

if ($BranchName -match '^(renovate/|release/|scratch/)') {
    exit 0
}

if ($Mode -eq 'staged') {
    if ([string]::IsNullOrWhiteSpace($MessageFile) -or -not (Test-Path -LiteralPath $MessageFile)) {
        Fail "Message file not found: $MessageFile"
    }

    $raw = [System.IO.File]::ReadAllText($MessageFile)
    $lines = Get-EffectiveLines -Text $raw
    if ($lines.Count -eq 0) {
        Fail 'Commit message is empty.'
    }

    $subject = $lines[0]
    if ($subject -match '^Merge ' -or $subject -match '^Revert "') {
        exit 0
    }

    $lastLine = $lines[$lines.Count - 1]
    $step = ''
    if ($lastLine -match '^Step: (kickoff|architect|design|scaffold|implement)$') {
        $step = $Matches[1]
    } else {
        Fail "Missing valid 'Step: <step>' trailer on last non-empty line."
    }

    $stagedFiles = @(& git diff --cached --name-only)
    if ($LASTEXITCODE -ne 0) {
        Fail 'Failed to list staged files.'
    }

    Assert-FilesMatchStep -Step $step -Files $stagedFiles -Context 'Staged commit'
    exit 0
}

if ([string]::IsNullOrWhiteSpace($BaseRef)) {
    Fail '-BaseRef is required in range mode.'
}

$commitMsgScript = Join-Path $PSScriptRoot 'check-commit-msg.ps1'
$commits = @(& git rev-list --no-merges "${BaseRef}..${HeadRef}")
if ($LASTEXITCODE -ne 0) {
    Fail "Failed to list commits in range ${BaseRef}..${HeadRef}."
}

foreach ($sha in $commits) {
    if ([string]::IsNullOrWhiteSpace($sha)) {
        continue
    }

    $msg = (& git show -s --format=%B $sha) -join "`n"
    if ($LASTEXITCODE -ne 0) {
        Fail "Failed to read commit message for $sha."
    }

    & $commitMsgScript -Mode commit-msg -Message $msg -BranchName $BranchName
    if ($LASTEXITCODE -ne 0) {
        Fail "Commit $sha failed commit-message validation."
    }

    $lines = Get-EffectiveLines -Text $msg
    $lastLine = $lines[$lines.Count - 1]
    $step = ''
    if ($lastLine -match '^Step: (kickoff|architect|design|scaffold|implement)$') {
        $step = $Matches[1]
    } else {
        Fail "Commit $sha is missing a valid 'Step: <step>' trailer."
    }

    $changedFiles = @(& git diff-tree --no-commit-id --name-only -r --root $sha)
    if ($LASTEXITCODE -ne 0) {
        Fail "Failed to inspect files changed in commit $sha."
    }

    Assert-FilesMatchStep -Step $step -Files $changedFiles -Context "Commit $sha"
}

exit 0
