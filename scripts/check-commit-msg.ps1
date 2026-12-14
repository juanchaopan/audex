[CmdletBinding()]
param(
    [ValidateSet('commit-msg', 'pr-title')]
    [string]$Mode = 'commit-msg',

    [string]$MessageFile = '',

    [string]$Message = '',

    [string]$BranchName = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Fail([string]$Reason) {
    [Console]::Error.WriteLine("check-commit-msg: FAIL: $Reason")
    exit 1
}

if ([string]::IsNullOrWhiteSpace($BranchName)) {
    $BranchName = (& git rev-parse --abbrev-ref HEAD).Trim()
    if ($LASTEXITCODE -ne 0) {
        Fail 'Unable to determine current Git branch name.'
    }
}

$raw = ''
if (-not [string]::IsNullOrWhiteSpace($MessageFile)) {
    if (-not (Test-Path -LiteralPath $MessageFile)) {
        Fail "Message file not found: $MessageFile"
    }
    $raw = [System.IO.File]::ReadAllText($MessageFile)
} elseif (-not [string]::IsNullOrWhiteSpace($Message)) {
    $raw = $Message
} else {
    Fail 'Either -MessageFile or -Message must be provided.'
}

$rawLines = $raw -split "`r?`n"
$effectiveLines = New-Object System.Collections.Generic.List[string]
foreach ($line in $rawLines) {
    if ($Mode -eq 'commit-msg') {
        if ($line -match '^# ------------------------ >8 ------------------------') {
            break
        }
        if ($line.StartsWith('#')) {
            continue
        }
    }
    $trimmed = $line.TrimEnd()
    if (-not [string]::IsNullOrWhiteSpace($trimmed)) {
        $effectiveLines.Add($trimmed)
    }
}

if ($effectiveLines.Count -eq 0) {
    Fail 'Commit message or PR title is empty.'
}

$subject = $effectiveLines[0]
$lastLine = $effectiveLines[$effectiveLines.Count - 1]

if ($Mode -eq 'commit-msg' -and ($subject -cmatch '^Merge ' -or $subject -cmatch '^Revert "')) {
    exit 0
}

if ($subject.Length -gt 100) {
    Fail "First line exceeds 100 characters ($($subject.Length) chars): $subject"
}

$branchTypeMap = @{
    'feature'     = 'feat'
    'fix'         = 'fix'
    'refactor'    = 'refactor'
    'maintenance' = 'chore'
}

if ($BranchName -cmatch '^(feature|fix|refactor|maintenance)/(\d+)-[a-z0-9][a-z0-9._-]*$') {
    $branchType = $Matches[1]
    $issueNumber = $Matches[2]
    $expectedType = $branchTypeMap[$branchType]
    $subjectPattern = "^${expectedType}(\([a-z0-9._/-]+\))?!?: .+ \(#${issueNumber}\)$"

    if ($subject -cnotmatch $subjectPattern) {
        Fail "On branch '$BranchName', first line must match '${expectedType}[(scope)]: <description> (#${issueNumber})'. Got: '$subject'"
    }

    if ($Mode -eq 'commit-msg') {
        if ($lastLine -cnotmatch '^Step: (kickoff|architect|design|scaffold|implement)$') {
            Fail "On issue branch '$BranchName', last non-empty line must be 'Step: kickoff|architect|design|scaffold|implement'. Got: '$lastLine'"
        }
    }

    exit 0
}

if ($BranchName -cmatch '^release/(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)$') {
    $releaseVersion = $Matches[1]
    $expectedSubject = "chore(release): $releaseVersion"
    if ($subject -cne $expectedSubject) {
        Fail "On release branch '$BranchName', first line must be exactly '$expectedSubject'. Got: '$subject'"
    }
    exit 0
}

if ($BranchName -cmatch '^renovate/') {
    if ($subject -cnotmatch '^(fix|chore)\(deps\): .+$') {
        Fail "On Renovate branch '$BranchName', first line must start with 'fix(deps): ' or 'chore(deps): '. Got: '$subject'"
    }
    exit 0
}

if ($BranchName -cmatch '^scratch/') {
    if ($subject -cnotmatch '^(feat|fix|refactor|chore|docs|test|style|perf|build|ci)(\([a-z0-9._/-]+\))?!?: .+$') {
        Fail "On scratch branch '$BranchName', first line must follow Conventional Commits. Got: '$subject'"
    }
    exit 0
}

Fail "Branch '$BranchName' does not match allowed naming conventions (feature/<N>-..., fix/<N>-..., refactor/<N>-..., maintenance/<N>-..., release/<ver>, renovate/*, scratch/*)."
