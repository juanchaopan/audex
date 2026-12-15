[CmdletBinding()]
param(
    [switch]$SkipBuild
)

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
    if ($version -notmatch '^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$') {
        throw "Invalid semantic version in VERSION: '$version'"
    }
    $msiVersion = ($version -split '-', 2)[0]

    $binPath = Join-Path $repoRoot 'target\release\audex.exe'
    if ($SkipBuild) {
        if (-not (Test-Path -LiteralPath $binPath)) {
            throw "Release binary not found at '$binPath' with -SkipBuild specified."
        }
    } else {
        Write-Host 'Building release binary via cargo build --workspace --release...'
        & cargo build --workspace --release
        if ($LASTEXITCODE -ne 0) {
            throw 'cargo build --workspace --release failed.'
        }
    }

    $ortRuntimeDir = Join-Path $repoRoot 'target\ort-runtime'
    $fetchOrtScript = Join-Path $PSScriptRoot 'fetch-ort-directml.ps1'
    & $fetchOrtScript -OutputDir $ortRuntimeDir

    $ortDllPath = Join-Path $ortRuntimeDir 'onnxruntime.dll'
    $directMlDllPath = Join-Path $ortRuntimeDir 'DirectML.dll'
    foreach ($dll in @($ortDllPath, $directMlDllPath)) {
        if (-not (Test-Path -LiteralPath $dll)) {
            throw "Required runtime DLL missing after fetch: '$dll'"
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
        Copy-Item -LiteralPath $ortDllPath -Destination (Join-Path $stagingDir 'onnxruntime.dll')
        Copy-Item -LiteralPath $directMlDllPath -Destination (Join-Path $stagingDir 'DirectML.dll')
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

    $dotnetToolsPath = Join-Path $repoRoot 'dotnet-tools.json'
    if (-not (Test-Path -LiteralPath $dotnetToolsPath)) {
        throw 'dotnet-tools.json not found at repository root.'
    }
    $dotnetTools = [System.IO.File]::ReadAllText($dotnetToolsPath) | ConvertFrom-Json
    $wixToolProp = if ($null -ne $dotnetTools -and $dotnetTools.PSObject.Properties['tools'] -and $null -ne $dotnetTools.tools) {
        $dotnetTools.tools.PSObject.Properties['wix']
    } else {
        $null
    }
    $wixVersion = if ($null -ne $wixToolProp -and $null -ne $wixToolProp.Value -and $wixToolProp.Value.PSObject.Properties['version']) {
        [string]$wixToolProp.Value.version
    } else {
        ''
    }
    $wixVersion = $wixVersion.Trim()
    if ($wixVersion -notmatch '^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$') {
        throw "Missing or invalid pinned WiX version in dotnet-tools.json: '$wixVersion'"
    }

    & dotnet tool restore
    if ($LASTEXITCODE -ne 0) {
        throw 'dotnet tool restore failed.'
    }

    $wixExtensionIds = @(
        'WixToolset.UI.wixext',
        'WixToolset.Util.wixext'
    )
    $installedExtensions = @(& dotnet wix --acceptEula wix7 extension list -g)
    $listExitCode = $LASTEXITCODE
    if ($listExitCode -ne 0 -and $listExitCode -ne 2) {
        throw "Failed to list installed WiX extensions (exit code $listExitCode)."
    }

    $wixExtArgs = @()
    foreach ($extId in $wixExtensionIds) {
        $extRef = "${extId}/${wixVersion}"
        $isInstalled = $false
        if ($listExitCode -eq 0) {
            $pattern = '^\s*' + [Regex]::Escape($extId) + '\s+' + [Regex]::Escape($wixVersion) + '\s*$'
            foreach ($line in $installedExtensions) {
                if ([string]$line -match $pattern) {
                    $isInstalled = $true
                    break
                }
            }
        }

        if (-not $isInstalled) {
            Write-Host "Installing WiX extension ${extRef}..."
            & dotnet wix --acceptEula wix7 extension add -g $extRef
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to install WiX extension '${extRef}'."
            }
        }

        $wixExtArgs += @('-ext', $extRef)
    }

    if (Test-Path -LiteralPath $msiPath) {
        Remove-Item -LiteralPath $msiPath -Force
    }

    & dotnet wix --acceptEula wix7 build 'installer\audex.wxs' @wixExtArgs -arch x64 -d "Version=$msiVersion" -d 'BinPath=target\release\audex.exe' -d "OrtDllPath=$ortDllPath" -d "DirectMlDllPath=$directMlDllPath" -o $msiPath
    if ($LASTEXITCODE -ne 0) {
        throw 'WiX MSI build failed.'
    }

    & dotnet wix --acceptEula wix7 msi validate $msiPath
    if ($LASTEXITCODE -ne 0) {
        throw "WiX MSI validation failed for '$msiPath'."
    }

    $verifyMsiScript = Join-Path $PSScriptRoot 'verify-msi.ps1'
    & $verifyMsiScript -MsiPath $msiPath -ExpectedVersion $msiVersion
    if ($LASTEXITCODE -ne 0) {
        throw "MSI database verification failed for '$msiPath'."
    }

    Write-Host "Packaged and validated artifacts for v${version} (MSI version ${msiVersion}):"
    Get-Item -LiteralPath $zipPath, $msiPath | ForEach-Object {
        $sizeKb = [Math]::Round($_.Length / 1KB, 1)
        Write-Host ("  - {0} ({1} KB)" -f $_.FullName, $sizeKb)
    }
} finally {
    Pop-Location
}
