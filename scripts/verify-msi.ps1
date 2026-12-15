[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$MsiPath,
    [Parameter(Mandatory = $true)]
    [string]$ExpectedVersion
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $MsiPath)) {
    throw "MSI file not found at '$MsiPath'."
}

$resolvedMsiPath = (Resolve-Path -LiteralPath $MsiPath).Path
$failures = New-Object System.Collections.Generic.List[string]

function Assert-Condition {
    param(
        [bool]$Condition,
        [string]$Message
    )
    if (-not $Condition) {
        $failures.Add($Message)
    }
}

function Invoke-MsiView {
    param(
        [object]$Database,
        [string]$Sql,
        [scriptblock]$RecordMapper,
        [switch]$FirstOnly
    )

    $results = New-Object System.Collections.Generic.List[object]
    $view = $Database.GetType().InvokeMember('OpenView', 'InvokeMethod', $null, $Database, @($Sql))
    try {
        $view.GetType().InvokeMember('Execute', 'InvokeMethod', $null, $view, $null) | Out-Null
        while ($true) {
            $record = $view.GetType().InvokeMember('Fetch', 'InvokeMethod', $null, $view, $null)
            if ($null -eq $record) {
                break
            }
            try {
                $mapped = & $RecordMapper $record
                $results.Add($mapped)
            } finally {
                [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($record)
            }
            if ($FirstOnly) {
                break
            }
        }
    } finally {
        try {
            $view.GetType().InvokeMember('Close', 'InvokeMethod', $null, $view, $null) | Out-Null
        } finally {
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($view)
        }
    }

    return ,$results
}

function Invoke-MsiQuery {
    param(
        [object]$Database,
        [string]$Sql
    )

    return ,(Invoke-MsiView -Database $Database -Sql $Sql -RecordMapper {
        param($record)
        $fieldCount = [int]$record.GetType().InvokeMember('FieldCount', 'GetProperty', $null, $record, $null)
        $values = New-Object string[] $fieldCount
        for ($i = 1; $i -le $fieldCount; $i++) {
            $values[$i - 1] = [string]$record.GetType().InvokeMember('StringData', 'GetProperty', $null, $record, @($i))
        }
        return ,$values
    })
}

function Get-MsiStreamSize {
    param(
        [object]$Database,
        [string]$Table,
        [string]$Name
    )

    $sql = "SELECT ``Data`` FROM ``$Table`` WHERE ``Name``='$Name'"
    $sizes = Invoke-MsiView -Database $Database -Sql $sql -FirstOnly -RecordMapper {
        param($record)
        [int]$record.GetType().InvokeMember('DataSize', 'GetProperty', $null, $record, @(1))
    }
    if ($sizes.Count -eq 0) {
        return -1
    }
    return [int]$sizes[0]
}

$installer = New-Object -ComObject WindowsInstaller.Installer
$database = $null
try {
    $database = $installer.GetType().InvokeMember(
        'OpenDatabase',
        'InvokeMethod',
        $null,
        $installer,
        @($resolvedMsiPath, 0)
    )

    # 1. Property table checks
    $props = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Property`, `Value` FROM `Property`')) {
        $props[$row[0]] = $row[1]
    }

    $expectedProps = @{
        'ProductName'                        = 'Audex'
        'ProductVersion'                     = $ExpectedVersion
        'UpgradeCode'                        = '{7E4D8C1F-9B6A-4E53-A1C2-8F3D0B2E5A94}'
        'ALLUSERS'                           = '1'
        'ARPPRODUCTICON'                     = 'AudexIcon'
        'ARPNOMODIFY'                        = '1'
        'WIXUI_INSTALLDIR'                   = 'INSTALLFOLDER'
        'WIXUI_EXITDIALOGOPTIONALCHECKBOX'   = '1'
        'WIXUI_EXITDIALOGOPTIONALCHECKBOXTEXT' = 'Launch Audex'
        'WixShellExecTarget'                 = '[#AudexExe]'
    }
    foreach ($key in $expectedProps.Keys) {
        $actual = if ($props.ContainsKey($key)) { $props[$key] } else { '<missing>' }
        Assert-Condition ($actual -eq $expectedProps[$key]) "Property '$key' expected '$($expectedProps[$key])', got '$actual'."
    }

    Assert-Condition (-not $props.ContainsKey('INSTALLDESKTOPSHORTCUT')) "Property 'INSTALLDESKTOPSHORTCUT' must be unset by default so the Desktop shortcut checkbox starts unchecked."

    $secureProps = @()
    if ($props.ContainsKey('SecureCustomProperties')) {
        $secureProps = $props['SecureCustomProperties'] -split ';'
    }
    Assert-Condition ($secureProps -contains 'INSTALLDESKTOPSHORTCUT') "SecureCustomProperties must contain 'INSTALLDESKTOPSHORTCUT'."
    Assert-Condition ($secureProps -contains 'INSTALLFOLDER') "SecureCustomProperties must contain 'INSTALLFOLDER'."

    # 2. Icon and Wizard Bitmap binary streams
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $binaryChecks = @(
        @{ Table = 'Icon'; Name = 'AudexIcon'; Asset = 'installer\assets\audex.ico' },
        @{ Table = 'Binary'; Name = 'WixUI_Bmp_Dialog'; Asset = 'installer\assets\wix-dialog.bmp' },
        @{ Table = 'Binary'; Name = 'WixUI_Bmp_Banner'; Asset = 'installer\assets\wix-banner.bmp' }
    )
    foreach ($check in $binaryChecks) {
        $streamSize = Get-MsiStreamSize -Database $database -Table $check.Table -Name $check.Name
        Assert-Condition ($streamSize -gt 0) "$($check.Table).$($check.Name) must exist with non-empty binary data (got size $streamSize)."
        $assetPath = Join-Path $repoRoot $check.Asset
        if (Test-Path -LiteralPath $assetPath) {
            $diskSize = (Get-Item -LiteralPath $assetPath).Length
            Assert-Condition ($streamSize -eq $diskSize) "$($check.Table).$($check.Name) size ($streamSize bytes) must match '$($check.Asset)' ($diskSize bytes)."
        }
    }

    # 3. Shortcut table checks
    $shortcuts = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Shortcut`, `Directory_`, `Name`, `Component_`, `Target`, `WkDir`, `Icon_` FROM `Shortcut`')) {
        $shortcuts[$row[0]] = @{
            Directory = $row[1]
            Name      = $row[2]
            Component = $row[3]
            Target    = $row[4]
            WkDir     = $row[5]
            Icon      = $row[6]
        }
    }

    $expectedShortcuts = @{
        'ApplicationStartMenuShortcut' = @{
            Directory = 'ApplicationProgramsFolder'
            Name      = 'Audex'
            Component = 'AudexStartMenuShortcut'
            Target    = '[#AudexExe]'
            WkDir     = 'INSTALLFOLDER'
            Icon      = 'AudexIcon'
        }
        'ApplicationDesktopShortcut' = @{
            Directory = 'DesktopFolder'
            Name      = 'Audex'
            Component = 'AudexDesktopShortcut'
            Target    = '[#AudexExe]'
            WkDir     = 'INSTALLFOLDER'
            Icon      = 'AudexIcon'
        }
    }
    foreach ($id in $expectedShortcuts.Keys) {
        Assert-Condition ($shortcuts.ContainsKey($id)) "Shortcut '$id' is missing from Shortcut table."
        if ($shortcuts.ContainsKey($id)) {
            $actual = $shortcuts[$id]
            $expected = $expectedShortcuts[$id]
            foreach ($field in $expected.Keys) {
                Assert-Condition ($actual[$field] -eq $expected[$field]) "Shortcut '$id'.$field expected '$($expected[$field])', got '$($actual[$field])'."
            }
        }
    }

    # 4. Component table checks
    $components = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Component`, `Directory_`, `Condition` FROM `Component`')) {
        $components[$row[0]] = @{
            Directory = $row[1]
            Condition = $row[2]
        }
    }
    Assert-Condition ($components.ContainsKey('AudexDesktopShortcut')) "Component 'AudexDesktopShortcut' is missing."
    if ($components.ContainsKey('AudexDesktopShortcut')) {
        Assert-Condition ($components['AudexDesktopShortcut'].Condition -eq 'INSTALLDESKTOPSHORTCUT = "1"') "Component 'AudexDesktopShortcut' condition expected 'INSTALLDESKTOPSHORTCUT = `"1`"', got '$($components['AudexDesktopShortcut'].Condition)'."
    }

    # 4b. Remember INSTALLFOLDER across Repair & Major Upgrades (Registry, RegLocator, AppSearch)
    $regLocators = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Signature_`, `Root`, `Key`, `Name`, `Type` FROM `RegLocator`')) {
        $regLocators[$row[0]] = @{
            Root = [int]$row[1]
            Key  = $row[2]
            Name = $row[3]
            Type = [int]$row[4]
        }
    }
    Assert-Condition ($regLocators.ContainsKey('FindSavedInstallFolder')) "RegLocator 'FindSavedInstallFolder' is missing."
    if ($regLocators.ContainsKey('FindSavedInstallFolder')) {
        $loc = $regLocators['FindSavedInstallFolder']
        Assert-Condition ($loc.Root -eq 2) "RegLocator 'FindSavedInstallFolder' Root expected 2 (HKLM), got $($loc.Root)."
        Assert-Condition ($loc.Key -eq 'Software\Audex\Installer') "RegLocator 'FindSavedInstallFolder' Key expected 'Software\Audex\Installer', got '$($loc.Key)'."
        Assert-Condition ($loc.Name -eq 'InstallDir') "RegLocator 'FindSavedInstallFolder' Name expected 'InstallDir', got '$($loc.Name)'."
        Assert-Condition (($loc.Type -band 2) -ne 0) "RegLocator 'FindSavedInstallFolder' Type must include raw value flag (bit 1), got $($loc.Type)."
    }

    $appSearches = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Property`, `Signature_` FROM `AppSearch`')) {
        $appSearches[$row[0]] = $row[1]
    }
    Assert-Condition ($appSearches.ContainsKey('SAVED_INSTALLFOLDER') -and $appSearches['SAVED_INSTALLFOLDER'] -eq 'FindSavedInstallFolder') "AppSearch must map 'SAVED_INSTALLFOLDER' to 'FindSavedInstallFolder'."

    $hasInstallDirReg = $false
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Root`, `Key`, `Name`, `Value`, `Component_` FROM `Registry`')) {
        if ([int]$row[0] -eq 2 -and $row[1] -eq 'Software\Audex\Installer' -and $row[2] -eq 'InstallDir' -and $row[3] -eq '[INSTALLFOLDER]' -and $row[4] -eq 'AudexExecutable') {
            $hasInstallDirReg = $true
            break
        }
    }
    Assert-Condition $hasInstallDirReg "Registry table must save HKLM Software\Audex\Installer\InstallDir = '[INSTALLFOLDER]' in component 'AudexExecutable'."

    # 5. Wix4CloseApplication table & InstallExecuteSequence ordering
    $closeRows = Invoke-MsiQuery -Database $database -Sql 'SELECT `CloseApplication`, `Target`, `Attributes`, `TerminateExitCode`, `Timeout` FROM `Wix4CloseApplication`'
    $closeAudex = $null
    foreach ($row in $closeRows) {
        if ($row[1] -eq 'audex.exe') {
            $closeAudex = $row
            break
        }
    }
    Assert-Condition ($null -ne $closeAudex) "Wix4CloseApplication table must contain an entry targeting 'audex.exe'."
    if ($null -ne $closeAudex) {
        $attrs = [int]$closeAudex[2]
        $termExit = [int]$closeAudex[3]
        $timeoutMs = [int]$closeAudex[4]
        Assert-Condition (($attrs -band 1) -ne 0) "CloseAudex must enable CloseMessage (bit 0) in Attributes=$attrs."
        Assert-Condition (($attrs -band 2) -eq 0) "CloseAudex must disable RebootPrompt (bit 1) in Attributes=$attrs."
        Assert-Condition (($attrs -band 4) -ne 0) "CloseAudex must enable EndSessionMessage (bit 2) in Attributes=$attrs."
        Assert-Condition (($attrs -band 8) -ne 0) "CloseAudex must enable ElevatedCloseMessage (bit 3) in Attributes=$attrs."
        Assert-Condition (($attrs -band 16) -ne 0) "CloseAudex must enable ElevatedEndSessionMessage (bit 4) in Attributes=$attrs."
        Assert-Condition (($attrs -band 32) -ne 0) "CloseAudex must enable TerminateProcess (bit 5) in Attributes=$attrs."
        Assert-Condition ($termExit -eq 1) "CloseAudex TerminateExitCode expected 1, got $termExit."
        Assert-Condition ($timeoutMs -eq 5000) "CloseAudex Timeout expected 5000 ms (5 seconds), got $timeoutMs."
    }

    $execSeq = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Action`, `Condition`, `Sequence` FROM `InstallExecuteSequence`')) {
        $execSeq[$row[0]] = @{
            Condition = $row[1]
            Sequence  = [int]$row[2]
        }
    }
    foreach ($action in @('AppSearch', 'SetINSTALLFOLDER', 'CostFinalize', 'InstallInitialize', 'Wix4CloseApplications_X64', 'RemoveFiles', 'InstallFiles', 'RemoveExistingProducts', 'InstallFinalize')) {
        Assert-Condition ($execSeq.ContainsKey($action)) "InstallExecuteSequence is missing '$action'."
    }
    if ($execSeq.ContainsKey('AppSearch') -and $execSeq.ContainsKey('SetINSTALLFOLDER') -and $execSeq.ContainsKey('CostFinalize')) {
        Assert-Condition ($execSeq['AppSearch'].Sequence -lt $execSeq['SetINSTALLFOLDER'].Sequence) "AppSearch must run before SetINSTALLFOLDER in InstallExecuteSequence."
        Assert-Condition ($execSeq['SetINSTALLFOLDER'].Sequence -lt $execSeq['CostFinalize'].Sequence) "SetINSTALLFOLDER must run before CostFinalize in InstallExecuteSequence."
        Assert-Condition ($execSeq['SetINSTALLFOLDER'].Condition -eq 'NOT INSTALLFOLDER AND SAVED_INSTALLFOLDER') "SetINSTALLFOLDER condition in InstallExecuteSequence expected 'NOT INSTALLFOLDER AND SAVED_INSTALLFOLDER', got '$($execSeq['SetINSTALLFOLDER'].Condition)'."
    }
    if ($execSeq.ContainsKey('InstallInitialize') -and $execSeq.ContainsKey('Wix4CloseApplications_X64') -and $execSeq.ContainsKey('RemoveFiles') -and $execSeq.ContainsKey('InstallFiles') -and $execSeq.ContainsKey('RemoveExistingProducts') -and $execSeq.ContainsKey('InstallFinalize')) {
        Assert-Condition ($execSeq['InstallInitialize'].Sequence -lt $execSeq['Wix4CloseApplications_X64'].Sequence) "Wix4CloseApplications_X64 must run after InstallInitialize so deferred termination is valid."
        Assert-Condition ($execSeq['Wix4CloseApplications_X64'].Sequence -lt $execSeq['RemoveFiles'].Sequence) "Wix4CloseApplications_X64 must run before RemoveFiles so uninstall and upgrade close running Audex before modifying files."
        Assert-Condition ($execSeq['RemoveFiles'].Sequence -lt $execSeq['InstallFiles'].Sequence) "RemoveFiles must run before InstallFiles."
        Assert-Condition ($execSeq['InstallFiles'].Sequence -lt $execSeq['RemoveExistingProducts'].Sequence) "RemoveExistingProducts must run after InstallFiles (MajorUpgrade Schedule='afterInstallExecute')."
        Assert-Condition ($execSeq['RemoveExistingProducts'].Sequence -lt $execSeq['InstallFinalize'].Sequence) "RemoveExistingProducts must run before InstallFinalize."
        $closeCond = $execSeq['Wix4CloseApplications_X64'].Condition
        Assert-Condition ($closeCond -like '*(NOT Installed OR REMOVE="ALL")*' -and $closeCond -like '*NOT UPGRADINGPRODUCTCODE*') "Wix4CloseApplications_X64 condition must exclude non-uninstall repair and older-product upgrade pass, got '$closeCond'."
    }

    $uiSeq = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Action`, `Condition`, `Sequence` FROM `InstallUISequence`')) {
        $uiSeq[$row[0]] = @{
            Condition = $row[1]
            Sequence  = [int]$row[2]
        }
    }
    if ($uiSeq.ContainsKey('AppSearch') -and $uiSeq.ContainsKey('SetINSTALLFOLDER') -and $uiSeq.ContainsKey('CostFinalize')) {
        Assert-Condition ($uiSeq['AppSearch'].Sequence -lt $uiSeq['SetINSTALLFOLDER'].Sequence) "AppSearch must run before SetINSTALLFOLDER in InstallUISequence."
        Assert-Condition ($uiSeq['SetINSTALLFOLDER'].Sequence -lt $uiSeq['CostFinalize'].Sequence) "SetINSTALLFOLDER must run before CostFinalize in InstallUISequence."
    } else {
        Assert-Condition $false "InstallUISequence must include AppSearch, SetINSTALLFOLDER, and CostFinalize so interactive upgrades pre-populate the saved folder."
    }

    # 6. Dialog & ControlEvent checks (4-screen English wizard, no LicenseAgreementDlg)
    $dialogs = New-Object System.Collections.Generic.HashSet[string]
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Dialog` FROM `Dialog`')) {
        [void]$dialogs.Add($row[0])
    }
    foreach ($requiredDialog in @('WelcomeDlg', 'AudexInstallDirDlg', 'BrowseDlg', 'InvalidDirDlg', 'ProgressDlg', 'ExitDialog', 'MaintenanceWelcomeDlg', 'MaintenanceTypeDlg', 'VerifyReadyDlg')) {
        Assert-Condition ($dialogs.Contains($requiredDialog)) "Dialog '$requiredDialog' is missing from Dialog table."
    }
    Assert-Condition (-not $dialogs.Contains('LicenseAgreementDlg')) "LicenseAgreementDlg must not be included in the Audex MSI wizard."

    $events = Invoke-MsiQuery -Database $database -Sql 'SELECT `Dialog_`, `Control_`, `Event`, `Argument`, `Condition` FROM `ControlEvent`'
    function Test-ControlEvent {
        param(
            [string]$Dialog,
            [string]$Control,
            [string]$EventName,
            [string]$Argument,
            [string]$Condition
        )
        $checkCondition = $PSBoundParameters.ContainsKey('Condition')
        foreach ($ev in $events) {
            if ($ev[0] -eq $Dialog -and $ev[1] -eq $Control -and $ev[2] -eq $EventName -and $ev[3] -eq $Argument) {
                if (-not $checkCondition -or $ev[4] -eq $Condition) {
                    return $true
                }
            }
        }
        return $false
    }

    $hasLicenseEvent = $false
    foreach ($ev in $events) {
        if ($ev[3] -eq 'LicenseAgreementDlg' -or $ev[0] -eq 'LicenseAgreementDlg') {
            $hasLicenseEvent = $true
            break
        }
    }
    Assert-Condition (-not $hasLicenseEvent) "ControlEvent table must never navigate to LicenseAgreementDlg."

    Assert-Condition (Test-ControlEvent -Dialog 'WelcomeDlg' -Control 'Next' -EventName 'NewDialog' -Argument 'AudexInstallDirDlg' -Condition 'NOT Installed') "WelcomeDlg Next must navigate directly to AudexInstallDirDlg."
    Assert-Condition (Test-ControlEvent -Dialog 'AudexInstallDirDlg' -Control 'Back' -EventName 'NewDialog' -Argument 'WelcomeDlg') "AudexInstallDirDlg Back must return to WelcomeDlg."
    Assert-Condition (Test-ControlEvent -Dialog 'AudexInstallDirDlg' -Control 'ChangeFolder' -EventName '[_BrowseProperty]' -Argument '[WIXUI_INSTALLDIR]') "AudexInstallDirDlg ChangeFolder must set [_BrowseProperty] to [WIXUI_INSTALLDIR]."
    Assert-Condition (Test-ControlEvent -Dialog 'AudexInstallDirDlg' -Control 'ChangeFolder' -EventName 'SpawnDialog' -Argument 'BrowseDlg') "AudexInstallDirDlg ChangeFolder must spawn BrowseDlg."
    Assert-Condition (Test-ControlEvent -Dialog 'AudexInstallDirDlg' -Control 'Install' -EventName 'DoAction' -Argument 'WixUIValidatePath_X64') "AudexInstallDirDlg Install must validate the path via WixUIValidatePath_X64."
    Assert-Condition (Test-ControlEvent -Dialog 'AudexInstallDirDlg' -Control 'Install' -EventName 'SpawnDialog' -Argument 'InvalidDirDlg' -Condition 'WIXUI_INSTALLDIR_VALID<>"1"') "AudexInstallDirDlg Install must spawn InvalidDirDlg when path validation fails."
    Assert-Condition (Test-ControlEvent -Dialog 'AudexInstallDirDlg' -Control 'Install' -EventName 'SetTargetPath' -Argument '[WIXUI_INSTALLDIR]' -Condition 'WIXUI_INSTALLDIR_VALID="1"') "AudexInstallDirDlg Install must call SetTargetPath for [WIXUI_INSTALLDIR]."
    Assert-Condition (Test-ControlEvent -Dialog 'AudexInstallDirDlg' -Control 'Install' -EventName 'EndDialog' -Argument 'Return' -Condition 'WIXUI_INSTALLDIR_VALID="1"') "AudexInstallDirDlg Install must end the dialog to begin installation when path is valid."
    Assert-Condition (Test-ControlEvent -Dialog 'ExitDialog' -Control 'Finish' -EventName 'DoAction' -Argument 'Wix4ShellExec_X64' -Condition 'WIXUI_EXITDIALOGOPTIONALCHECKBOX = 1 and NOT Installed') "ExitDialog Finish must invoke Wix4ShellExec_X64 conditioned on 'WIXUI_EXITDIALOGOPTIONALCHECKBOX = 1 and NOT Installed'."
    Assert-Condition (Test-ControlEvent -Dialog 'ExitDialog' -Control 'Finish' -EventName 'EndDialog' -Argument 'Return') "ExitDialog Finish must close the wizard via EndDialog Return."

    # 7. Control table checks for AudexInstallDirDlg
    $controls = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Control`, `Type`, `Attributes`, `Property`, `Text` FROM `Control` WHERE `Dialog_`=''AudexInstallDirDlg''')) {
        $controls[$row[0]] = @{
            Type       = $row[1]
            Attributes = [int]$row[2]
            Property   = $row[3]
            Text       = $row[4]
        }
    }
    Assert-Condition ($controls.ContainsKey('DesktopShortcutCheckBox')) "AudexInstallDirDlg is missing DesktopShortcutCheckBox."
    if ($controls.ContainsKey('DesktopShortcutCheckBox')) {
        $cb = $controls['DesktopShortcutCheckBox']
        Assert-Condition ($cb.Type -eq 'CheckBox') "DesktopShortcutCheckBox type expected 'CheckBox', got '$($cb.Type)'."
        Assert-Condition ($cb.Property -eq 'INSTALLDESKTOPSHORTCUT') "DesktopShortcutCheckBox property expected 'INSTALLDESKTOPSHORTCUT', got '$($cb.Property)'."
        Assert-Condition ($cb.Text -eq 'Create Desktop shortcut') "DesktopShortcutCheckBox text expected 'Create Desktop shortcut', got '$($cb.Text)'."
    }
    Assert-Condition ($controls.ContainsKey('Install') -and (($controls['Install'].Attributes -band 8388608) -ne 0)) "AudexInstallDirDlg Install button must carry the ElevationShield attribute (0x00800000)."

    # 8. CustomAction table checks
    $customActions = @{}
    foreach ($row in (Invoke-MsiQuery -Database $database -Sql 'SELECT `Action`, `Source`, `Target` FROM `CustomAction`')) {
        $customActions[$row[0]] = @{
            Source = $row[1]
            Target = $row[2]
        }
    }
    Assert-Condition ($customActions.ContainsKey('SetARPINSTALLLOCATION') -and $customActions['SetARPINSTALLLOCATION'].Source -eq 'ARPINSTALLLOCATION' -and $customActions['SetARPINSTALLLOCATION'].Target -eq '[INSTALLFOLDER]') "CustomAction SetARPINSTALLLOCATION must set ARPINSTALLLOCATION=[INSTALLFOLDER]."
    Assert-Condition ($customActions.ContainsKey('SetINSTALLFOLDER') -and $customActions['SetINSTALLFOLDER'].Source -eq 'INSTALLFOLDER' -and $customActions['SetINSTALLFOLDER'].Target -eq '[SAVED_INSTALLFOLDER]') "CustomAction SetINSTALLFOLDER must restore INSTALLFOLDER=[SAVED_INSTALLFOLDER]."
    Assert-Condition ($customActions.ContainsKey('RemoveAutostartRunEntry') -and $customActions['RemoveAutostartRunEntry'].Target -like '*HKCU\Software\Microsoft\Windows\CurrentVersion\Run*') "CustomAction RemoveAutostartRunEntry must remove HKCU Run Audex entry."
    Assert-Condition ($customActions.ContainsKey('Wix4ShellExec_X64') -and $customActions['Wix4ShellExec_X64'].Source -eq 'Wix4UtilCA_X64' -and $customActions['Wix4ShellExec_X64'].Target -eq 'WixShellExec') "CustomAction Wix4ShellExec_X64 must invoke WixShellExec from Wix4UtilCA_X64."
    Assert-Condition ($customActions.ContainsKey('Wix4CloseApplications_X64') -and $customActions['Wix4CloseApplications_X64'].Target -eq 'WixCloseApplications') "CustomAction Wix4CloseApplications_X64 must exist."
    Assert-Condition ($customActions.ContainsKey('WixUIValidatePath_X64') -and $customActions['WixUIValidatePath_X64'].Target -eq 'ValidatePath') "CustomAction WixUIValidatePath_X64 must exist."
} finally {
    if ($null -ne $database) {
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($database)
    }
    if ($null -ne $installer) {
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
    }
}

if ($failures.Count -gt 0) {
    throw ("MSI verification failed for '$resolvedMsiPath' ($($failures.Count) issue(s)):`n - " + ($failures -join "`n - "))
}

Write-Host "MSI database verification passed for '$resolvedMsiPath' (v$ExpectedVersion)."
