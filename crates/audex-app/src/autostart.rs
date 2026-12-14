//! Per-user Windows single-instance named mutex guard (`Local\AudexSingleInstance`)
//! and `HKCU\...\Run\Audex` sign-in autostart manager.

use std::path::{Path, PathBuf};

use audex_core::ports::{AutostartManager, PortError};
use windows::Win32::Foundation::{
    CloseHandle, ERROR_ALREADY_EXISTS, ERROR_FILE_NOT_FOUND, ERROR_SUCCESS, GetLastError, HANDLE,
    LPARAM, WIN32_ERROR, WPARAM,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, KEY_QUERY_VALUE, KEY_SET_VALUE, REG_EXPAND_SZ,
    REG_OPTION_NON_VOLATILE, REG_SZ, REG_VALUE_TYPE, RegCloseKey, RegCreateKeyExW, RegDeleteValueW,
    RegOpenKeyExW, RegQueryValueExW, RegSetValueExW,
};
use windows::Win32::System::Threading::CreateMutexW;
use windows::Win32::UI::WindowsAndMessaging::{
    ASFW_ANY, AllowSetForegroundWindow, HWND_BROADCAST, PostMessageW, RegisterWindowMessageW,
};
use windows::core::PCWSTR;

/// Per-user Windows named mutex preventing duplicate resident Audex instances.
pub const SINGLE_INSTANCE_MUTEX_NAME: &str = "Local\\AudexSingleInstance";

/// Registered Win32 broadcast message telling an existing Audex instance to show Settings.
pub const SHOW_SETTINGS_MESSAGE_NAME: &str = "Audex.ShowSettings";

/// Standard Windows current-user sign-in autostart Registry subkey.
pub const HKCU_RUN_SUBKEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";

/// Registry value name under [`HKCU_RUN_SUBKEY`].
pub const AUTOSTART_VALUE_NAME: &str = "Audex";

fn to_wide_null(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn format_win32_error(context: &str, code: WIN32_ERROR) -> PortError {
    PortError::System(format!(
        "{context} failed (Win32 error 0x{:08X}: {})",
        code.0,
        code.to_hresult().message()
    ))
}

/// Result of attempting to acquire the per-user single-instance mutex.
#[derive(Debug)]
pub enum SingleInstanceAcquisition {
    /// This process is the primary running instance and owns the mutex handle until dropped.
    Primary(SingleInstanceGuard),
    /// Another instance of Audex already holds the mutex.
    AlreadyRunning,
}

/// RAII owner of the `Local\AudexSingleInstance` Windows named mutex.
#[derive(Debug)]
pub struct SingleInstanceGuard {
    handle: HANDLE,
}

impl SingleInstanceGuard {
    /// Acquires the default [`SINGLE_INSTANCE_MUTEX_NAME`] per-user mutex.
    pub fn acquire() -> Result<SingleInstanceAcquisition, PortError> {
        Self::acquire_named(SINGLE_INSTANCE_MUTEX_NAME)
    }

    /// Acquires a named per-user mutex, detecting [`ERROR_ALREADY_EXISTS`] without leaving a
    /// dangling handle open on the secondary instance.
    pub fn acquire_named(mutex_name: &str) -> Result<SingleInstanceAcquisition, PortError> {
        if mutex_name.is_empty() || mutex_name.contains('\0') {
            return Err(PortError::System(
                "single-instance mutex name cannot be empty or contain NUL".to_owned(),
            ));
        }
        let wide_name = to_wide_null(mutex_name);

        // SAFETY: `wide_name` is a valid null-terminated UTF-16 string and `None` security
        // attributes apply the current user's default descriptor.
        let handle =
            unsafe { CreateMutexW(None, false, PCWSTR(wide_name.as_ptr())) }.map_err(|err| {
                PortError::System(format!("CreateMutexW({mutex_name}) failed: {err}"))
            })?;

        // SAFETY: `GetLastError` reads the calling thread's last-error slot immediately after
        // `CreateMutexW`, which reports `ERROR_ALREADY_EXISTS` when opening an existing mutex.
        let last_err = unsafe { GetLastError() };
        if last_err == ERROR_ALREADY_EXISTS {
            // SAFETY: `handle` is a valid mutex handle returned by `CreateMutexW` above and is not
            // retained anywhere else.
            let _ = unsafe { CloseHandle(handle) };
            return Ok(SingleInstanceAcquisition::AlreadyRunning);
        }

        Ok(SingleInstanceAcquisition::Primary(Self { handle }))
    }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        if !self.handle.is_invalid() {
            // SAFETY: `SingleInstanceGuard` exclusively owns `self.handle` and closes it once.
            let _ = unsafe { CloseHandle(self.handle) };
        }
    }
}

/// Broadcasts the registered `Audex.ShowSettings` window message so the already-running Audex
/// instance brings its Settings window to the foreground.
pub fn broadcast_show_settings() -> Result<(), PortError> {
    let msg_wide = to_wide_null(SHOW_SETTINGS_MESSAGE_NAME);
    // SAFETY: `msg_wide` is a valid null-terminated UTF-16 string.
    let msg_id = unsafe { RegisterWindowMessageW(PCWSTR(msg_wide.as_ptr())) };
    if msg_id == 0 {
        // SAFETY: `GetLastError` inspects why `RegisterWindowMessageW` returned 0.
        let err = unsafe { GetLastError() };
        return Err(format_win32_error(
            "RegisterWindowMessageW(Audex.ShowSettings)",
            err,
        ));
    }

    // SAFETY: `AllowSetForegroundWindow(ASFW_ANY)` is a standard Win32 hint granting the already-
    // running Audex process permission to bring its Settings window to the foreground; ignoring
    // errors is safe because foreground handoff is best-effort.
    let _ = unsafe { AllowSetForegroundWindow(ASFW_ANY) };

    // SAFETY: `PostMessageW` with `HWND_BROADCAST` posts asynchronously to top-level windows
    // using the system-wide registered message ID `msg_id` with no pointer payloads.
    unsafe { PostMessageW(Some(HWND_BROADCAST), msg_id, WPARAM(0), LPARAM(0)) }.map_err(|err| {
        PortError::System(format!(
            "PostMessageW(HWND_BROADCAST, Audex.ShowSettings) failed: {err}"
        ))
    })
}

/// Formats and validates the quoted executable command line stored in `HKCU\...\Run\Audex`.
pub fn format_run_command(executable_path: &Path) -> Result<String, PortError> {
    let raw = executable_path.to_str().ok_or_else(|| {
        PortError::System("executable path is not valid UTF-8 for HKCU Run registration".to_owned())
    })?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains(['"', '\0', '\r', '\n']) {
        return Err(PortError::System(
            "executable path contains invalid characters for HKCU Run registration".to_owned(),
        ));
    }
    Ok(format!("\"{trimmed}\""))
}

struct OwnedRegKey(HKEY);

impl Drop for OwnedRegKey {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: `OwnedRegKey` exclusively owns the Registry handle opened/created by us.
            let _ = unsafe { RegCloseKey(self.0) };
        }
    }
}

fn validate_string_reg_type(value_type: REG_VALUE_TYPE) -> Result<(), PortError> {
    if value_type == REG_SZ || value_type == REG_EXPAND_SZ {
        Ok(())
    } else {
        Err(PortError::System(format!(
            "HKCU Run value has unsupported registry type {} (expected REG_SZ or REG_EXPAND_SZ)",
            value_type.0
        )))
    }
}

/// Windows `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\Audex` autostart manager.
#[derive(Debug, Clone)]
pub struct WindowsAutostartManager {
    subkey: String,
    value_name: String,
    executable_path: PathBuf,
}

impl WindowsAutostartManager {
    /// Creates an autostart manager targeting the currently running `audex.exe` binary.
    pub fn for_current_exe() -> Result<Self, PortError> {
        let executable_path = std::env::current_exe().map_err(|err| {
            PortError::System(format!("failed to resolve current executable path: {err}"))
        })?;
        Ok(Self::with_executable_path(executable_path))
    }

    /// Creates an autostart manager targeting `executable_path` under the standard `HKCU\...\Run` key.
    pub fn with_executable_path(executable_path: PathBuf) -> Self {
        Self {
            subkey: HKCU_RUN_SUBKEY.to_owned(),
            value_name: AUTOSTART_VALUE_NAME.to_owned(),
            executable_path,
        }
    }

    /// Creates an autostart manager targeting a custom HKCU subkey and value name (used in tests
    /// so unit tests never touch the developer's real `HKCU\...\Run` key).
    #[cfg(test)]
    pub fn with_custom_key(
        subkey: impl Into<String>,
        value_name: impl Into<String>,
        executable_path: PathBuf,
    ) -> Self {
        Self {
            subkey: subkey.into(),
            value_name: value_name.into(),
            executable_path,
        }
    }

    /// Reads the raw string stored at `HKCU\<subkey>\<value_name>`, or `Ok(None)` if absent.
    pub fn read_command(&self) -> Result<Option<String>, PortError> {
        let subkey_wide = to_wide_null(&self.subkey);
        let value_wide = to_wide_null(&self.value_name);

        let mut raw_key = HKEY::default();
        // SAFETY: `subkey_wide` is null-terminated UTF-16 and `raw_key` receives the opened key.
        let open_status = unsafe {
            RegOpenKeyExW(
                HKEY_CURRENT_USER,
                PCWSTR(subkey_wide.as_ptr()),
                Some(0),
                KEY_QUERY_VALUE,
                &raw mut raw_key,
            )
        };
        if open_status == ERROR_FILE_NOT_FOUND {
            return Ok(None);
        }
        if open_status != ERROR_SUCCESS {
            return Err(format_win32_error("RegOpenKeyExW(HKCU Run)", open_status));
        }
        let key = OwnedRegKey(raw_key);

        let mut value_type = REG_VALUE_TYPE::default();
        let mut byte_len = 0_u32;
        // SAFETY: Querying required byte length with `lpdata = None` is documented Win32 behavior.
        let size_status = unsafe {
            RegQueryValueExW(
                key.0,
                PCWSTR(value_wide.as_ptr()),
                None,
                Some(&raw mut value_type),
                None,
                Some(&raw mut byte_len),
            )
        };
        if size_status == ERROR_FILE_NOT_FOUND {
            return Ok(None);
        }
        if size_status != ERROR_SUCCESS {
            return Err(format_win32_error("RegQueryValueExW(size)", size_status));
        }
        validate_string_reg_type(value_type)?;
        if byte_len == 0 {
            return Ok(Some(String::new()));
        }

        let buf_len = usize::try_from(byte_len).unwrap_or(0);
        let mut raw_bytes = vec![0_u8; buf_len];
        // SAFETY: `raw_bytes` has capacity `byte_len` writable bytes matching `RegQueryValueExW`.
        let read_status = unsafe {
            RegQueryValueExW(
                key.0,
                PCWSTR(value_wide.as_ptr()),
                None,
                Some(&raw mut value_type),
                Some(raw_bytes.as_mut_ptr()),
                Some(&raw mut byte_len),
            )
        };
        if read_status == ERROR_FILE_NOT_FOUND {
            return Ok(None);
        }
        if read_status != ERROR_SUCCESS {
            return Err(format_win32_error("RegQueryValueExW(read)", read_status));
        }
        validate_string_reg_type(value_type)?;

        let used_bytes = usize::try_from(byte_len).unwrap_or(0).min(raw_bytes.len());
        let units: Vec<u16> = raw_bytes[..used_bytes]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| u16::from_le_bytes(*pair))
            .take_while(|&ch| ch != 0)
            .collect();
        Ok(Some(String::from_utf16_lossy(&units)))
    }
}

impl AutostartManager for WindowsAutostartManager {
    fn is_enabled(&self) -> Result<bool, PortError> {
        Ok(self
            .read_command()?
            .is_some_and(|cmd| !cmd.trim().is_empty()))
    }

    fn set_enabled(&mut self, enabled: bool) -> Result<(), PortError> {
        let subkey_wide = to_wide_null(&self.subkey);
        let value_wide = to_wide_null(&self.value_name);

        if enabled {
            let command = format_run_command(&self.executable_path)?;
            let cmd_wide = to_wide_null(&command);
            let mut cmd_bytes = Vec::with_capacity(cmd_wide.len() * 2);
            for unit in cmd_wide {
                cmd_bytes.extend_from_slice(&unit.to_le_bytes());
            }

            let mut raw_key = HKEY::default();
            // SAFETY: `subkey_wide` is null-terminated UTF-16 and `raw_key` receives the opened
            // or created `HKCU` Registry key handle.
            let create_status = unsafe {
                RegCreateKeyExW(
                    HKEY_CURRENT_USER,
                    PCWSTR(subkey_wide.as_ptr()),
                    Some(0),
                    PCWSTR::null(),
                    REG_OPTION_NON_VOLATILE,
                    KEY_SET_VALUE,
                    None,
                    &raw mut raw_key,
                    None,
                )
            };
            if create_status != ERROR_SUCCESS {
                return Err(format_win32_error(
                    "RegCreateKeyExW(HKCU Run)",
                    create_status,
                ));
            }
            let key = OwnedRegKey(raw_key);

            // SAFETY: `key.0` is open with `KEY_SET_VALUE`, `value_wide` is null-terminated
            // UTF-16, and `cmd_bytes` contains a null-terminated UTF-16LE `REG_SZ` string.
            let set_status = unsafe {
                RegSetValueExW(
                    key.0,
                    PCWSTR(value_wide.as_ptr()),
                    Some(0),
                    REG_SZ,
                    Some(&cmd_bytes),
                )
            };
            if set_status != ERROR_SUCCESS {
                return Err(format_win32_error("RegSetValueExW(HKCU Run)", set_status));
            }
            return Ok(());
        }

        let mut raw_key = HKEY::default();
        // SAFETY: `subkey_wide` is null-terminated UTF-16 and `raw_key` receives the opened handle.
        let open_status = unsafe {
            RegOpenKeyExW(
                HKEY_CURRENT_USER,
                PCWSTR(subkey_wide.as_ptr()),
                Some(0),
                KEY_SET_VALUE,
                &raw mut raw_key,
            )
        };
        if open_status == ERROR_FILE_NOT_FOUND {
            return Ok(());
        }
        if open_status != ERROR_SUCCESS {
            return Err(format_win32_error("RegOpenKeyExW(HKCU Run)", open_status));
        }
        let key = OwnedRegKey(raw_key);

        // SAFETY: `key.0` is open with `KEY_SET_VALUE` and `value_wide` is null-terminated UTF-16.
        let del_status = unsafe { RegDeleteValueW(key.0, PCWSTR(value_wide.as_ptr())) };
        if del_status == ERROR_SUCCESS || del_status == ERROR_FILE_NOT_FOUND {
            Ok(())
        } else {
            Err(format_win32_error("RegDeleteValueW(HKCU Run)", del_status))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use windows::Win32::System::Registry::RegDeleteKeyW;

    use super::*;

    struct TestRegKeyCleanup {
        subkey: String,
    }

    impl Drop for TestRegKeyCleanup {
        fn drop(&mut self) {
            let wide = to_wide_null(&self.subkey);
            // SAFETY: Deletes only our throwaway unit-test subkey under `HKCU`.
            let _ = unsafe { RegDeleteKeyW(HKEY_CURRENT_USER, PCWSTR(wide.as_ptr())) };
        }
    }

    #[test]
    fn format_run_command_quotes_spaces_and_rejects_unsafe_paths() {
        let quoted =
            format_run_command(Path::new(r"C:\Program Files\Audex\audex.exe")).expect("quote path");
        assert_eq!(quoted, r#""C:\Program Files\Audex\audex.exe""#);

        for invalid in [
            "",
            "   ",
            "C:\\Audex\\audex.exe\" --injected",
            "C:\\Audex\\audex.exe\n--bad",
            "C:\\Audex\\audex.exe\0bad",
        ] {
            assert!(
                format_run_command(Path::new(invalid)).is_err(),
                "expected error for invalid path {invalid:?}"
            );
        }
    }

    #[test]
    fn single_instance_guard_detects_duplicate_and_releases_on_drop() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let name = format!("Local\\AudexTestMutex_{}_{}", std::process::id(), nonce);

        let first = SingleInstanceGuard::acquire_named(&name).expect("first acquire");
        let guard = match first {
            SingleInstanceAcquisition::Primary(guard) => guard,
            SingleInstanceAcquisition::AlreadyRunning => panic!("expected Primary acquisition"),
        };

        let second = SingleInstanceGuard::acquire_named(&name).expect("second acquire");
        assert!(matches!(second, SingleInstanceAcquisition::AlreadyRunning));

        drop(guard);

        let third = SingleInstanceGuard::acquire_named(&name).expect("re-acquire after drop");
        assert!(matches!(third, SingleInstanceAcquisition::Primary(_)));
    }

    #[test]
    fn autostart_manager_round_trips_throwaway_hkcu_key() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let subkey = format!(
            "Software\\AudexUnitTests\\Autostart_{}_{}",
            std::process::id(),
            nonce
        );
        let _cleanup_leaf = TestRegKeyCleanup {
            subkey: subkey.clone(),
        };
        let _cleanup_parent = TestRegKeyCleanup {
            subkey: "Software\\AudexUnitTests".to_owned(),
        };

        let exe_path = PathBuf::from(r"C:\Program Files\Audex\audex.exe");
        let mut manager =
            WindowsAutostartManager::with_custom_key(&subkey, "AudexTest", exe_path.clone());

        assert!(!manager.is_enabled().expect("initial is_enabled"));
        assert_eq!(manager.read_command().expect("initial read"), None);

        manager.set_enabled(true).expect("enable autostart");
        assert!(manager.is_enabled().expect("enabled is_enabled"));
        assert_eq!(
            manager.read_command().expect("read enabled").as_deref(),
            Some(r#""C:\Program Files\Audex\audex.exe""#)
        );

        manager.set_enabled(false).expect("disable autostart");
        assert!(!manager.is_enabled().expect("disabled is_enabled"));
        assert_eq!(manager.read_command().expect("read disabled"), None);

        // Disabling again when already absent must be idempotent.
        manager.set_enabled(false).expect("idempotent disable");
    }

    #[test]
    fn autostart_read_command_accepts_reg_expand_sz_and_rejects_non_string_types() {
        use windows::Win32::System::Registry::REG_DWORD;

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let subkey = format!(
            "Software\\AudexUnitTests\\AutostartTypes_{}_{}",
            std::process::id(),
            nonce
        );
        let _cleanup_leaf = TestRegKeyCleanup {
            subkey: subkey.clone(),
        };
        let _cleanup_parent = TestRegKeyCleanup {
            subkey: "Software\\AudexUnitTests".to_owned(),
        };

        let subkey_wide = to_wide_null(&subkey);
        let value_wide = to_wide_null("AudexTypeTest");
        let mut raw_key = HKEY::default();
        // SAFETY: Creates a throwaway unit-test key under `HKCU`.
        let create_status = unsafe {
            RegCreateKeyExW(
                HKEY_CURRENT_USER,
                PCWSTR(subkey_wide.as_ptr()),
                Some(0),
                PCWSTR::null(),
                REG_OPTION_NON_VOLATILE,
                KEY_SET_VALUE,
                None,
                &raw mut raw_key,
                None,
            )
        };
        assert_eq!(create_status, ERROR_SUCCESS);
        let key = OwnedRegKey(raw_key);

        let manager = WindowsAutostartManager::with_custom_key(
            &subkey,
            "AudexTypeTest",
            PathBuf::from(r"C:\Audex\audex.exe"),
        );

        // Write a REG_DWORD value and verify `read_command` rejects it with a clear error.
        let dword_bytes = 42_u32.to_le_bytes();
        // SAFETY: `key.0` is open with `KEY_SET_VALUE` and `dword_bytes` is a 4-byte REG_DWORD.
        let set_dword = unsafe {
            RegSetValueExW(
                key.0,
                PCWSTR(value_wide.as_ptr()),
                Some(0),
                REG_DWORD,
                Some(&dword_bytes),
            )
        };
        assert_eq!(set_dword, ERROR_SUCCESS);
        let err = manager
            .read_command()
            .expect_err("REG_DWORD must be rejected");
        assert!(
            err.to_string().contains("REG_SZ"),
            "expected clear REG_SZ error, got: {err}"
        );

        // Overwrite with a REG_EXPAND_SZ value and verify `read_command` accepts it.
        let expand_wide = to_wide_null(r#""%ProgramFiles%\Audex\audex.exe""#);
        let expand_bytes: Vec<u8> = expand_wide.into_iter().flat_map(u16::to_le_bytes).collect();
        // SAFETY: `key.0` is open with `KEY_SET_VALUE` and `expand_bytes` is null-terminated UTF-16LE.
        let set_expand = unsafe {
            RegSetValueExW(
                key.0,
                PCWSTR(value_wide.as_ptr()),
                Some(0),
                REG_EXPAND_SZ,
                Some(&expand_bytes),
            )
        };
        assert_eq!(set_expand, ERROR_SUCCESS);
        assert_eq!(
            manager
                .read_command()
                .expect("REG_EXPAND_SZ accepted")
                .as_deref(),
            Some(r#""%ProgramFiles%\Audex\audex.exe""#)
        );
    }
}
