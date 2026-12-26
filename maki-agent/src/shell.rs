use std::process::Command;

use maki_config::ShellPreference;

#[cfg(windows)]
pub const SHELL_TOOL_NAME: &str = "pwsh";
#[cfg(not(windows))]
pub const SHELL_TOOL_NAME: &str = "bash";

#[cfg(windows)]
pub const SHELL_HIGHLIGHT_LANG: &str = "pwsh";
#[cfg(not(windows))]
pub const SHELL_HIGHLIGHT_LANG: &str = "bash";

/// Builds a shell command for string execution (`jobstart`, UI `!`).
/// On Unix this always runs `bash -c`. On Windows this strictly uses PowerShell 7+
/// (`pwsh`), returning an error if no `pwsh` binary is installed.
pub fn shell_command(cmd: &str, shell: &ShellPreference) -> Result<Command, String> {
    #[cfg(unix)]
    {
        let _ = shell;
        let mut command = Command::new("bash");
        command.arg("-c").arg(cmd);
        Ok(command)
    }
    #[cfg(windows)]
    {
        windows::shell_command(cmd, shell)
    }
}

/// Compiled into tests on every OS so Linux/macOS CI still checks the PowerShell
/// resolution and command-encoding logic.
#[cfg(any(windows, test))]
mod windows {
    use std::env;
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::sync::Mutex;

    use base64::Engine;
    use base64::engine::general_purpose::STANDARD;
    use maki_config::ShellPreference;

    static CACHED_AUTO_PWSH: Mutex<Option<PathBuf>> = Mutex::new(None);
    const PWSH_EXE: &str = "pwsh.exe";
    const LOCAL_PWSH_DIR: &str = "maki-sini";
    const PWSH_SUBDIR: &str = "pwsh";
    const MISSING_PWSH_ERR: &str = "PowerShell 7+ (pwsh.exe) not found. Install it via `winget install Microsoft.PowerShell` or rerun install.ps1";

    /// Forces UTF-8 I/O, plain text rendering, and propagates both native
    /// `$LASTEXITCODE` and cmdlet `$?` failures to the process exit code.
    const SCRIPT_PRELUDE: &str = "\
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)\n\
try { [Console]::OutputEncoding = $OutputEncoding } catch {}\n\
if ($PSStyle) { $PSStyle.OutputRendering = 'PlainText' }\n\
$global:LASTEXITCODE = 0\n";

    const SCRIPT_EPILOGUE: &str = "\n\
$__maki_ok = $?\n\
if ($LASTEXITCODE -is [int] -and $LASTEXITCODE -ne 0) { exit $LASTEXITCODE }\n\
if (-not $__maki_ok) { exit 1 }\n\
exit 0";

    #[allow(dead_code)]
    pub(super) fn shell_command(cmd: &str, shell: &ShellPreference) -> Result<Command, String> {
        let program = resolve_pwsh(shell)?;
        Ok(build_pwsh_command(&program, cmd))
    }

    fn resolve_pwsh(shell: &ShellPreference) -> Result<PathBuf, String> {
        match shell {
            ShellPreference::Program(program) => {
                if program.is_file() {
                    Ok(program.clone())
                } else {
                    Err(format!("configured shell not found: {}", program.display()))
                }
            }
            ShellPreference::Auto => cached_pwsh(&CACHED_AUTO_PWSH, || {
                let exe_dir = env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(Path::to_path_buf));
                find_pwsh(
                    env::var_os("PATH").as_deref(),
                    exe_dir.as_deref(),
                    env::var_os("LOCALAPPDATA").as_deref(),
                    env::var_os("ProgramFiles").as_deref(),
                    env::var_os("ProgramW6432").as_deref(),
                )
            })
            .ok_or_else(|| MISSING_PWSH_ERR.to_owned()),
        }
    }

    fn cached_pwsh(
        cache: &Mutex<Option<PathBuf>>,
        search: impl FnOnce() -> Option<PathBuf>,
    ) -> Option<PathBuf> {
        let mut cached = cache.lock().unwrap_or_else(|e| e.into_inner());
        if !cached.as_ref().is_some_and(|path| path.is_file()) {
            *cached = search();
        }
        cached.clone()
    }

    fn find_pwsh(
        path_env: Option<&OsStr>,
        exe_dir: Option<&Path>,
        local_app_data: Option<&OsStr>,
        program_files: Option<&OsStr>,
        program_w6432: Option<&OsStr>,
    ) -> Option<PathBuf> {
        if let Some(paths) = path_env
            && let Some(found) = env::split_paths(paths)
                .map(|dir| dir.join(PWSH_EXE))
                .find(|candidate| candidate.is_file())
        {
            return Some(found);
        }

        let candidates: [Option<PathBuf>; 5] = [
            exe_dir.map(|dir| dir.join(PWSH_SUBDIR).join(PWSH_EXE)),
            local_app_data.map(|dir| {
                PathBuf::from(dir)
                    .join(LOCAL_PWSH_DIR)
                    .join(PWSH_SUBDIR)
                    .join(PWSH_EXE)
            }),
            program_files.map(|dir| {
                PathBuf::from(dir)
                    .join("PowerShell")
                    .join("7")
                    .join(PWSH_EXE)
            }),
            program_w6432.map(|dir| {
                PathBuf::from(dir)
                    .join("PowerShell")
                    .join("7")
                    .join(PWSH_EXE)
            }),
            program_files.map(|dir| {
                PathBuf::from(dir)
                    .join("PowerShell")
                    .join("7-preview")
                    .join(PWSH_EXE)
            }),
        ];

        candidates
            .into_iter()
            .flatten()
            .find(|candidate| candidate.is_file())
    }

    fn build_pwsh_command(program: &Path, cmd: &str) -> Command {
        let wrapped = wrap_script(cmd);
        let encoded = encode_utf16le_base64(&wrapped);
        let mut command = Command::new(program);
        command.args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            &encoded,
        ]);
        command
    }

    fn wrap_script(cmd: &str) -> String {
        let mut script =
            String::with_capacity(SCRIPT_PRELUDE.len() + cmd.len() + SCRIPT_EPILOGUE.len());
        script.push_str(SCRIPT_PRELUDE);
        script.push_str(cmd);
        script.push_str(SCRIPT_EPILOGUE);
        script
    }

    fn encode_utf16le_base64(script: &str) -> String {
        let bytes: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
        STANDARD.encode(bytes)
    }

    #[cfg(test)]
    mod tests {
        use std::ffi::OsString;
        use std::fs;

        use test_case::test_case;

        use super::*;

        fn touch(path: &Path) {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, []).unwrap();
        }

        #[test]
        fn auto_pwsh_reuses_existing_path_and_retries_after_removal_or_miss() {
            let dir = tempfile::tempdir().unwrap();
            let first = dir.path().join(PWSH_EXE);
            let second = dir.path().join(PWSH_SUBDIR).join(PWSH_EXE);
            let cache = Mutex::new(None);
            touch(&first);
            assert_eq!(
                cached_pwsh(&cache, || Some(first.clone())),
                Some(first.clone())
            );
            assert_eq!(
                cached_pwsh(&cache, || panic!("rescanned PATH")),
                Some(first.clone())
            );
            fs::remove_file(first).unwrap();
            assert_eq!(cached_pwsh(&cache, || None), None);
            touch(&second);
            assert_eq!(cached_pwsh(&cache, || Some(second.clone())), Some(second));
        }

        #[test]
        fn find_pwsh_prefers_path_over_fallback_locations() {
            let dir = tempfile::tempdir().unwrap();
            let path_dir = dir.path().join("bin");
            let path_pwsh = path_dir.join(PWSH_EXE);
            let local_dir = dir.path().join("local");
            let local_pwsh = local_dir
                .join(LOCAL_PWSH_DIR)
                .join(PWSH_SUBDIR)
                .join(PWSH_EXE);
            touch(&path_pwsh);
            touch(&local_pwsh);

            let path_env = env::join_paths([&path_dir]).unwrap();
            let found = find_pwsh(
                Some(&path_env),
                None,
                Some(local_dir.as_os_str()),
                None,
                None,
            );
            assert_eq!(found, Some(path_pwsh));
        }

        #[test_case("exe", "pwsh/pwsh.exe" ; "bundled_next_to_exe")]
        #[test_case("local", "maki-sini/pwsh/pwsh.exe" ; "bundled_localappdata")]
        #[test_case("pf", "PowerShell/7/pwsh.exe" ; "program_files_7")]
        #[test_case("pf64", "PowerShell/7/pwsh.exe" ; "program_w6432_7")]
        #[test_case("pf_preview", "PowerShell/7-preview/pwsh.exe" ; "program_files_7_preview")]
        fn find_pwsh_falls_back_to_known_install_dirs(slot: &str, rel: &str) {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().join(slot);
            let pwsh = root.join(rel);
            touch(&pwsh);

            let os = root.as_os_str();
            let found = match slot {
                "exe" => find_pwsh(None, Some(&root), None, None, None),
                "local" => find_pwsh(None, None, Some(os), None, None),
                "pf" | "pf_preview" => find_pwsh(None, None, None, Some(os), None),
                "pf64" => find_pwsh(None, None, None, None, Some(os)),
                _ => unreachable!(),
            };
            assert_eq!(found, Some(pwsh));
        }

        #[test]
        fn find_pwsh_returns_none_when_absent() {
            let dir = tempfile::tempdir().unwrap();
            let os = dir.path().as_os_str();
            assert_eq!(
                find_pwsh(Some(os), Some(dir.path()), Some(os), Some(os), Some(os)),
                None
            );
        }

        #[test]
        fn explicit_program_must_exist() {
            let dir = tempfile::tempdir().unwrap();
            let missing = dir.path().join("missing-pwsh.exe");
            let err = resolve_pwsh(&ShellPreference::Program(missing)).unwrap_err();
            assert!(err.contains("configured shell not found"), "{err}");

            let existing = dir.path().join("custom-pwsh.exe");
            touch(&existing);
            assert_eq!(
                resolve_pwsh(&ShellPreference::Program(existing.clone())).unwrap(),
                existing
            );
        }

        #[test]
        fn encoded_command_decodes_back_to_wrapped_utf16le_script() {
            let program = Path::new("pwsh.exe");
            let cmd = "Write-Output \"café\" && git status";
            let built = build_pwsh_command(program, cmd);
            let args: Vec<OsString> = built.get_args().map(ToOwned::to_owned).collect();

            assert_eq!(built.get_program(), program);
            assert_eq!(
                args[..6],
                [
                    "-NoLogo",
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-EncodedCommand",
                ]
            );

            let raw = STANDARD.decode(args[6].to_str().unwrap()).unwrap();
            let (chunks, remainder) = raw.as_chunks::<2>();
            assert!(remainder.is_empty());
            let units: Vec<u16> = chunks
                .iter()
                .map(|pair| u16::from_le_bytes(*pair))
                .collect();
            let decoded = String::from_utf16(&units).unwrap();
            assert!(decoded.contains(cmd), "{decoded}");
            assert!(decoded.starts_with(SCRIPT_PRELUDE), "{decoded}");
            assert!(decoded.ends_with(SCRIPT_EPILOGUE), "{decoded}");
        }
    }
}
