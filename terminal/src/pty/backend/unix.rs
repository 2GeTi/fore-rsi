use std::os::fd::{FromRawFd, OwnedFd};

#[cfg(not(target_os = "linux"))]
use portable_pty::{native_pty_system, PtySize};
use portable_pty::{Child, CommandBuilder};

use crate::pty::fd;

pub(crate) struct SpawnedPty {
    pub master_fd: OwnedFd,
    pub child: Box<dyn Child + Send + Sync>,
}

#[cfg(target_os = "linux")]
fn resolve_linux_command(cmd: &CommandBuilder) -> std::io::Result<std::process::Command> {
    use std::ffi::OsStr;
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};

    fn is_executable(path: &Path) -> bool {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
            return false;
        };
        unsafe { libc::access(c_path.as_ptr(), libc::X_OK) == 0 }
    }

    fn resolve_exe(exe: &OsStr, cwd: &Path, path_env: Option<&OsStr>) -> std::io::Result<PathBuf> {
        let exe_path = Path::new(exe);
        if exe_path.is_absolute() || exe_path.components().count() > 1 {
            let candidate = if exe_path.is_absolute() {
                exe_path.to_path_buf()
            } else {
                cwd.join(exe_path)
            };
            if candidate.is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("unable to spawn {}: is a directory", candidate.display()),
                ));
            }
            if is_executable(&candidate) {
                return Ok(candidate);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("unable to spawn {}", candidate.display()),
            ));
        }
        if let Some(paths) = path_env {
            for dir in std::env::split_paths(paths) {
                let candidate = if dir.is_absolute() {
                    dir.join(exe_path)
                } else {
                    cwd.join(dir).join(exe_path)
                };
                if !candidate.is_dir() && is_executable(&candidate) {
                    return Ok(candidate);
                }
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("unable to locate {:?} in PATH", exe),
        ))
    }

    let home = cmd
        .get_env("HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("/"));
    let cwd = cmd
        .get_cwd()
        .map(PathBuf::from)
        .filter(|dir| dir.is_dir())
        .unwrap_or(home);
    let shell = cmd.get_shell();

    let mut std_cmd = if cmd.is_default_prog() {
        let mut command = std::process::Command::new(&shell);
        let basename = shell.rsplit('/').next().unwrap_or(&shell);
        command.arg0(format!("-{basename}"));
        command
    } else {
        let argv = cmd.get_argv();
        let program = argv
            .first()
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "empty argv"))?;
        let resolved = resolve_exe(program, &cwd, cmd.get_env("PATH"))?;
        let mut command = std::process::Command::new(&resolved);
        command.arg0(program);
        if argv.len() > 1 {
            command.args(&argv[1..]);
        }
        command
    };

    std_cmd.current_dir(&cwd);
    std_cmd.env_clear();
    std_cmd.env("SHELL", &shell);
    for (key, value) in cmd.iter_full_env_as_str() {
        std_cmd.env(key, value);
    }
    Ok(std_cmd)
}

#[cfg(target_os = "linux")]
pub(crate) fn spawn_with_portable_pty(
    rows: u16,
    cols: u16,
    cmd: CommandBuilder,
) -> std::io::Result<SpawnedPty> {
    use std::os::fd::AsRawFd;
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;

    let mut master_raw: libc::c_int = -1;
    let mut slave_raw: libc::c_int = -1;
    let ws = libc::winsize {
        ws_row: rows,
        ws_col: cols,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    if unsafe {
        libc::openpty(
            &mut master_raw,
            &mut slave_raw,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &ws,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    let master_fd = unsafe { OwnedFd::from_raw_fd(master_raw) };
    let slave_fd = unsafe { OwnedFd::from_raw_fd(slave_raw) };
    fd::set_cloexec(master_fd.as_raw_fd())?;
    fd::set_cloexec(slave_fd.as_raw_fd())?;

    let mut std_cmd = resolve_linux_command(&cmd)?;
    let controlling_tty = cmd.get_controlling_tty();
    let parent_pid = unsafe { libc::getpid() };

    let dup_slave = || -> std::io::Result<Stdio> {
        let duplicated = fd::duplicate_cloexec_fd(slave_fd.as_raw_fd())?;
        Ok(unsafe { Stdio::from_raw_fd(duplicated) })
    };
    std_cmd
        .stdin(dup_slave()?)
        .stdout(dup_slave()?)
        .stderr(dup_slave()?);

    unsafe {
        std_cmd.pre_exec(move || {
            for signo in [
                libc::SIGCHLD,
                libc::SIGHUP,
                libc::SIGINT,
                libc::SIGQUIT,
                libc::SIGTERM,
                libc::SIGALRM,
            ] {
                libc::signal(signo, libc::SIG_DFL);
            }
            let empty_set: libc::sigset_t = std::mem::zeroed();
            libc::sigprocmask(libc::SIG_SETMASK, &empty_set, std::ptr::null_mut());

            // Ensure the child session leader receives SIGHUP if the terminal server dies
            // abruptly, tearing down interactive shells and their foreground process groups.
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGHUP) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() != parent_pid {
                libc::_exit(1);
            }

            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            if controlling_tty && libc::ioctl(0, libc::TIOCSCTTY as _, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }

            // Do not allocate or close FD_CLOEXEC descriptors here: pre_exec runs in a
            // post-fork async-signal-safe context and Rust's Command::spawn relies on its
            // internal O_CLOEXEC error-reporting pipe. master_fd and slave_fd already have
            // FD_CLOEXEC set so execve closes them automatically.
            Ok(())
        });
    }

    let mut child = std_cmd.spawn()?;
    child.stdin.take();
    child.stdout.take();
    child.stderr.take();
    drop(slave_fd);

    Ok(SpawnedPty {
        master_fd,
        child: Box::new(child),
    })
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn spawn_with_portable_pty(
    rows: u16,
    cols: u16,
    cmd: CommandBuilder,
) -> std::io::Result<SpawnedPty> {
    let pty_system = native_pty_system();
    let pair = pty_system
        .openpty(PtySize {
            rows,
            cols,
            pixel_width: 0,
            pixel_height: 0,
        })
        .map_err(|err| std::io::Error::other(err.to_string()))?;
    let master_fd = pair
        .master
        .as_raw_fd()
        .ok_or_else(|| std::io::Error::other("pty master fd is unavailable"))?;
    let actor_fd = fd::duplicate_cloexec_fd(master_fd)?;
    let actor_fd = unsafe { OwnedFd::from_raw_fd(actor_fd) };
    let child = pair
        .slave
        .spawn_command(cmd)
        .map_err(|err| std::io::Error::other(err.to_string()))?;
    drop(pair);

    Ok(SpawnedPty {
        master_fd: actor_fd,
        child,
    })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    fn pty_fd_test_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    fn parent_pty_fd_targets() -> Vec<String> {
        let Ok(entries) = std::fs::read_dir("/proc/self/fd") else {
            return Vec::new();
        };
        let mut targets: Vec<String> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| std::fs::read_link(entry.path()).ok())
            .map(|target| target.to_string_lossy().into_owned())
            .filter(|target| target.starts_with("/dev/pts/") || target == "/dev/ptmx")
            .collect();
        targets.sort();
        targets
    }

    fn slave_pts_name(master_fd: libc::c_int) -> Option<String> {
        let mut buf = [0 as libc::c_char; 128];
        if unsafe { libc::ptsname_r(master_fd, buf.as_mut_ptr(), buf.len()) } != 0 {
            return None;
        }
        let cstr = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
        Some(cstr.to_string_lossy().into_owned())
    }

    #[test]
    fn portable_pty_setup_leaves_one_parent_pty_fd() {
        use std::os::fd::AsRawFd;

        let _guard = pty_fd_test_lock().lock().expect("pty fd test lock");
        let mut cmd = CommandBuilder::new("/bin/cat");
        cmd.env(crate::HERDR_ENV_VAR, crate::HERDR_ENV_VALUE);

        let mut spawned =
            spawn_with_portable_pty(24, 80, cmd).expect("portable pty setup succeeds");
        let master_raw = spawned.master_fd.as_raw_fd();
        let slave_name = slave_pts_name(master_raw).expect("master fd resolves slave pts name");
        let master_flags = unsafe { libc::fcntl(master_raw, libc::F_GETFD) };
        assert_ne!(
            master_flags & libc::FD_CLOEXEC,
            0,
            "master fd must have FD_CLOEXEC set"
        );
        let leaked_slave_fds: Vec<String> = parent_pty_fd_targets()
            .into_iter()
            .filter(|target| target == &slave_name)
            .collect();
        assert!(
            leaked_slave_fds.is_empty(),
            "parent should not retain slave pts fd {slave_name} after spawn: {leaked_slave_fds:?}"
        );

        let _ = spawned.child.kill();
        let _ = spawned.child.wait();
        drop(spawned.master_fd);
    }
}
