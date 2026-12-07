//! Installation / suppression de FooocusR comme service système.
//!
//! - Windows : service du gestionnaire de services (SCM), démarrage automatique.
//!   L'exécutable est relancé avec `--run-as-service` et parle au SCM.
//! - Linux : unité systemd `/etc/systemd/system/<nom>.service`.
//!
//! Le service démarre dans le dossier courant au moment de l'installation
//! (`--workdir`), là où se trouvent `config.json`, `models/` et `outputs/`.
//! Les autres arguments passés avec `--install-service` sont repris tels quels.

use anyhow::Context;
use std::ffi::OsString;
use std::path::Path;

/// Arguments à transmettre au service : ceux de la ligne de commande, sans les
/// options propres à l'installation.
pub fn forwarded_args() -> Vec<OsString> {
    filter_args(std::env::args_os().skip(1))
}

fn filter_args(args: impl Iterator<Item = OsString>) -> Vec<OsString> {
    let mut out = Vec::new();
    let mut it = args;
    while let Some(a) = it.next() {
        let s = a.to_string_lossy();
        match s.as_ref() {
            "--install-service" | "--uninstall-service" | "--run-as-service" => {}
            "--service-name" | "--workdir" => {
                it.next();
            }
            _ if s.starts_with("--service-name=") || s.starts_with("--workdir=") => {}
            _ => out.push(a),
        }
    }
    out
}

#[cfg(windows)]
pub use windows_impl::{install, run_dispatcher, uninstall};

#[cfg(target_os = "linux")]
pub use linux_impl::{install, uninstall};

#[cfg(not(any(windows, target_os = "linux")))]
pub fn install(_name: &str, _workdir: &Path, _args: &[OsString]) -> anyhow::Result<()> {
    anyhow::bail!("Service installation is only supported on Windows and Linux (systemd)")
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn uninstall(_name: &str) -> anyhow::Result<()> {
    anyhow::bail!("Service installation is only supported on Windows and Linux (systemd)")
}

#[cfg(windows)]
mod windows_impl {
    use super::*;
    use std::sync::OnceLock;
    use std::time::{Duration, Instant};
    use windows_service::service::{
        ServiceAccess, ServiceControl, ServiceControlAccept, ServiceErrorControl, ServiceExitCode, ServiceInfo,
        ServiceStartType, ServiceState, ServiceStatus, ServiceType,
    };
    use windows_service::service_control_handler::{self, ServiceControlHandlerResult};
    use windows_service::service_manager::{ServiceManager, ServiceManagerAccess};
    use windows_service::{define_windows_service, service_dispatcher};

    const TYPE: ServiceType = ServiceType::OWN_PROCESS;

    fn admin_hint(e: windows_service::Error) -> anyhow::Error {
        anyhow::anyhow!("{e} (run this command from an administrator terminal)")
    }

    pub fn install(name: &str, workdir: &Path, args: &[OsString]) -> anyhow::Result<()> {
        let manager = ServiceManager::local_computer(None::<&str>, ServiceManagerAccess::CONNECT | ServiceManagerAccess::CREATE_SERVICE)
            .map_err(admin_hint)?;
        let mut launch_arguments: Vec<OsString> =
            vec!["--run-as-service".into(), "--service-name".into(), name.into(), "--workdir".into(), workdir.into()];
        launch_arguments.extend_from_slice(args);
        let info = ServiceInfo {
            name: name.into(),
            display_name: format!("{name} (FooocusR image generation)").into(),
            service_type: TYPE,
            start_type: ServiceStartType::AutoStart,
            error_control: ServiceErrorControl::Normal,
            executable_path: std::env::current_exe()?,
            launch_arguments,
            dependencies: vec![],
            account_name: None, // LocalSystem
            account_password: None,
        };
        let service = manager
            .create_service(&info, ServiceAccess::CHANGE_CONFIG | ServiceAccess::START)
            .map_err(admin_hint)
            .with_context(|| format!("cannot create service '{name}'"))?;
        let _ = service.set_description("FooocusR Stable Diffusion server (API + web UI)");
        service.start::<&str>(&[]).with_context(|| format!("service '{name}' created but failed to start"))?;
        println!("Service '{name}' installed and started (automatic start at boot).");
        println!("Working directory: {}", workdir.display());
        println!("Logs: {}", workdir.join("fooocusr.log").display());
        Ok(())
    }

    pub fn uninstall(name: &str) -> anyhow::Result<()> {
        let manager = ServiceManager::local_computer(None::<&str>, ServiceManagerAccess::CONNECT).map_err(admin_hint)?;
        let service = manager
            .open_service(name, ServiceAccess::QUERY_STATUS | ServiceAccess::STOP | ServiceAccess::DELETE)
            .map_err(admin_hint)
            .with_context(|| format!("cannot open service '{name}' (is it installed?)"))?;
        if service.query_status()?.current_state != ServiceState::Stopped {
            let _ = service.stop();
            let deadline = Instant::now() + Duration::from_secs(60);
            while service.query_status()?.current_state != ServiceState::Stopped && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(500));
            }
        }
        service.delete().with_context(|| format!("cannot delete service '{name}'"))?;
        println!("Service '{name}' stopped and removed.");
        Ok(())
    }

    static ENTRY: OnceLock<Box<dyn Fn() -> anyhow::Result<()> + Send + Sync>> = OnceLock::new();
    static NAME: OnceLock<String> = OnceLock::new();

    define_windows_service!(ffi_service_main, service_main);

    /// Passe la main au SCM ; `serve` tourne jusqu'à ce que le service soit arrêté.
    pub fn run_dispatcher(name: &str, serve: impl Fn() -> anyhow::Result<()> + Send + Sync + 'static) -> anyhow::Result<()> {
        let _ = NAME.set(name.to_string());
        let _ = ENTRY.set(Box::new(serve));
        service_dispatcher::start(name, ffi_service_main).context("not started by the Windows service manager")?;
        Ok(())
    }

    fn service_main(_args: Vec<OsString>) {
        let name = NAME.get().cloned().unwrap_or_default();
        let handler = move |control| match control {
            ServiceControl::Stop | ServiceControl::Shutdown => {
                crate::shutdown::request_stop();
                ServiceControlHandlerResult::NoError
            }
            ServiceControl::Interrogate => ServiceControlHandlerResult::NoError,
            _ => ServiceControlHandlerResult::NotImplemented,
        };
        let Ok(status) = service_control_handler::register(&name, handler) else { return };
        let set = |state, code| {
            let _ = status.set_service_status(ServiceStatus {
                service_type: TYPE,
                current_state: state,
                controls_accepted: if state == ServiceState::Running {
                    ServiceControlAccept::STOP | ServiceControlAccept::SHUTDOWN
                } else {
                    ServiceControlAccept::empty()
                },
                exit_code: ServiceExitCode::Win32(code),
                checkpoint: 0,
                wait_hint: Duration::from_secs(30),
                process_id: None,
            });
        };
        set(ServiceState::Running, 0);
        let result = ENTRY.get().map(|f| f()).unwrap_or(Ok(()));
        if let Err(e) = &result {
            log::error!("Service stopped with an error: {e:#}");
        }
        set(ServiceState::Stopped, if result.is_ok() { 0 } else { 1 });
    }
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::process::Command;

    fn unit_path(name: &str) -> std::path::PathBuf {
        Path::new("/etc/systemd/system").join(format!("{name}.service"))
    }

    fn systemctl(args: &[&str]) -> anyhow::Result<()> {
        let st = Command::new("systemctl").args(args).status().context("cannot run systemctl")?;
        anyhow::ensure!(st.success(), "systemctl {} failed ({st})", args.join(" "));
        Ok(())
    }

    /// Échappe un argument pour une ligne ExecStart de systemd.
    fn quote(s: &str) -> String {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace('%', "%%"))
    }

    pub fn install(name: &str, workdir: &Path, args: &[OsString]) -> anyhow::Result<()> {
        let exe = std::env::current_exe()?;
        let mut cmd = vec![quote(&exe.to_string_lossy()), "--workdir".into(), quote(&workdir.to_string_lossy())];
        cmd.extend(args.iter().map(|a| quote(&a.to_string_lossy())));
        let unit = format!(
            "[Unit]\nDescription=FooocusR Stable Diffusion server (API + web UI)\nAfter=network-online.target\nWants=network-online.target\n\n\
             [Service]\nType=simple\nWorkingDirectory={}\nExecStart={}\nRestart=on-failure\nRestartSec=5\nKillSignal=SIGTERM\nTimeoutStopSec=60\n\n\
             [Install]\nWantedBy=multi-user.target\n",
            quote(&workdir.to_string_lossy()),
            cmd.join(" ")
        );
        let path = unit_path(name);
        std::fs::write(&path, unit).with_context(|| format!("cannot write {} (run with sudo)", path.display()))?;
        systemctl(&["daemon-reload"])?;
        systemctl(&["enable", "--now", &format!("{name}.service")])?;
        println!("Service '{name}' installed and started ({}).", path.display());
        println!("Logs: journalctl -u {name} -f");
        Ok(())
    }

    pub fn uninstall(name: &str) -> anyhow::Result<()> {
        let path = unit_path(name);
        anyhow::ensure!(path.exists(), "service '{name}' is not installed ({} not found)", path.display());
        let _ = systemctl(&["disable", "--now", &format!("{name}.service")]);
        std::fs::remove_file(&path).with_context(|| format!("cannot remove {} (run with sudo)", path.display()))?;
        systemctl(&["daemon-reload"])?;
        println!("Service '{name}' stopped and removed.");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn strips_install_options() {
        let input = ["--install-service", "--service-name", "X", "--gpus", "all", "--workdir=C:/a", "-m", "models"];
        let out = super::filter_args(input.iter().map(Into::into));
        assert_eq!(out, ["--gpus", "all", "-m", "models"]);
    }
}
