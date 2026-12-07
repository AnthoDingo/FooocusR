//! Signal d'arrêt propre (Ctrl+C / SIGTERM) partagé par les serveurs HTTP.

use std::sync::LazyLock;
use tokio::sync::watch;

/// Arrêt demandé par programme (ex. le gestionnaire de services Windows).
static STOP: LazyLock<watch::Sender<bool>> = LazyLock::new(|| watch::channel(false).0);

/// Demande l'arrêt propre des serveurs (comme Ctrl+C).
#[allow(dead_code)] // utilisé par le service Windows
pub fn request_stop() {
    STOP.send_replace(true);
}

/// Se termine à la réception de Ctrl+C, (Unix) SIGTERM ou d'un `request_stop`.
pub async fn signal() {
    let mut stop = STOP.subscribe();
    let requested = async move {
        let _ = stop.wait_for(|v| *v).await;
    };
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            log::error!("Cannot listen for Ctrl+C: {}", e);
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let term = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(e) => {
                log::error!("Cannot listen for SIGTERM: {}", e);
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let term = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => log::info!("Ctrl+C received, shutting down gracefully..."),
        _ = term => log::info!("SIGTERM received, shutting down gracefully..."),
        _ = requested => log::info!("Stop requested, shutting down gracefully..."),
    }
}
