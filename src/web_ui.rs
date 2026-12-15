use crate::core::config::Config;
use crate::jobs::JobQueue;
use crate::pipeline::DiffusionPipeline;
use axum::{
    extract::Extension,
    response::Html,
    routing::{get, post},
    Router,
};
use std::sync::Arc;

pub async fn start_web_server(pipeline: Arc<DiffusionPipeline>, jobs: Arc<JobQueue>, config: Config) -> anyhow::Result<()> {
    // Le champ de clé API n'est affiché que si le serveur en exige une.
    let auth_required = !crate::security::effective_keys(&config).is_empty();
    let page: &'static str = Box::leak(
        include_str!("../assets/web_ui.html")
            .replace("__FOOOCUSR_AUTH__", if auth_required { "true" } else { "false" })
            .replace("__FOOOCUSR_DEFAULTS__", &ui_defaults(&config))
            .into_boxed_str(),
    );
    let app = Router::new()
        // CSP : la page ne peut charger ou contacter que ce serveur (pas de script, d'image
        // ni de requête vers un autre site, même si du texte injecté y parvenait).
        .route("/", get(move || async move { ([(axum::http::header::CONTENT_SECURITY_POLICY, UI_CSP)], Html(page)) }))
        // Même logique que l'API OpenAI-compatible
        .route("/api/generate", post(crate::api::handle_generation))
        .route("/api/jobs", post(crate::api::submit_job))
        .route("/api/jobs/:id", get(crate::api::get_job).delete(crate::api::cancel_job))
        .route("/api/styles", get(crate::api::list_styles))
        .route("/api/outputs/*file", axum::routing::delete(crate::api::delete_output))
        .with_state(pipeline)
        .layer(Extension(jobs));
    let app = crate::security::apply(app, crate::security::shared(&config));

    let addr = format!("{}:{}", config.ui_addr, config.ui_port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    log::info!("Web UI running on http://{}", addr);
    axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>()).with_graceful_shutdown(crate::shutdown::signal()).await?;
    log::info!("Web UI stopped");
    Ok(())
}



const UI_CSP: &str = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; \
    img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'";

/// Réglages par défaut transmis à la page (JSON ; `<` échappé pour rester dans le <script>).
fn ui_defaults(config: &Config) -> String {
    serde_json::json!({
        "width": config.default_width,
        "height": config.default_height,
        "steps": config.default_steps,
        "cfg": config.default_cfg_scale,
        "scheduler": config.scheduler,
        "model": config.sd_version,
    })
    .to_string()
    .replace('<', "\\u003c")
}
