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
    let app = Router::new()
        .route("/", get(handler))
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

async fn handler() -> Html<&'static str> {
    Html(include_str!("../assets/web_ui.html"))
}
