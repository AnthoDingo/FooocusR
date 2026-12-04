use axum::{
    extract::State,
    http::{header, StatusCode},
    response::{Html, IntoResponse},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::time::{SystemTime, UNIX_EPOCH};
use base64::Engine as _;
use std::sync::Arc;
use tokio::fs;
use crate::pipeline::DiffusionPipeline;
use crate::core::config::Config;

#[derive(Deserialize)]
pub struct GenerationRequest {
    pub prompt: String,
    pub style: Option<String>,
    pub n: Option<u32>,
    pub size: Option<Vec<u32>>,
    pub cfg: Option<f32>,
    pub steps: Option<u32>,
    /// "ddim" | "euler_a" ; `sampler` est accepté comme alias.
    #[serde(alias = "sampler")]
    pub scheduler: Option<String>,
}

#[derive(Serialize)]
pub struct GenerationResponse {
    pub data: Vec<ImageData>,
    /// Timestamp Unix (secondes), comme l'API OpenAI.
    pub created: u64,
}

#[derive(Serialize)]
pub struct ImageData {
    pub b64_json: String,
    pub revised_prompt: Option<String>,
}

pub async fn start_server(pipeline: Arc<DiffusionPipeline>, config: Config) -> anyhow::Result<()> {
    let mut app = Router::new()
        .route("/v1/images/generations", post(handle_generation))
        .with_state(pipeline);

    if config.enable_swagger {
        app = app
            .route("/swagger.yaml", get(get_swagger_spec))
            .route("/docs", get(get_swagger_ui));
    }
    let app = app.layer(tower_http::cors::CorsLayer::permissive());

    let addr = format!("{}:{}", config.api_addr, config.api_port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("API Server running on http://{}", addr);
    if config.enable_swagger {
        println!("Swagger UI available at http://{}/docs", addr);
    }
    axum::serve(listener, app).await?;
    Ok(())
}

async fn get_swagger_spec() -> impl IntoResponse {
    match fs::read_to_string("openapi.yaml").await {
        Ok(content) => ([(header::CONTENT_TYPE, "application/yaml")], content).into_response(),
        Err(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Could not load openapi.yaml",
        ).into_response(),
    }
}

async fn get_swagger_ui() -> impl IntoResponse {
    let html = r#"
        <!DOCTYPE html>
        <html>
        <head>
            <title>Swagger UI</title>
            <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css" />
        </head>
        <body>
            <div id="swagger-ui"></div>
            <script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.js" async></script>
            <script>
                window.onload = () => {
                    window.ui = SwaggerUI.init({
                        url: '/swagger.yaml',
                        dom_id: '#swagger-ui',
                    });
                };
            </script>
        </body>
        </html>
    "#;
    Html(html)
}

pub async fn handle_generation(
    State(pipeline): State<Arc<DiffusionPipeline>>,
    Json(payload): Json<GenerationRequest>,
) -> Result<Json<GenerationResponse>, (StatusCode, String)> {
    let style = payload.style.as_deref().unwrap_or("general");
    let prompt = match style {
        "realistic" => format!("{}, photorealistic, highly detailed, 8k uhd, masterpiece, cinematic lighting", payload.prompt),
        "anime" => format!("{}, anime style, illustration, vibrant colors, high quality", payload.prompt),
        "general" => payload.prompt,
        other => return Err((StatusCode::BAD_REQUEST, format!("Unknown style '{}'", other))),
    };
    let steps = payload.steps;
    let cfg = payload.cfg;
    let scheduler = payload.scheduler;
    if let Some(s) = scheduler.as_deref() {
        crate::models::sd::SchedulerKind::parse(s).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    }

    println!("API Request received: Prompt='{}', Style='{}', Steps={:?}, CFG={:?}", prompt, style, steps, cfg);

    // La generation est bloquante (calcul intensif) : on la sort du runtime async.
    let p = Arc::clone(&pipeline);
    let pr = prompt.clone();
    let result = tokio::task::spawn_blocking(move || p.generate_with_scheduler(&pr, steps, cfg, scheduler.as_deref()))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Task failed: {}", e)))?;

    match result {
        Ok(image) => {
            let png = crate::utils::tensor_to_png(&image)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("PNG encoding failed: {}", e)))?;
            let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            Ok(Json(GenerationResponse {
                data: vec![ImageData {
                    b64_json: base64::engine::general_purpose::STANDARD.encode(png),
                    revised_prompt: Some(prompt),
                }],
                created,
            }))
        }
        Err(e) => {
            eprintln!("Error during generation: {:?}", e);
            Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Internal Server Error: {}", e)))
        }
    }
}
