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
    /// Legacy single style (still accepted).
    pub style: Option<String>,
    /// Styles applied in order; merged with `style`.
    pub styles: Option<Vec<String>>,
    /// Append descriptive words to the prompt ("Fooocus V2"-like).
    pub prompt_expansion: Option<bool>,
    pub n: Option<u32>,
    pub size: Option<Vec<u32>>,
    pub cfg: Option<f32>,
    pub steps: Option<u32>,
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
        .route("/v1/styles", get(list_styles))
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
    let style_names = crate::styles::requested_styles(payload.style.as_deref(), payload.styles.as_deref());
    let (mut prompt, negative) = crate::styles::registry()
        .apply(&payload.prompt, &style_names)
        .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if crate::prompt_expansion::is_enabled(payload.prompt_expansion) {
        // TODO: use the request seed once GenerationParams/seed support lands.
        let seed = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
        prompt = crate::prompt_expansion::default_expander().expand(&prompt, seed);
    }
    let style = style_names.join(",");
    let steps = payload.steps;
    let cfg = payload.cfg;

    // TODO: pass `negative` to generate() once negative prompt support is merged.
    if !negative.is_empty() {
        println!("Style negative prompt (not yet applied): '{}'", negative);
    }
    println!("API Request received: Prompt='{}', Style='{}', Steps={:?}, CFG={:?}", prompt, style, steps, cfg);

    // La generation est bloquante (calcul intensif) : on la sort du runtime async.
    let p = Arc::clone(&pipeline);
    let pr = prompt.clone();
    let result = tokio::task::spawn_blocking(move || p.generate(&pr, steps, cfg))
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

/// GET /v1/styles : liste des styles disponibles.
pub async fn list_styles() -> Json<Vec<crate::styles::Style>> {
    Json(crate::styles::registry().list().to_vec())
}
