use axum::{extract::State, response::IntoResponse, routing::{get, post}, Json, Router};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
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
}

#[derive(Serialize)]
pub struct GenerationResponse {
    pub data: Vec<ImageData>,
    pub created: String,
}

#[derive(Serialize)]
pub struct ImageData {
    pub b64_json: String,
    pub revised_prompt: Option<String>,
}

pub async fn start_server(pipeline: Arc<DiffusionPipeline>, config: Config) {
    let mut app = Router::new()
        .route("/v1/images/generations", post(handle_generation))
        .layer(tower_http::cors::CorsLayer::permissive())
        .with_state(pipeline);

    if config.enable_swagger {
        app = app
            .route("/swagger.json", get(get_swagger_json))
            .route("/docs", get(get_swagger_ui));
    }

    let addr = SocketAddr::from(([0, 0, 0, 0], config.api_port));
    println!("API Server running on http://{}", addr);
    if config.enable_swagger {
        println!("Swagger UI available at http://{}/docs", addr);
    }
    
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn get_swagger_json() -> impl IntoResponse {
    match fs::read_to_string("openapi.yaml").await {
        Ok(content) => (
            [axum::http::StatusCode::OK],
            [(
                "Content-Type",
                "application/json",
            )],
            content,
        ).into_response(),
        Err(_) => (
            axum::http::StatusCode::INTERNAL_SERVER_ERROR,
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
                        url: '/swagger.json',
                        dom_id: '#swagger-ui',
                    });
                };
            </script>
        </body>
        </html>
    "#;
    (
        [axum::http::StatusCode::OK],
        [(
            "Content-Type",
            "text/html",
        )],
        html,
    ).into_response()
}

async fn handle_generation(
    State(pipeline): State<Arc<DiffusionPipeline>>,
    Json(payload): Json<GenerationRequest>,
) -> impl IntoResponse {
    let mut prompt = payload.prompt;
    let style = payload.style.as_deref().unwrap_or("general");
    let steps = payload.steps.unwrap_or(pipeline.config.default_steps);
    let cfg = payload.cfg.unwrap_or(pipeline.config.default_cfg_scale);
    
    // Apply style modifiers
    match style {
        "realistic" => {
            prompt = format!("{} , photorealistic, highly detailed, 8k uhd, masterpiece, cinematic lighting", prompt);
        }
        "anime" => {
            prompt = format!("{} , anime style, illustration, vibrant colors, high quality", prompt);
        }
        _ => {
            // "general" - we can leave it as is or add general enhancements
        }
    }

    println!("API Request received: Prompt='{}', Style='{}', Steps={}, CFG={}", prompt, style, steps, cfg);

    match pipeline.generate(&prompt, steps, cfg) {
        Ok(_) => {
            Json(GenerationResponse {
                data: vec![ImageData {
                    b64_json: "placeholder_base64_string".to_string(),
                    revised_prompt: Some(prompt),
                }],
                created: "2026-12-04T12:00:00Z".to_string(),
            })
        }
        Err(e) => {
            println!("Error during generation: {:?}", e);
            (axum::http::StatusCode::INTERNAL_SERVER_ERROR, format!("Internal Server Error: {:?}", e))
        }
    }
}

