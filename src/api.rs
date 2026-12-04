use axum::{extract::State, response::IntoResponse, routing::post, Router};
use serde::{Deserialize, Serialize};
use std::net::SocketAddr;
use std::sync::Arc;
use crate::pipeline::DiffusionPipeline;
use crate::core::config::Config;

#[derive(Deserialize)]
pub struct GenerationRequest {
    pub prompt: String,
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

pub async fn start_server(pipeline: Arc<DiffusionPipeline>, _config: Config) {
    let app = Router::new()
        .route("/v1/images/generations", post(handle_generation))
        .layer(tower_http::cors::CorsLayer::permissive())
        .with_state(pipeline);

    let addr = SocketAddr::from(([0, 0, 0, 0], 8080));
    println!("API Server running on http://{}", addr);
    
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn handle_generation(
    State(pipeline): State<Arc<DiffusionPipeline>>,
    Json(payload): Json<GenerationRequest>,
) -> impl IntoResponse {
    let prompt = payload.prompt;
    let steps = payload.steps.unwrap_or(pipeline.config.default_steps);
    let cfg = payload.cfg.unwrap_or(pipeline.config.default_cfg_scale);
    
    println!("API Request received: Prompt='{}', Steps={}, CFG={}", prompt, steps, cfg);

    // Execution of the diffusion pipeline
    match pipeline.generate(&prompt, steps, cfg) {
        Ok(_) => {
            // In a real implementation, we would convert the tensor to a base64 string here
            // For now, we return a placeholder to confirm the pipeline was called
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
