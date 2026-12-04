use axum::{
    response::Html,
    routing::get,
    Router,
};
use std::sync::Arc;
use crate::pipeline::DiffusionPipeline;
use crate::core::config::Config;

pub async fn start_web_server(pipeline: Arc<DiffusionPipeline>, config: Config) {
    let app = Router::new()
        .route("/", get(handler))
        .route("/api/generate", axum::routing::post(handle_generation)) // Simplified for example
        .with_state(pipeline);

    let addr = "0.0.0.0:7860";
    println!("Web UI running on http://{}", addr);

    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

async fn handler() -> Html<String> {
    Html(r#"
        <!DOCTYPE html>
        <html>
        <head><title>Fooocus Rust</title></head>
        <body>
            <h1>Fooocus Rust Web UI</h1>
            <p>Welcome to the web interface.</p>
            <input type="text" id="prompt" placeholder="Enter prompt">
            <button onclick="generate()">Generate</button>
            <script>
                async function generate() {
                    const prompt = document.getElementById('prompt').value;
                    const response = await fetch('/api/generate', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({prompt})
                    });
                    const result = await response.json();
                    console.log(result);
                }
            </script>
        </body>
        </html>
    "#.to_string())
}

// Re-using the logic or calling a similar handler
async fn handle_generation(
    axum::extract::State(pipeline): axum::extract::State<Arc<DiffusionPipeline>>,
    axum::Json(payload): axum::Json<crate::api::GenerationRequest>,
) -> axum::response::IntoResponse {
    // This is a placeholder for the actual integration logic
    // In a real app, you'd call the same logic as the API server
    println!("Web UI Generation Request: {}", payload.prompt);
    (axum::http::StatusCode::OK, "Success")
}
