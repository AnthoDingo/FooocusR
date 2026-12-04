use crate::core::config::Config;
use crate::pipeline::DiffusionPipeline;
use axum::{
    response::Html,
    routing::{get, post},
    Router,
};
use std::sync::Arc;

pub async fn start_web_server(pipeline: Arc<DiffusionPipeline>, config: Config) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/", get(handler))
        // Même logique que l'API OpenAI-compatible
        .route("/api/generate", post(crate::api::handle_generation))
        .route("/api/styles", get(crate::api::list_styles))
        .with_state(pipeline);

    let addr = format!("{}:{}", config.ui_addr, config.ui_port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("Web UI running on http://{}", addr);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn handler() -> Html<&'static str> {
    Html(
        r#"<!DOCTYPE html>
<html>
<head><title>Fooocus Rust</title></head>
<body>
    <h1>Fooocus Rust Web UI</h1>
    <input type="text" id="prompt" placeholder="Enter prompt">
    <br><label>Styles (Ctrl+click for several):<br><select id="styles" multiple size="8"></select></label>
    <br><label><input type="checkbox" id="expansion"> Prompt expansion</label>
    <br><button onclick="generate()">Generate</button>
    <pre id="result"></pre>
    <script>
        fetch('/api/styles').then(r => r.json()).then(list => {
            const sel = document.getElementById('styles');
            for (const s of list) {
                const o = document.createElement('option');
                o.value = s.name; o.textContent = s.name; o.title = s.prompt;
                sel.appendChild(o);
            }
        });
        async function generate() {
            const prompt = document.getElementById('prompt').value;
            const styles = Array.from(document.getElementById('styles').selectedOptions).map(o => o.value);
            const prompt_expansion = document.getElementById('expansion').checked;
            const response = await fetch('/api/generate', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({prompt, styles, prompt_expansion})
            });
            const text = await response.text();
            document.getElementById('result').textContent = text;
        }
    </script>
</body>
</html>"#,
    )
}
