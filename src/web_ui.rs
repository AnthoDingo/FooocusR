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
    let app = crate::security::apply(app, crate::security::shared(&config));

    let addr = format!("{}:{}", config.ui_addr, config.ui_port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("Web UI running on http://{}", addr);
    axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>()).await?;
    Ok(())
}

async fn handler() -> Html<&'static str> {
    Html(
        r#"<!DOCTYPE html>
<html>
<head><title>Fooocus Rust</title></head>
<body>
    <h1>Fooocus Rust Web UI</h1>
    <div><label>API key <input type="password" id="apikey" placeholder="only if the server requires one" size="40"></label>
        <button onclick="saveKey()">Save</button></div>
    <div><textarea id="prompt" rows="3" cols="60" placeholder="Enter prompt"></textarea></div>
    <div><textarea id="negative_prompt" rows="2" cols="60" placeholder="Negative prompt (optional)"></textarea></div>
    <div>
        <label>Width <input type="number" id="width" value="512" step="64" min="64" max="2048"></label>
        <label>Height <input type="number" id="height" value="512" step="64" min="64" max="2048"></label>
        <label>Images <input type="number" id="n" value="1" min="1" max="4"></label>
        <label>Seed <input type="number" id="seed" placeholder="random" min="0"></label>
    </div>
    <div><label>Styles (Ctrl+click for several):<br><select id="styles" multiple size="8"></select></label></div>
    <div><label><input type="checkbox" id="expansion"> Prompt expansion</label></div>
    <button id="go" onclick="generate()">Generate</button>
    <pre id="result"></pre>
    <div id="images"></div>
    <script>
        // API key kept in localStorage and sent as a Bearer token.
        document.getElementById('apikey').value = localStorage.getItem('fooocusr_api_key') || '';
        function authHeaders(extra) {
            const h = Object.assign({}, extra || {});
            const k = localStorage.getItem('fooocusr_api_key');
            if (k) h['Authorization'] = 'Bearer ' + k;
            return h;
        }
        function saveKey() {
            const k = document.getElementById('apikey').value.trim();
            if (k) localStorage.setItem('fooocusr_api_key', k); else localStorage.removeItem('fooocusr_api_key');
            loadStyles();
        }
        function loadStyles() { fetch('/api/styles', {headers: authHeaders()}).then(r => {
            if (r.status === 401) { document.getElementById('result').textContent = 'API key required (401)'; return []; }
            return r.json();
        }).then(list => {
            const sel = document.getElementById('styles');
            sel.innerHTML = '';
            for (const s of list) {
                const o = document.createElement('option');
                o.value = s.name; o.textContent = s.name; o.title = s.prompt;
                sel.appendChild(o);
            }
        }); }
        loadStyles();
        async function generate() {
            const val = id => document.getElementById(id).value;
            const body = {
                prompt: val('prompt'),
                negative_prompt: val('negative_prompt'),
                size: [parseInt(val('width')), parseInt(val('height'))],
                n: parseInt(val('n')),
                styles: Array.from(document.getElementById('styles').selectedOptions).map(o => o.value),
                prompt_expansion: document.getElementById('expansion').checked,
            };
            // Graine en texte pour ne pas perdre de précision au-delà de 2^53.
            const seedText = val('seed').trim();
            const result = document.getElementById('result');
            const images = document.getElementById('images');
            const btn = document.getElementById('go');
            let json = JSON.stringify(body);
            if (seedText !== '') {
                if (!/^\d+$/.test(seedText)) { result.textContent = 'Invalid seed'; return; }
                json = json.slice(0, -1) + ',"seed":' + seedText + '}';
            }
            result.textContent = 'Generating...';
            images.innerHTML = '';
            btn.disabled = true;
            try {
                const response = await fetch('/api/generate', {
                    method: 'POST',
                    headers: authHeaders({'Content-Type': 'application/json'}),
                    body: json
                });
                const text = await response.text();
                if (!response.ok) { result.textContent = 'Error ' + response.status + ': ' + text; return; }
                // Extrait les graines sous forme de texte (u64 > 2^53 non représentable en JS).
                const seeds = [...text.matchAll(/"seed":(\d+)/g)].map(m => m[1]);
                const data = JSON.parse(text).data;
                result.textContent = '';
                data.forEach((img, i) => {
                    const fig = document.createElement('figure');
                    const el = document.createElement('img');
                    el.src = 'data:image/png;base64,' + img.b64_json;
                    const cap = document.createElement('figcaption');
                    cap.textContent = 'seed ' + seeds[i];
                    fig.append(el, cap);
                    images.append(fig);
                });
            } catch (e) {
                result.textContent = 'Request failed: ' + e;
            } finally {
                btn.disabled = false;
            }
        }
    </script>
</body>
</html>"#,
    )
}
