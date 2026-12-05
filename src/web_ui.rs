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
    <button id="cancel" onclick="cancelJob()" disabled>Cancel</button>
    <div><progress id="progress" value="0" max="1" style="width:30em"></progress></div>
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
            images.innerHTML = '';
            btn.disabled = true;
            const prog = document.getElementById('progress');
            prog.value = 0;
            try {
                const response = await fetch('/api/jobs', {
                    method: 'POST',
                    headers: authHeaders({'Content-Type': 'application/json'}),
                    body: json
                });
                const text = await response.text();
                if (!response.ok) { result.textContent = 'Error ' + response.status + ': ' + text; return; }
                currentJob = JSON.parse(text).id;
                document.getElementById('cancel').disabled = false;
                // Poll the job until it is finished.
                while (true) {
                    const r = await fetch('/api/jobs/' + currentJob, {headers: authHeaders()});
                    const t = await r.text();
                    if (!r.ok) { result.textContent = 'Error ' + r.status + ': ' + t; return; }
                    const job = JSON.parse(t);
                    if (job.status === 'queued') {
                        result.textContent = 'Queued (position ' + job.position + ')';
                    } else if (job.status === 'running') {
                        const p = job.progress;
                        if (p && p.total) { prog.max = p.total; prog.value = p.step; }
                        result.textContent = 'Running' + (p ? ': step ' + p.step + ' / ' + p.total : '...');
                    } else if (job.status === 'succeeded') {
                        prog.value = prog.max;
                        // Extrait les graines sous forme de texte (u64 > 2^53 non représentable en JS).
                        const seeds = [...t.matchAll(/"seed":(\d+)/g)].map(m => m[1]);
                        result.textContent = '';
                        job.result.data.forEach((img, i) => {
                            const fig = document.createElement('figure');
                            const el = document.createElement('img');
                            el.src = 'data:image/png;base64,' + img.b64_json;
                            const cap = document.createElement('figcaption');
                            cap.textContent = 'seed ' + seeds[i];
                            fig.append(el, cap);
                            images.append(fig);
                        });
                        return;
                    } else {
                        result.textContent = job.status === 'cancelled' ? 'Cancelled' : 'Failed: ' + job.error;
                        return;
                    }
                    await new Promise(res => setTimeout(res, 500));
                }
            } catch (e) {
                result.textContent = 'Request failed: ' + e;
            } finally {
                currentJob = null;
                btn.disabled = false;
                document.getElementById('cancel').disabled = true;
            }
        }
        let currentJob = null;
        async function cancelJob() {
            if (!currentJob) return;
            document.getElementById('cancel').disabled = true;
            document.getElementById('result').textContent = 'Cancelling...';
            await fetch('/api/jobs/' + currentJob, {method: 'DELETE', headers: authHeaders()});
        }
    </script>
</body>
</html>"#,
    )
}
