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
use crate::pipeline::{DiffusionPipeline, GenerationParams};
use crate::core::config::Config;

#[derive(Deserialize)]
pub struct GenerationRequest {
    pub prompt: String,
    pub negative_prompt: Option<String>,
    /// Legacy single style (still accepted).
    pub style: Option<String>,
    /// Styles applied in order; merged with `style`.
    pub styles: Option<Vec<String>>,
    /// Append descriptive words to the prompt ("Fooocus V2"-like).
    pub prompt_expansion: Option<bool>,
    pub n: Option<u32>,
    pub size: Option<SizeParam>,
    pub seed: Option<u64>,
    pub cfg: Option<f32>,
    pub steps: Option<u32>,
    /// "ddim" | "euler_a" ; `sampler` est accepté comme alias.
    #[serde(alias = "sampler")]
    pub scheduler: Option<String>,
}

/// `size` : `[width, height]` ou chaîne OpenAI `"WxH"`.
#[derive(Deserialize)]
#[serde(untagged)]
pub enum SizeParam {
    Array(Vec<u32>),
    Text(String),
}

pub const MAX_SIDE: u32 = 2048;
pub const MAX_N: u32 = 4;

/// Valide `size` ; `None` => valeurs par défaut de la config.
/// `default` : résolution utilisée quand `size` est absent.
pub fn parse_size(size: Option<&SizeParam>, default: (u32, u32)) -> Result<(u32, u32), String> {
    let (w, h) = match size {
        None => default,
        Some(SizeParam::Array(v)) if v.len() == 2 => (v[0], v[1]),
        Some(SizeParam::Array(v)) => return Err(format!("size must be [width, height], got {} values", v.len())),
        Some(SizeParam::Text(t)) => {
            let parsed = t
                .split_once(['x', 'X'])
                .and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)));
            parsed.ok_or_else(|| format!("Invalid size '{}', expected \"WxH\"", t))?
        }
    };
    if w == 0 || h == 0 || w % 64 != 0 || h % 64 != 0 || w > MAX_SIDE || h > MAX_SIDE {
        return Err(format!(
            "Invalid size {}x{}: width and height must be non-zero multiples of 64, at most {}",
            w, h, MAX_SIDE
        ));
    }
    Ok((w, h))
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
    /// Graine utilisée (pour reproduire l'image).
    pub seed: u64,
}

pub async fn start_server(
    pipeline: Arc<DiffusionPipeline>,
    config: Config,
    health: Arc<crate::health::HealthState>,
) -> anyhow::Result<()> {
    let mut app = Router::new()
        .route("/v1/images/generations", post(handle_generation))
        .route("/v1/styles", get(list_styles))
        .with_state(pipeline)
        .merge(crate::health::router(health));

    if config.enable_swagger {
        app = app
            .route("/swagger.yaml", get(get_swagger_spec))
            .route("/docs", get(get_swagger_ui));
    }
    let app = app.layer(tower_http::cors::CorsLayer::permissive());

    let addr = format!("{}:{}", config.api_addr, config.api_port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    log::info!("API Server running on http://{}", addr);
    if config.enable_swagger {
        log::info!("Swagger UI available at http://{}/docs", addr);
    }
    axum::serve(listener, app).with_graceful_shutdown(crate::shutdown::signal()).await?;
    log::info!("API server stopped");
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
    let bad = |m: String| (StatusCode::BAD_REQUEST, m);
    let n = payload.n.unwrap_or(1);
    if !(1..=MAX_N).contains(&n) {
        return Err(bad(format!("n must be between 1 and {}, got {}", MAX_N, n)));
    }
    let (width, height) = parse_size(payload.size.as_ref(), {
        let (w, h) = pipeline.resolution();
        (w as u32, h as u32)
    }).map_err(bad)?;
    let base_seed = pipeline.resolve_seed(payload.seed);

    let style_names = crate::styles::requested_styles(payload.style.as_deref(), payload.styles.as_deref());
    let (mut prompt, style_negative) = crate::styles::registry()
        .apply(&payload.prompt, &style_names)
        .map_err(bad)?;
    if crate::prompt_expansion::is_enabled(payload.prompt_expansion) {
        prompt = crate::prompt_expansion::default_expander().expand(&prompt, base_seed);
    }
    let style = style_names.join(",");
    let steps = payload.steps;
    let cfg = payload.cfg;
    // Négatif utilisateur + négatifs des styles
    let negative_prompt = [payload.negative_prompt.unwrap_or_default(), style_negative]
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect::<Vec<_>>()
        .join(", ");
    let scheduler = payload.scheduler;
    if let Some(s) = scheduler.as_deref() {
        crate::models::sd::SchedulerKind::parse(s).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    }

    log::info!(
        "Generation request: size={}x{} n={} steps={:?} cfg={:?} seed={} styles=[{}] prompt_chars={}",
        width, height, n, steps, cfg, base_seed, style, prompt.chars().count()
    );
    log::debug!("Prompt='{}' Negative='{}'", prompt, negative_prompt);

    // La generation est bloquante (calcul intensif) : on la sort du runtime async.
    let p = Arc::clone(&pipeline);
    let pr = prompt.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<(Vec<u8>, u64)>> {
        let conf = &p.config;
        (0..n as u64)
            .map(|i| {
                let params = GenerationParams {
                    prompt: pr.clone(),
                    negative_prompt: negative_prompt.clone(),
                    steps,
                    cfg,
                    width: Some(width),
                    height: Some(height),
                    seed: Some(base_seed.wrapping_add(i)),
                    scheduler: scheduler.clone(),
                };
                let (image, seed) = p.generate(&params)?;
                let meta = crate::storage::ImageMetadata {
                    prompt: pr.clone(),
                    negative_prompt: negative_prompt.clone(),
                    styles: style_names.clone(),
                    seed,
                    steps: steps.unwrap_or(conf.default_steps).max(1),
                    cfg: cfg.unwrap_or(conf.default_cfg_scale),
                    scheduler: scheduler.clone().unwrap_or_else(|| conf.scheduler.clone()),
                    width,
                    height,
                    sd_version: conf.sd_version.clone(),
                };
                let png = crate::utils::tensor_to_png_with_metadata(&image, &meta.to_pairs())?;
                if conf.save_outputs {
                    // Un échec d'écriture ne fait pas échouer la requête.
                    match crate::storage::save_png(&conf.output_dir, seed, &png) {
                        Ok(path) => log::info!("Saved {}", path.display()),
                        Err(e) => log::error!("Could not save image to {:?}: {:#}", conf.output_dir, e),
                    }
                }
                Ok((png, seed))
            })
            .collect()
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Task failed: {}", e)))?;

    match result {
        Ok(images) => {
            let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let data = images
                .into_iter()
                .map(|(png, seed)| ImageData {
                    b64_json: base64::engine::general_purpose::STANDARD.encode(png),
                    revised_prompt: Some(prompt.clone()),
                    seed,
                })
                .collect();
            Ok(Json(GenerationResponse { data, created }))
        }
        Err(e) => {
            log::error!("Error during generation: {:#}", e);
            Err((StatusCode::INTERNAL_SERVER_ERROR, format!("Internal Server Error: {}", e)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_parsing_and_validation() {
        let c = (512, 512);
        assert_eq!(parse_size(None, c), Ok((512, 512)));
        assert_eq!(parse_size(Some(&SizeParam::Array(vec![768, 512])), c), Ok((768, 512)));
        assert_eq!(parse_size(Some(&SizeParam::Text("1024x640".into())), c), Ok((1024, 640)));
        assert!(parse_size(Some(&SizeParam::Array(vec![500, 512])), c).is_err());
        assert!(parse_size(Some(&SizeParam::Array(vec![512])), c).is_err());
        assert!(parse_size(Some(&SizeParam::Array(vec![4096, 512])), c).is_err());
        assert!(parse_size(Some(&SizeParam::Text("big".into())), c).is_err());
    }

    #[test]
    fn request_accepts_both_size_forms() {
        let a: GenerationRequest = serde_json::from_str(r#"{"prompt":"x","size":[256,256],"seed":7}"#).unwrap();
        assert!(matches!(a.size, Some(SizeParam::Array(_))));
        assert_eq!(a.seed, Some(7));
        let b: GenerationRequest = serde_json::from_str(r#"{"prompt":"x","size":"256x256"}"#).unwrap();
        assert!(matches!(b.size, Some(SizeParam::Text(_))));
    }
}

/// GET /v1/styles : liste des styles disponibles.
pub async fn list_styles() -> Json<Vec<crate::styles::Style>> {
    Json(crate::styles::registry().list().to_vec())
}
