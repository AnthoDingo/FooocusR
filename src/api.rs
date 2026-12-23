use axum::{
    extract::State,
    http::{header, StatusCode},
    response::{Html, IntoResponse},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::fs;
use crate::jobs::{CancelError, CancelOnDrop, GenerationJob, JobQueue, JobStatus, SubmitError};
use crate::pipeline::DiffusionPipeline;
use axum::extract::{Extension, Path};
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
    /// Translate a non-English prompt to English first (default: config `auto_translate`).
    pub translate: Option<bool>,
    pub n: Option<u32>,
    pub size: Option<SizeParam>,
    pub seed: Option<u64>,
    pub cfg: Option<f32>,
    pub steps: Option<u32>,
    /// "dpmpp_2m_karras" | "euler_a" | "ddim" ; `sampler` est accepté comme alias.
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

#[derive(Serialize, Clone)]
pub struct GenerationResponse {
    pub data: Vec<ImageData>,
    /// Timestamp Unix (secondes), comme l'API OpenAI.
    pub created: u64,
}

#[derive(Serialize, Clone)]
pub struct ImageData {
    pub b64_json: String,
    pub revised_prompt: Option<String>,
    /// Graine utilisée (pour reproduire l'image).
    pub seed: u64,
    /// Fichier enregistré sur le serveur, relatif à `output_dir`
    /// (à passer à `DELETE /v1/outputs/{file}`) ; absent si non enregistré.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
}

pub async fn start_server(
    pipeline: Arc<DiffusionPipeline>,
    jobs: Arc<JobQueue>,
    config: Config,
    health: Arc<crate::health::HealthState>,
) -> anyhow::Result<()> {
    let mut app = Router::new()
        .route("/v1/images/generations", post(handle_generation))
        .route("/v1/jobs", post(submit_job))
        .route("/v1/jobs/:id", get(get_job).delete(cancel_job))
        .route("/v1/styles", get(list_styles))
        .route("/v1/outputs/*file", axum::routing::delete(delete_output))
        .with_state(pipeline)
        .layer(Extension(Arc::clone(&jobs)))
        .merge(crate::health::router(health))
        .merge(crate::metrics::router(jobs, config.metrics));

    if config.enable_swagger {
        app = app
            .route("/swagger.yaml", get(get_swagger_spec))
            .route("/docs", get(get_swagger_ui));
    }
    let app = crate::security::apply(app, crate::security::shared(&config));

    let addr = format!("{}:{}", config.api_addr, config.api_port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    log::info!("API Server running on http://{}", addr);
    if config.enable_swagger {
        log::info!("Swagger UI available at http://{}/docs", addr);
    }
    axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>())
        .with_graceful_shutdown(crate::shutdown::signal())
        .await?;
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

type ApiError = (StatusCode, String);

/// Validates a request and resolves defaults (400 on invalid input).
pub fn prepare_job(pipeline: &DiffusionPipeline, payload: GenerationRequest) -> Result<GenerationJob, ApiError> {
    let bad = |m: String| (StatusCode::BAD_REQUEST, m);
    crate::security::validate_prompt("prompt", &payload.prompt).map_err(bad)?;
    crate::security::validate_prompt("negative_prompt", payload.negative_prompt.as_deref().unwrap_or("")).map_err(bad)?;
    let mut payload = payload;
    payload.prompt = crate::security::clean_prompt(&payload.prompt);
    payload.negative_prompt = payload.negative_prompt.as_deref().map(crate::security::clean_prompt);
    let n = payload.n.unwrap_or(1);
    if !(1..=MAX_N).contains(&n) {
        return Err(bad(format!("n must be between 1 and {}, got {}", MAX_N, n)));
    }
    let (width, height) = parse_size(payload.size.as_ref(), {
        let (w, h) = pipeline.resolution();
        (w as u32, h as u32)
    }).map_err(bad)?;
    let base_seed = pipeline.resolve_seed(payload.seed);

    // Traduction automatique (avant les styles, dont les gabarits sont en anglais).
    let models_dir = &pipeline.config.models_dir;
    let wants_translation = payload.translate.unwrap_or(pipeline.config.auto_translate);
    let (mut user_prompt, mut user_negative) = (payload.prompt.clone(), payload.negative_prompt.clone().unwrap_or_default());
    if wants_translation {
        if crate::translate::available(models_dir) {
            let run = || -> anyhow::Result<()> {
                let (p, lang) = crate::translate::auto(models_dir, &user_prompt)?;
                if let Some(lang) = lang {
                    log::info!("Prompt translated from {}: {:?} -> {:?}", lang, user_prompt, p);
                }
                user_prompt = p;
                let (n, lang) = crate::translate::auto(models_dir, &user_negative)?;
                if lang.is_some() {
                    user_negative = n;
                }
                Ok(())
            };
            tokio::task::block_in_place(run).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Translation failed: {e:#}")))?;
        } else if payload.translate == Some(true) {
            return Err(bad(format!(
                "translate=true but the translation model is missing from {}",
                models_dir.join("translate").display()
            )));
        }
    }

    let style_names = crate::styles::requested_styles(payload.style.as_deref(), payload.styles.as_deref());
    let (mut prompt, style_negative) = crate::styles::registry()
        .apply(&user_prompt, &style_names)
        .map_err(bad)?;
    if crate::prompt_expansion::is_enabled(payload.prompt_expansion) {
        prompt = crate::prompt_expansion::default_expander().expand(&prompt, base_seed);
    }
    let style = style_names.join(",");
    // Négatif utilisateur + négatifs des styles
    let negative_prompt = [user_negative, style_negative]
        .into_iter()
        .filter(|s| !s.trim().is_empty())
        .collect::<Vec<_>>()
        .join(", ");
    if let Some(s) = payload.scheduler.as_deref() {
        crate::models::sd::SchedulerKind::parse(s).map_err(|e| bad(e.to_string()))?;
    }

    log::info!(
        "Generation request: size={}x{} n={} steps={:?} cfg={:?} seed={} styles=[{}] prompt_chars={}",
        width, height, n, payload.steps, payload.cfg, base_seed, style, prompt.chars().count()
    );
    log::debug!("Prompt={:?} Negative={:?}", prompt, negative_prompt);

    Ok(GenerationJob {
        prompt,
        negative_prompt,
        steps: payload.steps,
        cfg: payload.cfg,
        width,
        height,
        base_seed,
        n,
        scheduler: payload.scheduler,
        styles: style_names,
    })
}

fn submit_error(e: SubmitError) -> ApiError {
    (StatusCode::TOO_MANY_REQUESTS, e.to_string())
}

/// POST /v1/images/generations : synchrone (OpenAI-compatible), passe par la file de jobs.
pub async fn handle_generation(
    State(pipeline): State<Arc<DiffusionPipeline>>,
    Extension(jobs): Extension<Arc<JobQueue>>,
    Json(payload): Json<GenerationRequest>,
) -> Result<Json<GenerationResponse>, ApiError> {
    let job = prepare_job(&pipeline, payload)?;
    let (id, _) = jobs.submit(job).map_err(submit_error)?;
    // Si le client se déconnecte, le future est abandonné et le job annulé.
    let mut guard = CancelOnDrop { queue: &jobs, id: Some(id.clone()) };
    let view = jobs.wait(&id).await;
    guard.id = None;
    let view = view.ok_or_else(|| (StatusCode::INTERNAL_SERVER_ERROR, "Job result was purged".to_string()))?;
    match (view.status, view.result) {
        (JobStatus::Succeeded, Some(result)) => Ok(Json(result)),
        (JobStatus::Cancelled, _) => Err((StatusCode::CONFLICT, "Generation was cancelled".into())),
        _ => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Internal Server Error: {}", view.error.unwrap_or_default()),
        )),
    }
}

/// POST /v1/jobs : met en file une génération, répond 202 immédiatement.
pub async fn submit_job(
    State(pipeline): State<Arc<DiffusionPipeline>>,
    Extension(jobs): Extension<Arc<JobQueue>>,
    Json(payload): Json<GenerationRequest>,
) -> Result<impl IntoResponse, ApiError> {
    let job = prepare_job(&pipeline, payload)?;
    let (id, position) = jobs.submit(job).map_err(submit_error)?;
    let body = serde_json::json!({ "id": id, "status": "queued", "position": position });
    Ok((StatusCode::ACCEPTED, [(header::LOCATION, format!("/v1/jobs/{}", id))], Json(body)))
}

fn not_found(id: &str) -> ApiError {
    (StatusCode::NOT_FOUND, format!("Unknown or expired job '{}'", id))
}

/// GET /v1/jobs/{id}
pub async fn get_job(
    Extension(jobs): Extension<Arc<JobQueue>>,
    Path(id): Path<String>,
) -> Result<Json<crate::jobs::JobView>, ApiError> {
    jobs.get(&id).map(Json).ok_or_else(|| not_found(&id))
}

/// DELETE /v1/jobs/{id} : annule un job en file, ou en cours (à la prochaine étape).
pub async fn cancel_job(
    Extension(jobs): Extension<Arc<JobQueue>>,
    Path(id): Path<String>,
) -> Result<Json<crate::jobs::JobView>, ApiError> {
    match jobs.cancel(&id) {
        Ok(v) => Ok(Json(v)),
        Err(CancelError::NotFound) => Err(not_found(&id)),
        Err(CancelError::AlreadyFinished(s)) => Err((
            StatusCode::CONFLICT,
            format!("Job '{}' already finished ({})", id, format!("{:?}", s).to_lowercase()),
        )),
    }
}

/// Supprime une image enregistrée sur le serveur (nom relatif renvoyé dans `data[].file`).
pub async fn delete_output(
    State(pipeline): State<Arc<DiffusionPipeline>>,
    Path(file): Path<String>,
) -> Result<StatusCode, ApiError> {
    use crate::storage::DeleteError;
    match crate::storage::delete_output(&pipeline.config.output_dir, &file) {
        Ok(()) => {
            log::info!("Deleted output {}", file);
            Ok(StatusCode::NO_CONTENT)
        }
        Err(DeleteError::Invalid) => Err((StatusCode::BAD_REQUEST, "Invalid file name".into())),
        Err(DeleteError::NotFound) => Err((StatusCode::NOT_FOUND, format!("Output '{}' not found", file))),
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
