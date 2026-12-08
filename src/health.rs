//! Sondes de vie / disponibilité (`GET /health`, `GET /ready`) et vérification des poids.
use axum::{extract::State, http::StatusCode, routing::get, Json, Router};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use crate::models::sd::SdVersion;

/// Informations publiées par `/ready` une fois les modèles chargés.
#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub sd_version: String,
    pub device: String,
    pub dtype: String,
}

/// État partagé des sondes.
pub struct HealthState {
    started: Instant,
    model: RwLock<Option<ModelInfo>>,
}

impl HealthState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { started: Instant::now(), model: RwLock::new(None) })
    }

    pub fn set_ready(&self, info: ModelInfo) {
        *self.model.write().unwrap_or_else(|e| e.into_inner()) = Some(info);
    }
}

#[derive(Serialize)]
struct ReadyResponse {
    status: &'static str,
    uptime_seconds: u64,
    version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<ModelInfo>,
}

/// Routes `/health` et `/ready`, fusionnables dans n'importe quel routeur.
pub fn router<S: Clone + Send + Sync + 'static>(state: Arc<HealthState>) -> Router<S> {
    Router::new().route("/health", get(health)).route("/ready", get(ready)).with_state(state)
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn ready(State(state): State<Arc<HealthState>>) -> (StatusCode, Json<ReadyResponse>) {
    let model = state.model.read().unwrap_or_else(|e| e.into_inner()).clone();
    let code = if model.is_some() { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    let body = ReadyResponse {
        status: if model.is_some() { "ready" } else { "loading" },
        uptime_seconds: state.started.elapsed().as_secs(),
        version: env!("CARGO_PKG_VERSION"),
        model,
    };
    (code, Json(body))
}

/// Fichiers de poids attendus dans `models_dir` pour une version donnée.
pub fn expected_weight_files(version: SdVersion) -> Vec<&'static str> {
    let mut v = vec!["unet.safetensors", "vae.safetensors", "clip/tokenizer.json", "clip/model.safetensors"];
    if version.is_xl() {
        v.extend(["clip2/tokenizer.json", "clip2/model.safetensors"]);
    }
    v
}

/// Fichiers de poids manquants (chemins complets).
pub fn missing_weight_files(models_dir: &Path, version: SdVersion) -> Vec<PathBuf> {
    expected_weight_files(version)
        .into_iter()
        .map(|f| models_dir.join(f))
        // Le UNet peut aussi être découpé en unet-00001.safetensors, unet-00002…
        .filter(|p| {
            if p.file_name().is_some_and(|n| n == "unet.safetensors") {
                crate::models::unet::unet_files(models_dir).is_empty()
            } else {
                !p.is_file()
            }
        })
        .collect()
}

/// Erreur lisible si des poids manquent, avec l'arborescence attendue.
pub fn check_weights(models_dir: &Path, sd_version: &str) -> anyhow::Result<()> {
    let version = SdVersion::parse(sd_version)?;
    let missing = missing_weight_files(models_dir, version);
    if missing.is_empty() {
        return Ok(());
    }
    let list = missing.iter().map(|p| format!("  - {}", p.display())).collect::<Vec<_>>().join("\n");
    let layout = expected_weight_files(version)
        .iter()
        .map(|f| format!("  {}/{}", models_dir.display(), f))
        .collect::<Vec<_>>()
        .join("\n");
    anyhow::bail!(
        "Missing model weight files for sd_version '{}':\n{}\n\nExpected layout:\n{}\n\
         Set `models_dir` in config.json or pass --models-dir.",
        sd_version,
        list,
        layout
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    async fn get_json(app: Router, uri: &str) -> (StatusCode, serde_json::Value) {
        let res = app.oneshot(Request::get(uri).body(Body::empty()).unwrap()).await.unwrap();
        let status = res.status();
        let bytes = axum::body::to_bytes(res.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn health_is_always_ok() {
        let (code, body) = get_json(router(HealthState::new()), "/health").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body, serde_json::json!({ "status": "ok" }));
    }

    #[tokio::test]
    async fn ready_reports_loading_then_ready() {
        let state = HealthState::new();
        let (code, body) = get_json(router(state.clone()), "/ready").await;
        assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["status"], "loading");
        state.set_ready(ModelInfo { sd_version: "v1.5".into(), device: "cpu".into(), dtype: "f32".into() });
        let (code, body) = get_json(router(state), "/ready").await;
        assert_eq!(code, StatusCode::OK);
        assert_eq!(body["model"]["device"], "cpu");
        assert!(body["uptime_seconds"].is_u64());
    }

    #[test]
    fn missing_weights_are_listed() {
        let dir = std::env::temp_dir().join(format!("fooocusr-weights-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("clip")).unwrap();
        std::fs::write(dir.join("unet.safetensors"), b"").unwrap();
        let missing = missing_weight_files(&dir, SdVersion::Xl);
        assert_eq!(missing.len(), 5);
        let err = check_weights(&dir, "v1.5").unwrap_err().to_string();
        assert!(err.contains(&format!("- {}", dir.join("vae.safetensors").display())));
        assert!(err.contains(&format!("- {}", dir.join("clip/model.safetensors").display())));
        assert!(!err.contains("clip2"));
        assert!(!err.contains(&format!("- {}", dir.join("unet.safetensors").display())));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
