use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Serialize, Deserialize, Clone)]
pub enum DeviceType {
    Cpu,
    Cuda,
    Apple,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Config {
    // Hardware & Paths
    pub device_type: DeviceType,
    pub gpu_ids: Vec<usize>,
    pub models_dir: PathBuf,
    pub output_dir: PathBuf,

    // Generation Parameters
    pub default_steps: u32,
    pub default_cfg_scale: f32,
    pub default_seed: Option<u64>,
    pub clip_skip: u32,
    pub precision: String, // "f16", "bf16", "f32"
    /// Utilisation de plusieurs GPU :
    /// - "parallel" : une copie complète du modèle par GPU, une image par GPU en parallèle
    ///   (le plus rapide, mais chaque carte doit contenir tout le modèle : ~5,1 Go pour SDXL) ;
    /// - "split" : le UNet est réparti sur chaque paire de GPU, qui génère une image à la
    ///   fois (pour SDXL sur des cartes de 8 Go) ;
    /// - "auto" (défaut) : "split" pour SDXL, "parallel" sinon.
    #[serde(default = "default_multi_gpu", alias = "unet_split")]
    pub multi_gpu: String,
    /// Version Stable Diffusion des poids : "v1.5", "v2.1", "xl" (SDXL 1.0) ou "xl_turbo"
    #[serde(default = "default_sd_version")]
    pub sd_version: String,
    /// Échantillonneur par défaut : "dpmpp_2m_karras" (défaut), "euler_a" ou "ddim"
    #[serde(default = "default_scheduler")]
    pub scheduler: String,

    // Resolution Defaults (0 = résolution native de la version : 512 v1.5/xl_turbo, 768 v2.1, 1024 xl)
    #[serde(default)]
    pub default_width: u32,
    #[serde(default)]
    pub default_height: u32,

    // Server Settings
    pub api_addr: String,
    pub api_port: u16,
    pub ui_addr: String,
    pub ui_port: u16,

    // UI Settings
    pub disable_ui: bool,
    #[serde(default)]
    pub enable_swagger: bool,
    /// Serve Prometheus metrics on GET /metrics (also: --metrics).
    #[serde(default)]
    pub metrics: bool,

    // Styles & prompt expansion
    /// User styles directory (default: models_dir/../styles).
    #[serde(default)]
    pub styles_dir: Option<PathBuf>,
    /// Enable prompt expansion by default (requests may override).
    #[serde(default)]
    pub prompt_expansion: bool,
    /// Translate non-English prompts to English (local model in models_dir/translate/)
    /// by default; requests may override with `translate`.
    #[serde(default = "default_true")]
    pub auto_translate: bool,

    // Security
    /// API keys; if non-empty, /v1/* and the UI's /api/* require one.
    /// Overridden by the FOOOCUSR_API_KEYS env var (comma-separated).
    #[serde(default)]
    pub api_keys: Vec<String>,
    /// Allowed CORS origins; empty = no CORS (same-origin only), "*" = any.
    #[serde(default)]
    pub cors_allowed_origins: Vec<String>,
    /// Max POST requests per minute per API key (or per IP); 0 = unlimited.
    #[serde(default = "default_rate_limit")]
    pub rate_limit_per_minute: u32,

    // Job queue
    /// Number of generations running at the same time (default 1).
    #[serde(default = "default_max_concurrent_jobs")]
    pub max_concurrent_jobs: usize,
    /// Maximum number of queued (not yet running) jobs; beyond that requests get 429.
    #[serde(default = "default_max_queue_size")]
    pub max_queue_size: usize,
    /// Seconds a finished job (and its images) is kept in memory.
    #[serde(default = "default_job_ttl_secs")]
    pub job_ttl_secs: u64,
    /// Maximum number of finished jobs kept in memory (oldest purged first).
    #[serde(default = "default_max_finished_jobs")]
    pub max_finished_jobs: usize,

    /// Write each generated PNG to output_dir/YYYY-MM-DD/<timestamp>_<seed>.png.
    #[serde(default = "default_true")]
    pub save_outputs: bool,

    /// Télécharge depuis Hugging Face les poids manquants au démarrage (aussi : --download-models).
    #[serde(default)]
    pub auto_download_models: bool,
}

fn default_max_concurrent_jobs() -> usize {
    1
}

fn default_max_queue_size() -> usize {
    16
}

fn default_job_ttl_secs() -> u64 {
    3600
}

fn default_max_finished_jobs() -> usize {
    64
}

fn default_rate_limit() -> u32 {
    30
}

fn default_true() -> bool {
    true
}

fn default_scheduler() -> String {
    "auto".to_string()
}

fn default_sd_version() -> String {
    "auto".to_string()
}

impl Default for Config {
    fn default() -> Self {
        Config {
            device_type: DeviceType::Cpu,
            gpu_ids: Vec::new(), // vide = tous les GPU détectés ; sinon indices dans DeviceManager::list_devices
            models_dir: PathBuf::from("models"),
            output_dir: PathBuf::from("outputs"),
            default_steps: 0,      // 0 = valeur recommandée pour le modèle
            default_cfg_scale: 0.0, // 0 = valeur recommandée pour le modèle
            default_seed: None,
            clip_skip: 1,
            precision: "f16".to_string(),
            multi_gpu: default_multi_gpu(),
            sd_version: default_sd_version(),
            scheduler: default_scheduler(),
            default_width: 0,
            default_height: 0,
            api_addr: "127.0.0.1".to_string(),
            api_port: 8080,
            ui_addr: "127.0.0.1".to_string(),
            ui_port: 7860,
            disable_ui: false,
            enable_swagger: false,
            metrics: false,
            styles_dir: None,
            prompt_expansion: false,
            auto_translate: true,
            api_keys: Vec::new(),
            cors_allowed_origins: Vec::new(),
            rate_limit_per_minute: default_rate_limit(),
            max_concurrent_jobs: default_max_concurrent_jobs(),
            max_queue_size: default_max_queue_size(),
            job_ttl_secs: default_job_ttl_secs(),
            max_finished_jobs: default_max_finished_jobs(),
            save_outputs: true,
            auto_download_models: false,
        }
    }
}

fn default_multi_gpu() -> String {
    "auto".to_string()
}

impl Config {
    /// Remplace les valeurs « auto » par celles recommandées pour le modèle trouvé dans
    /// `models_dir` (`sd_version` = "auto" : SDXL si `clip2/` existe, sinon SD 1.5 ;
    /// steps, CFG, sampler et taille à 0 / "auto" : réglages par défaut de Fooocus pour
    /// SDXL, valeurs usuelles pour SD 1.5 / 2.1).
    pub fn resolve_auto(&mut self) {
        use crate::models::sd::SdVersion;
        if self.sd_version.trim().is_empty() || self.sd_version.eq_ignore_ascii_case("auto") {
            let xl = self.models_dir.join("clip2").join("model.safetensors").is_file();
            self.sd_version = if xl { "xl" } else { "v1.5" }.to_string();
        }
        let Ok(version) = SdVersion::parse(&self.sd_version) else { return };
        let d = version.recommended();
        if self.default_steps == 0 {
            self.default_steps = d.steps;
        }
        if self.default_cfg_scale <= 0.0 {
            self.default_cfg_scale = d.cfg;
        }
        if self.scheduler.trim().is_empty() || self.scheduler.eq_ignore_ascii_case("auto") {
            self.scheduler = d.scheduler.to_string();
        }
        if self.default_width == 0 || self.default_height == 0 {
            self.default_width = d.width;
            self.default_height = d.height;
        }
    }
}
