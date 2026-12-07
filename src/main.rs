use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;

mod api;
mod core;
mod health;
mod jobs;
mod models;
mod pipeline;
mod prompt_expansion;
mod security;
mod selftest;
mod shutdown;
mod storage;
mod styles;
mod utils;
mod web_ui;

use crate::core::config_loader::load_or_create_config;
use crate::pipeline::DiffusionPipeline;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Models directory (unet.safetensors, vae.safetensors, clip/, clip2/ for SDXL)
    #[arg(short, long)]
    models_dir: Option<PathBuf>,

    /// Default number of diffusion steps
    #[arg(short, long)]
    steps: Option<u32>,

    /// Default guidance scale (CFG)
    #[arg(short, long)]
    cfg: Option<f32>,

    /// Disable the web UI
    #[arg(short, long, default_value_t = false)]
    disable_ui: bool,

    /// API listen address (default from config: 127.0.0.1; use 0.0.0.0 to expose)
    #[arg(long)]
    api_addr: Option<String>,

    /// API listen port (default from config: 8080)
    #[arg(long)]
    api_port: Option<u16>,

    /// UI listen address (default from config: 127.0.0.1; use 0.0.0.0 to expose)
    #[arg(long)]
    ui_addr: Option<String>,

    /// Web UI listen port (default from config: 7860)
    #[arg(long)]
    ui_port: Option<u16>,

    /// Enable Swagger documentation
    #[arg(long, default_value_t = false)]
    enable_swagger: bool,

    /// Run the self-test (device check + short generation) and exit without starting the servers.
    /// Exit codes: 0 = OK, 1 = failure, 2 = device OK but weights missing. See docs/SELFTEST.md
    #[arg(long, default_value_t = false)]
    self_test: bool,

    /// Number of steps for the self-test generation
    #[arg(long, default_value_t = 8)]
    self_test_steps: u32,

    /// Self-test image size (square, multiple of 64); default = native resolution of the model
    #[arg(long)]
    self_test_size: Option<u32>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    if args.self_test {
        selftest::init_logger();
    } else {
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    }

    // Configuration : fichier config.json, surchargée par la ligne de commande.
    let mut config = load_or_create_config()?;
    if let Some(dir) = args.models_dir {
        config.models_dir = dir;
    }
    if let Some(steps) = args.steps {
        config.default_steps = steps;
    }
    if let Some(cfg) = args.cfg {
        config.default_cfg_scale = cfg;
    }
    config.disable_ui |= args.disable_ui;
    config.enable_swagger |= args.enable_swagger;
    if let Some(a) = args.api_addr {
        config.api_addr = a;
    }
    if let Some(p) = args.api_port {
        config.api_port = p;
    }
    if let Some(a) = args.ui_addr {
        config.ui_addr = a;
    }
    if let Some(p) = args.ui_port {
        config.ui_port = p;
    }

    if args.self_test {
        let opts = selftest::Options { steps: args.self_test_steps, size: args.self_test_size };
        let code = tokio::task::spawn_blocking(move || selftest::run(&config, &opts)).await?;
        std::process::exit(code);
    }

    log::info!("--- Fooocus Rust Engine {} ---", env!("CARGO_PKG_VERSION"));
    log::info!(
        "models_dir={:?} sd_version={} steps={} cfg={} disable_ui={} save_outputs={} output_dir={:?}",
        config.models_dir,
        config.sd_version,
        config.default_steps,
        config.default_cfg_scale,
        config.disable_ui,
        config.save_outputs,
        config.output_dir
    );

    security::log_startup_warnings(&config);

    styles::init(&config);
    prompt_expansion::set_enabled_by_default(config.prompt_expansion);

    // Message clair listant les poids manquants plutôt qu'une chaîne d'erreurs brute.
    if let Err(e) = health::check_weights(&config.models_dir, &config.sd_version) {
        log::error!("{}", e);
        std::process::exit(2);
    }

    // Les modèles sont chargés avant de servir (les handlers prennent Arc<DiffusionPipeline>) ;
    // /ready est donc à 200 dès que le serveur écoute.
    let health_state = health::HealthState::new();
    let t0 = std::time::Instant::now();
    let pipeline = match DiffusionPipeline::from_config(&config) {
        Ok(p) => Arc::new(p),
        Err(e) => {
            log::error!("Failed to load models from {:?}: {:#}", config.models_dir, e);
            std::process::exit(1);
        }
    };
    log::info!(
        "Models loaded in {:.1}s (device={:?}, dtype={:?})",
        t0.elapsed().as_secs_f32(),
        pipeline.device,
        pipeline.dtype
    );
    health_state.set_ready(health::ModelInfo {
        sd_version: config.sd_version.clone(),
        device: format!("{:?}", pipeline.device),
        dtype: format!("{:?}", pipeline.dtype),
    });

    // File de jobs : limite le nombre de générations simultanées.
    let jobs = jobs::JobQueue::start(
        Arc::new(jobs::PipelineGenerator(Arc::clone(&pipeline))),
        jobs::QueueLimits::from_config(&config),
    );

    // Serveur API (toujours actif)
    let api = tokio::spawn(api::start_server(
        Arc::clone(&pipeline),
        Arc::clone(&jobs),
        config.clone(),
        Arc::clone(&health_state),
    ));

    // Web UI optionnelle
    let ui = if !config.disable_ui {
        Some(tokio::spawn(web_ui::start_web_server(Arc::clone(&pipeline), Arc::clone(&jobs), config.clone())))
    } else {
        None
    };

    log::info!("Engine is running");

    api.await??;
    if let Some(ui) = ui {
        ui.await??;
    }
    log::info!("Shutdown complete");
    Ok(())
}
