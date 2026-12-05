use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;

mod api;
mod core;
mod jobs;
mod models;
mod pipeline;
mod prompt_expansion;
mod styles;
mod utils;
mod web_ui;

use crate::core::config_loader::load_or_create_config;
use crate::pipeline::DiffusionPipeline;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Dossier des modèles (unet.safetensors, vae.safetensors, clip/tokenizer.json)
    #[arg(short, long)]
    models_dir: Option<PathBuf>,

    /// Nombre d'étapes de diffusion par défaut
    #[arg(short, long)]
    steps: Option<u32>,

    /// Force de guidage par défaut (CFG Scale)
    #[arg(short, long)]
    cfg: Option<f32>,

    /// Disable the web UI
    #[arg(short, long, default_value_t = false)]
    disable_ui: bool,

    /// API Listen Address
    #[arg(long, default_value = "0.0.0.0")]
    api_addr: String,

    /// API Port
    #[arg(long, default_value_t = 8080)]
    api_port: u16,

    /// UI Listen Address
    #[arg(long, default_value = "0.0.0.0")]
    ui_addr: String,

    /// UI Port
    #[arg(long, default_value_t = 7860)]
    ui_port: u16,

    /// Enable Swagger documentation
    #[arg(long, default_value_t = false)]
    enable_swagger: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    env_logger::init();
    let args = Args::parse();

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
    config.api_addr = args.api_addr;
    config.api_port = args.api_port;
    config.ui_addr = args.ui_addr;
    config.ui_port = args.ui_port;

    println!("--- Fooocus Rust Engine ---");
    println!("Models: {:?}", config.models_dir);
    println!("Steps: {}", config.default_steps);
    println!("CFG: {}", config.default_cfg_scale);
    println!("Disable UI: {}", config.disable_ui);

    styles::init(&config);
    prompt_expansion::set_enabled_by_default(config.prompt_expansion);

    let pipeline = Arc::new(DiffusionPipeline::from_config(&config)?);

    // File de jobs : limite le nombre de générations simultanées.
    let jobs = jobs::JobQueue::start(
        Arc::new(jobs::PipelineGenerator(Arc::clone(&pipeline))),
        jobs::QueueLimits::from_config(&config),
    );

    // Serveur API (toujours actif)
    let api = tokio::spawn(api::start_server(Arc::clone(&pipeline), Arc::clone(&jobs), config.clone()));

    // Web UI optionnelle
    let ui = if !config.disable_ui {
        Some(tokio::spawn(web_ui::start_web_server(Arc::clone(&pipeline), Arc::clone(&jobs), config.clone())))
    } else {
        None
    };

    println!("\n[Status] Engine is running...");

    api.await??;
    if let Some(ui) = ui {
        ui.await??;
    }
    Ok(())
}
