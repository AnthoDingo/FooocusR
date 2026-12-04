use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;

mod api;
mod core;
mod pipeline;
mod web_ui;

use crate::core::config::Config;
use crate::pipeline::DiffusionPipeline;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Le prompt pour la génération d'image
    #[arg(short, long)]
    prompt: String,

    /// Chemin vers le modèle de base (ex: sd_v1_5.safetensors)
    #[arg(short, long, default_value = "models/sd_v1_5.safetensors")]
    model_path: PathBuf,

    /// Chemin de sortie pour l'image générée
    #[arg(short, long, default_value = "output/result.png")]
    output: PathBuf,

    /// Nombre d'étapes de diffusion
    #[arg(short, long, default_value_t = 20)]
    steps: u32,

    /// Force de guidage (CFG Scale)
    #[arg(short, long, default_value_t = 7.5)]
    cfg: f32,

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

    println!("--- Fooocus Rust Engine ---");
    println!("Prompt: {}", args.prompt);
    println!("Model: {:?}", args.model_path);
    println!("Steps: {}", args.steps);
    println!("CFG: {}", args.cfg);
    println!("Disable UI: {}", args.disable_ui);

    // Placeholder: Initialize config and pipeline
    let config = Config::default();
    let pipeline = Arc::new(DiffusionPipeline::new(config));

    // Start API Server (always runs)
    let api_pipeline = Arc::clone(&pipeline);
    let api_config = config.clone();
    let api_handle = tokio::spawn(async move {
        api::start_server(api_pipeline, api_config).await;
    });

    // Start Web UI conditionally
    if !args.disable_ui {
        let ui_pipeline = Arc::clone(&pipeline);
        let ui_config = config.clone();
        let ui_handle = tokio::spawn(async move {
            web_ui::start_web_server(ui_pipeline, ui_config).await;
        });
        
        // Wait for UI handle if needed, or just let it run
        let _ = ui_handle;
    }

    // Keep main thread alive or run the engine
    println!("\n[Status] Engine is running...");
    
    // Wait for the API server to finish (it runs indefinitely)
    let _ = api_handle.await;

    Ok(())
}
