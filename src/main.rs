use clap::Parser;
use std::path::PathBuf;
use std::sync::Arc;

mod api;
mod core;
mod download;
mod health;
mod jobs;
mod metrics;
mod models;
mod pipeline;
mod prompt_expansion;
mod security;
mod selftest;
mod service;
mod shutdown;
mod storage;
mod styles;
mod translate;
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

    /// Model version: auto (default: SDXL when models/clip2 exists, else SD 1.5), v1.5, v2.1, xl, xl_turbo
    #[arg(long)]
    sd_version: Option<String>,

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

    /// Enable the Prometheus-compatible metrics endpoint (GET /metrics on the API server)
    #[arg(long, default_value_t = false)]
    metrics: bool,

    /// Devices to use: "all" (every detected GPU) or a comma-separated list of indices, e.g. "0,1".
    /// Overrides `gpu_ids` from config.json
    #[arg(long)]
    gpus: Option<String>,

    /// Install FooocusR as a system service (Windows service / systemd unit) that starts at boot,
    /// then exit. Run as administrator / root. The service runs in the current directory and keeps
    /// the other arguments given here (e.g. --install-service --gpus all --api-addr 0.0.0.0)
    #[arg(long, default_value_t = false)]
    install_service: bool,

    /// Stop and remove the system service, then exit (administrator / root)
    #[arg(long, default_value_t = false)]
    uninstall_service: bool,

    /// Service name for --install-service / --uninstall-service
    #[arg(long, default_value = "FooocusR")]
    service_name: String,

    /// Working directory (where config.json, models/ and outputs/ are); default: current directory
    #[arg(long)]
    workdir: Option<PathBuf>,

    /// Internal: started by the Windows service manager
    #[arg(long, default_value_t = false, hide = true)]
    run_as_service: bool,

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

    /// Download missing model weights from Hugging Face before starting (Juggernaut XL for
    /// SDXL / "auto", SD 1.5, SDXL Turbo). Same as "auto_download_models": true in config.json
    #[arg(long, default_value_t = false)]
    download_models: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    if args.install_service || args.uninstall_service {
        let name = args.service_name.clone();
        let result = if args.uninstall_service {
            service::uninstall(&name)
        } else {
            let workdir = match &args.workdir {
                Some(d) => std::fs::canonicalize(d)?,
                None => std::env::current_dir()?,
            };
            service::install(&name, &workdir, &service::forwarded_args())
        };
        if let Err(e) = result {
            eprintln!("Error: {e:#}");
            std::process::exit(1);
        }
        return Ok(());
    }

    if let Some(dir) = &args.workdir {
        std::env::set_current_dir(dir).map_err(|e| anyhow::anyhow!("cannot use --workdir {}: {}", dir.display(), e))?;
    }

    if args.self_test {
        selftest::init_logger();
    } else if args.run_as_service {
        // Pas de console pour un service : journal dans fooocusr.log (dossier de travail).
        let file = std::fs::OpenOptions::new().create(true).append(true).open("fooocusr.log")?;
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info"))
            .target(env_logger::Target::Pipe(Box::new(file)))
            .init();
    } else {
        env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    }

    #[cfg(windows)]
    if args.run_as_service {
        let name = args.service_name.clone();
        let args = std::sync::Mutex::new(Some(args));
        return service::run_dispatcher(&name, move || {
            let a = args.lock().unwrap().take().ok_or_else(|| anyhow::anyhow!("service already started"))?;
            tokio::runtime::Runtime::new()?.block_on(run(a))
        });
    }

    tokio::runtime::Runtime::new()?.block_on(run(args))
}

async fn run(args: Args) -> anyhow::Result<()> {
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
    if let Some(v) = &args.sd_version {
        config.sd_version = v.clone();
    }
    // Poids manquants téléchargés avant la détection « auto » de la version (qui
    // regarde les dossiers présents).
    config.auto_download_models |= args.download_models;
    if config.auto_download_models {
        let version = download::version_to_fetch(&config.models_dir, &config.sd_version)?;
        let dir = config.models_dir.clone();
        tokio::task::spawn_blocking(move || download::ensure_models(&dir, version))
            .await?
            .map_err(|e| anyhow::anyhow!("Échec du téléchargement des modèles : {:#}", e))?;
    }
    // "auto" / 0 → réglages recommandés pour le modèle trouvé (ceux de Fooocus pour SDXL).
    config.resolve_auto();
    config.disable_ui |= args.disable_ui;
    config.enable_swagger |= args.enable_swagger;
    config.metrics |= args.metrics;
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

    if let Some(g) = &args.gpus {
        config.gpu_ids = if g.trim().eq_ignore_ascii_case("all") {
            Vec::new()
        } else {
            g.split(',').map(|x| x.trim().parse::<usize>()).collect::<Result<_, _>>()
                .map_err(|_| anyhow::anyhow!("--gpus attend \"all\" ou une liste d'indices, ex. 0,1"))?
        };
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
    // Un pipeline (copie complète des poids) par appareil, chargés en parallèle.
    let ids = core::device_manager::DeviceManager::resolve_ids(&config.gpu_ids);
    let detected = core::device_manager::DeviceManager::list_devices().iter().filter(|d| !d.is_cpu()).count();
    if detected > ids.len() {
        log::warn!(
            "{} GPU(s) detected but only {:?} used (gpu_ids in config.json); use --gpus all or set \"gpu_ids\": [] to use them all",
            detected, ids
        );
    }
    // SDXL sur des GPU de 8 Go : un pipeline par paire de GPU, UNet réparti sur les deux.
    let gpus_used = ids.iter().filter(|&&i| i < detected).count();
    let split = gpus_used >= 2
        && match config.multi_gpu.to_ascii_lowercase().as_str() {
            "split" | "on" | "true" | "yes" => true,
            "parallel" | "off" | "false" | "no" => false,
            "auto" | "" => {
                let mut c = config.clone();
                c.resolve_auto();
                models::sd::SdVersion::parse(&c.sd_version).map(|v| v.is_xl()).unwrap_or(false)
            }
            other => {
                log::error!("multi_gpu: valeur inconnue '{}' (attendu: auto, split ou parallel)", other);
                std::process::exit(1);
            }
        };
    let groups: Vec<(usize, Option<usize>)> = if split {
        ids.chunks(2).map(|c| (c[0], c.get(1).copied())).collect()
    } else {
        ids.iter().map(|&i| (i, None)).collect()
    };
    if split {
        log::info!("SDXL UNet split across GPU pairs: {:?}", groups);
    }
    let loaded: Vec<anyhow::Result<DiffusionPipeline>> = std::thread::scope(|s| {
        let handles: Vec<_> = groups.iter().map(|&(i, j)| {
            let config = &config;
            s.spawn(move || DiffusionPipeline::from_config_split(config, i, j))
        }).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("model loading panicked")))).collect()
    });
    let mut pipelines = Vec::new();
    for ((i, _), r) in groups.iter().zip(loaded) {
        match r {
            Ok(p) => pipelines.push(Arc::new(p)),
            Err(e) => {
                log::error!("Failed to load models from {:?} on device #{}: {:#}", config.models_dir, i, e);
                std::process::exit(1);
            }
        }
    }
    let pool = Arc::new(jobs::PipelinePool::new(pipelines));
    let pipeline = Arc::clone(pool.first());
    log::info!(
        "Models loaded in {:.1}s on {} device(s) {:?} (dtype={:?})",
        t0.elapsed().as_secs_f32(),
        pool.len(),
        ids,
        pipeline.dtype
    );
    health_state.set_ready(health::ModelInfo {
        sd_version: config.sd_version.clone(),
        device: format!("{:?}", pipeline.device),
        dtype: format!("{:?}", pipeline.dtype),
    });

    // File de jobs : limite le nombre de générations simultanées.
    // Au moins un job par appareil, pour que chaque GPU ait du travail.
    let mut limits = jobs::QueueLimits::from_config(&config);
    limits.max_concurrent = limits.max_concurrent.max(pool.len());
    let jobs = jobs::JobQueue::start(Arc::new(jobs::PipelineGenerator(Arc::clone(&pool))), limits);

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
