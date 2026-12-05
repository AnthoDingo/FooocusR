//! `fooocusr --self-test` : diagnostic matériel + génération courte, sans démarrer les serveurs.
//!
//! Codes de sortie :
//! - 0 : tout est OK (appareil + génération) ;
//! - 1 : échec (GPU inutilisable alors que le build est CUDA, calcul faux, génération en erreur,
//!       image invalide...) ;
//! - 2 : partie appareil OK mais poids absents (génération non testée).
//!
//! Rapport écrit dans `selftest-report.txt` (et l'image dans `selftest.png`) à côté de l'exécutable.

use crate::core::config::Config;
use crate::core::device_manager::DeviceManager;
use crate::pipeline::{DiffusionPipeline, GenerationParams};
use candle_core::{DType, Device, Tensor};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub const EXIT_OK: i32 = 0;
pub const EXIT_FAIL: i32 = 1;
pub const EXIT_NO_WEIGHTS: i32 = 2;

/// Version majeure de CUDA visée par le build (fixée par la CI via FOOOCUSR_CUDA_VERSION, ex. "12.4.1").
pub const CUDA_BUILD_VERSION: Option<&str> = option_env!("FOOOCUSR_CUDA_VERSION");
/// Architecture GPU ciblée par les kernels (CUDA_COMPUTE_CAP en CI).
pub const CUDA_COMPUTE_CAP: Option<&str> = option_env!("CUDA_COMPUTE_CAP");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok,
    Warn,
    Fail,
    Info,
}

impl Status {
    fn tag(self) -> &'static str {
        match self {
            Status::Ok => "[ OK ]",
            Status::Warn => "[WARN]",
            Status::Fail => "[FAIL]",
            Status::Info => "[INFO]",
        }
    }
}

/// Rapport lisible : sections de lignes étiquetées.
#[derive(Debug, Default)]
pub struct Report {
    lines: Vec<String>,
    pub failures: usize,
    pub warnings: usize,
}

impl Report {
    pub fn section(&mut self, title: &str) {
        let line = format!("\n== {} ==", title);
        println!("{}", line);
        self.lines.push(line);
    }

    pub fn add(&mut self, status: Status, msg: impl AsRef<str>) {
        match status {
            Status::Fail => self.failures += 1,
            Status::Warn => self.warnings += 1,
            _ => {}
        }
        let mut text = String::new();
        for (i, l) in msg.as_ref().lines().enumerate() {
            if i == 0 {
                text.push_str(&format!("{} {}", status.tag(), l));
            } else {
                text.push_str(&format!("\n       {}", l));
            }
        }
        println!("{}", text);
        self.lines.push(text);
    }

    pub fn render(&self) -> String {
        let mut s = String::from("FooocusR self-test report\n");
        for l in &self.lines {
            s.push_str(l);
            s.push('\n');
        }
        s
    }
}

pub fn fmt_duration(d: Duration) -> String {
    let s = d.as_secs_f64();
    if s < 1.0 {
        format!("{:.0} ms", s * 1000.0)
    } else {
        format!("{:.2} s", s)
    }
}

/// Fonctionnalités compilées (cuda/cudnn/metal).
pub fn compiled_features() -> Vec<&'static str> {
    let mut f = Vec::new();
    if cfg!(feature = "cuda") {
        f.push("cuda");
    }
    if cfg!(feature = "cudnn") {
        f.push("cudnn");
    }
    if cfg!(feature = "metal") {
        f.push("metal");
    }
    f
}

/// Majeure CUDA ("12", "13") d'une version "12.4.1".
pub fn cuda_major(version: &str) -> Option<&str> {
    version.split('.').next().filter(|m| !m.is_empty() && m.chars().all(|c| c.is_ascii_digit()))
}

/// Explication d'une erreur CUDA (driver, DLL runtime, GPU trop ancien).
pub fn explain_cuda_error(err: &str, build_version: Option<&str>, compute_cap: Option<&str>) -> String {
    let lower = err.to_lowercase();
    let major = build_version.and_then(cuda_major).unwrap_or("12 ou 13");
    let cap = compute_cap.unwrap_or("80");
    let mut hints = Vec::new();
    if lower.contains("no kernel image") || lower.contains("invalid_ptx") || lower.contains("unsupported_ptx") {
        hints.push(format!(
            "Les kernels sont compilés pour sm_{} (Ampere, RTX 30xx) et plus récent : \
             'no kernel image is available' signifie un GPU antérieur (Turing RTX 20xx, Pascal GTX 10xx...) \
             ou un driver trop ancien pour JIT-compiler le PTX.",
            cap
        ));
    }
    if lower.contains("dll") || lower.contains("library") || lower.contains("loadlibrary")
        || lower.contains("cannot open") || lower.contains("not found") || lower.contains("nvrtc")
        || lower.contains("cublas") || lower.contains("curand") || lower.contains("cudart")
    {
        hints.push(format!(
            "Bibliothèques CUDA introuvables : le zip n'inclut PAS les DLL cudart / cublas / curand / nvrtc. \
             Installez le CUDA Toolkit {}.x (ou ajoutez son dossier bin\\ au PATH).",
            major
        ));
    }
    if lower.contains("driver") || lower.contains("nvcuda") || lower.contains("no cuda-capable")
        || lower.contains("no_device") || lower.contains("insufficient")
    {
        hints.push(format!(
            "Driver NVIDIA absent ou trop ancien : installez un driver récent compatible CUDA {}.x \
             (nvidia-smi doit fonctionner).",
            major
        ));
    }
    if hints.is_empty() {
        hints.push(format!(
            "Vérifiez : driver NVIDIA récent (nvidia-smi), CUDA Toolkit {}.x installé (le zip n'inclut pas \
             cudart/cublas/curand/nvrtc), GPU Ampere (sm_{}) ou plus récent.",
            major, cap
        ));
    }
    hints.join("\n")
}

/// Statistiques d'une image u8 [1,3,H,W] ou [3,H,W].
#[derive(Debug, Clone, PartialEq)]
pub struct ImageStats {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
    pub std: f32,
    pub nan: usize,
    pub len: usize,
}

pub fn image_stats(img: &Tensor) -> anyhow::Result<ImageStats> {
    let v = img.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let len = v.len();
    let nan = v.iter().filter(|x| !x.is_finite()).count();
    let finite: Vec<f32> = v.into_iter().filter(|x| x.is_finite()).collect();
    if finite.is_empty() {
        return Ok(ImageStats { min: f32::NAN, max: f32::NAN, mean: f32::NAN, std: f32::NAN, nan, len });
    }
    let n = finite.len() as f64;
    let mean = finite.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = finite.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    let min = finite.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = finite.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    Ok(ImageStats { min, max, mean: mean as f32, std: var.sqrt() as f32, nan, len })
}

/// Vérifie qu'une image n'est ni vide/NaN, ni noire, ni constante. Erreur = raison.
pub fn check_image_sanity(stats: &ImageStats) -> Result<(), String> {
    if stats.len == 0 {
        return Err("image vide".into());
    }
    if stats.nan == stats.len {
        return Err("image entièrement NaN/infinie".into());
    }
    if stats.nan > 0 {
        return Err(format!("{} valeurs NaN/infinies sur {}", stats.nan, stats.len));
    }
    if stats.max <= 2.0 {
        return Err(format!("image noire (max={})", stats.max));
    }
    if stats.std < 2.0 || stats.max - stats.min < 8.0 {
        return Err(format!("image quasi constante (std={:.2}, min={}, max={})", stats.std, stats.min, stats.max));
    }
    Ok(())
}

/// Fichiers de poids attendus pour une version SD (relatifs à models_dir).
pub fn expected_weight_files(sd_version: &str) -> Vec<&'static str> {
    let mut v = vec!["unet.safetensors", "vae.safetensors", "clip/tokenizer.json", "clip/model.safetensors"];
    if sd_version.starts_with("xl") {
        v.extend(["clip2/tokenizer.json", "clip2/model.safetensors"]);
    }
    v
}

pub fn missing_weight_files(models_dir: &Path, sd_version: &str) -> Vec<PathBuf> {
    expected_weight_files(sd_version)
        .into_iter()
        .map(|f| models_dir.join(f))
        .filter(|p| !p.is_file())
        .collect()
}

/// Résolution native par version (0 dans la config).
pub fn native_size(sd_version: &str) -> u32 {
    match sd_version {
        "v2.1" => 768,
        "xl" => 1024,
        _ => 512,
    }
}

fn device_name(d: &Device) -> String {
    match d {
        Device::Cpu => "CPU".into(),
        Device::Cuda(_) => "CUDA GPU".into(),
        #[allow(unreachable_patterns)]
        _ => format!("{:?}", d),
    }
}

// --- Chronométrage par étape : le pipeline journalise "step i/n" (log::info) ---

static STEP_TIMES: Mutex<Vec<Instant>> = Mutex::new(Vec::new());

struct StepLogger {
    inner: env_logger::Logger,
}

impl log::Log for StepLogger {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        if record.level() == log::Level::Info && format!("{}", record.args()).starts_with("step ") {
            if let Ok(mut v) = STEP_TIMES.lock() {
                v.push(Instant::now());
            }
        }
        if self.inner.enabled(record.metadata()) {
            self.inner.log(record);
        }
    }
    fn flush(&self) {
        self.inner.flush();
    }
}

/// Logger à installer à la place de `env_logger::init()` en mode self-test.
pub fn init_logger() {
    let inner = env_logger::Builder::from_default_env().build();
    if log::set_boxed_logger(Box::new(StepLogger { inner })).is_ok() {
        log::set_max_level(log::LevelFilter::Info);
    }
}

/// Durées de chaque étape à partir des instants de début d'étape et de la fin de boucle (approx. : la
/// dernière étape inclut le décodage VAE).
pub fn step_durations(starts: &[Instant], end: Instant) -> Vec<Duration> {
    let mut out = Vec::new();
    for (i, s) in starts.iter().enumerate() {
        let next = starts.get(i + 1).copied().unwrap_or(end);
        out.push(next.saturating_duration_since(*s));
    }
    out
}

pub struct Options {
    pub steps: u32,
    pub size: Option<u32>,
}

fn output_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

#[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
fn gpu_matmul_check(report: &mut Report, dev: &Device) -> bool {
    let run = || -> anyhow::Result<f32> {
        let a = Tensor::arange(0f32, 64.0 * 64.0, &Device::Cpu)?.reshape((64, 64))?.affine(1e-3, -1.0)?;
        let b = a.t()?.contiguous()?.sin()?;
        let cpu = a.matmul(&b)?;
        let gpu = a.to_device(dev)?.matmul(&b.to_device(dev)?)?.to_device(&Device::Cpu)?;
        let diff = (cpu - gpu)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        Ok(diff)
    };
    match run() {
        Ok(diff) if diff < 1e-2 => {
            report.add(Status::Ok, format!("Matmul 64x64 sur {} = CPU (écart max {:.2e})", device_name(dev), diff));
            true
        }
        Ok(diff) => {
            report.add(Status::Fail, format!("Matmul GPU différent du CPU (écart max {:.3e})", diff));
            false
        }
        Err(e) => {
            let msg = format!("{:#}", e);
            report.add(
                Status::Fail,
                format!("Calcul sur GPU impossible : {}\n{}", msg, explain_cuda_error(&msg, CUDA_BUILD_VERSION, CUDA_COMPUTE_CAP)),
            );
            false
        }
    }
}

/// Lance l'auto-test et renvoie le code de sortie.
pub fn run(config: &Config, opts: &Options) -> i32 {
    let mut report = Report::default();
    let out_dir = output_dir();
    let code = run_inner(config, opts, &mut report, &out_dir);

    report.section("Résultat");
    let verdict = match code {
        EXIT_OK => "SUCCÈS (code 0)".to_string(),
        EXIT_NO_WEIGHTS => "APPAREIL OK, poids absents : génération non testée (code 2)".to_string(),
        _ => format!("ÉCHEC (code {}) : {} erreur(s)", code, report.failures),
    };
    report.add(if code == EXIT_OK { Status::Ok } else if code == EXIT_NO_WEIGHTS { Status::Warn } else { Status::Fail }, verdict);

    let path = out_dir.join("selftest-report.txt");
    match std::fs::write(&path, report.render()) {
        Ok(()) => println!("\nRapport écrit dans {}", path.display()),
        Err(e) => eprintln!("\nImpossible d'écrire {} : {}", path.display(), e),
    }
    code
}

fn run_inner(config: &Config, opts: &Options, report: &mut Report, out_dir: &Path) -> i32 {
    // 1. Build
    report.section("Build");
    report.add(Status::Info, format!("FooocusR v{}", env!("CARGO_PKG_VERSION")));
    let feats = compiled_features();
    report.add(Status::Info, format!("Fonctionnalités : {}", if feats.is_empty() { "aucune (CPU)".into() } else { feats.join(", ") }));
    report.add(Status::Info, format!("Cible : {} / {}", std::env::consts::OS, std::env::consts::ARCH));
    if cfg!(feature = "cuda") {
        report.add(
            Status::Info,
            format!(
                "CUDA du build : {} (kernels sm_{})",
                CUDA_BUILD_VERSION.unwrap_or("inconnue (build local)"),
                CUDA_COMPUTE_CAP.unwrap_or("auto")
            ),
        );
    }

    // 2. Appareils
    report.section("Appareils");
    let devices = DeviceManager::list_devices();
    for (i, d) in devices.iter().enumerate() {
        report.add(Status::Info, format!("#{} : {}", i, device_name(d)));
    }
    #[allow(unused_mut)]
    let mut device_ok = true;
    #[cfg(feature = "cuda")]
    {
        match Device::new_cuda(0) {
            Ok(dev) => {
                report.add(Status::Ok, "Device::new_cuda(0) : GPU initialisé");
                device_ok = gpu_matmul_check(report, &dev);
            }
            Err(e) => {
                let msg = format!("{}", e);
                report.add(
                    Status::Fail,
                    format!("Device::new_cuda(0) a échoué : {}\n{}", msg, explain_cuda_error(&msg, CUDA_BUILD_VERSION, CUDA_COMPUTE_CAP)),
                );
                device_ok = false;
            }
        }
        report.add(Status::Info, "Mémoire GPU libre/totale : non mesurée (voir nvidia-smi)");
    }
    #[cfg(feature = "metal")]
    if let Ok(dev) = Device::new_metal(0) {
        device_ok &= gpu_matmul_check(report, &dev);
    }
    if !cfg!(any(feature = "cuda", feature = "metal")) {
        report.add(Status::Ok, "Build CPU : pas de GPU à tester");
    }
    if !device_ok {
        return EXIT_FAIL;
    }

    // 3. Génération
    report.section("Génération");
    report.add(Status::Info, format!("models_dir = {} (sd_version {})", config.models_dir.display(), config.sd_version));
    let missing = missing_weight_files(&config.models_dir, &config.sd_version);
    if !missing.is_empty() {
        let list: Vec<String> = missing.iter().map(|p| format!("  - {}", p.display())).collect();
        report.add(Status::Warn, format!("Poids absents, génération non testée :\n{}", list.join("\n")));
        return EXIT_NO_WEIGHTS;
    }

    let mut config = config.clone();
    let index = config.gpu_ids.first().copied().unwrap_or(0);
    let on_cpu = matches!(devices.get(index), Some(Device::Cpu) | None);
    if on_cpu && config.precision != "f32" {
        report.add(Status::Info, format!("Appareil CPU : précision {} -> f32", config.precision));
        config.precision = "f32".into();
    }
    let size = opts.size.unwrap_or_else(|| native_size(&config.sd_version));

    let t = Instant::now();
    let pipeline = match DiffusionPipeline::from_config(&config) {
        Ok(p) => p,
        Err(e) => {
            report.add(Status::Fail, format!("Chargement du pipeline impossible : {:#}", e));
            return EXIT_FAIL;
        }
    };
    report.add(Status::Ok, format!("Pipeline chargé en {} sur {} ({:?})", fmt_duration(t.elapsed()), device_name(&pipeline.device), pipeline.dtype));

    let params = GenerationParams {
        prompt: "a red apple on a wooden table, photo".into(),
        negative_prompt: "blurry, low quality".into(),
        steps: Some(opts.steps),
        cfg: Some(7.5),
        width: Some(size),
        height: Some(size),
        seed: Some(1234),
        scheduler: None,
    };
    STEP_TIMES.lock().map(|mut v| v.clear()).ok();
    let t = Instant::now();
    let result = pipeline.generate(&params);
    let end = Instant::now();
    let (img, _) = match result {
        Ok(r) => r,
        Err(e) => {
            let msg = format!("{:#}", e);
            let hint = if cfg!(feature = "cuda") { format!("\n{}", explain_cuda_error(&msg, CUDA_BUILD_VERSION, CUDA_COMPUTE_CAP)) } else { String::new() };
            report.add(Status::Fail, format!("Génération en erreur : {}{}", msg, hint));
            return EXIT_FAIL;
        }
    };
    let total = end - t;
    report.add(Status::Ok, format!("{}x{}, {} étapes, seed 1234 : {}", size, size, opts.steps, fmt_duration(total)));
    let starts = STEP_TIMES.lock().map(|v| v.clone()).unwrap_or_default();
    if !starts.is_empty() {
        let durs = step_durations(&starts, end);
        let list: Vec<String> = durs.iter().map(|d| fmt_duration(*d)).collect();
        report.add(Status::Info, format!("Par étape (la dernière inclut le décodage VAE) : {}", list.join(", ")));
        if durs.len() > 1 {
            let unet: Duration = durs[..durs.len() - 1].iter().sum();
            report.add(Status::Info, format!("Moyenne UNet : {}/étape", fmt_duration(unet / (durs.len() - 1) as u32)));
        }
        report.add(Status::Info, format!("Encodage du texte (avant étape 1) : {}", fmt_duration(starts[0].saturating_duration_since(t))));
    } else {
        report.add(Status::Info, format!("Moyenne : {}/étape (temps par étape indisponible)", fmt_duration(total / opts.steps.max(1))));
    }

    match image_stats(&img) {
        Ok(stats) => {
            let desc = format!("min {} max {} moyenne {:.1} écart-type {:.1}", stats.min, stats.max, stats.mean, stats.std);
            match check_image_sanity(&stats) {
                Ok(()) => report.add(Status::Ok, format!("Image valide ({})", desc)),
                Err(why) => report.add(Status::Fail, format!("Image invalide : {} ({})", why, desc)),
            }
        }
        Err(e) => report.add(Status::Fail, format!("Analyse de l'image impossible : {:#}", e)),
    }
    let png_path = out_dir.join("selftest.png");
    match crate::utils::tensor_to_png(&img).and_then(|png| Ok(std::fs::write(&png_path, png)?)) {
        Ok(()) => report.add(Status::Ok, format!("Image enregistrée : {}", png_path.display())),
        Err(e) => report.add(Status::Fail, format!("Écriture de {} impossible : {:#}", png_path.display(), e)),
    }

    if report.failures > 0 { EXIT_FAIL } else { EXIT_OK }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u8_img(f: impl Fn(usize) -> u8, h: usize, w: usize) -> Tensor {
        let data: Vec<u8> = (0..3 * h * w).map(f).collect();
        Tensor::from_vec(data, (1, 3, h, w), &Device::Cpu).unwrap()
    }

    #[test]
    fn sanity_accepts_varied_image() {
        let s = image_stats(&u8_img(|i| (i * 37 % 256) as u8, 8, 8)).unwrap();
        assert!(check_image_sanity(&s).is_ok(), "{:?}", s);
    }

    #[test]
    fn sanity_rejects_black_and_constant() {
        let black = image_stats(&u8_img(|_| 0, 8, 8)).unwrap();
        assert!(check_image_sanity(&black).unwrap_err().contains("noire"));
        let grey = image_stats(&u8_img(|_| 128, 8, 8)).unwrap();
        assert!(check_image_sanity(&grey).unwrap_err().contains("constante"));
    }

    #[test]
    fn sanity_rejects_nan() {
        let t = Tensor::from_vec(vec![f32::NAN; 12], (3, 2, 2), &Device::Cpu).unwrap();
        let s = image_stats(&t).unwrap();
        assert_eq!(s.nan, 12);
        assert!(check_image_sanity(&s).unwrap_err().contains("NaN"));
        let mut v: Vec<f32> = (0..12).map(|i| i as f32 * 20.0).collect();
        v[3] = f32::NAN;
        let s = image_stats(&Tensor::from_vec(v, (3, 2, 2), &Device::Cpu).unwrap()).unwrap();
        assert_eq!(s.nan, 1);
        assert!(check_image_sanity(&s).is_err());
    }

    #[test]
    fn report_formatting() {
        let mut r = Report::default();
        r.section("Build");
        r.add(Status::Ok, "un");
        r.add(Status::Fail, "deux\ntrois");
        r.add(Status::Warn, "quatre");
        assert_eq!((r.failures, r.warnings), (1, 1));
        let text = r.render();
        assert!(text.starts_with("FooocusR self-test report\n"));
        assert!(text.contains("\n== Build ==\n[ OK ] un\n[FAIL] deux\n       trois\n[WARN] quatre\n"));
    }

    #[test]
    fn durations_and_format() {
        assert_eq!(fmt_duration(Duration::from_millis(250)), "250 ms");
        assert_eq!(fmt_duration(Duration::from_millis(1500)), "1.50 s");
        let t0 = Instant::now();
        let starts = [t0, t0 + Duration::from_millis(100), t0 + Duration::from_millis(300)];
        let d = step_durations(&starts, t0 + Duration::from_millis(600));
        assert_eq!(d, vec![Duration::from_millis(100), Duration::from_millis(200), Duration::from_millis(300)]);
    }

    #[test]
    fn cuda_error_hints() {
        assert_eq!(cuda_major("12.4.1"), Some("12"));
        assert_eq!(cuda_major(""), None);
        let h = explain_cuda_error("CUDA_ERROR_NO_BINARY_FOR_GPU: no kernel image is available", Some("13.5.0"), Some("80"));
        assert!(h.contains("sm_80") && h.contains("antérieur"));
        let h = explain_cuda_error("LoadLibrary failed: cublas64_12.dll not found", Some("12.4.1"), None);
        assert!(h.contains("cudart") && h.contains("12.x"));
        let h = explain_cuda_error("weird", None, None);
        assert!(h.contains("12 ou 13"));
    }

    #[test]
    fn weights_layout() {
        assert_eq!(expected_weight_files("v1.5").len(), 4);
        assert!(expected_weight_files("xl").contains(&"clip2/model.safetensors"));
        assert!(expected_weight_files("xl_turbo").contains(&"clip2/tokenizer.json"));
        let missing = missing_weight_files(Path::new("/nonexistent-dir"), "v1.5");
        assert_eq!(missing.len(), 4);
        assert_eq!(native_size("xl"), 1024);
        assert_eq!(native_size("v1.5"), 512);
    }
}
