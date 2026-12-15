use crate::core::config::Config;
use crate::core::device_manager::DeviceManager;
use crate::models::clip::CLIP;
use crate::models::sd::{SchedulerKind, SdVersion};
use crate::models::unet::UNet;
use crate::models::vae::VAE;
use candle_core::{DType, Device, Tensor, D};
use rand::SeedableRng;
use rand_distr::Distribution;

const LATENT_CHANNELS: usize = 4;

/// Paramètres d'une génération (une image). Les champs `None` prennent les valeurs de `Config`.
#[derive(Debug, Clone, Default)]
pub struct GenerationParams {
    pub prompt: String,
    pub negative_prompt: String,
    pub steps: Option<u32>,
    pub cfg: Option<f32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Graine du bruit initial ; `None` => `config.default_seed`, sinon aléatoire.
    pub seed: Option<u64>,
    /// "dpmpp_2m_karras" | "euler_a" | "ddim" ; `None` => `config.scheduler`.
    pub scheduler: Option<String>,
}

/// Bruit gaussien N(0,1) reproductible (candle ne permet pas de fixer la graine de `randn` sur CPU).
pub fn seeded_noise(seed: u64, shape: (usize, usize, usize, usize), device: &Device) -> anyhow::Result<Tensor> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let len = shape.0 * shape.1 * shape.2 * shape.3;
    let data: Vec<f32> = (0..len).map(|_| rand_distr::StandardNormal.sample(&mut rng)).collect();
    Ok(Tensor::from_vec(data, shape, device)?)
}

/// Erreur renvoyée quand une génération est annulée via le callback de progression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled;

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("generation cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// Encodeur(s) de texte. Pour SDXL sur GPU, ils tournent sur CPU en f32 (comme
/// Fooocus, qui les décharge) : ~1,6 Go de VRAM économisés pour l'UNet, pour un coût
/// d'environ une seconde par image. Une seule copie est partagée entre les GPU.
fn shared_clip(dir: &std::path::Path, version: SdVersion, device: &Device, dtype: DType) -> anyhow::Result<std::sync::Arc<CLIP>> {
    use std::sync::{Arc, Mutex, OnceLock};
    if !(version.is_xl() && !device.is_cpu()) {
        return Ok(Arc::new(CLIP::new(dir, version, device, dtype)?));
    }
    static CPU_CLIP: OnceLock<Mutex<Option<(std::path::PathBuf, Arc<CLIP>)>>> = OnceLock::new();
    let mut slot = CPU_CLIP.get_or_init(Default::default).lock().unwrap();
    if let Some((p, c)) = slot.as_ref() {
        if p == dir {
            return Ok(Arc::clone(c));
        }
    }
    log::info!("Text encoders on CPU (saves GPU memory for SDXL)");
    let clip = Arc::new(CLIP::new(dir, version, &Device::Cpu, DType::F32)?);
    *slot = Some((dir.to_path_buf(), Arc::clone(&clip)));
    Ok(clip)
}

pub struct DiffusionPipeline {
    pub unet: UNet,
    pub clip: std::sync::Arc<CLIP>,
    pub vae: VAE,
    pub version: SdVersion,
    pub device: Device,
    pub dtype: DType,
    pub config: Config,
}

impl DiffusionPipeline {
    /// Charge les modèles depuis `config.models_dir` :
    /// `unet.safetensors`, `vae.safetensors` et `clip/{tokenizer.json,model.safetensors}`
    /// (+ `clip2/{tokenizer.json,model.safetensors}` pour SDXL).
    #[allow(dead_code)] // API publique conservée (tests, autres appelants)
    pub fn from_config(config: &Config) -> anyhow::Result<Self> {
        let index = config.gpu_ids.first().copied().unwrap_or(0);
        Self::from_config_on(config, index)
    }

    /// Comme `from_config`, sur l'appareil `index` de `DeviceManager::list_devices`.
    pub fn from_config_on(config: &Config, index: usize) -> anyhow::Result<Self> {
        Self::from_config_split(config, index, None)
    }

    /// Comme `from_config_on` ; avec `second`, le UNet est réparti sur deux GPU
    /// (≈ 2,8 + 2,4 Go en f16 pour SDXL au lieu de 5,1 Go sur une seule carte) et le
    /// VAE est placé sur le second.
    pub fn from_config_split(config: &Config, index: usize, second: Option<usize>) -> anyhow::Result<Self> {
        let dir = &config.models_dir;
        Self::new_split(
            &crate::models::unet::unet_files(dir),
            &dir.join("clip"),
            &dir.join("vae.safetensors"),
            config,
            index,
            second,
        )
    }

    pub fn new(
        unet_files: &[std::path::PathBuf],
        clip_dir: &std::path::Path,
        vae_path: &std::path::Path,
        config: &Config,
        index: usize,
    ) -> anyhow::Result<Self> {
        Self::new_split(unet_files, clip_dir, vae_path, config, index, None)
    }

    pub fn new_split(
        unet_files: &[std::path::PathBuf],
        clip_dir: &std::path::Path,
        vae_path: &std::path::Path,
        config: &Config,
        index: usize,
        second: Option<usize>,
    ) -> anyhow::Result<Self> {
        let device = DeviceManager::get_device(index)?;
        let device2 = second.map(DeviceManager::get_device).transpose()?;
        // Valeurs « auto » non résolues (appel direct, tests) : on les résout ici.
        let mut config = config.clone();
        config.resolve_auto();
        let config = &config;

        let dtype = match config.precision.as_str() {
            "f16" => DType::F16,
            "bf16" => DType::BF16,
            "f32" => DType::F32,
            other => {
                log::warn!("precision '{}' inconnue (attendu : f16, bf16 ou f32) : f32 utilisé", other);
                DType::F32
            }
        };
        let version = SdVersion::parse(&config.sd_version)?;

        let clip = shared_clip(clip_dir, version, &device, dtype)?;
        let vae = VAE::new(vae_path, version, device2.as_ref().unwrap_or(&device), dtype)?;
        let unet = UNet::new(unet_files, version, &device, device2.as_ref(), dtype)?;

        Ok(Self { unet, clip, vae, version, device, dtype, config: config.clone() })
    }

    /// Résolution (largeur, hauteur) ; 0 dans la config = résolution native de la version.
    pub fn resolution(&self) -> (usize, usize) {
        let native = self.version.default_resolution();
        let pick = |v: u32| if v == 0 { native } else { v as usize };
        (pick(self.config.default_width), pick(self.config.default_height))
    }

    /// Graine effective : explicite, sinon `config.default_seed`, sinon aléatoire.
    pub fn resolve_seed(&self, seed: Option<u64>) -> u64 {
        seed.or(self.config.default_seed).unwrap_or_else(rand::random)
    }

    /// Génère une image ; renvoie (tenseur u8 [1, 3, H, W], graine utilisée).
    #[allow(dead_code)] // API publique conservée (tests, autres appelants)
    pub fn generate(&self, params: &GenerationParams) -> anyhow::Result<(Tensor, u64)> {
        self.generate_with_progress(params, &|_, _| true)
    }

    /// Comme `generate`, mais appelle `progress(step, total)` avant chaque étape
    /// (step = étapes terminées) puis à la fin ; si le callback renvoie `false`,
    /// la génération s'arrête avec une erreur [`Cancelled`].
    pub fn generate_with_progress(
        &self,
        params: &GenerationParams,
        progress: &dyn Fn(usize, usize) -> bool,
    ) -> anyhow::Result<(Tensor, u64)> {
        self.generate_with_helper(params, progress, None)
    }

    /// Comme `generate_with_progress` ; avec `helper` (un pipeline libre sur un autre GPU),
    /// la passe « négative » du CFG tourne sur ce second GPU en parallèle de la passe
    /// « positive » : les deux GPU travaillent sur la même image et chacun ne garde que la
    /// moitié des activations. Sans `helper`, SDXL fait les deux passes l'une après l'autre
    /// (batch 1) pour tenir dans 8 Go ; SD 1.x/2.x les fait en un seul batch de 2.
    pub fn generate_with_helper(
        &self,
        params: &GenerationParams,
        progress: &dyn Fn(usize, usize) -> bool,
        helper: Option<&DiffusionPipeline>,
    ) -> anyhow::Result<(Tensor, u64)> {
        let steps = params.steps.unwrap_or(self.config.default_steps).max(1) as usize;
        let cfg_scale = params.cfg.unwrap_or(self.config.default_cfg_scale) as f64;
        let (native_w, native_h) = self.resolution();
        let w = params.width.filter(|&v| v > 0).map_or(native_w, |v| v as usize);
        let h = params.height.filter(|&v| v > 0).map_or(native_h, |v| v as usize);
        let seed = self.resolve_seed(params.seed);
        let scheduler_kind = SchedulerKind::parse(params.scheduler.as_deref().unwrap_or(&self.config.scheduler))?;
        anyhow::ensure!(
            w % 64 == 0 && h % 64 == 0 && w > 0 && h > 0,
            "width/height doivent être des multiples de 64 ({}x{})",
            w,
            h
        );

        if self.version == SdVersion::Xl && w * h < 768 * 768 {
            log::warn!(
                "SDXL en {}x{} : ce modèle est entraîné vers 1024x1024 (≈1 Mpx) ; en dessous de ~768 px \
                 les images sont déformées (sujets dupliqués, couleurs saturées). Utilisez 1024x1024 ou 1152x896.",
                w, h
            );
        }
        let started = std::time::Instant::now();
        log::info!(
            "Starting pipeline: {}x{}, steps: {}, cfg: {}, seed: {}, scheduler: {:?}",
            w, h, steps, cfg_scale, seed, scheduler_kind
        );

        let mut scheduler = self.version.build_scheduler(scheduler_kind, steps, seed)?;

        // Embeddings [uncond ; cond] pour le Classifier-Free Guidance en un seul passage
        // (l'encodeur de texte peut tourner sur CPU : résultat ramené sur l'appareil).
        let (uncond, uncond_pooled) = self.clip.encode_with_pooled(&params.negative_prompt)?;
        let (cond, cond_pooled) = self.clip.encode_with_pooled(&params.prompt)?;
        let context = Tensor::cat(&[uncond, cond], 0)?.to_device(&self.device)?.to_dtype(self.dtype)?;
        // SDXL : embedding poolé + « time ids » (taille d'origine, recadrage, taille cible).
        // Comme Fooocus (« ADM guidance »), la taille d'origine annoncée est ×1.5 pour le
        // prompt et ×0.8 pour le négatif pendant les premiers 30 % des étapes, ce qui pousse
        // vers une image nette et détaillée ; ensuite, les vraies tailles.
        let added = match (uncond_pooled, cond_pooled) {
            (Some(u), Some(c)) if self.version.is_xl() => {
                let pooled = Tensor::cat(&[u, c], 0)?.to_device(&self.device)?.to_dtype(self.dtype)?;
                let ids = |pos: f64, neg: f64| -> candle_core::Result<Tensor> {
                    let (hf, wf) = (h as f32, w as f32);
                    let row = |k: f64| [hf * k as f32, wf * k as f32, 0.0, 0.0, hf, wf];
                    Tensor::new(&[row(neg), row(pos)], &self.device)?.to_dtype(self.dtype)
                };
                Some((pooled, ids(1.5, 0.8)?, ids(1.0, 1.0)?))
            }
            _ => None,
        };
        let adm_end = (steps as f64 * 0.3).ceil() as usize;

        let latent_shape = (1, LATENT_CHANNELS, h / 8, w / 8);
        let mut latents = (seeded_noise(seed, latent_shape, &self.device)?
            * scheduler.init_noise_sigma())?
        .to_dtype(self.dtype)?;

        // Moitiés [uncond] / [cond] : (contexte, pooled, ids ADM, ids normaux) sur leur appareil.
        let batched = helper.is_none() && !self.version.is_xl();
        let half = |k: usize, dev: &Device| -> candle_core::Result<[Option<Tensor>; 4]> {
            let pick = |x: &Tensor| crate::models::move_to(&x.narrow(0, k, 1)?, dev);
            Ok([
                Some(pick(&context)?),
                added.as_ref().map(|a| pick(&a.0)).transpose()?,
                added.as_ref().map(|a| pick(&a.1)).transpose()?,
                added.as_ref().map(|a| pick(&a.2)).transpose()?,
            ])
        };
        let (h_unet, h_dev) = match helper {
            Some(hp) => (&hp.unet, hp.device.clone()),
            None => (&self.unet, self.device.clone()),
        };
        let (part_u, part_c) = if batched {
            (None, None)
        } else {
            (Some(half(0, &h_dev)?), Some(half(1, &self.device)?))
        };
        if let Some(hp) = helper {
            log::info!("CFG split over two devices: {:?} + {:?}", self.device, hp.device);
        }
        let run = |unet: &UNet, dev: &Device, x: &Tensor, part: &[Option<Tensor>; 4], t: f64, adm: bool| -> candle_core::Result<Tensor> {
            let ex = match (&part[1], if adm { &part[2] } else { &part[3] }) {
                (Some(p), Some(ids)) => Some((p, ids)),
                _ => None,
            };
            unet.forward(&crate::models::move_to(x, dev)?, t, part[0].as_ref().unwrap(), ex)
        };

        let timesteps = scheduler.timesteps().to_vec();
        for (i, &t) in timesteps.iter().enumerate() {
            if !progress(i, timesteps.len()) {
                return Err(Cancelled.into());
            }
            log::debug!("step {}/{} (t={})", i + 1, timesteps.len(), t);
            let adm = i < adm_end;
            let (uncond_noise, cond_noise) = if batched {
                let input = Tensor::cat(&[&latents, &latents], 0)?;
                let input = scheduler.scale_model_input(input, t)?;
                let extra = added.as_ref().map(|(p, a, plain)| (p, if adm { a } else { plain }));
                let noise = self.unet.forward(&input, t as f64, &context, extra)?;
                let chunks = noise.chunk(2, 0)?;
                (chunks[0].clone(), chunks[1].clone())
            } else {
                let input = scheduler.scale_model_input(latents.clone(), t)?;
                let (pu, pc) = (part_u.as_ref().unwrap(), part_c.as_ref().unwrap());
                if helper.is_some() {
                    let (u, c) = std::thread::scope(|s| {
                        let hu = s.spawn(|| run(h_unet, &h_dev, &input, pu, t as f64, adm));
                        let c = run(&self.unet, &self.device, &input, pc, t as f64, adm);
                        (hu.join().unwrap_or_else(|_| Err(candle_core::Error::Msg("helper GPU panicked".into()))), c)
                    });
                    (crate::models::move_to(&u?, &self.device)?, c?)
                } else {
                    let u = run(&self.unet, &self.device, &input, pu, t as f64, adm)?;
                    (u, run(&self.unet, &self.device, &input, pc, t as f64, adm)?)
                }
            };

            // uncond + cfg * (cond - uncond)
            let noise_pred = (&uncond_noise + ((&cond_noise - &uncond_noise)? * cfg_scale)?)?;

            latents = scheduler.step(&noise_pred, t, &latents)?;
        }

        if !progress(timesteps.len(), timesteps.len()) {
            return Err(Cancelled.into());
        }
        let image = self.vae.decode(&latents)?;
        debug_assert_eq!(image.dim(D::Minus1)?, w);
        log::info!(
            "Generated {}x{} image in {:.2}s ({} steps, seed {})",
            w,
            h,
            started.elapsed().as_secs_f32(),
            steps,
            seed
        );
        Ok((image, seed))
    }
}

/// `FOOOCUSR_TEST_WEIGHTS=<dir> cargo test --release -- --ignored` (poids SD 1.5 complets),
/// `FOOOCUSR_TEST_WEIGHTS_XL=<dir>` pour SDXL (clip/, clip2/, unet.safetensors, vae.safetensors).
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_noise_is_reproducible() -> anyhow::Result<()> {
        let shape = (1, LATENT_CHANNELS, 8, 8);
        let a = seeded_noise(42, shape, &Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let b = seeded_noise(42, shape, &Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let c = seeded_noise(43, shape, &Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(a, b);
        assert_ne!(a, c);
        let mean = a.iter().sum::<f32>() / a.len() as f32;
        assert!(mean.abs() < 0.3, "mean={}", mean);
        Ok(())
    }

    #[test]
    #[ignore]
    fn generates_an_image_end_to_end() -> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS")?);
        let config = Config {
            models_dir: dir.clone(),
            precision: "f32".into(),
            ..Config::default()
        };
        let pipeline = DiffusionPipeline::from_config(&config)?;
        let params = GenerationParams {
            prompt: "a red apple on a wooden table, photo".into(),
            negative_prompt: "blurry, low quality".into(),
            steps: Some(4),
            cfg: Some(7.5),
            width: Some(256),
            height: Some(256),
            seed: Some(1234),
            scheduler: Some("ddim".into()),
        };
        let (img, seed) = pipeline.generate(&params)?;
        assert_eq!(seed, 1234);
        assert_eq!(img.dims(), &[1, 3, 256, 256]);
        std::fs::write(dir.join("e2e.png"), crate::utils::tensor_to_png(&img)?)?;
        Ok(())
    }

    /// La passe négative sur un second pipeline donne la même image qu'un batch de 2,
    /// et le décodage VAE par tuiles est proche du décodage d'un bloc.
    #[test]
    #[ignore]
    fn helper_split_and_tiled_vae_match() -> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS")?);
        let config = Config { models_dir: dir.clone(), precision: "f32".into(), ..Config::default() };
        let a = DiffusionPipeline::from_config(&config)?;
        let b = DiffusionPipeline::from_config(&config)?;
        let params = GenerationParams {
            prompt: "a red apple on a wooden table, photo".into(),
            negative_prompt: "blurry".into(),
            steps: Some(4),
            cfg: Some(7.5),
            width: Some(256),
            height: Some(256),
            seed: Some(7),
            scheduler: Some("ddim".into()),
        };
        let diff = |x: &Tensor, y: &Tensor| -> anyhow::Result<f32> {
            let d = (x.to_dtype(DType::F32)? - y.to_dtype(DType::F32)?)?.abs()?;
            Ok(d.mean_all()?.to_scalar::<f32>()?)
        };
        let (one, _) = a.generate(&params)?;
        let (split, _) = a.generate_with_helper(&params, &|_, _| true, Some(&b))?;
        let d = diff(&one, &split)?;
        assert!(d < 1.0, "split CFG differs: mean |Δ| = {d}");

        // 512x512 -> latents 64x64 ; tuiles de 32 avec chevauchement 8.
        let z = (seeded_noise(3, (1, LATENT_CHANNELS, 64, 64), &Device::Cpu)? * 0.5)?;
        let full = a.vae.model().decode(&z)?;
        let tiled = crate::models::vae::decode_tiled(a.vae.model(), &z, 32, 8)?;
        let d = diff(&full, &tiled)?;
        assert!(d < 0.08, "tiled VAE differs: mean |Δ| = {d}");
        Ok(())
    }

    #[test]
    #[ignore]
    fn generates_with_euler_ancestral() -> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS")?);
        let config = Config {
            models_dir: dir.clone(),
            precision: "f32".into(),
            ..Config::default()
        };
        let pipeline = DiffusionPipeline::from_config(&config)?;
        let params = GenerationParams {
            prompt: "a red apple on a wooden table, photo".into(),
            negative_prompt: String::new(),
            steps: Some(15),
            cfg: Some(7.5),
            width: Some(512),
            height: Some(512),
            seed: Some(1),
            scheduler: Some("euler_a".into()),
        };
        let (img, _) = pipeline.generate(&params)?;
        assert_eq!(img.dims(), &[1, 3, 512, 512]);
        std::fs::write(dir.join("e2e_euler_a.png"), crate::utils::tensor_to_png(&img)?)?;
        Ok(())
    }

    #[test]
    #[ignore]
    fn generates_with_dpmpp_2m_karras() -> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS")?);
        let config = Config { models_dir: dir.clone(), precision: "f32".into(), ..Config::default() };
        let pipeline = DiffusionPipeline::from_config(&config)?;
        let params = GenerationParams {
            prompt: "a red apple on a wooden table, photo".into(),
            negative_prompt: String::new(),
            steps: Some(15),
            cfg: Some(7.5),
            width: Some(512),
            height: Some(512),
            seed: Some(1),
            scheduler: None, // défaut de la config : dpmpp_2m_karras
        };
        let (img, _) = pipeline.generate(&params)?;
        assert_eq!(img.dims(), &[1, 3, 512, 512]);
        std::fs::write(dir.join("e2e_dpmpp.png"), crate::utils::tensor_to_png(&img)?)?;
        Ok(())
    }

    #[test]
    #[ignore]
    fn generates_an_sdxl_image()-> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS_XL")?);
        let config = Config {
            models_dir: dir.clone(),
            // f16 : en f32 le UNet SDXL (~10 Go) + encoders dépassent 15 Go de RAM.
            precision: "f16".into(),
            sd_version: "xl".into(),
            default_width: 512,
            default_height: 512,
            ..Config::default()
        };
        let pipeline = DiffusionPipeline::from_config(&config)?;
        let params = GenerationParams {
            prompt: std::env::var("FOOOCUSR_TEST_PROMPT").unwrap_or_else(|_| "a red apple on a wooden table, photo".into()),
            negative_prompt: String::new(),
            steps: Some(std::env::var("FOOOCUSR_TEST_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20)),
            cfg: Some(std::env::var("FOOOCUSR_TEST_CFG").ok().and_then(|v| v.parse().ok()).unwrap_or(7.0)),
            width: None,
            height: None,
            seed: Some(1),
            scheduler: std::env::var("FOOOCUSR_TEST_SCHEDULER").ok(),
        };
        let (img, _) = pipeline.generate(&params)?;
        assert_eq!(img.dims(), &[1, 3, 512, 512]);
        let mean = img.to_dtype(DType::F32)?.mean_all()?.to_scalar::<f32>()?;
        println!("mean pixel {mean}");
        assert!(mean > 10.0, "image noire (moyenne {mean})");
        std::fs::write(dir.join("e2e_xl.png"), crate::utils::tensor_to_png(&img)?)?;
        Ok(())
    }

    /// Compare encodeurs de texte et UNet SDXL à diffusers (f32, CPU) :
    /// `FOOOCUSR_TEST_WEIGHTS_XL=<dir> FOOOCUSR_REF_XL=<ref.safetensors>` (fichier de
    /// référence produit avec diffusers : ctx_c, pooled_c, ctx_u, pooled_u, x, time_ids, eps).
    #[test]
    #[ignore]
    fn sdxl_matches_diffusers() -> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS_XL")?);
        let r = candle_core::safetensors::load(std::env::var("FOOOCUSR_REF_XL")?, &Device::Cpu)?;
        let rel = |a: &Tensor, b: &Tensor| -> anyhow::Result<f32> {
            let d = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?.abs()?.mean_all()?.to_scalar::<f32>()?;
            let m = b.to_dtype(DType::F32)?.abs()?.mean_all()?.to_scalar::<f32>()?;
            Ok(d / m)
        };
        let v = SdVersion::Xl;
        let clip = CLIP::new(&dir.join("clip"), v, &Device::Cpu, DType::F32)?;
        for (p, tag) in [("a red apple on a wooden table, photo", "c"), ("", "u")] {
            let (ctx, pooled) = clip.encode_with_pooled(p)?;
            let (e1, e2) = (rel(&ctx, &r[&format!("ctx_{tag}")])?, rel(&pooled.unwrap(), &r[&format!("pooled_{tag}")])?);
            println!("[{tag}] ctx rel err {e1:.5}, pooled rel err {e2:.5}");
            assert!(e1 < 1e-3 && e2 < 1e-3);
        }
        let files = crate::models::unet::unet_files(&dir);
        for (second, dt) in [(None, DType::F32), (Some(&Device::Cpu), DType::F32), (None, DType::F16)] {
            let unet = UNet::new(&files, v, &Device::Cpu, second, dt)?;
            let f = |k: &str| r[k].to_dtype(dt);
            let eps = unet.forward(&f("x")?, 500.0, &f("ctx_c")?, Some((&f("pooled_c")?, &f("time_ids")?)))?;
            let e = rel(&eps, &r["eps"])?;
            println!("UNet ({dt:?}, split: {}) rel err {e:.5}", second.is_some());
            assert!(e < 1e-2);
        }
        Ok(())
    }

    /// VAE SDXL comparé à diffusers : `FOOOCUSR_REF_VAE=<refvae.safetensors>` (z, img).
    #[test]
    #[ignore]
    fn sdxl_vae_matches_diffusers() -> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS_XL")?);
        let r = candle_core::safetensors::load(std::env::var("FOOOCUSR_REF_VAE")?, &Device::Cpu)?;
        let vae = VAE::new(&dir.join("vae.safetensors"), SdVersion::Xl, &Device::Cpu, DType::F32)?;
        let img = vae.model().decode(&r["z"])?;
        let d = (&img - &r["img"])?.abs()?.mean_all()?.to_scalar::<f32>()?;
        println!("VAE mean |diff| {d:.5}");
        assert!(d < 1e-3);
        Ok(())
    }
}
