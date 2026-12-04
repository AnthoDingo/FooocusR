use crate::core::config::Config;
use crate::core::device_manager::DeviceManager;
use crate::models::clip::CLIP;
use crate::models::sd::{SchedulerKind, SdVersion};
use crate::models::unet::UNet;
use crate::models::vae::VAE;
use candle_core::{DType, Device, Tensor, D};

const LATENT_CHANNELS: usize = 4;

pub struct DiffusionPipeline {
    pub unet: UNet,
    pub clip: CLIP,
    pub vae: VAE,
    pub version: SdVersion,
    pub device: Device,
    pub dtype: DType,
    pub config: Config,
}

impl DiffusionPipeline {
    /// Charge les modèles depuis `config.models_dir` :
    /// `unet.safetensors`, `vae.safetensors` et `clip/{tokenizer.json,model.safetensors}`.
    pub fn from_config(config: &Config) -> anyhow::Result<Self> {
        let dir = &config.models_dir;
        Self::new(
            &dir.join("unet.safetensors"),
            &dir.join("clip"),
            &dir.join("vae.safetensors"),
            config,
        )
    }

    pub fn new(
        unet_path: &std::path::Path,
        clip_dir: &std::path::Path,
        vae_path: &std::path::Path,
        config: &Config,
    ) -> anyhow::Result<Self> {
        let index = *config.gpu_ids.first().ok_or_else(|| anyhow::anyhow!("gpu_ids est vide"))?;
        if config.gpu_ids.len() > 1 {
            log::warn!("Plusieurs appareils configurés : seul l'index {} est utilisé", index);
        }
        let device = DeviceManager::get_device(index)?;

        let dtype = match config.precision.as_str() {
            "f16" => DType::F16,
            "bf16" => DType::BF16,
            _ => DType::F32,
        };
        let version = SdVersion::parse(&config.sd_version)?;

        let clip = CLIP::new(clip_dir, version, &device, dtype)?;
        let vae = VAE::new(vae_path, version, &device, dtype)?;
        let unet = UNet::new(unet_path, version, &device, dtype)?;

        Ok(Self { unet, clip, vae, version, device, dtype, config: config.clone() })
    }

    /// Génère une image ; renvoie un tenseur u8 [1, 3, H, W].
    #[allow(dead_code)] // API publique (utilisée par les tests)
    pub fn generate(&self, prompt: &str, steps: Option<u32>, cfg: Option<f32>) -> anyhow::Result<Tensor> {
        self.generate_with_scheduler(prompt, steps, cfg, None)
    }

    /// Comme `generate`, avec un scheduler explicite ("ddim" | "euler_a"),
    /// sinon `config.scheduler`.
    pub fn generate_with_scheduler(
        &self,
        prompt: &str,
        steps: Option<u32>,
        cfg: Option<f32>,
        scheduler: Option<&str>,
    ) -> anyhow::Result<Tensor> {
        let scheduler_kind = SchedulerKind::parse(scheduler.unwrap_or(&self.config.scheduler))?;
        let steps = steps.unwrap_or(self.config.default_steps).max(1) as usize;
        let cfg_scale = cfg.unwrap_or(self.config.default_cfg_scale) as f64;
        let (w, h) = (self.config.default_width as usize, self.config.default_height as usize);
        anyhow::ensure!(
            w % 64 == 0 && h % 64 == 0 && w > 0 && h > 0,
            "width/height doivent être des multiples de 64 ({}x{})",
            w,
            h
        );

        println!(
            "Starting pipeline: {}x{}, steps: {}, cfg: {}, scheduler: {:?}",
            w, h, steps, cfg_scale, scheduler_kind
        );

        let scheduler = self.version.build_scheduler(scheduler_kind, steps)?;

        // Embeddings [uncond ; cond] pour le Classifier-Free Guidance en un seul passage.
        let uncond = self.clip.encode("")?;
        let cond = self.clip.encode(prompt)?;
        let context = Tensor::cat(&[uncond, cond], 0)?.to_dtype(self.dtype)?;

        let latent_shape = (1, LATENT_CHANNELS, h / 8, w / 8);
        let mut latents = (Tensor::randn(0f32, 1f32, latent_shape, &self.device)?
            * scheduler.init_noise_sigma())?
        .to_dtype(self.dtype)?;

        let timesteps = scheduler.timesteps().to_vec();
        for (i, &t) in timesteps.iter().enumerate() {
            log::info!("step {}/{} (t={})", i + 1, timesteps.len(), t);
            let input = Tensor::cat(&[&latents, &latents], 0)?;
            let input = scheduler.scale_model_input(input, t)?;
            let noise = self.unet.forward(&input, t as f64, &context)?;

            // uncond + cfg * (cond - uncond)
            let chunks = noise.chunk(2, 0)?;
            let (uncond_noise, cond_noise) = (&chunks[0], &chunks[1]);
            let noise_pred = (uncond_noise + ((cond_noise - uncond_noise)? * cfg_scale)?)?;

            latents = scheduler.step(&noise_pred, t, &latents)?;
        }

        let image = self.vae.decode(&latents)?;
        debug_assert_eq!(image.dim(D::Minus1)?, w);
        Ok(image)
    }
}

/// `FOOOCUSR_TEST_WEIGHTS=<dir> cargo test --release -- --ignored` (poids SD 1.5 complets).
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore]
    fn generates_an_image_end_to_end() -> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS")?);
        let config = Config {
            models_dir: dir.clone(),
            precision: "f32".into(),
            default_width: 512,
            default_height: 512,
            ..Config::default()
        };
        let pipeline = DiffusionPipeline::from_config(&config)?;
        let img = pipeline.generate("a red apple on a wooden table, photo", Some(15), Some(7.5))?;
        assert_eq!(img.dims(), &[1, 3, 512, 512]);
        std::fs::write(dir.join("e2e.png"), crate::utils::tensor_to_png(&img)?)?;
        Ok(())
    }

    #[test]
    #[ignore]
    fn generates_with_euler_ancestral_small() -> anyhow::Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS")?);
        let config = Config {
            models_dir: dir.clone(),
            precision: "f32".into(),
            default_width: 256,
            default_height: 256,
            ..Config::default()
        };
        let pipeline = DiffusionPipeline::from_config(&config)?;
        let img = pipeline.generate_with_scheduler("a red apple", Some(6), Some(7.5), Some("euler_a"))?;
        assert_eq!(img.dims(), &[1, 3, 256, 256]);
        std::fs::write(dir.join("e2e_euler_a.png"), crate::utils::tensor_to_png(&img)?)?;
        Ok(())
    }
}
