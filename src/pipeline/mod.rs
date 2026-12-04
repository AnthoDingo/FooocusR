use crate::core::config::Config;
use crate::core::device_manager::DeviceManager;
use crate::core::weights::WeightLoader;
use crate::models::clip::CLIP;
use crate::models::sd::SdVersion;
use crate::models::unet::UNet;
use crate::models::vae::VAE;
use candle_core::{DType, Device, Tensor};

pub mod scheduler;

use self::scheduler::{Scheduler, SchedulerType};

const HIDDEN_DIM: usize = 1024;
const LATENT_CHANNELS: usize = 4;

pub struct DiffusionPipeline {
    pub unet: UNet,
    pub clip: CLIP,
    pub vae: VAE,
    pub scheduler_type: SchedulerType,
    pub devices: Vec<Device>,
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
            config.gpu_ids.clone(),
            config,
        )
    }

    pub fn new(
        unet_path: &std::path::Path,
        clip_dir: &std::path::Path,
        vae_path: &std::path::Path,
        device_indices: Vec<usize>,
        config: &Config,
    ) -> anyhow::Result<Self> {
        let devices = device_indices
            .iter()
            .map(|&i| DeviceManager::get_device(i))
            .collect::<candle_core::Result<Vec<Device>>>()?;
        if devices.is_empty() {
            anyhow::bail!("Aucun appareil disponible.");
        }

        let dtype = match config.precision.as_str() {
            "f16" => DType::F16,
            "bf16" => DType::BF16,
            _ => DType::F32,
        };
        let main = &devices[0];

        let version = SdVersion::parse(&config.sd_version)?;
        let clip = CLIP::new(clip_dir, version, main, dtype)?;
        let vae = VAE::new(vae_path, version, main, dtype)?;

        // Un VarBuilder par appareil pour répartir l'UNet (pipeline parallelism).
        let unet_vbs = devices
            .iter()
            .map(|d| WeightLoader::load_safetensors(unet_path, d, dtype))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let unet = UNet::new(&unet_vbs, LATENT_CHANNELS, HIDDEN_DIM, clip.hidden_dim)?;

        Ok(Self {
            unet,
            clip,
            vae,
            scheduler_type: SchedulerType::Euler,
            devices,
            dtype,
            config: config.clone(),
        })
    }

    /// Génère une image ; renvoie un tenseur u8 [1, 3, H, W].
    pub fn generate(&self, prompt: &str, steps: Option<u32>, cfg: Option<f32>) -> anyhow::Result<Tensor> {
        let steps = steps.unwrap_or(self.config.default_steps).max(1);
        let cfg_scale = cfg.unwrap_or(self.config.default_cfg_scale) as f64;
        let device = &self.devices[0];

        println!("Starting pipeline on {} devices, steps: {}, cfg: {}", self.devices.len(), steps, cfg_scale);

        // Le scheduler dépend du nombre d'étapes de la requête.
        let scheduler = Scheduler::new(steps as usize, self.scheduler_type);

        let cond_embeddings = self.clip.encode(prompt)?;
        let uncond_embeddings = self.clip.encode("")?;

        // Latents = image / 8 ; l'UNet impose un multiple de 16 (soit 128 px).
        let (w, h) = (self.config.default_width as usize, self.config.default_height as usize);
        anyhow::ensure!(w % 128 == 0 && h % 128 == 0, "width/height doivent être multiples de 128 ({}x{})", w, h);
        let latent_shape = (1, LATENT_CHANNELS, h / 8, w / 8);
        let mut latents = Tensor::randn(0f32, 1f32, latent_shape, device)?.to_dtype(self.dtype)?;

        for i in (0..steps as usize).rev() {
            let timestep = Tensor::new(&[i as f32], device)?;

            let uncond_noise = self.unet.forward(&latents, &timestep, &uncond_embeddings)?;
            let cond_noise = self.unet.forward(&latents, &timestep, &cond_embeddings)?;

            // Classifier-Free Guidance : uncond + cfg * (cond - uncond)
            let noise_pred = (&uncond_noise + (&cond_noise - &uncond_noise)?.affine(cfg_scale, 0.0)?)?;

            latents = scheduler.step(&latents, &noise_pred, i)?;
        }

        Ok(self.vae.decode(&latents)?)
    }
}
