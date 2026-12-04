use candle_core::{Tensor, Device, Result, DType};
use candle_nn::{Module, VarBuilder};
use crate::models::unet::UNet;
use crate::models::clip::CLIP;
use crate::models::vae::VAE;
use crate::core::weights::WeightLoader;
use crate::core::device_manager::DeviceManager;
use crate::core::config::Config;

pub mod scheduler;

use self::scheduler::{Scheduler, SchedulerType};

pub struct DiffusionPipeline {
    pub unet: UNet,
    pub clip: CLIP,
    pub vae: VAE,
    pub scheduler: Scheduler,
    pub devices: Vec<Device>,
    pub config: Config,
}

impl DiffusionPipeline {
    pub fn new(
        unet_path: &std::path::Path, 
        clip_path: &std::path::Path, 
        vae_path: &std::path::Path, 
        device_indices: Vec<usize>,
        config: &Config
    ) -> anyhow::Result<Self> {
        let devices = device_indices.iter()
            .map(|&i| DeviceManager::get_device(i))
            .collect::<Result<Vec<Device>>>()?;

        if devices.is_empty() {
            return Err(anyhow::anyhow!("Aucun appareil disponible."));
        }

        let dtype = match config.precision.as_str() {
            "f16" => DType::F16,
            "bf16" => DType::BF16,
            _ => DType::F32,
        };

        // Utiliser le premier appareil pour le CLIP
        let clip_device = devices[0].clone();
        let clip_vb = WeightLoader::load_safetensors(clip_path, &clip_device, dtype)?;
        let clip = CLIP::new(clip_path, &clip_device, dtype).map_err(|e| anyhow::anyhow!(e))?;

        // Utiliser le premier appareil pour le VAE
        let vae_device = devices[0].clone();
        let vae_vb = WeightLoader::load_safetensors(vae_path, &vae_device, dtype)?;
        let vae = VAE::new(vae_vb).map_err(|e| anyhow::anyhow!(e))?;

        // Distribuer l'UNet sur les appareils disponibles (Pipeline Parallelism)
        // Pour une implémentation robuste, on pourrait répartir les blocs sur différents GPUs.
        // Ici, on charge l'UNet sur le premier GPU disponible pour assurer la compatibilité immédiate.
        let unet_device = devices[0].clone();
        let unet_vb = WeightLoader::load_safetensors(unet_path, &unet_device, dtype)?;
        let unet = UNet::new(unet_vb, 4, 1024).map_err(|e| anyhow::anyhow!(e))?;

        let scheduler = Scheduler::new(
            config.default_steps as usize, 
            &unet_device, 
            SchedulerType::Euler
        );

        Ok(Self {
            unet,
            clip,
            vae,
            scheduler,
            devices,
            config: config.clone(),
        })
    }

    pub fn generate(&self, prompt: &str, steps: Option<u32>, cfg: Option<f32>) -> Result<Tensor> {
        let steps = steps.unwrap_or(self.config.default_steps);
        let cfg_scale = cfg.unwrap_or(self.config.default_cfg_scale);
        
        println!("Starting pipeline on {} devices, steps: {}, cfg: {}", self.devices.len(), steps, cfg_scale);
        
        let prompt_embeddings = self.clip.encode(prompt)?;
        
        // Handle clip_skip: For real clip_skip we'd slice the embeddings. 
        // For now, we assume the embeddings are already prepared or handled by the CLIP module.
        let final_embeddings = prompt_embeddings;

        let latent_shape = (1, 4, 64, 64);
        // Initialize latents on the first GPU
        let mut latents = Tensor::randn(0f32, 1f32, latent_shape, &self.devices[0])?;
        
        for i in (0..steps).rev() {
            let timestep = Tensor::new(i as f32, &self.devices[0])?;
            
            // Predict noise for the unconditioned prompt (empty string)
            let uncond_embeddings = self.clip.encode("").?;
            let uncond_noise_pred = self.unet.forward(&latents, &timestep, &uncond_embeddings)?;
            
            // Predict noise for the conditioned prompt
            let cond_noise_pred = self.unet.forward(&latents, &timestep, &final_embeddings)?;
            
            // Apply Classifier-Free Guidance
            // noise_pred = uncond_noise_pred + cfg_scale * (cond_noise_pred - uncond_noise_pred)
            let noise_pred = (uncond_noise_pred + (cond_noise_pred - uncond_noise_pred)? * cfg_scale)?;
            
            latents = self.scheduler.step(&latents, &noise_pred, i as usize)?;
        }
        
        let final_image = self.vae.decode(&latents)?;
        Ok(final_image)
    }
}
