use crate::models::sd::SdVersion;
use candle_core::{DType, Device, Result, Tensor};
use candle_transformers::models::stable_diffusion::vae::AutoEncoderKL;
use std::path::Path;

/// Facteur d'échelle de l'espace latent de Stable Diffusion.
pub const LATENT_SCALE: f64 = 0.18215;

/// Auto-encodeur KL de Stable Diffusion (image <-> latents, facteur 8).
pub struct VAE {
    model: AutoEncoderKL,
}

impl VAE {
    pub fn new(weights: &Path, version: SdVersion, device: &Device, dtype: DType) -> Result<Self> {
        println!("Initializing VAE from {:?}...", weights);
        Ok(Self { model: version.sd_config().build_vae(weights, device, dtype)? })
    }

    /// Image [B, 3, H, W] dans [-1, 1] -> latents [B, 4, H/8, W/8] (mis à l'échelle).
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        self.model.encode(x)?.sample()? * LATENT_SCALE
    }

    /// Latents [B, 4, h, w] -> image [B, 3, 8h, 8w] en u8 (0..255).
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let img = self.model.decode(&(z / LATENT_SCALE)?)?;
        ((img.to_dtype(DType::F32)? / 2.)? + 0.5)?
            .clamp(0f32, 1f32)?
            .affine(255., 0.)?
            .to_dtype(DType::U8)
    }
}
