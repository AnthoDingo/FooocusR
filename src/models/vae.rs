use crate::models::sd::SdVersion;
use candle_core::{DType, Device, Result, Tensor};
use candle_transformers::models::stable_diffusion::vae::AutoEncoderKL;
use std::path::Path;

/// Auto-encodeur KL de Stable Diffusion (image <-> latents, facteur 8).
///
/// Pour SDXL, le VAE tourne toujours en f32 : le VAE SDXL original produit des NaN en f16.
/// Les latents sont convertis en entrée/sortie. Les poids `madebyollin/sdxl-vae-fp16-fix`
/// sont recommandés (mêmes latents, numériquement stables).
pub struct VAE {
    model: AutoEncoderKL,
    scale: f64,
    dtype: DType,
}

impl VAE {
    pub fn new(weights: &Path, version: SdVersion, device: &Device, dtype: DType) -> Result<Self> {
        log::info!("Initializing VAE from {:?}...", weights);
        let dtype = if version.is_xl() { DType::F32 } else { dtype };
        let model = version.sd_config().build_vae(weights, device, dtype)?;
        Ok(Self { model, scale: version.latent_scale(), dtype })
    }

    /// Image [B, 3, H, W] dans [-1, 1] -> latents [B, 4, H/8, W/8] (mis à l'échelle).
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        self.model.encode(&x.to_dtype(self.dtype)?)?.sample()? * self.scale
    }

    /// Latents [B, 4, h, w] -> image [B, 3, 8h, 8w] en u8 (0..255).
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let img = self.model.decode(&(z.to_dtype(self.dtype)? / self.scale)?)?;
        ((img.to_dtype(DType::F32)? / 2.)? + 0.5)?
            .clamp(0f32, 1f32)?
            .affine(255., 0.)?
            .to_dtype(DType::U8)
    }
}
