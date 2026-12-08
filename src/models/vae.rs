use crate::models::sd::SdVersion;
use candle_core::{DType, Device, Result, Tensor};
use candle_transformers::models::stable_diffusion::vae::AutoEncoderKL;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Auto-encodeur KL de Stable Diffusion (image <-> latents, facteur 8).
///
/// Le VAE tourne dans la précision du pipeline (f16 sur GPU), ce qui divise par deux la
/// mémoire du décodage d'une image SDXL. Le VAE SDXL d'origine déborde en f16 (NaN) :
/// les poids `madebyollin/sdxl-vae-fp16-fix` l'évitent. Si un décodage produit malgré
/// tout des NaN, il est refait en f32 (poids rechargés une fois, à la demande).
pub struct VAE {
    model: AutoEncoderKL,
    scale: f64,
    dtype: DType,
    weights: PathBuf,
    version: SdVersion,
    device: Device,
    f32_model: OnceLock<AutoEncoderKL>,
}

impl VAE {
    pub fn new(weights: &Path, version: SdVersion, device: &Device, dtype: DType) -> Result<Self> {
        log::info!("Initializing VAE from {:?}...", weights);
        let model = version.sd_config().build_vae(weights, device, dtype)?;
        Ok(Self {
            model,
            scale: version.latent_scale(),
            dtype,
            weights: weights.to_path_buf(),
            version,
            device: device.clone(),
            f32_model: OnceLock::new(),
        })
    }

    /// Image [B, 3, H, W] dans [-1, 1] -> latents [B, 4, H/8, W/8] (mis à l'échelle).
    #[allow(dead_code)]
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        self.model.encode(&x.to_dtype(self.dtype)?)?.sample()? * self.scale
    }

    /// Latents [B, 4, h, w] -> image [B, 3, 8h, 8w] en u8 (0..255).
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let z = (z.to_dtype(DType::F32)? / self.scale)?;
        let mut img = self.model.decode(&z.to_dtype(self.dtype)?)?.to_dtype(DType::F32)?;
        if self.dtype != DType::F32 && has_nan(&img)? {
            log::warn!(
                "VAE produced NaN in {:?}; decoding again in f32 (use the sdxl-vae-fp16-fix weights to avoid this)",
                self.dtype
            );
            let m = match self.f32_model.get() {
                Some(m) => m,
                None => {
                    let m = self.version.sd_config().build_vae(&self.weights, &self.device, DType::F32)?;
                    self.f32_model.get_or_init(|| m)
                }
            };
            img = m.decode(&z)?;
        }
        ((img / 2.)? + 0.5)?.clamp(0f32, 1f32)?.affine(255., 0.)?.to_dtype(DType::U8)
    }
}

fn has_nan(t: &Tensor) -> Result<bool> {
    // NaN != NaN : la somme est NaN dès qu'un élément l'est.
    let s = t.sum_all()?.to_scalar::<f32>()?;
    Ok(s.is_nan())
}
