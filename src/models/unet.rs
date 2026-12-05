use crate::models::sd::SdVersion;
use candle_core::{DType, Device, Result, Tensor};
use candle_transformers::models::stable_diffusion::unet_2d::UNet2DConditionModel;
use std::path::Path;

/// UNet conditionné par le texte de Stable Diffusion (prédit le bruit).
pub struct UNet {
    model: UNet2DConditionModel,
}

impl UNet {
    pub fn new(weights: &Path, version: SdVersion, device: &Device, dtype: DType) -> Result<Self> {
        log::info!("Initializing UNet from {:?}...", weights);
        let model = version.sd_config().build_unet(weights, device, 4, false, dtype)?;
        Ok(Self { model })
    }

    /// x : latents [B, 4, h, w] ; context : embeddings CLIP [B, 77, dim].
    pub fn forward(&self, x: &Tensor, timestep: f64, context: &Tensor) -> Result<Tensor> {
        self.model.forward(x, timestep, context)
    }
}
