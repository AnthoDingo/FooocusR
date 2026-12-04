pub mod unet;
pub mod clip;
pub mod vae;
pub mod attention;
pub mod mid_block;
pub mod downsampling;
pub mod upsampling;
pub mod time_embedding;
pub mod conv_block;
pub mod device_manager;
pub mod traits;

pub struct ModelContext {
    pub unet: unet::UNet,
    pub clip: clip::CLIP,
    pub vae: vae::VAE,
}
