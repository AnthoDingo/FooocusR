//! Paramètres des versions Stable Diffusion supportées.
use candle_transformers::models::stable_diffusion::{clip, StableDiffusionConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdVersion {
    V1_5,
    V2_1,
}

impl SdVersion {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "v1.5" | "v1_5" | "1.5" => Ok(Self::V1_5),
            "v2.1" | "v2_1" | "2.1" => Ok(Self::V2_1),
            other => anyhow::bail!("Version SD inconnue '{}' (attendu: v1.5 ou v2.1)", other),
        }
    }

    pub fn sd_config(self) -> StableDiffusionConfig {
        self.sd_config_sized(None, None)
    }

    /// Configuration pour une résolution donnée (multiple de 8 obligatoire).
    pub fn sd_config_sized(self, height: Option<usize>, width: Option<usize>) -> StableDiffusionConfig {
        match self {
            Self::V1_5 => StableDiffusionConfig::v1_5(None, height, width),
            Self::V2_1 => StableDiffusionConfig::v2_1(None, height, width),
        }
    }

    pub fn clip_config(self) -> clip::Config {
        self.sd_config().clip
    }

    /// Dimension des embeddings en sortie du text encoder CLIP.
    pub fn clip_embed_dim(self) -> usize {
        match self {
            Self::V1_5 => 768,
            Self::V2_1 => 1024,
        }
    }
}
