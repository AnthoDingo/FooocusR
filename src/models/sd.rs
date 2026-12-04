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
        match self {
            Self::V1_5 => StableDiffusionConfig::v1_5(None, None, None),
            Self::V2_1 => StableDiffusionConfig::v2_1(None, None, None),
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
