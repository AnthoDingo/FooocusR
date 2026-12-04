//! Paramètres des versions Stable Diffusion supportées.
use candle_transformers::models::stable_diffusion::{clip, StableDiffusionConfig};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdVersion {
    V1_5,
    V2_1,
    /// SDXL 1.0 base (deux text encoders : CLIP ViT-L + OpenCLIP bigG, contexte 2048).
    Xl,
    /// SDXL Turbo (même architecture que XL, 512px, 1-4 steps sans CFG).
    XlTurbo,
}

impl SdVersion {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "v1.5" | "v1_5" | "1.5" => Ok(Self::V1_5),
            "v2.1" | "v2_1" | "2.1" => Ok(Self::V2_1),
            "xl" | "sdxl" | "xl1.0" | "xl_1.0" => Ok(Self::Xl),
            "xl_turbo" | "xl-turbo" | "sdxl_turbo" | "turbo" => Ok(Self::XlTurbo),
            other => anyhow::bail!("Version SD inconnue '{}' (attendu: v1.5, v2.1, xl ou xl_turbo)", other),
        }
    }

    pub fn is_xl(self) -> bool {
        matches!(self, Self::Xl | Self::XlTurbo)
    }

    pub fn sd_config(self) -> StableDiffusionConfig {
        self.sd_config_sized(None, None)
    }

    /// Configuration pour une résolution donnée (multiple de 8 obligatoire).
    pub fn sd_config_sized(self, height: Option<usize>, width: Option<usize>) -> StableDiffusionConfig {
        match self {
            Self::V1_5 => StableDiffusionConfig::v1_5(None, height, width),
            Self::V2_1 => StableDiffusionConfig::v2_1(None, height, width),
            Self::Xl => StableDiffusionConfig::sdxl(None, height, width),
            Self::XlTurbo => StableDiffusionConfig::sdxl_turbo(None, height, width),
        }
    }

    pub fn clip_config(self) -> clip::Config {
        self.sd_config().clip
    }

    /// Configuration du second text encoder (OpenCLIP bigG) pour SDXL.
    pub fn clip2_config(self) -> Option<clip::Config> {
        self.sd_config().clip2
    }

    /// Dimension du contexte passé au UNet (concaténation des deux encoders pour XL).
    pub fn clip_embed_dim(self) -> usize {
        match self {
            Self::V1_5 => 768,
            Self::V2_1 => 1024,
            Self::Xl | Self::XlTurbo => 768 + 1280,
        }
    }

    /// Facteur d'échelle de l'espace latent du VAE.
    pub fn latent_scale(self) -> f64 {
        if self.is_xl() {
            0.13025
        } else {
            0.18215
        }
    }

    /// Résolution native (carrée) utilisée quand la configuration indique 0.
    pub fn default_resolution(self) -> usize {
        match self {
            Self::V1_5 | Self::XlTurbo => 512,
            Self::V2_1 => 768,
            Self::Xl => 1024,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xl_versions() {
        assert_eq!(SdVersion::parse("xl").unwrap(), SdVersion::Xl);
        assert_eq!(SdVersion::parse("XL_Turbo").unwrap(), SdVersion::XlTurbo);
        assert!(SdVersion::Xl.clip2_config().is_some());
        assert!(SdVersion::V1_5.clip2_config().is_none());
        assert_eq!(SdVersion::Xl.clip_embed_dim(), 2048);
        assert_eq!(SdVersion::Xl.default_resolution(), 1024);
    }
}
