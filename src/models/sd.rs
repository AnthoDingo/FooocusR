//! Paramètres des versions Stable Diffusion supportées.
use crate::models::samplers::{KSampler, Method};
use candle_transformers::models::stable_diffusion::{
    clip,
    ddim::DDIMSchedulerConfig,
    schedulers::{PredictionType, Scheduler, SchedulerConfig, TimestepSpacing},
    StableDiffusionConfig,
};

/// Échantillonneurs disponibles.
///
/// - `Ddim` : scheduler DDIM de candle-transformers (déterministe).
/// - `EulerA` : Euler ancestral (stochastique). Implémenté dans [`crate::models::samplers`]
///   car celui de candle tire son bruit du RNG de l'appareil, que `Device::set_seed` ne
///   permet toujours pas d'initialiser sur CPU (candle 0.11) : ici le bruit vient d'un RNG
///   initialisé avec la graine de la requête, donc même graine => même image.
/// - `DpmPp2MKarras` : DPM++ 2M avec sigmas de Karras (déterministe, défaut). C'est la
///   variante non-SDE du défaut de Fooocus (DPM++ 2M SDE Karras), qu'aucune version de
///   candle ne fournit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchedulerKind {
    Ddim,
    EulerA,
    DpmPp2MKarras,
}

impl SchedulerKind {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "ddim" => Ok(Self::Ddim),
            "euler_a" | "euler_ancestral" | "euler_ancestral_discrete" => Ok(Self::EulerA),
            "dpmpp_2m_karras" | "dpm++_2m_karras" | "dpmpp_2m" | "dpm++_2m" => Ok(Self::DpmPp2MKarras),
            other => anyhow::bail!("Scheduler inconnu '{}' (attendu: dpmpp_2m_karras, euler_a ou ddim)", other),
        }
    }
}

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

    /// Type de prédiction du UNet (identique à celui que candle passe à DDIM
    /// dans `StableDiffusionConfig::v1_5` / `v2_1`).
    pub fn prediction_type(self) -> PredictionType {
        match self {
            Self::V1_5 | Self::Xl | Self::XlTurbo => PredictionType::Epsilon,
            Self::V2_1 => PredictionType::VPrediction,
        }
    }

    /// Construit le scheduler demandé en conservant le type de prédiction et le
    /// beta schedule (scaled_linear 0.00085..0.012, comme les `Default` de candle).
    /// `seed` initialise le bruit des échantillonneurs stochastiques (Euler ancestral).
    pub fn build_scheduler(self, kind: SchedulerKind, steps: usize, seed: u64) -> anyhow::Result<Box<dyn Scheduler>> {
        let prediction_type = self.prediction_type();
        // SDXL Turbo est distillé pour un espacement "trailing" (1 à 4 étapes).
        let timestep_spacing = match self {
            Self::XlTurbo => TimestepSpacing::Trailing,
            _ => TimestepSpacing::default(),
        };
        let s = match kind {
            SchedulerKind::Ddim => {
                DDIMSchedulerConfig { prediction_type, timestep_spacing, ..Default::default() }.build(steps)?
            }
            SchedulerKind::EulerA => {
                Box::new(KSampler::spaced(Method::EulerAncestral, steps, timestep_spacing, prediction_type, seed))
            }
            SchedulerKind::DpmPp2MKarras => Box::new(KSampler::karras(Method::DpmPp2M, steps, prediction_type, seed)),
        };
        Ok(s)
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
    fn parses_scheduler_kinds() {
        assert_eq!(SchedulerKind::parse("DDIM").unwrap(), SchedulerKind::Ddim);
        assert_eq!(SchedulerKind::parse("euler-a").unwrap(), SchedulerKind::EulerA);
        assert_eq!(SchedulerKind::parse("dpmpp_2m_karras").unwrap(), SchedulerKind::DpmPp2MKarras);
        assert_eq!(SchedulerKind::parse("DPM++-2M").unwrap(), SchedulerKind::DpmPp2MKarras);
        assert!(SchedulerKind::parse("dpmpp").is_err());
    }

    #[test]
    fn builds_all_schedulers() {
        for v in [SdVersion::V1_5, SdVersion::V2_1, SdVersion::Xl, SdVersion::XlTurbo] {
            for k in [SchedulerKind::Ddim, SchedulerKind::EulerA, SchedulerKind::DpmPp2MKarras] {
                let s = v.build_scheduler(k, 10, 0).unwrap();
                assert_eq!(s.timesteps().len(), 10);
            }
        }
    }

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
