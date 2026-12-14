//! Paramètres des versions Stable Diffusion supportées.
use crate::models::samplers::{KSampler, Method};
use candle_transformers::models::stable_diffusion::{
    ddim::DDIMSchedulerConfig,
    schedulers::{PredictionType, Scheduler, SchedulerConfig, TimestepSpacing},
    unet_2d::{BlockConfig, UNet2DConditionModelConfig},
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
    /// DPM++ 2M SDE (stochastique, bruit à graine fixe) avec sigmas de Karras : le
    /// sampler par défaut de Fooocus.
    DpmPp2MSdeKarras,
}

impl SchedulerKind {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "ddim" => Ok(Self::Ddim),
            "euler_a" | "euler_ancestral" | "euler_ancestral_discrete" => Ok(Self::EulerA),
            "dpmpp_2m_karras" | "dpm++_2m_karras" | "dpmpp_2m" | "dpm++_2m" => Ok(Self::DpmPp2MKarras),
            "dpmpp_2m_sde_karras" | "dpm++_2m_sde_karras" | "dpmpp_2m_sde" | "dpm++_2m_sde" | "dpmpp_2m_sde_gpu" => {
                Ok(Self::DpmPp2MSdeKarras)
            }
            other => anyhow::bail!(
                "Scheduler inconnu '{}' (attendu: dpmpp_2m_sde_karras, dpmpp_2m_karras, euler_a ou ddim)",
                other
            ),
        }
    }
}

/// Réglages par défaut recommandés pour une version.
#[derive(Debug, Clone, Copy)]
pub struct Recommended {
    pub steps: u32,
    pub cfg: f32,
    pub scheduler: &'static str,
    pub width: u32,
    pub height: u32,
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
            SchedulerKind::DpmPp2MSdeKarras => {
                Box::new(KSampler::karras(Method::DpmPp2MSde, steps, prediction_type, seed))
            }
        };
        Ok(s)
    }

    /// Configuration du UNet (identique à `StableDiffusionConfig` de candle, dont le
    /// champ est privé).
    pub fn unet_config(self) -> UNet2DConditionModelConfig {
        let bc = |out_channels, use_cross_attn, attention_head_dim| BlockConfig { out_channels, use_cross_attn, attention_head_dim };
        let (blocks, cross_attention_dim, use_linear_projection) = match self {
            Self::V1_5 => (vec![bc(320, Some(1), 8), bc(640, Some(1), 8), bc(1280, Some(1), 8), bc(1280, None, 8)], 768, false),
            Self::V2_1 => (vec![bc(320, Some(1), 5), bc(640, Some(1), 10), bc(1280, Some(1), 20), bc(1280, None, 20)], 1024, true),
            Self::Xl | Self::XlTurbo => (vec![bc(320, None, 5), bc(640, Some(2), 10), bc(1280, Some(10), 20)], 2048, true),
        };
        UNet2DConditionModelConfig {
            blocks,
            center_input_sample: false,
            cross_attention_dim,
            downsample_padding: 1,
            flip_sin_to_cos: true,
            freq_shift: 0.,
            layers_per_block: 2,
            mid_block_scale_factor: 1.,
            norm_eps: 1e-5,
            norm_num_groups: 32,
            sliced_attention_size: None,
            use_linear_projection,
        }
    }

    pub fn clip_config(self) -> crate::models::clip_model::Config {
        use crate::models::clip_model::Config;
        match self {
            Self::V1_5 => Config::v1_5(),
            Self::V2_1 => Config::v2_1(),
            Self::Xl | Self::XlTurbo => Config::sdxl(),
        }
    }

    /// Configuration du second text encoder (OpenCLIP bigG) pour SDXL.
    pub fn clip2_config(self) -> Option<crate::models::clip_model::Config> {
        self.is_xl().then(crate::models::clip_model::Config::sdxl2)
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

    /// Réglages recommandés (utilisés quand la configuration indique 0 / "auto").
    /// SDXL : ceux de Fooocus (30 steps, CFG 4, DPM++ 2M SDE Karras, 1152×896).
    pub fn recommended(self) -> Recommended {
        match self {
            Self::V1_5 => Recommended { steps: 25, cfg: 7.0, scheduler: "dpmpp_2m_karras", width: 512, height: 512 },
            Self::V2_1 => Recommended { steps: 25, cfg: 7.0, scheduler: "dpmpp_2m_karras", width: 768, height: 768 },
            Self::Xl => Recommended { steps: 30, cfg: 4.0, scheduler: "dpmpp_2m_sde_karras", width: 1152, height: 896 },
            Self::XlTurbo => Recommended { steps: 4, cfg: 1.0, scheduler: "euler_a", width: 512, height: 512 },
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
            for k in [SchedulerKind::Ddim, SchedulerKind::EulerA, SchedulerKind::DpmPp2MKarras, SchedulerKind::DpmPp2MSdeKarras] {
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
