use crate::models::sd::SdVersion;
use crate::models::unet_2d_xl::UNet2DConditionModel;
use candle_core::{DType, Device, Result, Tensor};
use std::path::{Path, PathBuf};

/// Fichiers de poids du UNet dans `models_dir` : `unet.safetensors`, ou des morceaux
/// `unet-00001.safetensors`, `unet-00002.safetensors`… (un gros UNet SDXL découpé
/// pour rester sous la limite de taille des téléchargements). Vide si aucun.
pub fn unet_files(models_dir: &Path) -> Vec<PathBuf> {
    let single = models_dir.join("unet.safetensors");
    if single.is_file() {
        return vec![single];
    }
    let mut shards: Vec<PathBuf> = std::fs::read_dir(models_dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    name.starts_with("unet-") && name.ends_with(".safetensors")
                })
                .collect()
        })
        .unwrap_or_default();
    shards.sort();
    shards
}

/// UNet conditionné par le texte de Stable Diffusion (prédit le bruit).
pub struct UNet {
    model: UNet2DConditionModel,
}

impl UNet {
    /// `second` : un autre GPU qui porte une partie des poids (SDXL sur des cartes de 8 Go).
    pub fn new(files: &[PathBuf], version: SdVersion, device: &Device, second: Option<&Device>, dtype: DType) -> Result<Self> {
        log::info!("Initializing UNet from {:?}...", files);
        if files.is_empty() {
            candle_core::bail!("no UNet weights (unet.safetensors or unet-*.safetensors)");
        }
        let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(files, dtype, device)? };
        let vb2 = match second {
            Some(d) => {
                log::info!("UNet split over {:?} + {:?}", device, d);
                Some(unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(files, dtype, d)? })
            }
            None => None,
        };
        let model = UNet2DConditionModel::new(vb, vb2, 4, 4, false, version.unet_config())?;
        Ok(Self { model })
    }

    /// x : latents [B, 4, h, w] ; context : embeddings CLIP [B, 77, dim] ;
    /// added (SDXL) : embeddings poolés [B, 1280] et time ids [B, 6].
    pub fn forward(&self, x: &Tensor, timestep: f64, context: &Tensor, added: Option<(&Tensor, &Tensor)>) -> Result<Tensor> {
        self.model.forward(x, timestep, context, added)
    }
}
