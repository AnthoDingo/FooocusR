use crate::models::sd::SdVersion;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor, D};
use candle_transformers::models::stable_diffusion::{
    build_clip_transformer,
    clip::{ClipTextTransformer, Config as ClipConfig},
};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

const EOS_TOKEN: &str = "<|endoftext|>";

/// Un tokenizer + text encoder CLIP.
struct TextEncoder {
    tokenizer: Tokenizer,
    model: ClipTextTransformer,
    max_len: usize,
    pad_id: u32,
    /// Sortie de l'avant-dernière couche (sans layer norm finale) au lieu de la dernière.
    penultimate: bool,
}

impl TextEncoder {
    fn load(model_dir: &Path, config: &ClipConfig, penultimate: bool, device: &Device, dtype: DType) -> Result<Self> {
        let tok_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("Erreur lors du chargement du tokenizer {:?}: {}", tok_path, e))?;

        let pad_token = config.pad_with.clone().unwrap_or_else(|| EOS_TOKEN.to_string());
        let pad_id = *tokenizer
            .get_vocab(true)
            .get(&pad_token)
            .with_context(|| format!("Token de padding '{}' absent du tokenizer {:?}", pad_token, tok_path))?;

        let weights = model_dir.join("model.safetensors");
        let model = build_clip_transformer(config, &weights, device, dtype)
            .with_context(|| format!("Chargement des poids CLIP {:?}", weights))?;

        Ok(Self { tokenizer, model, max_len: config.max_position_embeddings, pad_id, penultimate })
    }

    fn encode(&self, prompt: &str, device: &Device) -> Result<Tensor> {
        let mut ids = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("Erreur d'encodage du prompt: {}", e))?
            .get_ids()
            .to_vec();
        if ids.len() > self.max_len {
            log::warn!("Prompt tronqué à {} tokens ({} fournis)", self.max_len, ids.len());
            ids.truncate(self.max_len);
        }
        ids.resize(self.max_len, self.pad_id);

        let input = Tensor::new(ids.as_slice(), device)?.unsqueeze(0)?;
        if self.penultimate {
            let (_, hidden) = self.model.forward_until_encoder_layer(&input, usize::MAX, -2)?;
            return Ok(hidden);
        }
        Ok(self.model.forward(&input)?)
    }
}

/// Text encoder(s) CLIP : ViT-L/14 pour SD 1.5, OpenCLIP ViT-H/14 pour SD 2.1,
/// ViT-L/14 + OpenCLIP ViT-bigG/14 (sorties concaténées, 768 + 1280 = 2048) pour SDXL.
pub struct CLIP {
    encoders: Vec<TextEncoder>,
    device: Device,
    pub hidden_dim: usize,
}

impl CLIP {
    /// `model_dir` doit contenir `tokenizer.json` et `model.safetensors`
    /// (poids du text encoder au format Hugging Face diffusers).
    /// Pour SDXL, le second encoder est lu dans le dossier voisin `clip2/`
    /// (même structure, tokenizer laion CLIP-ViT-bigG).
    pub fn new(model_dir: &Path, version: SdVersion, device: &Device, dtype: DType) -> Result<Self> {
        let clip2_dir = version.is_xl().then(|| sibling_clip2_dir(model_dir));
        Self::with_dirs(model_dir, clip2_dir.as_deref(), version, device, dtype)
    }

    /// Comme [`CLIP::new`] avec un dossier explicite pour le second encoder (SDXL).
    pub fn with_dirs(
        model_dir: &Path,
        clip2_dir: Option<&Path>,
        version: SdVersion,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        // SDXL a été entraîné sur l'avant-dernière couche des deux encoders (`hidden_states[-2]`
        // dans diffusers) ; SD 1.5 / 2.1 utilisent la dernière (après layer norm).
        let penultimate = version.is_xl();
        let mut encoders = vec![TextEncoder::load(model_dir, &version.clip_config(), penultimate, device, dtype)?];
        if let Some(config2) = version.clip2_config() {
            let dir2 = clip2_dir.context("SDXL nécessite un second text encoder (dossier clip2)")?;
            encoders.push(TextEncoder::load(dir2, &config2, penultimate, device, dtype)?);
        }
        Ok(Self { encoders, device: device.clone(), hidden_dim: version.clip_embed_dim() })
    }

    /// Transforme le prompt en embeddings [1, 77, hidden_dim].
    ///
    /// Pour SDXL, les hidden states de l'avant-dernière couche des deux encoders sont
    /// concaténés (comme diffusers). Le conditionnement additionnel de SDXL (pooled text
    /// embeds + time ids, `addition_embed_type = "text_time"`) n'est pas transmis : le
    /// `UNet2DConditionModel` de candle-transformers 0.11 ne l'implémente toujours pas
    /// (ni poids `add_embedding`, ni entrée correspondante dans `forward`).
    pub fn encode(&self, prompt: &str) -> Result<Tensor> {
        let outputs = self
            .encoders
            .iter()
            .map(|e| e.encode(prompt, &self.device))
            .collect::<Result<Vec<_>>>()?;
        if outputs.len() == 1 {
            return Ok(outputs.into_iter().next().unwrap());
        }
        Ok(Tensor::cat(&outputs, D::Minus1)?)
    }
}

fn sibling_clip2_dir(model_dir: &Path) -> PathBuf {
    model_dir.parent().map(|p| p.join("clip2")).unwrap_or_else(|| PathBuf::from("clip2"))
}
