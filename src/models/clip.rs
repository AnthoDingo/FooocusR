use crate::models::sd::SdVersion;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_transformers::models::stable_diffusion::{build_clip_transformer, clip::ClipTextTransformer};
use std::path::Path;
use tokenizers::Tokenizer;

const EOS_TOKEN: &str = "<|endoftext|>";

/// Text encoder CLIP (ViT-L/14 pour SD 1.5, OpenCLIP ViT-H/14 pour SD 2.1).
pub struct CLIP {
    tokenizer: Tokenizer,
    model: ClipTextTransformer,
    max_len: usize,
    pad_id: u32,
    device: Device,
    pub hidden_dim: usize,
}

impl CLIP {
    /// `model_dir` doit contenir `tokenizer.json` et `model.safetensors`
    /// (poids du text encoder au format Hugging Face diffusers).
    pub fn new(model_dir: &Path, version: SdVersion, device: &Device, dtype: DType) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Erreur lors du chargement du tokenizer: {}", e))?;
        let config = version.clip_config();

        let pad_token = config.pad_with.clone().unwrap_or_else(|| EOS_TOKEN.to_string());
        let pad_id = *tokenizer
            .get_vocab(true)
            .get(&pad_token)
            .with_context(|| format!("Token de padding '{}' absent du tokenizer", pad_token))?;

        let weights = model_dir.join("model.safetensors");
        let model = build_clip_transformer(&config, &weights, device, dtype)
            .with_context(|| format!("Chargement des poids CLIP {:?}", weights))?;

        Ok(Self {
            tokenizer,
            model,
            max_len: config.max_position_embeddings,
            pad_id,
            device: device.clone(),
            hidden_dim: version.clip_embed_dim(),
        })
    }

    /// Transforme le prompt en embeddings [1, 77, hidden_dim].
    pub fn encode(&self, prompt: &str) -> Result<Tensor> {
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

        let input = Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?;
        Ok(self.model.forward(&input)?)
    }
}
