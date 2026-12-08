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
    eos_id: u32,
    /// Projection du token EOS (`text_projection`, encodeur OpenCLIP de SDXL) : donne
    /// l'embedding « poolé » attendu par le conditionnement additionnel du UNet SDXL.
    projection: Option<Tensor>,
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

        let eos_id = *tokenizer
            .get_vocab(true)
            .get(EOS_TOKEN)
            .with_context(|| format!("Token '{}' absent du tokenizer {:?}", EOS_TOKEN, tok_path))?;

        let weights = model_dir.join("model.safetensors");
        let model = build_clip_transformer(config, &weights, device, dtype)
            .with_context(|| format!("Chargement des poids CLIP {:?}", weights))?;
        let vb = unsafe { candle_nn::VarBuilder::from_mmaped_safetensors(&[&weights], dtype, device)? };
        let projection = if vb.contains_tensor("text_projection.weight") {
            Some(vb.get_unchecked("text_projection.weight")?)
        } else {
            None
        };

        Ok(Self { tokenizer, model, max_len: config.max_position_embeddings, pad_id, penultimate, eos_id, projection })
    }

    /// Renvoie (hidden states [1, 77, dim], embedding poolé [1, proj] si projection).
    fn encode(&self, prompt: &str, device: &Device) -> Result<(Tensor, Option<Tensor>)> {
        let mut ids = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("Erreur d'encodage du prompt: {}", e))?
            .get_ids()
            .to_vec();
        if ids.len() > self.max_len {
            log::warn!("Prompt tronqué à {} tokens ({} fournis)", self.max_len, ids.len());
            ids.truncate(self.max_len);
            if let Some(last) = ids.last_mut() {
                *last = self.eos_id;
            }
        }
        let eos_pos = ids.iter().position(|&t| t == self.eos_id).unwrap_or(ids.len() - 1);
        ids.resize(self.max_len, self.pad_id);

        let input = Tensor::new(ids.as_slice(), device)?.unsqueeze(0)?;
        let (last, hidden) = if self.penultimate {
            let (last, hidden) = self.model.forward_until_encoder_layer(&input, usize::MAX, -2)?;
            (last, hidden)
        } else {
            let out = self.model.forward(&input)?;
            (out.clone(), out)
        };
        let pooled = match &self.projection {
            // pooled = LN(final)[eos] @ text_projection^T
            Some(p) => Some(last.narrow(1, eos_pos, 1)?.squeeze(1)?.matmul(&p.t()?)?),
            None => None,
        };
        Ok((hidden, pooled))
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
    /// concaténés (comme diffusers).
    pub fn encode(&self, prompt: &str) -> Result<Tensor> {
        Ok(self.encode_with_pooled(prompt)?.0)
    }

    /// Comme [`CLIP::encode`], avec l'embedding poolé du dernier encodeur qui en a un
    /// (SDXL : OpenCLIP bigG, [1, 1280]).
    pub fn encode_with_pooled(&self, prompt: &str) -> Result<(Tensor, Option<Tensor>)> {
        let mut hidden = Vec::new();
        let mut pooled = None;
        for e in &self.encoders {
            let (h, p) = e.encode(prompt, &self.device)?;
            hidden.push(h);
            if p.is_some() {
                pooled = p;
            }
        }
        let hidden = if hidden.len() == 1 { hidden.pop().unwrap() } else { Tensor::cat(&hidden, D::Minus1)? };
        Ok((hidden, pooled))
    }
}

fn sibling_clip2_dir(model_dir: &Path) -> PathBuf {
    model_dir.parent().map(|p| p.join("clip2")).unwrap_or_else(|| PathBuf::from("clip2"))
}
