use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use tokenizers::Tokenizer;

pub struct CLIP {
    tokenizer: Tokenizer,
    device: Device,
    dtype: DType,
    pub hidden_dim: usize,
}

impl CLIP {
    /// `model_dir` doit contenir `tokenizer.json`.
    pub fn new(model_dir: &std::path::Path, device: &Device, dtype: DType, hidden_dim: usize) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Erreur lors du chargement du tokenizer: {}", e))?;
        Ok(Self { tokenizer, device: device.clone(), dtype, hidden_dim })
    }

    /// Transforme le prompt en embeddings [1, n_tokens, hidden_dim].
    pub fn encode(&self, prompt: &str) -> Result<Tensor> {
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("Erreur d'encodage du prompt: {}", e))?;
        let n_tokens = encoding.len().max(1);
        println!("Success: Prompt encoded into {} tokens.", n_tokens);

        // TODO: passer les tokens dans le transformer CLIP. En attendant,
        // on renvoie des embeddings nuls de la bonne forme.
        Ok(Tensor::zeros((1, n_tokens, self.hidden_dim), self.dtype, &self.device)?)
    }
}
