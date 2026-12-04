use candle_core::{Result, Tensor, D};
use candle_nn::{Linear, Module, VarBuilder};

pub struct AttentionBlock {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl AttentionBlock {
    /// `context_dim` : dimension des embeddings texte (cross-attention).
    pub fn new(dim: usize, context_dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let head_dim = dim / num_heads;
        Ok(Self {
            q_proj: candle_nn::linear(dim, dim, vb.pp("q_proj"))?,
            k_proj: candle_nn::linear(context_dim, dim, vb.pp("k_proj"))?,
            v_proj: candle_nn::linear(context_dim, dim, vb.pp("v_proj"))?,
            out_proj: candle_nn::linear(dim, dim, vb.pp("out_proj"))?,
            num_heads,
            head_dim,
        })
    }

    /// x : [B, C, H, W] (carte de features) ou [B, Seq, Dim].
    /// context : Option<[B, Seq, Dim]> pour la cross-attention.
    pub fn forward(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        let spatial = x.dims4().ok();
        let seq = match spatial {
            // [B, C, H, W] -> [B, H*W, C]
            Some((b, c, h, w)) => x.reshape((b, c, h * w))?.transpose(1, 2)?.contiguous()?,
            None => x.clone(),
        };

        let q = self.q_proj.forward(&seq)?;
        let kv_src = match context {
            Some(ctx) => ctx,
            None => candle_core::bail!("AttentionBlock: contexte requis (cross-attention)"),
        };
        let k = self.k_proj.forward(kv_src)?;
        let v = self.v_proj.forward(kv_src)?;

        // Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        let scale = (self.head_dim as f64).sqrt();
        let scores = (q.matmul(&k.t()?.contiguous()?)? / scale)?;
        let attn = candle_nn::ops::softmax(&scores, D::Minus1)?;
        let out = self.out_proj.forward(&attn.matmul(&v)?)?;

        match spatial {
            Some((b, c, h, w)) => out.transpose(1, 2)?.contiguous()?.reshape((b, c, h, w)),
            None => Ok(out),
        }
    }
}
