use candle_core::{Tensor, Result};
use candle_nn::{Module, VarBuilder, linear};

pub struct AttentionBlock {
    pub q_proj: candle_nn::Linear,
    pub k_proj: candle_nn::Linear,
    pub v_proj: candle_nn::Linear,
    pub out_proj: candle_nn::Linear,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl AttentionBlock {
    pub fn new(dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let head_dim = dim / num_heads;
        
        let q_proj = candle_nn::linear(dim, dim, vb.pp("q_proj"))?;
        let k_proj = candle_nn::linear(dim, dim, vb.pp("k_proj"))?;
        let v_proj = candle_nn::linear(dim, dim, vb.pp("v_proj"))?;
        let out_proj = candle_nn::linear(dim, dim, vb.pp("out_proj"))?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            num_heads,
            head_dim,
        })
    }

    /// Calcule l'attention entre les Query et les Key/Value.
    pub fn forward(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        // x : [Batch, Seq_Len, Dim]
        // context : Option<[Batch, Seq_Len, Dim]> (pour la Cross-Attention)
        
        let q = self.q_proj.forward(x)?;
        
        let (k, v) = match context {
            Some(ctx) => {
                // Cross-Attention : Keys et Values viennent du contexte (CLIP)
                let k = self.k_proj.forward(ctx)?;
                let v = self.v_proj.forward(ctx)?;
                (k, v)
            },
            None => {
                // Self-Attention : Keys et Values viennent de l'entrée x
                let k = self.k_proj.forward(x)?;
                let v = self.v_proj.forward(x)?;
                (k, v)
            }
        };

        // Scaled Dot-Product Attention
        // Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
        let scale = (self.head_dim as f64).sqrt();
        
        // Use memory efficient attention if possible (simulated here for now, but structure for Flash Attention integration)
        let scores = (q.matmul(&k.transpose(1, 2)?)? / scale)?;
        let attn = candle_nn::ops::softmax(&scores, candle_core::D_1)?;
        let out = attn.matmul(&v)?;
        
        self.out_proj.forward(&out)
    }
}
