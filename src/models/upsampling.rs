use crate::models::attention::AttentionBlock;
use crate::models::traits::ContextualModule;
use candle_core::{Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, GroupNorm, Module, VarBuilder};

pub struct UpsamplingBlock {
    pub conv: Conv2d,
    pub norm: GroupNorm,
    pub attention: AttentionBlock,
}

impl ContextualModule for UpsamplingBlock {
    fn forward(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        // Double la résolution avant la convolution
        let (_, _, h, w) = x.dims4()?;
        let x = x.upsample_nearest2d(h * 2, w * 2)?;
        let h = self.conv.forward(&x)?;
        let h = self.norm.forward(&h)?;
        self.attention.forward(&h, context)
    }
}

impl UpsamplingBlock {
    pub fn new(dim: usize, context_dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig { padding: 1, ..Default::default() };
        Ok(Self {
            conv: candle_nn::conv2d(dim, dim, 3, cfg, vb.pp("conv"))?,
            norm: candle_nn::group_norm(32, dim, 1e-5, vb.pp("norm"))?,
            attention: AttentionBlock::new(dim, context_dim, num_heads, vb.pp("attention"))?,
        })
    }
}
