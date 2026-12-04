use candle_core::{Tensor, Result};
use candle_nn::{Module, VarBuilder, Conv2d, GroupNorm};
use crate::models::traits::ContextualModule;

pub struct DownsamplingBlock {
    pub conv: Conv2d,
    pub norm: GroupNorm,
    pub attention: crate::models::attention::AttentionBlock,
}

impl ContextualModule for DownsamplingBlock {
    fn forward(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        let h = self.conv.forward(x)?;
        let h = self.norm.forward(&h)?;
        let h = self.attention.forward(&h, context)?;
        Ok(h)
    }
}

impl DownsamplingBlock {
    pub fn new(dim: usize, num_heads: usize, vb: VarBuilder) -> Result<Self> {
        let conv = candle_nn::conv2d(dim, dim, 3, Default::default(), vb.pp("conv"))?;
        let norm = GroupNorm::new(32, dim, 1e-1, vb.pp("norm"))?;
        let attention = crate::models::attention::AttentionBlock::new(dim, num_heads, vb.pp("attention"))?;

        Ok(Self {
            conv,
            norm,
            attention,
        })
    }
}
