use crate::models::attention::AttentionBlock;
use crate::models::traits::ContextualModule;
use candle_core::{Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};

pub struct MiddleBlock {
    pub conv1: Conv2d,
    pub conv2: Conv2d,
    pub attention: AttentionBlock,
}

impl ContextualModule for MiddleBlock {
    fn forward(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        let h = self.conv1.forward(x)?;
        let h = self.conv2.forward(&h)?;
        self.attention.forward(&h, context)
    }
}

impl MiddleBlock {
    pub fn new(vb: VarBuilder, dim: usize, context_dim: usize) -> Result<Self> {
        let cfg = Conv2dConfig { padding: 1, ..Default::default() };
        Ok(Self {
            conv1: candle_nn::conv2d(dim, dim, 3, cfg, vb.pp("conv1"))?,
            conv2: candle_nn::conv2d(dim, dim, 3, cfg, vb.pp("conv2"))?,
            attention: AttentionBlock::new(dim, context_dim, 8, vb.pp("attention"))?,
        })
    }
}
