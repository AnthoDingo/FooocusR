use candle_core::{Tensor, Result};
use candle_nn::{Module, VarBuilder, Conv2d, Linear};
use crate::models::traits::ContextualModule;

pub struct MiddleBlock {
    pub conv1: Conv2d,
    pub conv2: Conv2d,
    pub attention: crate::models::attention::AttentionBlock,
}

impl ContextualModule for MiddleBlock {
    fn forward(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor> {
        let h = self.conv1.forward(x)?;
        let h = self.conv2.forward(&h)?;
        let h = self.attention.forward(&h, context)?;
        Ok(h)
    }
}

impl MiddleBlock {
    pub fn new(vb: VarBuilder, dim: usize) -> Result<Self> {
        let conv1 = candle_nn::conv2d(dim, dim, 3, Default::default(), vb.pp("conv1"))?;
        let conv2 = candle_nn::conv2d(dim, dim, 3, Default::default(), vb.pp("conv2"))?;
        let attention = crate::models::attention::AttentionBlock::new(dim, 8, vb.pp("attention"))?;

        Ok(Self {
            conv1,
            conv2,
            attention,
        })
    }
}
