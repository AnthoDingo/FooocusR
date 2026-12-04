use candle_core::{Tensor, Result};
use candle_nn::{Module, VarBuilder, Conv2d, GroupNorm};

pub struct ConvBlock {
    pub conv: Conv2d,
    pub norm: GroupNorm,
    pub activation: candle_nn::Activation,
}

impl ConvBlock {
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize, groups: usize, vb: VarBuilder) -> Result<Self> {
        let conv = candle_nn::conv2d(in_channels, out_channels, kernel_size, Default::default(), vb.pp("conv"))?;
        let norm = GroupNorm::new(groups, out_channels, 1e-1, vb.pp("norm"))?;
        
        Ok(Self {
            conv,
            norm,
            activation: candle_nn::Activation::Relu,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv.forward(x)?;
        let h = self.norm.forward(&h)?;
        Ok(self.activation.forward(&h)?)
    }
}
