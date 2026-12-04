use candle_core::{Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, GroupNorm, Module, VarBuilder};

pub struct ConvBlock {
    pub conv: Conv2d,
    pub norm: GroupNorm,
    pub activation: candle_nn::Activation,
}

impl ConvBlock {
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize, groups: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig { padding: kernel_size / 2, ..Default::default() };
        Ok(Self {
            conv: candle_nn::conv2d(in_channels, out_channels, kernel_size, cfg, vb.pp("conv"))?,
            norm: candle_nn::group_norm(groups, out_channels, 1e-5, vb.pp("norm"))?,
            activation: candle_nn::Activation::Relu,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.conv.forward(x)?;
        let h = self.norm.forward(&h)?;
        self.activation.forward(&h)
    }
}
