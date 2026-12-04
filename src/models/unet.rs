use crate::models::downsampling::DownsamplingBlock;
use crate::models::mid_block::MiddleBlock;
use crate::models::time_embedding::TimeEmbedding;
use crate::models::traits::ContextualModule;
use crate::models::upsampling::UpsamplingBlock;
use candle_core::{Device, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, Module, VarBuilder};

const NUM_LEVELS: usize = 4;

pub struct UNet {
    pub input_channels: usize,
    pub hidden_dim: usize,
    pub conv_in: Conv2d,
    pub time_embedding: TimeEmbedding,
    pub down_blocks: Vec<Box<dyn ContextualModule>>,
    pub mid_block: Box<dyn ContextualModule>,
    pub up_blocks: Vec<Box<dyn ContextualModule>>,
    pub conv_out: Conv2d,
    pub devices: Vec<Device>,
}

impl UNet {
    /// `vbs` : un VarBuilder par appareil (mêmes poids), utilisé pour répartir
    /// les blocs sur plusieurs GPUs.
    pub fn new(vbs: &[VarBuilder], input_channels: usize, hidden_dim: usize, context_dim: usize) -> Result<Self> {
        if vbs.is_empty() {
            candle_core::bail!("UNet::new: aucun VarBuilder fourni");
        }
        println!("Initializing UNet on {} device(s)...", vbs.len());
        let n = vbs.len();
        let pad = Conv2dConfig { padding: 1, ..Default::default() };

        let conv_in = candle_nn::conv2d(input_channels, hidden_dim, 3, pad, vbs[0].pp("conv_in"))?;
        let time_embedding = TimeEmbedding::new(1, hidden_dim, vbs[0].pp("time_emb"))?;

        let mut down_blocks: Vec<Box<dyn ContextualModule>> = Vec::new();
        for i in 0..NUM_LEVELS {
            let vb = vbs[i % n].pp(format!("down_{}", i));
            down_blocks.push(Box::new(DownsamplingBlock::new(hidden_dim, context_dim, 8, vb)?));
        }

        let mid_block = Box::new(MiddleBlock::new(vbs[Self::mid_idx(n)].pp("mid_block"), hidden_dim, context_dim)?);

        let mut up_blocks: Vec<Box<dyn ContextualModule>> = Vec::new();
        for i in 0..NUM_LEVELS {
            let vb = vbs[i % n].pp(format!("up_{}", i));
            up_blocks.push(Box::new(UpsamplingBlock::new(hidden_dim, context_dim, 8, vb)?));
        }

        let conv_out = candle_nn::conv2d(hidden_dim, input_channels, 3, pad, vbs[0].pp("conv_out"))?;

        Ok(Self {
            input_channels,
            hidden_dim,
            conv_in,
            time_embedding,
            down_blocks,
            mid_block,
            up_blocks,
            conv_out,
            devices: vbs.iter().map(|vb| vb.device().clone()).collect(),
        })
    }

    fn mid_idx(n: usize) -> usize {
        (NUM_LEVELS / 2) % n
    }

    /// x : latents [B, C, H, W] (H et W multiples de 16).
    pub fn forward(&self, x: &Tensor, timestep: &Tensor, context: &Tensor) -> Result<Tensor> {
        let main = &self.devices[0];
        let n = self.devices.len();

        let t_emb = self.time_embedding.forward(&timestep.to_dtype(x.dtype())?)?; // [B?, hidden]
        let t_emb = t_emb.unsqueeze(2)?.unsqueeze(3)?;
        let mut h = self.conv_in.forward(x)?.broadcast_add(&t_emb)?;

        for (i, block) in self.down_blocks.iter().enumerate() {
            let dev = &self.devices[i % n];
            h = block.forward(&h.to_device(dev)?, Some(&context.to_device(dev)?))?;
        }

        let dev = &self.devices[Self::mid_idx(n)];
        h = self.mid_block.forward(&h.to_device(dev)?, Some(&context.to_device(dev)?))?;

        for (i, block) in self.up_blocks.iter().enumerate() {
            let dev = &self.devices[i % n];
            h = block.forward(&h.to_device(dev)?, Some(&context.to_device(dev)?))?;
        }

        self.conv_out.forward(&h.to_device(main)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::scheduler::{Scheduler, SchedulerType};
    use candle_core::DType;

    #[test]
    fn unet_forward_and_scheduler_step_keep_latent_shape() -> Result<()> {
        let dev = Device::Cpu;
        let vb = VarBuilder::zeros(DType::F32, &dev);
        let unet = UNet::new(&[vb], 4, 64, 32)?;
        let x = Tensor::randn(0f32, 1f32, (1, 4, 32, 32), &dev)?;
        let t = Tensor::new(&[3f32], &dev)?;
        let ctx = Tensor::zeros((1, 5, 32), DType::F32, &dev)?;
        let eps = unet.forward(&x, &t, &ctx)?;
        assert_eq!(eps.dims(), x.dims());

        let sched = Scheduler::new(1, SchedulerType::Euler);
        let next = sched.step(&x, &eps, 0)?;
        assert_eq!(next.dims(), x.dims());
        assert!(sched.step(&x, &eps, 1).is_err());
        Ok(())
    }
}
