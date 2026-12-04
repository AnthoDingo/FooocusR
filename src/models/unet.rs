use candle_core::{Tensor, Device, Result, DType};
use candle_nn::{Module, VarBuilder};
use crate::models::traits::ContextualModule;

pub struct UNet {
    pub device: Device,
    pub input_channels: usize,
    pub down_blocks: Vec<Box<dyn ContextualModule>>,
    pub mid_block: Box<dyn ContextualModule>,
    pub up_blocks: Vec<Box<dyn ContextualModule>>,
    pub time_embedding: crate::models::time_embedding::TimeEmbedding,
    pub devices: Vec<Device>,
}

impl UNet {
    pub fn new(
        vb: VarBuilder, 
        input_channels: usize, 
        _hidden_dim: usize, 
        devices: &[Device]
    ) -> Result<Self> {
        println!("Initializing UNet with Multi-GPU Sharding...");
        
        let num_devices = devices.len();
        let total_down = 4;
        
        let mut down_assignments = Vec::new();
        for i in 0..total_down {
            down_assignments.push(i % num_devices);
        }
        
        let mut up_assignments = Vec::new();
        for i in 0..total_down {
            up_assignments.push(i % num_devices);
        }
        
        let mid_device_idx = (total_down / 2) % num_devices;
        let mid_device = devices[mid_device_idx].clone();
        
        let mid_block = crate::models::mid_block::MiddleBlock::new(
            vb.pp("mid_block").map_device(mid_device), 
            1024
        )?;
        
        let time_embedding = crate::models::time_embedding::TimeEmbedding::new(
            1, 1024, vb.pp("time_emb").map_device(devices[0].clone())
        )?;
        
        let mut down_blocks: Vec<Box<dyn ContextualModule>> = Vec::new();
        for i in 0..total_down {
            let dev = devices[down_assignments[i]].clone();
            let block = crate::models::downsampling::DownsamplingBlock::new(
                1024, 8, vb.pp(format!("down_{}", i)).map_device(dev)
            );
            down_blocks.push(Box::new(block));
        }
        
        let mut up_blocks: Vec<Box<dyn ContextualModule>> = Vec::new();
        for i in 0..total_down {
            let dev = devices[up_assignments[i]].clone();
            let block = crate::models::upsampling::UpsamplingBlock::new(
                1024, 8, vb.pp(format!("up_{}", i)).map_device(dev)
            );
            up_blocks.push(Box::new(block));
        }
        
        Ok(Self {
            device: devices[0].clone(),
            input_channels,
            down_blocks,
            mid_block,
            up_blocks,
            time_embedding,
            devices: devices.to_vec(),
        })
    }
    
    pub fn forward(&self, x: &Tensor, timestep: &Tensor, context: &Tensor) -> Result<Tensor> {
        println!("UNet: Processing diffusion with Sharding...");
        
        let t_emb = self.time_embedding.forward(timestep)?;
        
        let mut h = x.clone();
        
        for (i, block) in self.down_blocks.iter().enumerate() {
            let target_device = &self.devices[i % self.devices.len()];
            h = block.forward(&h.to_device(target_device)?, Some(context))?;
        }
        
        let mid_device_idx = (self.down_blocks.len() / 2) % self.devices.len();
        let mid_device = &self.devices[mid_device_idx];
        h = self.mid_block.forward(&h.to_device(mid_device)?, Some(context))?;
        
        for (i, block) in self.up_blocks.iter().enumerate() {
            let target_device = &self.devices[i % self.devices.len()];
            h = block.forward(&h.to_device(target_device)?, Some(context))?;
        }
        
        Ok(h)
    }
}
