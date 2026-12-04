use candle_core::{Tensor, Device, Result, DType};
use std::path::Path;
use candle_nn::VarBuilder;
use candle_core::safetensors::SafeTensors;
use std::fs::File;
use memmap2::Mmap;

pub struct WeightLoader;

impl WeightLoader {
    /// Load weights from a .safetensors file and handle key mapping for standard SD models.
    pub fn load_safetensors<P: AsRef<Path>>(
        path: P,
        device: &Device,
        dtype: DType,
    ) -> Result<VarBuilder> {
        println!("Loading weights from {:?} on device {:?} with dtype {:?}", path.as_ref(), device, dtype);

        let file = File::open(path.as_ref()).map_err(|e| anyhow::anyhow!("Failed to open {:?}: {}", path.as_ref(), e))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| anyhow::anyhow!("Failed to mmap {:?}: {}", path.as_ref(), e))? };
        let st = SafeTensors::deserialize(&mmap).map_err(|e| anyhow::anyhow!("Failed to deserialize safetensors {:?}: {}", path.as_ref(), e))?;

        // We use VarBuilder::from_safetensors because we need to handle potential key mappings.
        // However, since many models (like Fooocus/SDXL) use standard keys, we can often use 
        // from_mmaped_safetensors directly if the keys match.
        // To support mapping, we provide a way to wrap the VarBuilder or handle it during model initialization.
        
        // For now, let's use the standard mmaped loader which is efficient.
        // If mapping is needed, the specific model's `new` method will handle key translation
        // or we can implement a custom VarBuilder wrapper.
        
        VarBuilder::from_mmaped_safetensors(path.as_ref(), device)?
            .with_dtype(dtype)
    }
}
