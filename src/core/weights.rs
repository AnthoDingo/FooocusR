use candle_core::{DType, Device, Result};
use candle_nn::VarBuilder;
use std::path::Path;

pub struct WeightLoader;

impl WeightLoader {
    /// Charge les poids d'un fichier .safetensors (memory-mapped).
    pub fn load_safetensors<P: AsRef<Path>>(
        path: P,
        device: &Device,
        dtype: DType,
    ) -> Result<VarBuilder<'static>> {
        let path = path.as_ref();
        println!("Loading weights from {:?} on device {:?} with dtype {:?}", path, device, dtype);
        // SAFETY: le fichier ne doit pas être modifié pendant qu'il est mappé.
        unsafe { VarBuilder::from_mmaped_safetensors(&[path], dtype, device) }
    }
}
