use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder};

pub struct TimeEmbedding {
    pub projection: Linear,
}

impl TimeEmbedding {
    pub fn new(input_dim: usize, hidden_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self { projection: candle_nn::linear(input_dim, hidden_dim, vb.pp("projection"))? })
    }

    /// Transforme un timestep (scalaire ou [B]) en embedding [B, hidden_dim].
    pub fn forward(&self, timestep: &Tensor) -> Result<Tensor> {
        let t = timestep.flatten_all()?.unsqueeze(1)?;
        self.projection.forward(&t)
    }
}
