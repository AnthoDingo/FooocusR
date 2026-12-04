use candle_core::{Tensor, Result};
use candle_nn::{Module, VarBuilder, Linear};

pub struct TimeEmbedding {
    pub projection: Linear,
}

impl TimeEmbedding {
    pub fn new(input_dim: usize, hidden_dim: usize, vb: VarBuilder) -> Result<Self> {
        // Projection du timestep (scalaire) vers une dimension plus riche
        let projection = candle_nn::linear(input_dim, hidden_dim, vb.pp("projection"))?;
        Ok(Self { projection })
    }

    /// Transforme un scalaire de timestep en un tenseur d'embedding.
    pub fn forward(&self, timestep: &Tensor) -> Result<Tensor> {
        // Le timestep est souvent injecté via une sinusoïde (Positional Encoding) 
        // avant d'être projeté par cette couche linéaire.
        self.projection.forward(timestep)
    }
}
