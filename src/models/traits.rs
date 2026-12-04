use candle_core::{Result, Tensor};

pub trait ContextualModule: Send + Sync {
    fn forward(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor>;
}
