use candle_core::{Tensor, Result};

pub trait ContextualModule {
    fn forward(&self, x: &Tensor, context: Option<&Tensor>) -> Result<Tensor>;
}
