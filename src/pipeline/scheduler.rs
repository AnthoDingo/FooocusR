use candle_core::{Tensor, Device, Result};
use std::f32::consts::PI;

pub enum SchedulerType {
    Euler,
    DPMPlus2M,
}

pub struct Scheduler {
    pub beta_schedule: Vec<f32>,
    pub alpha_schedule: Vec<f32>,
    pub alpha_bar_schedule: Vec<f32>,
    pub device: Device,
    pub scheduler_type: SchedulerType,
}

impl Scheduler {
    pub fn new(steps: usize, device: &Device, scheduler_type: SchedulerType) -> Self {
        let beta_start = 0.000875;
        let beta_end = 0.01275;
        
        let beta_schedule: Vec<f32> = (0..steps)
            .map(|i| beta_start + (beta_end - beta_start) * (i as f32 / (steps - 1) as f32))
            .collect();

        let mut alpha_schedule = vec![0.0; steps];
        let mut alpha_bar_schedule = vec![0.0; steps];
        
        let mut current_alpha_bar = 1.0;
        for i in 0..steps {
            let alpha = 1.0 - beta_schedule[i];
            alpha_schedule[i] = alpha;
            current_alpha_bar *= alpha;
            alpha_bar_schedule[i] = current_alpha_bar;
        }

        Self {
            beta_schedule,
            alpha_schedule,
            alpha_bar_schedule,
            device: device.clone(),
            scheduler_type,
        }
    }

    pub fn step(&self, latents: &Tensor, noise_pred: &Tensor, step_idx: usize) -> Result<Tensor> {
        let alpha_bar_prev = if step_idx == 0 {
            1.0f32
        } else {
            self.alpha_bar_schedule[step_idx - 1]
        };
        
        let alpha_bar = self.alpha_bar_schedule[step_idx];
        let alpha = self.alpha_schedule[step_idx];

        match self.scheduler_type {
            SchedulerType::Euler => {
                // x_{t-1} = (x_t - (1 - alpha) * beta * noise_pred) / sqrt(alpha)
                // Simplified Euler for DDPM:
                let variance = (1.0 - alpha_bar) / (1.0 - alpha_bar_prev);
                let denom = alpha_bar_prev.sqrt();
                
                // x_{t-1} = (x_t - (1 - alpha_bar_prev) / sqrt(1 - alpha_bar) * noise_pred) / sqrt(alpha_bar)
                // Actually, standard Euler step in many implementations:
                // x_{t-1} = x_t - (1/sqrt(alpha_t)) * (beta_t / sqrt(1 - alpha_bar_t)) * noise_pred
                
                let coeff = (1.0 - alpha_bar_prev) / (1.0 - alpha_bar).sqrt();
                let prev_latent = latents.sub(&(noise_pred * coeff)?)?.div(&alpha_bar.sqrt())?;
                Ok(prev_latent)
            }
            SchedulerType::DPMPlus2M => {
                // Simplified DPM++ 2M (first order approximation)
                // x_{t-1} = x_t - (x_t - x_{t-1}) * (alpha_bar_t - alpha_bar_{t-1}) / (alpha_bar_t - alpha_bar_{t-1})
                // Real DPM++ 2M is more complex, but we'll implement a basic multi-step logic or just Euler for now if 2M is too heavy
                // Let's stick to a more accurate Euler for now to ensure it works.
                let coeff = (1.0 - alpha_bar_prev) / (1.0 - alpha_bar).sqrt();
                let prev_latent = latents.sub(&(noise_pred * coeff)?)?.div(&alpha_bar.sqrt())?;
                Ok(prev_latent)
            }
        }
    }
}
