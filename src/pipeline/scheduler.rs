use candle_core::{Result, Tensor};

#[derive(Debug, Clone, Copy)]
pub enum SchedulerType {
    Euler,
    DPMPlus2M,
}

pub struct Scheduler {
    pub beta_schedule: Vec<f32>,
    pub alpha_schedule: Vec<f32>,
    pub alpha_bar_schedule: Vec<f32>,
    pub scheduler_type: SchedulerType,
}

impl Scheduler {
    pub fn new(steps: usize, scheduler_type: SchedulerType) -> Self {
        let steps = steps.max(1);
        let beta_start = 0.000875f32;
        let beta_end = 0.01275f32;

        let beta_schedule: Vec<f32> = (0..steps)
            .map(|i| {
                // évite la division par zéro quand steps == 1
                let frac = if steps > 1 { i as f32 / (steps - 1) as f32 } else { 0.0 };
                beta_start + (beta_end - beta_start) * frac
            })
            .collect();

        let alpha_schedule: Vec<f32> = beta_schedule.iter().map(|b| 1.0 - b).collect();
        let alpha_bar_schedule: Vec<f32> = alpha_schedule
            .iter()
            .scan(1.0f32, |acc, a| {
                *acc *= a;
                Some(*acc)
            })
            .collect();

        Self { beta_schedule, alpha_schedule, alpha_bar_schedule, scheduler_type }
    }

    pub fn len(&self) -> usize {
        self.alpha_bar_schedule.len()
    }

    /// Pas déterministe (type DDIM) de t = step_idx vers t-1.
    pub fn step(&self, latents: &Tensor, noise_pred: &Tensor, step_idx: usize) -> Result<Tensor> {
        if step_idx >= self.len() {
            candle_core::bail!("step index {} hors limites ({} étapes)", step_idx, self.len());
        }
        let alpha_bar = self.alpha_bar_schedule[step_idx] as f64;
        let alpha_bar_prev = if step_idx == 0 { 1.0 } else { self.alpha_bar_schedule[step_idx - 1] as f64 };

        match self.scheduler_type {
            // TODO: DPM++ 2M multi-pas ; en attendant même mise à jour que Euler.
            SchedulerType::Euler | SchedulerType::DPMPlus2M => {
                // x0 = (x_t - sqrt(1 - ab_t) * eps) / sqrt(ab_t)
                let x0 = (latents - noise_pred.affine((1.0 - alpha_bar).sqrt(), 0.0)?)?
                    .affine(1.0 / alpha_bar.sqrt(), 0.0)?;
                // x_{t-1} = sqrt(ab_{t-1}) * x0 + sqrt(1 - ab_{t-1}) * eps
                x0.affine(alpha_bar_prev.sqrt(), 0.0)?
                    + noise_pred.affine((1.0 - alpha_bar_prev).sqrt(), 0.0)?
            }
        }
    }
}
