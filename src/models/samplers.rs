//! Échantillonneurs « k-diffusion » (espace des sigmas) implémentant le trait
//! [`Scheduler`] de candle-transformers.
//!
//! candle-transformers 0.11 ne fournit ni DPM++ 2M ni Euler ancestral à graine fixe :
//! son `EulerAncestralDiscreteScheduler` tire son bruit via `randn_like`, c'est-à-dire
//! le RNG de l'appareil, et `Device::set_seed` échoue toujours sur CPU. Ces versions
//! utilisent un `StdRng` initialisé avec la graine de la requête : le résultat est
//! reproductible quel que soit l'appareil.
//!
//! Formules reprises de k-diffusion (`sample_euler_ancestral`, `sample_dpmpp_2m`) et du
//! schéma de sigmas de Karras et al. (2022), comme dans Fooocus / ComfyUI.
use crate::pipeline::seeded_noise;
use candle_core::{Result, Tensor};
use candle_transformers::models::stable_diffusion::schedulers::{PredictionType, Scheduler, TimestepSpacing};
use rand::SeedableRng;

const TRAIN_TIMESTEPS: usize = 1000;
const BETA_START: f64 = 0.00085;
const BETA_END: f64 = 0.012;
const KARRAS_RHO: f64 = 7.0;

/// Sigmas d'entraînement (beta schedule scaled_linear de SD 1.x / 2.x / XL), croissants.
fn train_sigmas() -> Vec<f64> {
    let (s, e) = (BETA_START.sqrt(), BETA_END.sqrt());
    let mut alpha_cumprod = 1.0;
    (0..TRAIN_TIMESTEPS)
        .map(|i| {
            let beta = (s + (e - s) * i as f64 / (TRAIN_TIMESTEPS - 1) as f64).powi(2);
            alpha_cumprod *= 1.0 - beta;
            ((1.0 - alpha_cumprod) / alpha_cumprod).sqrt()
        })
        .collect()
}

/// Timestep (arrondi) correspondant à un sigma, par interpolation en log-sigma.
fn sigma_to_timestep(sigma: f64, table: &[f64]) -> usize {
    let ls = sigma.ln();
    match table.iter().position(|&s| s.ln() >= ls) {
        None => table.len() - 1,
        Some(0) => 0,
        Some(i) => {
            let (lo, hi) = (table[i - 1].ln(), table[i].ln());
            let w = (ls - lo) / (hi - lo);
            ((i - 1) as f64 + w).round() as usize
        }
    }
}

/// Espacement des timesteps identique aux schedulers de candle (leading / trailing / linspace).
fn spaced_timesteps(steps: usize, spacing: TimestepSpacing) -> Vec<usize> {
    let ratio = (TRAIN_TIMESTEPS / steps).max(1);
    let ts: Vec<usize> = match spacing {
        TimestepSpacing::Leading => (0..steps).map(|s| s * ratio + 1).rev().collect(),
        TimestepSpacing::Trailing => (0..steps).map(|s| TRAIN_TIMESTEPS - 1 - s * ratio).collect(),
        TimestepSpacing::Linspace => (0..steps)
            .map(|s| {
                let f = if steps == 1 { 0.0 } else { s as f64 / (steps - 1) as f64 };
                (f * (TRAIN_TIMESTEPS - 1) as f64) as usize
            })
            .rev()
            .collect(),
    };
    ts.into_iter().map(|t| t.min(TRAIN_TIMESTEPS - 1)).collect()
}

/// Schéma de Karras : `steps` sigmas de sigma_max à sigma_min (rho = 7).
fn karras_sigmas(steps: usize, sigma_min: f64, sigma_max: f64) -> Vec<f64> {
    let (min_r, max_r) = (sigma_min.powf(1.0 / KARRAS_RHO), sigma_max.powf(1.0 / KARRAS_RHO));
    (0..steps)
        .map(|i| {
            let f = if steps == 1 { 0.0 } else { i as f64 / (steps - 1) as f64 };
            (max_r + f * (min_r - max_r)).powf(KARRAS_RHO)
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Euler ancestral (stochastique, bruit tiré d'un RNG à graine fixe).
    EulerAncestral,
    /// DPM++ 2M (multistep d'ordre 2, déterministe).
    DpmPp2M,
    /// DPM++ 2M SDE (eta = 1, correction « midpoint ») : défaut de Fooocus.
    DpmPp2MSde,
}

/// Échantillonneur en espace sigma. Les appels doivent suivre l'ordre de `timesteps()`
/// (`scale_model_input` puis `step` pour chaque timestep), comme dans le pipeline.
pub struct KSampler {
    method: Method,
    prediction_type: PredictionType,
    timesteps: Vec<usize>,
    /// `timesteps.len() + 1` valeurs, la dernière vaut 0.
    sigmas: Vec<f64>,
    init_noise_sigma: f64,
    index: usize,
    old_denoised: Option<Tensor>,
    /// Pas h de l'étape précédente (DPM++ 2M SDE).
    h_last: Option<f64>,
    rng: rand::rngs::StdRng,
}

impl KSampler {
    /// Sigmas aux timesteps espacés comme les schedulers candle (utilisé pour Euler ancestral,
    /// qui reproduit ainsi `EulerAncestralDiscreteScheduler`, bruit mis à part).
    pub fn spaced(
        method: Method,
        steps: usize,
        spacing: TimestepSpacing,
        prediction_type: PredictionType,
        seed: u64,
    ) -> Self {
        let table = train_sigmas();
        let timesteps = spaced_timesteps(steps.max(1), spacing);
        let mut sigmas: Vec<f64> = timesteps.iter().map(|&t| table[t]).collect();
        sigmas.push(0.0);
        let init_noise_sigma = match spacing {
            TimestepSpacing::Leading => (sigmas[0].powi(2) + 1.0).sqrt(),
            _ => sigmas[0],
        };
        Self::with_sigmas(method, timesteps, sigmas, init_noise_sigma, prediction_type, seed)
    }

    /// Sigmas de Karras entre les sigmas min/max d'entraînement.
    pub fn karras(method: Method, steps: usize, prediction_type: PredictionType, seed: u64) -> Self {
        let table = train_sigmas();
        let mut sigmas = karras_sigmas(steps.max(1), table[0], table[TRAIN_TIMESTEPS - 1]);
        let timesteps = sigmas.iter().map(|&s| sigma_to_timestep(s, &table)).collect();
        let init_noise_sigma = sigmas[0];
        sigmas.push(0.0);
        Self::with_sigmas(method, timesteps, sigmas, init_noise_sigma, prediction_type, seed)
    }

    fn with_sigmas(
        method: Method,
        timesteps: Vec<usize>,
        sigmas: Vec<f64>,
        init_noise_sigma: f64,
        prediction_type: PredictionType,
        seed: u64,
    ) -> Self {
        Self {
            method,
            prediction_type,
            timesteps,
            sigmas,
            init_noise_sigma,
            index: 0,
            old_denoised: None,
            h_last: None,
            // Flux distinct du bruit initial (qui utilise `seed` directement).
            rng: rand::rngs::StdRng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15),
        }
    }

    #[cfg(test)]
    pub fn sigmas(&self) -> &[f64] {
        &self.sigmas
    }

    /// Prédiction de l'échantillon débruité x0 à partir de la sortie du UNet.
    fn denoised(&self, model_output: &Tensor, sample: &Tensor, sigma: f64) -> Result<Tensor> {
        match self.prediction_type {
            PredictionType::Epsilon => sample - (model_output * sigma)?,
            PredictionType::VPrediction => {
                let c = sigma * sigma + 1.0;
                (sample / c)? - (model_output * (sigma / c.sqrt()))?
            }
            PredictionType::Sample => Ok(model_output.clone()),
        }
    }
}

impl Scheduler for KSampler {
    fn timesteps(&self) -> &[usize] {
        &self.timesteps
    }

    fn add_noise(&self, original: &Tensor, noise: Tensor, timestep: usize) -> Result<Tensor> {
        let i = self.timesteps.iter().position(|&t| t == timestep).unwrap_or(0);
        original + (noise * self.sigmas[i])?
    }

    fn init_noise_sigma(&self) -> f64 {
        self.init_noise_sigma
    }

    fn scale_model_input(&self, sample: Tensor, _timestep: usize) -> Result<Tensor> {
        let sigma = self.sigmas[self.index.min(self.timesteps.len() - 1)];
        sample / (sigma * sigma + 1.0).sqrt()
    }

    fn step(&mut self, model_output: &Tensor, _timestep: usize, sample: &Tensor) -> Result<Tensor> {
        let i = self.index;
        if i >= self.timesteps.len() {
            candle_core::bail!("KSampler: plus d'étapes que de timesteps ({})", self.timesteps.len());
        }
        self.index += 1;
        let (sigma, sigma_next) = (self.sigmas[i], self.sigmas[i + 1]);
        let denoised = self.denoised(model_output, sample, sigma)?;

        match self.method {
            Method::EulerAncestral => {
                let sigma_up = (sigma_next.powi(2) * (sigma.powi(2) - sigma_next.powi(2)) / sigma.powi(2)).sqrt();
                let sigma_down = (sigma_next.powi(2) - sigma_up.powi(2)).sqrt();
                let d = ((sample - &denoised)? / sigma)?;
                let x = (sample + (d * (sigma_down - sigma))?)?;
                if sigma_next == 0.0 {
                    return Ok(x);
                }
                let noise = seeded_noise_from(&mut self.rng, &x)?;
                x + (noise * sigma_up)?
            }
            Method::DpmPp2M => {
                let out = if sigma_next == 0.0 {
                    denoised.clone()
                } else {
                    let t = -sigma.ln();
                    let t_next = -sigma_next.ln();
                    let h = t_next - t;
                    let d = match (&self.old_denoised, i) {
                        (Some(old), i) if i > 0 => {
                            let h_last = t - (-self.sigmas[i - 1].ln());
                            let r = h_last / h;
                            ((&denoised * (1.0 + 1.0 / (2.0 * r)))? - (old * (1.0 / (2.0 * r)))?)?
                        }
                        _ => denoised.clone(),
                    };
                    ((sample * (sigma_next / sigma))? - (d * (-h).exp_m1())?)?
                };
                self.old_denoised = Some(denoised);
                Ok(out)
            }
            Method::DpmPp2MSde => {
                // k-diffusion `sample_dpmpp_2m_sde` (eta = 1, s_noise = 1, solver_type = "midpoint").
                let out = if sigma_next == 0.0 {
                    denoised.clone()
                } else {
                    let (t, s) = (-sigma.ln(), -sigma_next.ln());
                    let h = s - t;
                    let eta_h = h; // eta = 1
                    let mut x = ((sample * (sigma_next / sigma * (-eta_h).exp()))?
                        + (&denoised * -((-h - eta_h).exp_m1()))?)?;
                    if let (Some(old), Some(h_last)) = (&self.old_denoised, self.h_last) {
                        let r = h_last / h;
                        let coef = -((-h - eta_h).exp_m1()) * 0.5 / r;
                        x = (x + ((&denoised - old)? * coef)?)?;
                    }
                    let noise = seeded_noise_from(&mut self.rng, &x)?;
                    let amp = sigma_next * (-((-2.0 * eta_h).exp_m1())).sqrt();
                    x = (x + (noise * amp)?)?;
                    self.h_last = Some(h);
                    x
                };
                self.old_denoised = Some(denoised);
                Ok(out)
            }
        }
    }
}

/// Bruit N(0,1) de même forme/appareil/dtype que `like`, tiré de `rng`.
fn seeded_noise_from(rng: &mut rand::rngs::StdRng, like: &Tensor) -> Result<Tensor> {
    use rand::RngCore;
    let shape = like.dims4()?;
    let noise = seeded_noise(rng.next_u64(), shape, like.device()).map_err(candle_core::Error::wrap)?;
    noise.to_dtype(like.dtype())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn karras_schedule_is_decreasing_and_bounded() {
        let s = KSampler::karras(Method::DpmPp2M, 20, PredictionType::Epsilon, 0);
        let sig = s.sigmas();
        assert_eq!(sig.len(), 21);
        assert_eq!(*sig.last().unwrap(), 0.0);
        assert!(sig.windows(2).all(|w| w[0] > w[1]));
        assert!((sig[0] - 14.6146).abs() < 1e-2, "sigma_max={}", sig[0]);
        assert!((sig[19] - 0.0292).abs() < 1e-3, "sigma_min={}", sig[19]);
        assert_eq!(s.timesteps()[0], 999);
        assert!(s.timesteps().windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn euler_a_matches_candle_sigmas() -> Result<()> {
        use candle_transformers::models::stable_diffusion::{
            euler_ancestral_discrete::EulerAncestralDiscreteSchedulerConfig, schedulers::SchedulerConfig,
        };
        let candle = EulerAncestralDiscreteSchedulerConfig::default().build(15)?;
        let ours = KSampler::spaced(Method::EulerAncestral, 15, TimestepSpacing::Leading, PredictionType::Epsilon, 0);
        assert_eq!(candle.timesteps(), ours.timesteps());
        assert!((candle.init_noise_sigma() - ours.init_noise_sigma()).abs() < 1e-6);
        Ok(())
    }

    /// Avec une sortie de modèle nulle (epsilon), x0 = x : DPM++ 2M doit converger vers x.
    #[test]
    fn dpmpp_2m_with_zero_eps_keeps_sample() -> Result<()> {
        let dev = Device::Cpu;
        let mut s = KSampler::karras(Method::DpmPp2M, 8, PredictionType::Epsilon, 0);
        let x0 = Tensor::ones((1, 4, 2, 2), candle_core::DType::F32, &dev)?;
        let zero = x0.zeros_like()?;
        let mut x = x0.clone();
        for &t in s.timesteps().to_vec().iter() {
            x = s.step(&zero, t, &x)?;
        }
        let err = (x - x0)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err < 1e-5, "err={}", err);
        Ok(())
    }

    #[test]
    fn euler_a_is_reproducible_with_seed() -> Result<()> {
        let dev = Device::Cpu;
        let run = |seed| -> Result<Vec<f32>> {
            let mut s = KSampler::spaced(Method::EulerAncestral, 5, TimestepSpacing::Leading, PredictionType::Epsilon, seed);
            let mut x = Tensor::ones((1, 4, 2, 2), candle_core::DType::F32, &dev)?;
            let eps = (x.clone() * 0.1)?;
            for &t in s.timesteps().to_vec().iter() {
                x = s.step(&eps, t, &x)?;
            }
            x.flatten_all()?.to_vec1::<f32>()
        };
        assert_eq!(run(7)?, run(7)?);
        assert_ne!(run(7)?, run(8)?);
        Ok(())
    }
}
