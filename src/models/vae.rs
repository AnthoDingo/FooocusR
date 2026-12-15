use crate::models::sd::SdVersion;
use candle_core::{DType, Device, Result, Tensor};
use candle_transformers::models::stable_diffusion::vae::AutoEncoderKL;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Auto-encodeur KL de Stable Diffusion (image <-> latents, facteur 8).
///
/// Le VAE tourne dans la précision du pipeline (f16 sur GPU), ce qui divise par deux la
/// mémoire du décodage d'une image SDXL. Le VAE SDXL d'origine déborde en f16 (NaN) :
/// les poids `madebyollin/sdxl-vae-fp16-fix` l'évitent. Si un décodage produit malgré
/// tout des NaN, il est refait en f32 (poids rechargés une fois, à la demande).
pub struct VAE {
    model: AutoEncoderKL,
    scale: f64,
    dtype: DType,
    weights: PathBuf,
    version: SdVersion,
    device: Device,
    f32_model: OnceLock<AutoEncoderKL>,
    /// Dernier recours : VAE f32 sur CPU (chargé à la demande).
    cpu_model: OnceLock<AutoEncoderKL>,
}

impl VAE {
    pub fn new(weights: &Path, version: SdVersion, device: &Device, dtype: DType) -> Result<Self> {
        log::info!("Initializing VAE from {:?}...", weights);
        let model = version.sd_config().build_vae(weights, device, dtype)?;
        Ok(Self {
            model,
            scale: version.latent_scale(),
            dtype,
            weights: weights.to_path_buf(),
            version,
            device: device.clone(),
            f32_model: OnceLock::new(),
            cpu_model: OnceLock::new(),
        })
    }

    #[cfg(test)]
    pub fn model(&self) -> &AutoEncoderKL {
        &self.model
    }

    /// Image [B, 3, H, W] dans [-1, 1] -> latents [B, 4, H/8, W/8] (mis à l'échelle).
    #[allow(dead_code)]
    pub fn encode(&self, x: &Tensor) -> Result<Tensor> {
        self.model.encode(&x.to_dtype(self.dtype)?)?.sample()? * self.scale
    }

    /// Latents [B, 4, h, w] -> image [B, 3, 8h, 8w] en u8 (0..255).
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let z = (crate::models::move_to(z, &self.device)?.to_dtype(DType::F32)? / self.scale)?;
        let img = match self.decode_gpu(&z) {
            Ok(img) => img,
            Err(e) if is_oom(&e) && !self.device.is_cpu() => {
                // Même par petites tuiles la carte est pleine : décodage sur CPU (lent mais sûr).
                log::warn!("VAE still out of memory on {:?} ({}); decoding on CPU", self.device, e);
                let m = match self.cpu_model.get() {
                    Some(m) => m,
                    None => {
                        let m = self.version.sd_config().build_vae(&self.weights, &Device::Cpu, DType::F32)?;
                        self.cpu_model.get_or_init(|| m)
                    }
                };
                m.decode(&z.to_device(&Device::Cpu)?)?
            }
            Err(e) => return Err(e),
        };
        ((img / 2.)? + 0.5)?.clamp(0f32, 1f32)?.affine(255., 0.)?.to_dtype(DType::U8)
    }

    fn decode_gpu(&self, z: &Tensor) -> Result<Tensor> {
        let mut img = decode_fit(&self.model, &z.to_dtype(self.dtype)?)?;
        if self.dtype != DType::F32 && has_nan(&img)? {
            log::warn!(
                "VAE produced NaN in {:?}; decoding again in f32 (use the sdxl-vae-fp16-fix weights to avoid this)",
                self.dtype
            );
            let m = match self.f32_model.get() {
                Some(m) => m,
                None => {
                    let m = self.version.sd_config().build_vae(&self.weights, &self.device, DType::F32)?;
                    self.f32_model.get_or_init(|| m)
                }
            };
            img = decode_fit(m, z)?;
        }
        Ok(img)
    }
}

fn has_nan(t: &Tensor) -> Result<bool> {
    // NaN != NaN : la somme est NaN dès qu'un élément l'est.
    let s = t.sum_all()?.to_scalar::<f32>()?;
    Ok(s.is_nan())
}

fn is_oom(e: &candle_core::Error) -> bool {
    let m = e.to_string().to_ascii_lowercase();
    m.contains("out of memory") || m.contains("out_of_memory") || m.contains("alloc") || m.contains("memory")
}

/// Décode d'un bloc ; si la mémoire manque, décode par tuiles de plus en plus petites
/// (latents 64, 32 puis 16, soit 512, 256 et 128 px). Sans cuDNN, chaque convolution
/// passe par un tampon im2col énorme aux derniers niveaux du décodeur (≈1,2 Go pour
/// 512 px en f16), d'où des OOM en fin de génération même quand le UNet tient.
fn decode_fit(model: &AutoEncoderKL, z: &Tensor) -> Result<Tensor> {
    let mut err = match model.decode(z) {
        Ok(img) => return img.to_dtype(DType::F32),
        Err(e) if is_oom(&e) => e,
        Err(e) => return Err(e),
    };
    let (_, _, lh, lw) = z.dims4()?;
    for (tile, overlap) in [(64, 16), (32, 8), (16, 4)] {
        if tile >= lh.max(lw) && tile != 16 {
            continue; // une tuile couvrant tout = le décodage qui vient d'échouer
        }
        log::warn!("VAE out of memory ({}); decoding in {}px tiles", err, tile * 8);
        match decode_tiled(model, z, tile, overlap) {
            Ok(img) => return Ok(img),
            Err(e) if is_oom(&e) => err = e,
            Err(e) => return Err(e),
        }
    }
    Err(err)
}

/// Positions de départ des tuiles de taille `tile` (pas `tile - overlap`) couvrant `len`.
fn tile_starts(len: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if len <= tile {
        return vec![0];
    }
    let step = tile - overlap;
    let mut v: Vec<usize> = (0..).map(|k| k * step).take_while(|&s| s + tile < len).collect();
    v.push(len - tile);
    v
}

/// Décodage par tuiles de `tile` latents se chevauchant de `overlap`, fondues
/// linéairement dans les zones de recouvrement (pas de couture visible).
pub fn decode_tiled(model: &AutoEncoderKL, z: &Tensor, tile: usize, overlap: usize) -> Result<Tensor> {
    let (b, _, lh, lw) = z.dims4()?;
    let (th, tw) = (tile.min(lh), tile.min(lw));
    let (h, w) = (lh * 8, lw * 8);
    let mut acc = vec![0f32; b * 3 * h * w];
    let mut wsum = vec![0f32; h * w];
    let ramp = (overlap * 8) as f32;
    for &y0 in &tile_starts(lh, th, overlap) {
        for &x0 in &tile_starts(lw, tw, overlap) {
            let part = z.narrow(2, y0, th)?.narrow(3, x0, tw)?;
            let img = model.decode(&part)?.to_dtype(DType::F32)?.to_device(&candle_core::Device::Cpu)?;
            let data = img.flatten_all()?.to_vec1::<f32>()?;
            let (ph, pw) = (th * 8, tw * 8);
            let (py, px) = (y0 * 8, x0 * 8);
            // Poids : rampe sur les bords intérieurs uniquement.
            let edge = |i: usize, n: usize, at_start: bool, at_end: bool| -> f32 {
                let mut v = 1f32;
                if !at_start { v = v.min((i as f32 + 0.5) / ramp); }
                if !at_end { v = v.min(((n - i) as f32 - 0.5) / ramp); }
                v.clamp(1e-3, 1.0)
            };
            for yy in 0..ph {
                let wy = edge(yy, ph, y0 == 0, y0 + th >= lh);
                for xx in 0..pw {
                    let wgt = wy * edge(xx, pw, x0 == 0, x0 + tw >= lw);
                    let o = (py + yy) * w + px + xx;
                    wsum[o] += wgt;
                    for bc in 0..b * 3 {
                        acc[bc * h * w + o] += wgt * data[bc * ph * pw + yy * pw + xx];
                    }
                }
            }
        }
    }
    for bc in 0..b * 3 {
        for o in 0..h * w {
            acc[bc * h * w + o] /= wsum[o];
        }
    }
    Tensor::from_vec(acc, (b, 3, h, w), z.device())
}

#[cfg(test)]
mod tests {
    use super::tile_starts;

    #[test]
    fn tiles_cover_the_latent() {
        assert_eq!(tile_starts(40, 64, 16), vec![0]);
        assert_eq!(tile_starts(144, 64, 16), vec![0, 48, 80]);
        assert_eq!(tile_starts(112, 64, 16), vec![0, 48]);
        for len in [65usize, 100, 128, 144, 200] {
            let s = tile_starts(len, 64, 16);
            assert_eq!(*s.last().unwrap() + 64, len);
            assert!(s.windows(2).all(|p| p[1] - p[0] <= 48));
        }
    }
}
