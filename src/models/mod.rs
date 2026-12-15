pub mod clip;
pub mod clip_model;
pub mod samplers;
pub mod sd;
pub mod unet;
pub mod unet_2d_xl;
pub mod vae;


/// Tests avec de vrais poids SD 1.5 : `FOOOCUSR_TEST_WEIGHTS=<dir> cargo test -- --ignored`
/// (`<dir>` contient `vae.safetensors` et `clip/{model.safetensors,tokenizer.json}`).
#[cfg(test)]
mod weight_tests {
    use super::{clip::CLIP, sd::SdVersion, vae::VAE};
    use candle_core::{DType, Device, Tensor, D};
    use std::path::PathBuf;

    fn dir() -> PathBuf {
        PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS").expect("FOOOCUSR_TEST_WEIGHTS non défini"))
    }

    #[test]
    #[ignore]
    fn clip_encodes_prompts() -> anyhow::Result<()> {
        let clip = CLIP::new(&dir().join("clip"), SdVersion::V1_5, &Device::Cpu, DType::F32)?;
        let a = clip.encode("a photo of a cat")?;
        let b = clip.encode("a painting of a mountain")?;
        assert_eq!(a.dims(), &[1, 77, 768]);
        let diff = (a - b)?.abs()?.mean_all()?.to_scalar::<f32>()?;
        assert!(diff > 1e-3, "embeddings identiques pour des prompts différents");
        Ok(())
    }

    #[test]
    #[ignore]
    fn vae_roundtrip() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        let vae = VAE::new(&dir().join("vae.safetensors"), SdVersion::V1_5, &dev, DType::F32)?;
        // Dégradé horizontal en [-1, 1], 64x64
        let row = Tensor::arange(0f32, 64., &dev)?.affine(2. / 63., -1.)?;
        let img = row.reshape((1, 1, 1, 64))?.broadcast_as((1, 3, 64, 64))?.contiguous()?;
        let z = vae.encode(&img)?;
        assert_eq!(z.dims(), &[1, 4, 8, 8]);
        let out = vae.decode(&z)?;
        assert_eq!(out.dims(), &[1, 3, 64, 64]);
        let expected = ((img + 1.)? * 127.5)?;
        let err = (out.to_dtype(DType::F32)? - expected)?.abs()?.mean(D::Minus1)?.mean_all()?.to_scalar::<f32>()?;
        assert!(err < 20., "erreur moyenne de reconstruction trop élevée: {}", err);
        std::fs::write(dir().join("roundtrip.png"), crate::utils::tensor_to_png(&out)?)?;
        Ok(())
    }
}

/// Tests SDXL : `FOOOCUSR_TEST_WEIGHTS_XL=<dir> cargo test --release -- --ignored`
/// (`<dir>` contient `clip/`, `clip2/`, `vae.safetensors`).
#[cfg(test)]
mod xl_weight_tests {
    use super::{clip::CLIP, sd::SdVersion, vae::VAE};
    use candle_core::{DType, Device, Tensor};
    use std::path::PathBuf;

    fn dir() -> PathBuf {
        PathBuf::from(std::env::var("FOOOCUSR_TEST_WEIGHTS_XL").expect("FOOOCUSR_TEST_WEIGHTS_XL non défini"))
    }

    #[test]
    #[ignore]
    fn sdxl_clip_concatenates_both_encoders() -> anyhow::Result<()> {
        let clip = CLIP::new(&dir().join("clip"), SdVersion::Xl, &Device::Cpu, DType::F32)?;
        let a = clip.encode("a photo of a cat")?;
        assert_eq!(a.dims(), &[1, 77, 2048]);
        let b = clip.encode("a painting of a mountain")?;
        let diff = (a - b)?.abs()?.mean_all()?.to_scalar::<f32>()?;
        assert!(diff.is_finite() && diff > 1e-3);
        Ok(())
    }

    #[test]
    #[ignore]
    fn sdxl_vae_decodes_without_nan() -> anyhow::Result<()> {
        let dev = Device::Cpu;
        // dtype f16 demandé : le VAE SDXL doit quand même tourner en f32.
        let vae = VAE::new(&dir().join("vae.safetensors"), SdVersion::Xl, &dev, DType::F16)?;
        let row = Tensor::arange(0f32, 64., &dev)?.affine(2. / 63., -1.)?;
        let img = row.reshape((1, 1, 1, 64))?.broadcast_as((1, 3, 64, 64))?.contiguous()?;
        let z = vae.encode(&img)?;
        assert_eq!(z.dims(), &[1, 4, 8, 8]);
        assert!(z.sum_all()?.to_scalar::<f32>()?.is_finite());
        let out = vae.decode(&z.to_dtype(DType::F16)?)?;
        let err = (out.to_dtype(DType::F32)? - ((img + 1.)? * 127.5)?)?.abs()?.mean_all()?.to_scalar::<f32>()?;
        assert!(err < 20., "erreur moyenne de reconstruction trop élevée: {}", err);
        Ok(())
    }
}

/// Déplace un tenseur vers `dev`. Entre deux GPU CUDA différents, la copie passe par le
/// CPU : la copie directe de candle (`clone_dtod` sur le flux du GPU destination)
/// n'attend pas la fin des calculs du GPU source et peut lire des données incomplètes
/// (images bruitées / NaN avec le UNet réparti sur deux GPU).
pub fn move_to(t: &candle_core::Tensor, dev: &candle_core::Device) -> candle_core::Result<candle_core::Tensor> {
    let (src, same) = (t.device(), t.device().same_device(dev));
    if src.is_cuda() && dev.is_cuda() && !same {
        t.to_device(&candle_core::Device::Cpu)?.to_device(dev)
    } else {
        t.to_device(dev)
    }
}
