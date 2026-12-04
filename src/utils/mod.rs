// Utilitaires de traitement d'image et de fichiers

pub fn load_image(path: &str) -> anyhow::Result<image::DynamicImage> {
    Ok(image::open(path)?)
}

/// Convertit une image u8 [1, 3, H, W] (ou [3, H, W]) en PNG encodé.
pub fn tensor_to_png(img: &candle_core::Tensor) -> anyhow::Result<Vec<u8>> {
    let img = if img.rank() == 4 { img.squeeze(0)? } else { img.clone() };
    let (c, h, w) = img.dims3()?;
    anyhow::ensure!(c == 3, "3 canaux attendus, {} reçus", c);
    let pixels = img
        .to_dtype(candle_core::DType::U8)?
        .permute((1, 2, 0))?
        .flatten_all()?
        .to_vec1::<u8>()?;
    let buf = image::RgbImage::from_raw(w as u32, h as u32, pixels)
        .ok_or_else(|| anyhow::anyhow!("Buffer image invalide"))?;
    let mut out = std::io::Cursor::new(Vec::new());
    buf.write_to(&mut out, image::ImageOutputFormat::Png)?;
    Ok(out.into_inner())
}

#[cfg(test)]
mod tests {
    #[test]
    fn png_roundtrip() -> anyhow::Result<()> {
        let t = candle_core::Tensor::zeros((1, 3, 8, 16), candle_core::DType::U8, &candle_core::Device::Cpu)?;
        let png = super::tensor_to_png(&t)?;
        let img = image::load_from_memory(&png)?;
        assert_eq!((img.width(), img.height()), (16, 8));
        Ok(())
    }
}
