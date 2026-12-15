// Utilitaires de traitement d'image et de fichiers

pub fn load_image(path: &str) -> anyhow::Result<image::DynamicImage> {
    Ok(image::open(path)?)
}

/// Convertit une image u8 [1, 3, H, W] (ou [3, H, W]) en PNG encodé.
#[allow(dead_code)] // utilisé par les tests et les appelants sans métadonnées
pub fn tensor_to_png(img: &candle_core::Tensor) -> anyhow::Result<Vec<u8>> {
    tensor_to_png_with_metadata(img, &[])
}

/// Comme `tensor_to_png`, en ajoutant des chunks texte (`tEXt`, ou `iTXt` si la
/// valeur n'est pas en Latin-1) avec les paramètres de génération.
pub fn tensor_to_png_with_metadata(
    img: &candle_core::Tensor,
    metadata: &[(String, String)],
) -> anyhow::Result<Vec<u8>> {
    let img = if img.rank() == 4 { img.squeeze(0)? } else { img.clone() };
    let (c, h, w) = img.dims3()?;
    anyhow::ensure!(c == 3, "3 canaux attendus, {} reçus", c);
    let pixels = img
        .to_dtype(candle_core::DType::U8)?
        .permute((1, 2, 0))?
        .flatten_all()?
        .to_vec1::<u8>()?;
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        for (k, v) in metadata {
            if v.chars().all(|ch| (ch as u32) < 256) {
                enc.add_text_chunk(k.clone(), v.clone())?;
            } else {
                enc.add_itxt_chunk(k.clone(), v.clone())?;
            }
        }
        let mut writer = enc.write_header()?;
        writer.write_image_data(&pixels)?;
        writer.finish()?;
    }
    Ok(out)
}

/// Relit les chunks texte (tEXt + iTXt) d'un PNG.
#[allow(dead_code)]
pub fn read_png_text(data: &[u8]) -> anyhow::Result<Vec<(String, String)>> {
    let mut reader = png::Decoder::new(std::io::Cursor::new(data)).read_info()?;
    let mut buf = vec![0; reader.output_buffer_size()];
    reader.next_frame(&mut buf)?;
    reader.finish()?;
    let info = reader.info();
    let mut out: Vec<(String, String)> =
        info.uncompressed_latin1_text.iter().map(|t| (t.keyword.clone(), t.text.clone())).collect();
    for t in &info.utf8_text {
        out.push((t.keyword.clone(), t.get_text()?));
    }
    Ok(out)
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

    #[test]
    fn png_metadata_roundtrip() -> anyhow::Result<()> {
        let t = candle_core::Tensor::zeros((1, 3, 8, 16), candle_core::DType::U8, &candle_core::Device::Cpu)?;
        let meta = vec![
            ("prompt".to_string(), "a cat, photo".to_string()),
            ("seed".to_string(), "42".to_string()),
            ("negative_prompt".to_string(), "flou, ✗ unicode".to_string()),
        ];
        let png = super::tensor_to_png_with_metadata(&t, &meta)?;
        let img = image::load_from_memory(&png)?;
        assert_eq!((img.width(), img.height()), (16, 8));
        let mut read = super::read_png_text(&png)?;
        read.sort();
        let mut expected = meta.clone();
        expected.sort();
        assert_eq!(read, expected);
        Ok(())
    }
}

