// Utilitaires de traitement d'image et de fichiers
pub mod image_processing;
pub mod tensor_utils;

pub fn load_image(path: &str) -> anyhow::Result<image::DynamicImage> {
    Ok(image::open(path)?)
}
