// Utilitaires de traitement d'image et de fichiers

pub fn load_image(path: &str) -> anyhow::Result<image::DynamicImage> {
    Ok(image::open(path)?)
}
