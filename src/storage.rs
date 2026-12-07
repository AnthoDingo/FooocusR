//! Sauvegarde des images générées et métadonnées PNG.
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Paramètres effectifs d'une image, intégrés au PNG (chunks texte).
#[derive(Debug, Clone)]
pub struct ImageMetadata {
    pub prompt: String,
    pub negative_prompt: String,
    pub styles: Vec<String>,
    pub seed: u64,
    pub steps: u32,
    pub cfg: f32,
    pub scheduler: String,
    pub width: u32,
    pub height: u32,
    pub sd_version: String,
}

impl ImageMetadata {
    /// Paires (mot-clé, valeur) ; les champs optionnels vides sont omis.
    pub fn to_pairs(&self) -> Vec<(String, String)> {
        let mut v = vec![
            ("prompt", self.prompt.clone()),
            ("negative_prompt", self.negative_prompt.clone()),
            ("styles", self.styles.join(",")),
            ("seed", self.seed.to_string()),
            ("steps", self.steps.to_string()),
            ("cfg", self.cfg.to_string()),
            ("scheduler", self.scheduler.clone()),
            ("size", format!("{}x{}", self.width, self.height)),
            ("sd_version", self.sd_version.clone()),
            ("software", format!("FooocusR {}", env!("CARGO_PKG_VERSION"))),
        ];
        v.retain(|(k, val)| !val.is_empty() || *k == "prompt");
        v.into_iter().map(|(k, val)| (k.to_string(), val)).collect()
    }
}

/// (année, mois, jour) UTC pour un nombre de jours depuis 1970-01-01 (algorithme de H. Hinnant).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// output_dir/YYYY-MM-DD/<unix_millis>_<seed>.png (date UTC).
pub fn output_path(output_dir: &Path, time: SystemTime, seed: u64) -> PathBuf {
    let ms = time.duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    let (y, m, d) = civil_from_days((ms / 86_400_000) as i64);
    output_dir.join(format!("{:04}-{:02}-{:02}", y, m, d)).join(format!("{}_{}.png", ms, seed))
}

/// Écrit le PNG sur disque sans écraser de fichier existant ; renvoie le chemin créé.
pub fn save_png(output_dir: &Path, seed: u64, png: &[u8]) -> anyhow::Result<PathBuf> {
    let base = output_path(output_dir, SystemTime::now(), seed);
    if let Some(dir) = base.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("image").to_string();
    let mut path = base.clone();
    let mut i = 1;
    loop {
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                std::io::Write::write_all(&mut f, png)?;
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                path = base.with_file_name(format!("{}_{}.png", stem, i));
                i += 1;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// Chemin relatif à `output_dir` (séparateurs `/`), renvoyé aux clients pour la suppression.
pub fn relative_name(output_dir: &Path, path: &Path) -> Option<String> {
    let rel = path.strip_prefix(output_dir).ok()?;
    let parts: Vec<_> = rel.components().map(|c| c.as_os_str().to_str()).collect::<Option<_>>()?;
    Some(parts.join("/"))
}

/// Valide un nom relatif reçu d'un client : uniquement des composants simples
/// (pas de `..`, de racine ni de lecteur), au plus 2 niveaux, extension `.png`.
fn checked_relative(rel: &str) -> Option<PathBuf> {
    let parts: Vec<&str> = rel.split('/').collect();
    let ok_part = |p: &&str| {
        !p.is_empty() && *p != "." && *p != ".." && p.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    if parts.is_empty() || parts.len() > 2 || !parts.iter().all(ok_part) || !rel.ends_with(".png") {
        return None;
    }
    Some(parts.iter().collect())
}

#[derive(Debug, PartialEq)]
pub enum DeleteError {
    Invalid,
    NotFound,
}

/// Supprime une image de `output_dir` (et son dossier du jour s'il devient vide).
pub fn delete_output(output_dir: &Path, rel: &str) -> Result<(), DeleteError> {
    let rel = checked_relative(rel).ok_or(DeleteError::Invalid)?;
    let path = output_dir.join(&rel);
    // Défense en profondeur : le fichier réel doit rester sous output_dir.
    let (Ok(root), Ok(real)) = (output_dir.canonicalize(), path.canonicalize()) else {
        return Err(DeleteError::NotFound);
    };
    if !real.starts_with(&root) || !real.is_file() {
        return Err(DeleteError::NotFound);
    }
    std::fs::remove_file(&real).map_err(|_| DeleteError::NotFound)?;
    if let Some(dir) = real.parent().filter(|d| *d != root) {
        let _ = std::fs::remove_dir(dir); // échoue simplement s'il n'est pas vide
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delete_output_validates_names() {
        let dir = std::env::temp_dir().join(format!("fooocusr_del_{}", std::process::id()));
        let path = save_png(&dir, 42, b"png").unwrap();
        let rel = relative_name(&dir, &path).unwrap();
        assert!(rel.contains('/') && rel.ends_with("_42.png"));
        for bad in ["../x.png", "/etc/x.png", "a/b/c.png", "x.txt", "a\\..\\b.png", ""] {
            assert_eq!(delete_output(&dir, bad), Err(DeleteError::Invalid), "{bad}");
        }
        assert_eq!(delete_output(&dir, "2000-01-01/none.png"), Err(DeleteError::NotFound));
        assert_eq!(delete_output(&dir, &rel), Ok(()));
        assert!(!path.exists() && !path.parent().unwrap().exists());
        assert_eq!(delete_output(&dir, &rel), Err(DeleteError::NotFound));
        let _ = std::fs::remove_dir_all(&dir);
    }

    use std::time::Duration;

    #[test]
    fn output_path_uses_utc_date_and_seed() {
        let t = UNIX_EPOCH + Duration::from_millis(1_764_939_600_123); // 2025-12-05T13:00:00.123Z
        let p = output_path(Path::new("out"), t, 42);
        assert_eq!(p, Path::new("out/2025-12-05/1764939600123_42.png"));
        assert_eq!(output_path(Path::new("o"), UNIX_EPOCH, 1), Path::new("o/1970-01-01/0_1.png"));
        let leap = UNIX_EPOCH + Duration::from_secs(951_782_400); // 2000-02-29
        assert!(output_path(Path::new("o"), leap, 1).starts_with("o/2000-02-29"));
    }

    #[test]
    fn save_png_writes_without_overwriting() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("fooocusr-storage-{}", std::process::id()));
        let a = save_png(&dir, 7, b"a")?;
        let b = save_png(&dir, 7, b"b")?;
        assert_ne!(a, b);
        assert_eq!(std::fs::read(&a)?, b"a");
        assert_eq!(std::fs::read(&b)?, b"b");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn metadata_pairs_include_parameters() {
        let m = ImageMetadata {
            prompt: "cat".into(),
            negative_prompt: String::new(),
            styles: vec!["A".into(), "B".into()],
            seed: 3,
            steps: 20,
            cfg: 7.5,
            scheduler: "ddim".into(),
            width: 512,
            height: 768,
            sd_version: "v1.5".into(),
        };
        let p = m.to_pairs();
        let get = |k: &str| p.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.as_str());
        assert_eq!(get("styles"), Some("A,B"));
        assert_eq!(get("size"), Some("512x768"));
        assert_eq!(get("negative_prompt"), None);
        assert!(get("software").unwrap().starts_with("FooocusR "));
    }
}
