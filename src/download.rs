//! Téléchargement automatique des poids manquants depuis Hugging Face
//! (`--download-models` ou `"auto_download_models": true` dans config.json).
//!
//! Les fichiers sont pris au format diffusers (f16) et rangés dans la disposition que
//! FooocusR lit (`unet.safetensors`, `vae.safetensors`, `clip/`, `clip2/`). Seuls les
//! fichiers absents sont téléchargés ; un téléchargement interrompu (`*.part`) reprend
//! là où il s'était arrêté. Le proxy (`HTTPS_PROXY`) et le magasin de certificats du
//! système sont utilisés ; `HF_TOKEN`, s'il est défini, est envoyé à Hugging Face.
use crate::models::sd::SdVersion;
use anyhow::{Context, Result};
use std::io::{Read, Write};
use std::path::Path;

const HF: &str = "https://huggingface.co";
/// Modèle SDXL par défaut : Juggernaut XL (le modèle par défaut de Fooocus est la v8,
/// publiée uniquement en checkpoint ; la v9 existe au format diffusers).
const XL_REPO: &str = "RunDiffusion/Juggernaut-XL-v9";
/// VAE SDXL stable en f16 (le VAE d'origine déborde en NaN).
const XL_VAE: (&str, &str) = ("madebyollin/sdxl-vae-fp16-fix", "diffusion_pytorch_model.safetensors");
const CLIP_L_TOKENIZER: (&str, &str) = ("openai/clip-vit-large-patch14", "tokenizer.json");
const CLIP_G_TOKENIZER: (&str, &str) = ("laion/CLIP-ViT-bigG-14-laion2B-39B-b160k", "tokenizer.json");

/// (fichier local relatif à models_dir, dépôt Hugging Face, fichier dans le dépôt).
fn sources(version: SdVersion) -> Result<Vec<(&'static str, &'static str, &'static str)>> {
    let diffusers = |repo: &'static str| {
        vec![
            ("unet.safetensors", repo, "unet/diffusion_pytorch_model.fp16.safetensors"),
            ("clip/model.safetensors", repo, "text_encoder/model.fp16.safetensors"),
            ("clip/tokenizer.json", CLIP_L_TOKENIZER.0, CLIP_L_TOKENIZER.1),
        ]
    };
    Ok(match version {
        SdVersion::V1_5 => {
            let repo = "stable-diffusion-v1-5/stable-diffusion-v1-5";
            let mut v = diffusers(repo);
            v.push(("vae.safetensors", repo, "vae/diffusion_pytorch_model.fp16.safetensors"));
            v
        }
        SdVersion::Xl | SdVersion::XlTurbo => {
            let repo = if version == SdVersion::Xl { XL_REPO } else { "stabilityai/sdxl-turbo" };
            let mut v = diffusers(repo);
            v.extend([
                ("clip2/model.safetensors", repo, "text_encoder_2/model.fp16.safetensors"),
                ("clip2/tokenizer.json", CLIP_G_TOKENIZER.0, CLIP_G_TOKENIZER.1),
                ("vae.safetensors", XL_VAE.0, XL_VAE.1),
            ]);
            v
        }
        SdVersion::V2_1 => anyhow::bail!(
            "Téléchargement automatique indisponible pour SD 2.1 (plus publié par Stability AI) : \
             placez les poids à la main ou utilisez sd_version \"xl\" ou \"v1.5\""
        ),
    })
}

/// Version à télécharger : celle de la config ; "auto" sans aucun poids => SDXL
/// (comme Fooocus), "auto" avec un `clip/` existant => la détection habituelle.
pub fn version_to_fetch(models_dir: &Path, sd_version: &str) -> Result<SdVersion> {
    if sd_version.trim().is_empty() || sd_version.eq_ignore_ascii_case("auto") {
        let xl = models_dir.join("clip2").is_dir() || !models_dir.join("clip").is_dir();
        return Ok(if xl { SdVersion::Xl } else { SdVersion::V1_5 });
    }
    SdVersion::parse(sd_version)
}

/// Télécharge les poids manquants de `version` dans `models_dir`.
pub fn ensure_models(models_dir: &Path, version: SdVersion) -> Result<()> {
    let missing: Vec<_> = crate::health::missing_weight_files(models_dir, version);
    if missing.is_empty() {
        return Ok(());
    }
    let agent = agent();
    for (local, repo, file) in sources(version)? {
        let dest = models_dir.join(local);
        if !missing.contains(&dest) {
            continue;
        }
        let url = format!("{HF}/{repo}/resolve/main/{file}");
        log::info!("Downloading {} -> {}", url, dest.display());
        download(&agent, &url, &dest).with_context(|| format!("téléchargement de {url}"))?;
    }
    Ok(())
}

fn agent() -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder().root_certs(ureq::tls::RootCerts::PlatformVerifier).build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .user_agent(concat!("FooocusR/", env!("CARGO_PKG_VERSION")))
        // Pas de délai global (fichiers de plusieurs Go), mais une connexion qui ne répond plus échoue.
        .timeout_connect(Some(std::time::Duration::from_secs(30)))
        .timeout_recv_body(Some(std::time::Duration::from_secs(120)))
        .build()
        .into()
}

/// Télécharge `url` dans `dest` via `dest.part` (reprise avec Range si le fichier partiel existe).
fn download(agent: &ureq::Agent, url: &str, dest: &Path) -> Result<()> {
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let part = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|e| e.to_str()).unwrap_or("")
    ));
    let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let mut req = agent.get(url);
    if have > 0 {
        req = req.header("Range", &format!("bytes={have}-"));
    }
    if let Ok(token) = std::env::var("HF_TOKEN") {
        if !token.trim().is_empty() {
            req = req.header("Authorization", &format!("Bearer {}", token.trim()));
        }
    }
    let resp = match req.call() {
        Ok(r) => r,
        // Fichier partiel déjà complet (ou plus grand que le fichier distant) : on recommence.
        Err(ureq::Error::StatusCode(416)) => {
            std::fs::remove_file(&part)?;
            return download(agent, url, dest);
        }
        Err(ureq::Error::StatusCode(c @ (401 | 403))) => anyhow::bail!(
            "accès refusé (HTTP {c}) : ce modèle demande peut-être d'accepter sa licence sur \
             Hugging Face et de définir la variable d'environnement HF_TOKEN"
        ),
        Err(e) => return Err(e.into()),
    };
    let resumed = resp.status() == 206;
    let remaining: Option<u64> = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse().ok());
    let start = if resumed { have } else { 0 };
    let total = remaining.map(|r| r + start);
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(&part)?;
    if resumed {
        log::info!("Resuming at {:.0} MB", start as f64 / 1e6);
    }

    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut last_log) = (start, std::time::Instant::now());
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        done += n as u64;
        if last_log.elapsed().as_secs() >= 10 {
            last_log = std::time::Instant::now();
            match total {
                Some(t) => log::info!("  {:.0} / {:.0} MB ({:.0} %)", done as f64 / 1e6, t as f64 / 1e6, done as f64 * 100.0 / t as f64),
                None => log::info!("  {:.0} MB", done as f64 / 1e6),
            }
        }
    }
    file.sync_all()?;
    drop(file);
    if let Some(t) = total {
        anyhow::ensure!(done == t, "téléchargement incomplet ({done} / {t} octets) : relancez pour reprendre");
    }
    std::fs::rename(&part, dest)?;
    log::info!("  done: {} ({:.0} MB)", dest.display(), done as f64 / 1e6);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sources_cover_expected_files() {
        for v in [SdVersion::V1_5, SdVersion::Xl, SdVersion::XlTurbo] {
            let local: Vec<_> = sources(v).unwrap().into_iter().map(|s| s.0).collect();
            for f in crate::health::expected_weight_files(v) {
                assert!(local.contains(&f), "{v:?}: {f} sans source");
            }
        }
        assert!(sources(SdVersion::V2_1).is_err());
    }

    #[test]
    fn auto_version_defaults_to_xl_when_empty() {
        let dir = std::env::temp_dir().join(format!("fooocusr_dl_{}", std::process::id()));
        assert_eq!(version_to_fetch(&dir, "auto").unwrap(), SdVersion::Xl);
        std::fs::create_dir_all(dir.join("clip")).unwrap();
        assert_eq!(version_to_fetch(&dir, "auto").unwrap(), SdVersion::V1_5);
        assert_eq!(version_to_fetch(&dir, "xl_turbo").unwrap(), SdVersion::XlTurbo);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Téléchargement réel d'un petit fichier (réseau) : `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn downloads_a_tokenizer() {
        let dir = std::env::temp_dir().join(format!("fooocusr_dl_net_{}", std::process::id()));
        let dest = dir.join("clip/tokenizer.json");
        let url = format!("{HF}/{}/resolve/main/{}", CLIP_L_TOKENIZER.0, CLIP_L_TOKENIZER.1);
        download(&agent(), &url, &dest).unwrap();
        assert!(std::fs::metadata(&dest).unwrap().len() > 1_000_000);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
