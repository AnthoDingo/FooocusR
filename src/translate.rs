//! Traduction locale et automatique du prompt vers l'anglais.
//!
//! L'encodeur de texte de Stable Diffusion (CLIP) ne comprend vraiment que
//! l'anglais. La langue du prompt est détectée (crate `whatlang`) et, si ce
//! n'est pas de l'anglais, le texte est traduit par un modèle Marian → anglais :
//! un modèle dédié quand il existe (`romance` : fr/es/it/pt/ro/ca/gl, `de`, `pl`),
//! sinon le modèle multilingue `mul` (Helsinki-NLP/opus-mt-mul-en, 100+ langues).
//! Chaque modèle est un dossier `models_dir/translate/<nom>/` (voir
//! `.github/scripts/convert_marian.py`) : `config.json`, `model.safetensors`,
//! `tokenizer-source.json`, `tokenizer-target.json` (~150 Mo, chargé au premier
//! usage, sur CPU).

use anyhow::Context;
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::marian;
use std::path::{Path, PathBuf};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use tokenizers::Tokenizer;

/// Longueur maximale (en tokens) de la traduction d'un prompt.
const MAX_OUTPUT_TOKENS: usize = 256;

struct Translator {
    model: marian::MTModel,
    config: marian::Config,
    source: Tokenizer,
    target: Tokenizer,
}

impl Translator {
    fn load(dir: &Path) -> anyhow::Result<Self> {
        let cfg_path = dir.join("config.json");
        let config: marian::Config = serde_json::from_str(
            &std::fs::read_to_string(&cfg_path).with_context(|| format!("cannot read {}", cfg_path.display()))?,
        )
        .with_context(|| format!("invalid {}", cfg_path.display()))?;
        let tok = |f: &str| Tokenizer::from_file(dir.join(f)).map_err(|e| anyhow::anyhow!("{}: {}", dir.join(f).display(), e));
        let source = tok("tokenizer-source.json")?;
        let target = tok("tokenizer-target.json")?;
        let weights = dir.join("model.safetensors");
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, &Device::Cpu) }
            .with_context(|| format!("cannot read {}", weights.display()))?;
        let model = marian::MTModel::new(&config, vb)?;
        Ok(Self { model, config, source, target })
    }

    /// Traduction gloutonne d'un texte court.
    fn translate(&mut self, text: &str) -> anyhow::Result<String> {
        let mut ids = self.source.encode(text, true).map_err(anyhow::Error::msg)?.get_ids().to_vec();
        ids.truncate(self.config.max_position_embeddings - 1);
        ids.push(self.config.eos_token_id);
        let input = Tensor::new(ids.as_slice(), &Device::Cpu)?.unsqueeze(0)?;
        self.model.reset_kv_cache();
        let encoded = self.model.encoder().forward(&input, 0)?;

        let mut out = vec![self.config.decoder_start_token_id];
        for index in 0..MAX_OUTPUT_TOKENS {
            // Avec le cache KV, seul le dernier token est fourni après la première étape.
            let ctx = if index >= 1 { 1 } else { out.len() };
            let start = out.len().saturating_sub(ctx);
            let xs = Tensor::new(&out[start..], &Device::Cpu)?.unsqueeze(0)?;
            let logits = self.model.decode(&xs, &encoded, start)?;
            let logits = logits.squeeze(0)?;
            let mut last = logits.i(logits.dim(0)? - 1)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            // Comme `bad_words_ids` de transformers : le token de padding n'est jamais généré.
            if let Some(p) = last.get_mut(self.config.pad_token_id as usize) {
                *p = f32::NEG_INFINITY;
            }
            let next = last
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(self.config.eos_token_id);
            if next == self.config.eos_token_id || next == self.config.forced_eos_token_id {
                break;
            }
            out.push(next);
        }
        let text = self.target.decode(&out[1..], true).map_err(anyhow::Error::msg)?;
        Ok(text.trim().to_string())
    }
}

const FILES: [&str; 4] = ["config.json", "model.safetensors", "tokenizer-source.json", "tokenizer-target.json"];

fn model_dir(models_dir: &Path, name: &str) -> PathBuf {
    models_dir.join("translate").join(name)
}

fn present(models_dir: &Path, name: &str) -> bool {
    FILES.iter().all(|f| model_dir(models_dir, name).join(f).is_file())
}

/// Modèle dédié à une langue (code ISO 639-3), s'il existe.
fn dedicated(lang: &str) -> Option<&'static str> {
    match lang {
        "fra" | "spa" | "ita" | "por" | "ron" | "cat" | "glg" => Some("romance"),
        "deu" => Some("de"),
        "pol" => Some("pl"),
        _ => None,
    }
}

/// Modèle à utiliser pour `lang` : le dédié s'il est installé, sinon `mul`.
fn model_for(models_dir: &Path, lang: &str) -> Option<&'static str> {
    dedicated(lang).filter(|m| present(models_dir, m)).or_else(|| present(models_dir, "mul").then_some("mul"))
}

/// Vrai si au moins un modèle de traduction est installé.
pub fn available(models_dir: &Path) -> bool {
    ["mul", "romance", "de", "pl"].iter().any(|m| present(models_dir, m))
}

/// Langue détectée (code ISO 639-3, ex. "fra") si `text` doit être traduit,
/// `None` s'il est (probablement) déjà en anglais.
pub fn needs_translation(text: &str) -> Option<&'static str> {
    // Liste restreinte : la détection est bien plus fiable sur des textes courts.
    use whatlang::Lang::*;
    let detector = whatlang::Detector::with_allowlist(vec![
        Eng, Fra, Spa, Ita, Deu, Por, Pol, Nld, Swe, Dan, Nob, Fin, Ces, Slk, Slv, Hrv, Ron, Hun, Tur,
        Rus, Ukr, Bul, Ell, Ara, Heb, Hin, Cmn, Jpn, Kor, Vie, Ind, Tha, Lit, Lav, Est, Cat,
    ]);
    let info = detector.detect(text)?;
    if info.lang() == whatlang::Lang::Eng {
        return None;
    }
    // Sur un texte court en ASCII (« a pug, 4k »), la détection est peu fiable :
    // on ne traduit que si elle est sûre ou si le texte a des lettres non ASCII.
    let non_ascii = text.chars().any(|c| c.is_alphabetic() && !c.is_ascii());
    (info.is_reliable() || non_ascii || info.confidence() >= 0.5).then(|| info.lang().code())
}

type Slot = Arc<OnceLock<Result<Mutex<Translator>, String>>>;
static MODELS: OnceLock<Mutex<HashMap<String, Slot>>> = OnceLock::new();

/// Traduit `text` vers l'anglais, ligne par ligne.
pub fn to_english(models_dir: &Path, name: &str, text: &str) -> anyhow::Result<String> {
    if text.trim().is_empty() {
        return Ok(text.to_string());
    }
    let slot = Arc::clone(
        MODELS.get_or_init(Default::default).lock().unwrap().entry(name.to_string()).or_default(),
    );
    let cell = slot.get_or_init(|| {
        let dir = model_dir(models_dir, name);
        let t0 = std::time::Instant::now();
        match Translator::load(&dir) {
            Ok(t) => {
                log::info!("Translation model '{}' loaded in {:.1}s", name, t0.elapsed().as_secs_f32());
                Ok(Mutex::new(t))
            }
            Err(e) => Err(format!("translation model not available in {}: {e:#}", dir.display())),
        }
    });
    let translator = cell.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut t = translator.lock().unwrap();
    // Phrase par phrase (lignes) : couper aux virgules prive le modèle de contexte.
    let mut lines = Vec::new();
    for line in text.split('\n') {
        lines.push(if line.trim().is_empty() { String::new() } else { t.translate(line.trim())?.trim_end_matches('.').to_string() });
    }
    Ok(lines.join("\n"))
}

/// Traduit `text` si sa langue n'est pas l'anglais ; renvoie le texte final et
/// la langue détectée quand une traduction a eu lieu.
pub fn auto(models_dir: &Path, text: &str) -> anyhow::Result<(String, Option<&'static str>)> {
    let Some(lang) = needs_translation(text) else { return Ok((text.to_string(), None)) };
    match model_for(models_dir, lang) {
        Some(name) => Ok((to_english(models_dir, name, text)?, Some(lang))),
        None => {
            log::warn!("No translation model for '{}' in {}: prompt used as is", lang, models_dir.join("translate").display());
            Ok((text.to_string(), None))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_english_and_others() {
        assert_eq!(needs_translation("a pug sitting on a red sofa, soft light, highly detailed"), None);
        assert_eq!(needs_translation("un carlin assis sur un canapé rouge, lumière douce"), Some("fra"));
        assert_eq!(needs_translation("ein Hund, der am Strand läuft"), Some("deu"));
        assert_eq!(needs_translation("una casa en la montaña con nieve"), Some("spa"));
        assert_eq!(needs_translation(""), None);
    }

    /// Nécessite le modèle : FOOOCUSR_MODELS=<dossier> cargo test --release -- --ignored translate
    #[test]
    #[ignore]
    fn translate_many_languages() {
        let dir = PathBuf::from(std::env::var("FOOOCUSR_MODELS").expect("FOOOCUSR_MODELS"));
        for s in [
            "un carlin assis sur un canapé rouge, lumière douce",
            "un chat noir sur un toit, nuit de pleine lune",
            "una casa en la montaña con nieve, atardecer",
            "un gatto nero su un tetto, notte di luna piena",
            "ein Hund, der am Strand läuft, Sonnenuntergang",
            "um cão a correr na praia, pôr do sol",
            "kot siedzący na czerwonej kanapie",
            "a pug on a red sofa",
        ] {
            let (out, lang) = auto(&dir, s).unwrap();
            println!("{lang:?}: {s}  =>  {out}");
        }
    }
}
