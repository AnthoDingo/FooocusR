//! Style system: each style wraps the user prompt in a positive template
//! (containing `{prompt}`) and contributes a negative prompt.
//!
//! Built-in styles are embedded from `assets/styles.json`. User styles are
//! loaded from `config.styles_dir` if set, otherwise `models_dir/../styles`.
//! A user style with the same name as a built-in one overrides it.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::core::config::Config;

const BUILTIN_STYLES: &str = include_str!("../assets/styles.json");

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Style {
    pub name: String,
    /// Positive template; `{prompt}` is replaced by the user prompt.
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
}

impl Style {
    fn apply(&self, prompt: &str) -> String {
        if self.prompt.contains("{prompt}") {
            self.prompt.replace("{prompt}", prompt)
        } else if self.prompt.trim().is_empty() {
            prompt.to_string()
        } else {
            format!("{}, {}", prompt, self.prompt)
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct StyleRegistry {
    styles: Vec<Style>,
}

impl StyleRegistry {
    pub fn builtin() -> Self {
        let styles: Vec<Style> =
            serde_json::from_str(BUILTIN_STYLES).expect("assets/styles.json is invalid");
        StyleRegistry { styles }
    }

    /// Built-ins plus user styles from the configured directory.
    pub fn from_config(config: &Config) -> Self {
        let mut reg = Self::builtin();
        let dir = user_styles_dir(config);
        if let Err(e) = reg.load_dir(&dir) {
            log::warn!("Could not load user styles from {:?}: {}", dir, e);
        }
        reg
    }

    /// Loads every `*.json` file (an array of styles) from `dir`.
    /// A missing directory is not an error.
    pub fn load_dir(&mut self, dir: &Path) -> anyhow::Result<()> {
        if !dir.is_dir() {
            return Ok(());
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map(|x| x == "json").unwrap_or(false))
            .collect();
        files.sort();
        for f in files {
            match std::fs::read_to_string(&f)
                .map_err(anyhow::Error::from)
                .and_then(|s| serde_json::from_str::<Vec<Style>>(&s).map_err(Into::into))
            {
                Ok(list) => list.into_iter().for_each(|s| self.insert(s)),
                Err(e) => log::warn!("Skipping style file {:?}: {}", f, e),
            }
        }
        Ok(())
    }

    pub fn insert(&mut self, style: Style) {
        match self.styles.iter_mut().find(|s| s.name.eq_ignore_ascii_case(&style.name)) {
            Some(existing) => *existing = style,
            None => self.styles.push(style),
        }
    }

    pub fn get(&self, name: &str) -> Option<&Style> {
        self.styles.iter().find(|s| s.name.eq_ignore_ascii_case(name))
    }

    pub fn list(&self) -> &[Style] {
        &self.styles
    }

    /// Applies styles in order (each wraps the result of the previous one) and
    /// returns `(positive, negative)`. Negatives are joined with ", ".
    /// Unknown style names produce an error naming the style.
    pub fn apply(&self, prompt: &str, names: &[String]) -> Result<(String, String), String> {
        let mut positive = prompt.to_string();
        let mut negatives: Vec<&str> = Vec::new();
        for name in names {
            let style = self
                .get(name)
                .ok_or_else(|| format!("Unknown style '{}'", name))?;
            positive = style.apply(&positive);
            let neg = style.negative_prompt.trim();
            if !neg.is_empty() {
                negatives.push(neg);
            }
        }
        Ok((positive, negatives.join(", ")))
    }
}

fn user_styles_dir(config: &Config) -> PathBuf {
    match &config.styles_dir {
        Some(d) => d.clone(),
        None => config
            .models_dir
            .parent()
            .map(|p| p.join("styles"))
            .unwrap_or_else(|| PathBuf::from("styles")),
    }
}

static REGISTRY: OnceLock<StyleRegistry> = OnceLock::new();

/// Initialises the global registry from the config (call once at startup).
pub fn init(config: &Config) {
    let _ = REGISTRY.set(StyleRegistry::from_config(config));
}

/// Global registry; falls back to built-ins if `init` was never called.
pub fn registry() -> &'static StyleRegistry {
    REGISTRY.get_or_init(StyleRegistry::builtin)
}

/// Merges the legacy `style` field and the `styles` list into one list.
pub fn requested_styles(style: Option<&str>, styles: Option<&[String]>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(s) = style {
        out.push(s.to_string());
    }
    if let Some(list) = styles {
        for s in list {
            if !out.iter().any(|o| o.eq_ignore_ascii_case(s)) {
                out.push(s.clone());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_has_valid_styles() {
        let reg = StyleRegistry::builtin();
        assert!(reg.list().len() >= 30);
        for s in reg.list() {
            assert!(s.prompt.contains("{prompt}"), "style {} lacks {{prompt}}", s.name);
        }
        assert!(reg.get("general").is_some());
        assert!(reg.get("Realistic").is_some());
    }

    #[test]
    fn apply_single_style() {
        let reg = StyleRegistry::builtin();
        let (p, n) = reg.apply("a cat", &["watercolor".into()]).unwrap();
        assert_eq!(p, "loose watercolor of a cat, bleeding washes, paper texture, delicate pastel tones");
        assert!(n.contains("photo"));
    }

    #[test]
    fn apply_multiple_styles_and_general() {
        let reg = StyleRegistry::builtin();
        let (p, n) = reg.apply("a cat", &["general".into()]).unwrap();
        assert_eq!((p.as_str(), n.as_str()), ("a cat", ""));
        let (p, n) = reg
            .apply("a cat", &["pixel-art".into(), "cyberpunk".into()])
            .unwrap();
        assert!(p.starts_with("pixel art of a cat"));
        assert!(p.contains("neon megacity"));
        assert!(n.contains("blurry") && n.contains("medieval"));
    }

    #[test]
    fn unknown_style_errors() {
        let reg = StyleRegistry::builtin();
        assert!(reg.apply("x", &["nope".into()]).unwrap_err().contains("nope"));
    }

    #[test]
    fn user_styles_override_and_load() {
        let dir = std::env::temp_dir().join(format!("fooocusr_styles_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("mine.json"),
            r#"[{"name":"mine","prompt":"<{prompt}>","negative_prompt":"bad"},
                {"name":"anime","prompt":"ANIME {prompt}"}]"#,
        )
        .unwrap();
        let mut reg = StyleRegistry::builtin();
        let before = reg.list().len();
        reg.load_dir(&dir).unwrap();
        assert_eq!(reg.list().len(), before + 1);
        assert_eq!(reg.apply("x", &["mine".into()]).unwrap(), ("<x>".into(), "bad".into()));
        assert_eq!(reg.apply("x", &["anime".into()]).unwrap().0, "ANIME x");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn requested_merges_legacy_field() {
        let v = requested_styles(Some("anime"), Some(&["anime".into(), "clay".into()]));
        assert_eq!(v, vec!["anime".to_string(), "clay".to_string()]);
        assert!(requested_styles(None, None).is_empty());
    }
}
