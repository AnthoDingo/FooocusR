//! Prompt expansion (in the spirit of Fooocus "V2").
//!
//! Fooocus appends descriptive words to the prompt using a fine-tuned GPT-2.
//! Here we provide a [`PromptExpander`] trait and a lightweight, deterministic
//! [`WordBankExpander`]: it picks tags from original word banks, chosen by
//! keywords found in the prompt and a seed (same prompt + seed => same output).
//!
//! Future work — GPT-2 expander: candle-transformers (0.3.3, still true in 0.11.1) ships no GPT-2
//! model. `bigcode.rs` (GPTBigCode) is the closest architecture
//! (learned positions, fused `c_attn`, `multi_query: false` gives MHA), but
//! HF GPT-2 checkpoints store Conv1D weights transposed and use different
//! tensor names, so loading would need a remapping/transposing VarBuilder plus
//! a sampling loop. That is left for a later candle upgrade or a dedicated
//! port; the intended layout is `models_dir/prompt_expansion/{model.safetensors,tokenizer.json}`.

/// Something that rewrites a prompt by appending descriptive words.
pub trait PromptExpander: Send + Sync {
    fn expand(&self, prompt: &str, seed: u64) -> String;
}

/// Small splitmix64 PRNG: deterministic, dependency-free.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const QUALITY: &[&str] = &[
    "finely crafted", "rich detail", "balanced composition", "crisp focus",
    "refined textures", "clean edges", "harmonious colors", "polished finish",
    "carefully composed", "high fidelity",
];

const LIGHTING: &[&str] = &[
    "soft diffused light", "warm rim light", "gentle morning glow",
    "dramatic side lighting", "subtle ambient occlusion", "glowing highlights",
    "moody low key light", "luminous backlight",
];

const DETAIL: &[&str] = &[
    "intricate surface detail", "delicate fine lines", "subtle color variation",
    "layered depth", "tactile materials", "nuanced shading", "vivid accents",
];

/// Topic banks triggered by keywords in the prompt.
const TOPICS: &[(&[&str], &[&str])] = &[
    (
        &["portrait", "face", "woman", "man", "girl", "boy", "person", "people"],
        &["expressive eyes", "natural skin texture", "thoughtful expression", "flattering light on the face"],
    ),
    (
        &["landscape", "mountain", "forest", "sea", "ocean", "lake", "valley", "sky"],
        &["vast sense of scale", "atmospheric perspective", "distant haze", "sweeping vista"],
    ),
    (
        &["city", "street", "building", "architecture", "town"],
        &["strong leading lines", "weathered facades", "bustling ambience", "geometric structure"],
    ),
    (
        &["cat", "dog", "animal", "bird", "horse", "fox", "wolf"],
        &["soft fur detail", "alert posture", "lifelike anatomy", "curious gaze"],
    ),
    (
        &["food", "cake", "dish", "fruit", "coffee"],
        &["appetizing presentation", "fresh glistening surfaces", "styled table setting"],
    ),
    (
        &["robot", "spaceship", "futuristic", "cyber", "mech"],
        &["sleek engineered panels", "glowing interface lights", "precise mechanical detail"],
    ),
];

/// Deterministic keyword + seed based expander.
#[derive(Default, Clone, Copy)]
pub struct WordBankExpander;

impl WordBankExpander {
    fn pick<'a>(rng: &mut SplitMix64, bank: &[&'a str], n: usize, out: &mut Vec<&'a str>) {
        let mut tries = 0;
        let mut added = 0;
        while added < n && tries < bank.len() * 4 {
            tries += 1;
            let w = bank[rng.below(bank.len())];
            if !out.contains(&w) {
                out.push(w);
                added += 1;
            }
        }
    }
}

impl PromptExpander for WordBankExpander {
    fn expand(&self, prompt: &str, seed: u64) -> String {
        let base = prompt.trim().trim_end_matches(',').trim();
        // Mix the prompt into the seed so different prompts diverge.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in base.bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
        let mut rng = SplitMix64(seed ^ h);
        let lower = base.to_lowercase();
        let words: Vec<&str> = lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();

        let mut tags: Vec<&str> = Vec::new();
        for (keys, bank) in TOPICS {
            if keys.iter().any(|k| words.iter().any(|w| w == k || w.strip_suffix('s') == Some(k))) {
                Self::pick(&mut rng, bank, 2, &mut tags);
            }
        }
        Self::pick(&mut rng, LIGHTING, 1, &mut tags);
        Self::pick(&mut rng, DETAIL, 1, &mut tags);
        Self::pick(&mut rng, QUALITY, 2, &mut tags);
        // Drop tags already present in the prompt.
        tags.retain(|t| !lower.contains(t));

        if tags.is_empty() {
            base.to_string()
        } else if base.is_empty() {
            tags.join(", ")
        } else {
            format!("{}, {}", base, tags.join(", "))
        }
    }
}

/// Default expander used when expansion is enabled.
pub fn default_expander() -> &'static dyn PromptExpander {
    static E: WordBankExpander = WordBankExpander;
    &E
}

static ENABLED_BY_DEFAULT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sets the config-level default (`Config::prompt_expansion`).
pub fn set_enabled_by_default(v: bool) {
    ENABLED_BY_DEFAULT.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// Request value wins; otherwise the config default.
pub fn is_enabled(request: Option<bool>) -> bool {
    request.unwrap_or_else(|| ENABLED_BY_DEFAULT.load(std::sync::atomic::Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_seed() {
        let e = WordBankExpander;
        let a = e.expand("a portrait of a woman", 42);
        assert_eq!(a, e.expand("a portrait of a woman", 42));
        assert!(a.starts_with("a portrait of a woman, "));
        assert!(a.len() > "a portrait of a woman".len());
    }

    #[test]
    fn seed_changes_output() {
        let e = WordBankExpander;
        let outs: std::collections::HashSet<String> =
            (0..8).map(|s| e.expand("a mountain lake", s)).collect();
        assert!(outs.len() > 1);
    }

    #[test]
    fn keyword_topics_used() {
        let e = WordBankExpander;
        let topic = TOPICS[3].1; // animals
        let out = e.expand("a cat on a sofa", 7);
        assert!(topic.iter().any(|t| out.contains(t)), "{}", out);
    }

    #[test]
    fn no_duplicate_tags() {
        let e = WordBankExpander;
        for s in 0..20 {
            let out = e.expand("city street", s);
            let parts: Vec<&str> = out.split(", ").collect();
            let set: std::collections::HashSet<&&str> = parts.iter().collect();
            assert_eq!(parts.len(), set.len(), "{}", out);
        }
    }
}
