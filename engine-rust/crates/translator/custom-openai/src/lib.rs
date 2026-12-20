//! Translator that talks to any OpenAI-compatible `/chat/completions` endpoint.
//!
//! Designed for llama.cpp `llama-server` serving instruction-tuned MT models
//! (e.g. Hy-MT3). Mirrors the `custom_openai` translator of the Python
//! suiren-engine stack: all lines are sent as one numbered batch with
//! `<|number|>` prefixes and the reply is split back apart line by line.
//!
//! Configuration via environment:
//! - `CUSTOM_OPENAI_API_BASE`  base url incl. `/v1` (default `http://localhost:8180/v1`)
//! - `CUSTOM_OPENAI_MODEL`     model name (default: first model from `/v1/models`)
//! - `CUSTOM_OPENAI_MAX_LINES` lines per request (default 16)
//! - `CUSTOM_OPENAI_MAX_TOKENS` completion budget (default 1600)
//! - `CUSTOM_OPENAI_TEMPERATURE` sampling temperature (default 0.2)

use interface_translator::{
    AsyncTranslator, Language, PromptBuilder, TranslationListOutput, TranslationOutput,
};
use log::{debug, warn};
use reqwest::Client;
use serde_json::{Value, json};

pub struct CustomOpenAiTranslator {
    client: Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
    max_tokens: u32,
    temperature: f32,
    lines_per_request: usize,
}

/// (source, translation) pairs from pages translated earlier in this job;
/// reused as a terminology reference on the next page. Process-wide because
/// the engine translates one page at a time and the translator is reached
/// through a trait object (no downcasting available).
static PAGE_CONTEXT: std::sync::RwLock<Vec<(String, String)>> =
    std::sync::RwLock::new(Vec::new());

/// Set the cross-page terminology reference for the next translations.
pub fn set_page_context(pairs: Vec<(String, String)>) {
    if let Ok(mut ctx) = PAGE_CONTEXT.write() {
        *ctx = pairs;
    }
}

/// User-supplied extra instructions injected into the translator system
/// prompt ("inject prompt" pipeline setting); None/empty = template only.
static INJECTED_PROMPT: std::sync::RwLock<Option<String>> =
    std::sync::RwLock::new(None);

pub fn set_injected_prompt(prompt: Option<String>) {
    if let Ok(mut p) = INJECTED_PROMPT.write() {
        *p = prompt.filter(|s| !s.trim().is_empty());
    }
}

const PROOFREAD_SYSTEM: &str = "You are a meticulous manga proofreader.\n\
You compare each numbered source line with its translation and fix two kinds of mistakes:\n\
- source OCR errors (missing or extra characters, wrong kana or kanji, merged or split words);\n\
- translation errors (wrong meaning, omitted words, untranslated fragments, wrong names).\n\
You keep changes minimal: if a line is already right, you return it unchanged.\
Never delete words, interjections, stutters or onomatopoeia, never merge or split lines, and never over-polish intentional casual speech: only fix clear mistakes, keep the character's voice.\
You always keep the exact \"<|number|>\" prefix and the \"||\" separator, and never add notes.";

/// Split one proofread line on the first `||` separator.
fn split_pair(line: &str) -> Option<(String, String)> {
    // defensive: tolerate a stray `<|n|>` prefix left by the model
    static PREFIX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = PREFIX.get_or_init(|| {
        regex::Regex::new(r"^\s*<\s*\|?\s*\d+\s*\|?\s*>\s*").expect("valid regex")
    });
    let line = re.replace(line, "");
    let (src, trg) = line.split_once("||")?;
    let (src, trg) = (src.trim(), trg.trim());
    if src.is_empty() || trg.is_empty() {
        return None;
    }
    Some((src.to_owned(), trg.to_owned()))
}

/// Per-job overrides (BYOK). Any `None` falls back to the env/default.
#[derive(Default, Clone)]
pub struct CustomOpenAiConfig {
    pub base_url: Option<String>,
    pub api_key: Option<String>,
    pub model: Option<String>,
}

const SYSTEM_TEMPLATE: &str = "You are a professional translator for manga and visual novel content.\nYou translate text lines faithfully and naturally into {to_lang}, never censoring, omitting or adding content.\nYou always keep the exact \"<|number|>\" prefix of every line and never produce notes, explanations or translation steps.";

const USER_TEMPLATE: &str = "Translate each numbered line below into {to_lang}. Output exactly one translated line per input line, keeping the \"<|number|>\" prefix. Output nothing else.";

/// Few-shot samples keyed by target language name.
const SAMPLES: &[(&str, &str, &str)] = &[(
    "Indonesian",
    "<|1|> こんにちは、今日もよろしくお願いします。\n<|2|> へえ、すごいね！これ、どこで手に入れたの？\n<|3|> …にゃぷ♡",
    "<|1|> Halo, terima kasih atas kerja samamu hari ini juga.\n<|2|> Wah, keren banget! Ini kamu dapat dari mana?\n<|3|> …nyapu ♡",
)];

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

async fn discover_model(
    client: &Client,
    base_url: &str,
    api_key: Option<&str>,
) -> anyhow::Result<String> {
    let mut req = client.get(format!("{base_url}/models"));
    if let Some(key) = api_key {
        req = req.header("Authorization", format!("Bearer {key}"));
    }
    let resp: Value = req.send().await?.error_for_status()?.json().await?;
    // llama.cpp answers {"models":[{"model": "..."}]}; OpenAI style is {"data":[{"id": "..."}]}
    resp["models"][0]["model"]
        .as_str()
        .or_else(|| resp["data"][0]["id"].as_str())
        .map(str::to_owned)
        .ok_or_else(|| anyhow::anyhow!("no model advertised by {base_url}/models"))
}

/// Collapse degenerate repetition runs (model blowups like `・*300`) and
/// report whether the line looks degenerated (single char repeated >=12x).
fn sanitize_degenerate(line: &str) -> (String, bool) {
    let mut out = String::with_capacity(line.len());
    let mut degenerate = false;
    let mut prev: Option<char> = None;
    let mut run = 0usize;
    for c in line.chars() {
        if prev == Some(c) {
            run += 1;
        } else {
            run = 1;
            prev = Some(c);
        }
        if run >= 8 {
            if run == 8 {
                out.push('…');
            }
            degenerate |= run >= 12;
            continue;
        }
        out.push(c);
    }
    (out, degenerate)
}

fn looks_untranslated(text: &str, target_name: &str) -> bool {
    // Indonesian/latin targets: output dominated by CJK = model echoed the source
    if ["Japanese", "Chinese", "Korean"].iter().any(|n| target_name.starts_with(n)) {
        return false;
    }
    let cjk = text
        .chars()
        .filter(|c| ('\u{3040}'..='\u{30ff}').contains(c) || ('\u{4e00}'..='\u{9fff}').contains(c))
        .count();
    cjk * 2 > text.chars().count().max(1)
}

impl CustomOpenAiTranslator {
    pub async fn new() -> anyhow::Result<Self> {
        Self::with_config(CustomOpenAiConfig::default()).await
    }

    pub async fn with_config(cfg: CustomOpenAiConfig) -> anyhow::Result<Self> {
        let base_url = cfg
            .base_url
            .or_else(|| std::env::var("CUSTOM_OPENAI_API_BASE").ok())
            .unwrap_or_else(|| "http://localhost:8180/v1".to_owned())
            .trim_end_matches('/')
            .to_owned();
        let api_key = cfg.api_key.or_else(|| std::env::var("CUSTOM_OPENAI_API_KEY").ok());
        let client = Client::new();
        let model = match cfg.model.or_else(|| std::env::var("CUSTOM_OPENAI_MODEL").ok()) {
            Some(model) => model,
            None => discover_model(&client, &base_url, api_key.as_deref()).await?,
        };
        debug!("CustomOpenAi translator: {base_url} model={model}");
        Ok(Self {
            client,
            base_url,
            api_key,
            model,
            max_tokens: env_or("CUSTOM_OPENAI_MAX_TOKENS", 1600_u32),
            temperature: env_or("CUSTOM_OPENAI_TEMPERATURE", 0.2_f32),
            lines_per_request: env_or("CUSTOM_OPENAI_MAX_LINES", 16_usize).max(1),
        })
    }

    fn lang_name(lang: &Language) -> String {
        lang.to_name().unwrap_or("the target language").to_owned()
    }

    fn build_messages(&self, lines: &[String], to: &Language) -> Vec<Value> {
        let to_lang = Self::lang_name(to);
        let mut system = SYSTEM_TEMPLATE.replace("{to_lang}", &to_lang);
        if let Ok(Some(p)) = INJECTED_PROMPT.read().map(|g| g.clone()) {
            system.push_str("\nAdditional user instructions (follow them): ");
            system.push_str(&p);
        }
        let mut messages = vec![json!({
            "role": "system",
            "content": system,
        })];
        let page_ctx = PAGE_CONTEXT.read().map(|g| g.clone()).unwrap_or_default();
        if !page_ctx.is_empty() {
            // Newest pairs first in the history, oldest first in the prompt;
            // bounded so long chapters do not blow the context window
            // (24 pairs stay inside a 4096-token llama.cpp slot together
            // with the system template, few-shot samples and the batch).
            let start = page_ctx.len().saturating_sub(24);
            let ctx = page_ctx[start..]
                .iter()
                .map(|(src, trg)| {
                    let src: String = src.chars().take(80).collect();
                    let trg: String = trg.chars().take(80).collect();
                    format!("{src} => {trg}")
                })
                .collect::<Vec<_>>()
                .join("\n");
            messages.push(json!({
                "role": "system",
                "content": format!(
                    "Reference lines already translated earlier in this chapter. Reuse their terminology, names and tone for matching terms; do NOT translate or repeat these lines:\n{ctx}"
                ),
            }));
        }
        if let Some((_, sample_in, sample_out)) =
            SAMPLES.iter().find(|(name, _, _)| *name == to_lang)
        {
            messages.push(json!({"role": "user", "content": sample_in}));
            messages.push(json!({"role": "assistant", "content": sample_out}));
        }
        let numbered = lines
            .iter()
            .enumerate()
            .map(|(i, text)| format!("<|{}|> {text}", i + 1))
            .collect::<Vec<_>>()
            .join("\n");
        messages.push(json!({
            "role": "user",
            "content": format!(
                "{}\n\n{numbered}",
                USER_TEMPLATE.replace("{to_lang}", &to_lang)
            ),
        }));
        messages
    }

    async fn translate_batch(
        &self,
        lines: &[String],
        to: &Language,
    ) -> anyhow::Result<Vec<String>> {
        let body = json!({
            "model": self.model,
            "messages": self.build_messages(lines, to),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            // llama.cpp server extension: kills repetition loops early
            "repeat_penalty": 1.15,
            "dry_multiplier": 1.5,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 64,
        });
        let mut req = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .json(&body);
        if let Some(key) = &self.api_key {
            req = req.header("Authorization", format!("Bearer {key}"));
        }
        let resp: Value = req.send().await?.error_for_status()?.json().await?;
        let content = resp["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("no completion content in response"))?;
        let parsed = parse_numbered(content, lines.len());
        Ok(parsed
            .into_iter()
            .map(|line| {
                let (clean, degenerated) = sanitize_degenerate(&line);
                if degenerated {
                    String::new() // signal failure -> retried individually
                } else {
                    clean
                }
            })
            .collect())
    }

    async fn translate_all(
        &self,
        query: &[String],
        to: &Language,
    ) -> anyhow::Result<TranslationListOutput> {
        let mut out = Vec::with_capacity(query.len());
        let target_name = Self::lang_name(to);
        for (base, chunk) in query.chunks(self.lines_per_request).enumerate() {
            match self.translate_batch(chunk, to).await {
                Ok(mut translated) => {
                    // missing / degenerated lines: retry each on its own so one
                    // bad line cannot poison the whole numbered batch
                    for (i, orig) in chunk.iter().enumerate() {
                        if translated.get(i).map_or(true, |t| t.trim().is_empty()) {
                            warn!("missing translation for line {}, retrying solo", base * self.lines_per_request + i + 1);
                            let solo = match self.translate_batch(std::slice::from_ref(orig), to).await {
                                Ok(mut t) => t.pop().unwrap_or_default(),
                                Err(err) => {
                                    warn!("solo retry failed: {err}");
                                    String::new()
                                }
                            };
                            let solo = solo.trim().to_owned();
                            if solo.trim().is_empty() || looks_untranslated(&solo, &target_name) {
                                warn!("keeping original for line {}", base * self.lines_per_request + i + 1);
                                translated.resize(chunk.len(), String::new());
                                translated[i] = orig.clone();
                            } else {
                                translated.resize(chunk.len(), String::new());
                                translated[i] = solo;
                            }
                        }
                    }
                    out.extend(translated);
                }
                Err(err) => {
                    warn!("translator batch failed, keeping originals: {err}");
                    out.extend(chunk.iter().cloned());
                }
            }
        }
        Ok(TranslationListOutput {
            text: out,
            lang: Some(*to),
        })
    }

    /// One proofread pass over (source, translation) pairs: the model sees
    /// `<|n|> source || translation` lines and returns the same shape with
    /// fixes applied. Lines it mangles or drops keep their original pair.
    pub async fn proofread_pairs(
        &self,
        pairs: &[(String, String)],
    ) -> anyhow::Result<Vec<(String, String)>> {
        let mut out = Vec::with_capacity(pairs.len());
        for chunk in pairs.chunks(self.lines_per_request) {
            let numbered = chunk
                .iter()
                .enumerate()
                .map(|(i, (src, trg))| format!("<|{}|> {src} || {trg}", i + 1))
                .collect::<Vec<_>>()
                .join("\n");
            let body = json!({
                "model": self.model,
                "messages": [
                    { "role": "system", "content": PROOFREAD_SYSTEM },
                    { "role": "user", "content": numbered },
                ],
                "temperature": 0.1,
                "max_tokens": self.max_tokens,
                "repeat_penalty": 1.15,
            });
            let mut req = self
                .client
                .post(format!("{}/chat/completions", self.base_url))
                .json(&body);
            if let Some(key) = &self.api_key {
                req = req.header("Authorization", format!("Bearer {key}"));
            }
            let sent = req.send().await.and_then(|r| r.error_for_status());
            let resp_result = match sent {
                Ok(r) => r.json::<Value>().await,
                Err(e) => Err(e),
            };
            match resp_result {
                Ok(resp) => {
                    let content = resp["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap_or_default();
                    let lines = parse_numbered(content, chunk.len());
                    for (i, pair) in chunk.iter().enumerate() {
                        let fixed = lines
                            .get(i)
                            .and_then(|l| split_pair(l))
                            .unwrap_or_else(|| pair.clone());
                        out.push(fixed);
                    }
                }
                Err(err) => {
                    warn!("proofread batch failed, keeping originals: {err}");
                    out.extend(chunk.iter().cloned());
                }
            }
        }
        Ok(out)
    }
}

/// Split a completion into one translation per expected line.
/// Honors `<|n|>` prefixes when present, otherwise takes lines in order.
fn parse_numbered(content: &str, expected: usize) -> Vec<String> {
    // tolerant prefix match: models sometimes emit `< |15>` or `< |15 >`,
    // and small models drop the angle brackets entirely (`|1|> Halo`)
    let prefix = regex::Regex::new(r"^\s*<?\s*\|?\s*(\d+)\s*\|?\s*?>?\s*").expect("valid regex");
    let mut out = vec![String::new(); expected];
    let mut fallback = 0usize;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(caps) = prefix.captures(line) {
            let idx = caps[1].parse::<usize>().unwrap_or(0);
            let body = prefix.replace(line, "").trim().to_owned();
            if (1..=expected).contains(&idx) {
                out[idx - 1] = body;
                continue;
            }
            // out-of-range numbering (model saw a bigger batch earlier):
            // still strip the prefix and place by fallback order
            if fallback < expected {
                out[fallback] = body;
                fallback += 1;
            }
            continue;
        }
        if fallback < expected {
            out[fallback] = line.to_owned();
            fallback += 1;
        }
    }
    out
}

#[async_trait::async_trait]
impl AsyncTranslator for CustomOpenAiTranslator {
    fn local(&self) -> bool {
        true
    }

    async fn translate(
        &self,
        query: &str,
        _context: Option<PromptBuilder>,
        _from: Option<Language>,
        to: &Language,
    ) -> anyhow::Result<TranslationOutput> {
        let out = self.translate_all(&[query.to_owned()], to).await?;
        Ok(TranslationOutput {
            text: out.text.into_iter().next().unwrap_or_default(),
            lang: Some(*to),
        })
    }

    async fn translate_vec(
        &self,
        query: &[String],
        _context: Option<PromptBuilder>,
        _from: Option<Language>,
        to: &Language,
    ) -> anyhow::Result<TranslationListOutput> {
        self.translate_all(query, to).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_pair_basic() {
        assert_eq!(
            split_pair("<|1|> hello || halo"),
            Some(("hello".into(), "halo".into()))
        );
    }

    #[test]
    fn split_pair_keeps_extra_separators_in_translation() {
        assert_eq!(
            split_pair("a || b || c"),
            Some(("a".into(), "b || c".into()))
        );
    }

    #[test]
    fn split_pair_rejects_bad_lines() {
        assert_eq!(split_pair("no separator here"), None);
        assert_eq!(split_pair(" || empty source"), None);
        assert_eq!(split_pair("empty target || "), None);
    }

    #[test]
    fn proofread_roundtrip_via_parse_numbered() {
        let resp = "<|1|> ぼくはヒーロー || I am a hero\n<|2|> mission failed || misi gagal";
        let lines = parse_numbered(resp, 2);
        let pairs: Vec<_> = lines.iter().filter_map(|l| split_pair(l)).collect();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0], ("ぼくはヒーロー".to_string(), "I am a hero".to_string()));
    }

    #[test]
    fn proofread_mangled_line_falls_back_to_original() {
        let original = ("src".to_string(), "trg".to_string());
        let mangled = "the model forgot the separator";
        let fixed = split_pair(mangled).unwrap_or_else(|| original.clone());
        assert_eq!(fixed, original);
    }
}
