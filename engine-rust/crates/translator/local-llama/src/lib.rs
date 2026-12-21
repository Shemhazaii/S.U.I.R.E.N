//! In-process llama.cpp translator (the `local_llama` backend).
//!
//! Same numbered `<|n|>` batch protocol as the `custom_openai` translator, but
//! instead of talking HTTP to a resident `llama-server`, this loads the GGUF
//! *inside the engine process* on first use, fitting it into the VRAM that is
//! free at that moment (llama.cpp `common_fit_params` via
//! `LlamaModelParams::fit_params`), and releases it when the job is done
//! (`release()`), so detection/inpaint ONNX sessions and the MT model never
//! fight for the same card. This is the Koharu-style VRAM lifecycle.
//!
//! Configuration via environment:
//! - `LOCAL_LLAMA_MODEL`      GGUF path (default `~/Projects/suiren/models/translation/Hy-MT3-7B-Q4_K_M.gguf`)
//! - `LOCAL_LLAMA_N_CTX`      requested context size (default 4096; fit may shrink it)
//! - `LOCAL_LLAMA_MARGIN_MB`  per-GPU headroom left free for other stages (default 400)
//! - `LOCAL_LLAMA_MAX_TOKENS` completion budget (default 1600)
//! - `LOCAL_LLAMA_MAX_LINES`  lines per numbered batch (default 16)
//! - `LOCAL_LLAMA_TEMPERATURE` sampling temperature (default 0.2)
//! - `LOCAL_LLAMA_KEEP_ALIVE` "0" unloads the model after every translate call (default keep until job end)

use interface_translator::{
    AsyncTranslator, Language, PromptBuilder, TranslationListOutput, TranslationOutput,
};
use llama_cpp_2::{
    context::params::LlamaContextParams, llama_backend::LlamaBackend, llama_batch::LlamaBatch,
    model::LlamaChatMessage, model::LlamaModel, model::params::LlamaModelParams,
    sampling::LlamaSampler,
};
use log::{info, warn};
use std::{
    ffi::CString,
    num::NonZeroU32,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        Arc, Mutex, OnceLock, RwLock,
    },
};

pub struct LocalLlamaTranslator {
    max_tokens: u32,
    temperature: f32,
    lines_per_request: usize,
}

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn default_model_path() -> String {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_owned());
    format!("{home}/Projects/suiren/models/translation/Hy-MT3-7B-Q4_K_M.gguf")
}

fn model_path() -> std::path::PathBuf {
    std::path::PathBuf::from(
        std::env::var("LOCAL_LLAMA_MODEL").unwrap_or_else(|_| default_model_path()),
    )
}

/// True when the configured GGUF exists on disk — used by the engine setup to
/// decide whether the backend can be offered at all.
pub fn is_configured() -> bool {
    model_path().exists()
}

static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();
static MODEL: Mutex<Option<Arc<LlamaModel>>> = Mutex::new(None);
/// Context size chosen by fit_params at load time (0 = not loaded yet).
static FIT_N_CTX: AtomicU32 = AtomicU32::new(0);
/// Koharu-style Stop: set by the engine when the user aborts a stage run.
/// translate_all skips remaining chunks; generate stops mid-decode.
static TRANSLATE_ABORT: AtomicBool = AtomicBool::new(false);

pub fn request_abort() {
    TRANSLATE_ABORT.store(true, Ordering::Relaxed);
}
/// True + clears (one-shot so a later run starts clean).
pub fn take_abort() -> bool {
    TRANSLATE_ABORT.swap(false, Ordering::Relaxed)
}
pub fn aborted() -> bool {
    TRANSLATE_ABORT.load(Ordering::Relaxed)
}

/// Unload the model (frees its VRAM). Called by the runtime at job start/end.
pub fn release() {
    if let Ok(mut guard) = MODEL.lock() {
        if guard.take().is_some() {
            FIT_N_CTX.store(0, Ordering::Relaxed);
            info!("local-llama: model unloaded, VRAM released");
        }
    }
}

/// Whether the GGUF already sits in-process — its GPU offload was fitted
/// when it loaded, so callers should NOT evict other sessions "for it" again.
pub fn is_loaded() -> bool {
    MODEL.lock().map(|g| g.is_some()).unwrap_or(false)
}

/// (source, translation) pairs from pages translated earlier in this job;
/// reused as a terminology reference on the next page (mirrors custom-openai).
static PAGE_CONTEXT: RwLock<Vec<(String, String)>> = RwLock::new(Vec::new());

/// User-supplied extra instructions injected into the system prompt.
static INJECTED_PROMPT: RwLock<Option<String>> = RwLock::new(None);

pub fn set_injected_prompt(prompt: Option<String>) {
    if let Ok(mut p) = INJECTED_PROMPT.write() {
        *p = prompt.filter(|s| !s.trim().is_empty());
    }
}

/// Set the cross-page terminology reference for the next translations.
pub fn set_page_context(pairs: Vec<(String, String)>) {
    if let Ok(mut ctx) = PAGE_CONTEXT.write() {
        *ctx = pairs;
    }
}

/// Load (or reuse) the model, fitting GPU offload into currently-free VRAM.
/// Blocking — call from `spawn_blocking`.
fn ensure_model() -> anyhow::Result<(Arc<LlamaModel>, &'static LlamaBackend)> {
    let backend = BACKEND.get_or_init(|| match LlamaBackend::init() {
        Ok(b) => b,
        Err(e) => {
            warn!("local-llama: llama backend already initialized ({e}); reusing");
            LlamaBackend {}
        }
    });
    let mut guard = MODEL.lock().map_err(|_| anyhow::anyhow!("local-llama lock poisoned"))?;
    if let Some(model) = &*guard {
        return Ok((model.clone(), backend));
    }
    let path = model_path();
    anyhow::ensure!(path.is_file(), "local-llama: model file not found: {path:?}");
    let n_ctx = env_or("LOCAL_LLAMA_N_CTX", 4096_u32).max(1024);
    let margin = env_or("LOCAL_LLAMA_MARGIN_MB", 400_usize).max(64) * 1024 * 1024;

    let mut mparams = LlamaModelParams::default();
    let mut cparams = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(512);
    // Flash attention: ~25% faster decode on small models and a much
    // smaller KV cache, which fit_params converts into MORE offloaded
    // layers. Opt out with LOCAL_LLAMA_FLASH_ATTN=0 if a GPU misbehaves.
    if env_or("LOCAL_LLAMA_FLASH_ATTN", true) {
        cparams = cparams.with_flash_attention_policy(
            llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED,
        );
    }
    let mut margins = vec![0_usize; llama_cpp_2::max_devices().max(1)];
    if let Some(first) = margins.first_mut() {
        *first = margin;
    }
    let cpath = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| anyhow::anyhow!("invalid model path"))?;
    let fit = Pin::new(&mut mparams)
        .fit_params(
            &cpath,
            &mut cparams,
            &mut margins,
            512,
            llama_cpp_sys_2::GGML_LOG_LEVEL_INFO,
        )
        .map_err(|e| anyhow::anyhow!("local-llama fit_params failed: {e:?}"))?;
    info!(
        "local-llama: fitting {} to free VRAM (requested n_ctx={n_ctx}, fitted n_ctx={})",
        path.display(),
        fit.n_ctx
    );
    let model = std::sync::Arc::new(
        LlamaModel::load_from_file(backend, &path, &mparams)
            .map_err(|e| anyhow::anyhow!("local-llama model load failed: {e}"))?,
    );
    FIT_N_CTX.store(fit.n_ctx.max(512), Ordering::Relaxed);
    info!(
        "local-llama: model loaded ({} MB on disk, n_ctx={})",
        std::fs::metadata(&path).map(|m| m.len() / 1_048_576).unwrap_or(0),
        fit.n_ctx
    );
    *guard = Some(model.clone());
    Ok((model, backend))
}

/// One chat completion against the in-process model. Blocking.
fn generate_blocking(
    messages: &[(String, String)],
    max_tokens: u32,
    temperature: f32,
    expect_lines: usize,
) -> anyhow::Result<String> {
    let (model, backend) = ensure_model()?;
    let n_ctx = FIT_N_CTX.load(Ordering::Relaxed).max(1024);
    let vocab = model.vocab();
    let n_vocab = model.n_vocab();

    let template = model
        .chat_template(None)
        .map_err(|e| anyhow::anyhow!("local-llama: no chat template in GGUF: {e}"))?;
    let chat: Result<Vec<LlamaChatMessage>, _> = messages
        .iter()
        .map(|(role, content)| LlamaChatMessage::new(role.clone(), content.clone()))
        .collect();
    let prompt = model
        .apply_chat_template(&template, &chat?, true)
        .map_err(|e| anyhow::anyhow!("local-llama chat template failed: {e}"))?;
    let tokens = vocab.tokenize(prompt.as_bytes(), true, true);
    anyhow::ensure!(
        (tokens.len() as u32) + 96 < n_ctx,
        "local-llama: prompt too long for fitted ctx ({} tokens, n_ctx={n_ctx})",
        tokens.len()
    );

    // Sampler cost dominates decode here (measured: ~2.4 ms/token GPU vs
    // ~21 ms/token CPU for the whole chain; DRY adds little but never helps).
    // Full-chapter control: fast = 41.3 tok/s decode wall, quality spot-check
    // clean (even livelier SFX), shift-guard hits dropped 21 -> 6.
    // "full" restores the original chain.
    let sampler_kind = env_or("LOCAL_LLAMA_SAMPLER", "fast".to_string());
    let mut sampler = if sampler_kind == "greedy" {
        // argmax only — skips every logits transform (the ~21 ms/token CPU
        // chain). Deterministic; pair with the degenerate-run safeguards.
        LlamaSampler::chain([LlamaSampler::greedy()], false)
    } else if sampler_kind == "fast" {
        LlamaSampler::chain(
            [
                LlamaSampler::penalties(n_vocab, 64, 1.15, 0.0, 0.0),
                LlamaSampler::top_k(40),
                LlamaSampler::top_p(0.9, 1),
                LlamaSampler::temp(temperature),
                LlamaSampler::dist(42), // fixed seed: stable reruns
            ],
            false,
        )
    } else {
        LlamaSampler::chain(
            [
                LlamaSampler::penalties(n_vocab, 64, 1.15, 0.0, 0.0),
                LlamaSampler::dry(&model, 1.5, 1.0, 2, 64, ["\n"]),
                LlamaSampler::top_k(40),
                LlamaSampler::top_p(0.9, 1),
                LlamaSampler::temp(temperature),
                LlamaSampler::dist(42), // fixed seed: stable reruns
            ],
            false,
        )
    };
    let mut cparams = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(n_ctx))
        .with_n_batch(512);
    if env_or("LOCAL_LLAMA_FLASH_ATTN", true) {
        cparams = cparams.with_flash_attention_policy(
            llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED,
        );
    }
    let mut ctx = model
        .new_context(backend, cparams)
        .map_err(|e| anyhow::anyhow!("local-llama context alloc failed: {e}"))?;

    // feed the prompt in n_batch chunks; logits only on the final token
    const N_BATCH: usize = 512;
    let prefill_t = std::time::Instant::now();
    let mut batch = LlamaBatch::new(N_BATCH, 1);
    let mut fed = 0usize;
    while fed < tokens.len() {
        let end = (fed + N_BATCH).min(tokens.len());
        batch.clear();
        for (j, tok) in tokens[fed..end].iter().enumerate() {
            batch
                .add(*tok, (fed + j) as i32, &[0], fed + j + 1 == tokens.len())
                .map_err(|e| anyhow::anyhow!("local-llama batch add: {e}"))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("local-llama prompt decode: {e}"))?;
        fed = end;
    }
    let prefill_ms = prefill_t.elapsed().as_millis();

    let mut out: Vec<u8> = Vec::new();
    let mut pos = tokens.len() as i32;
    let budget = max_tokens.min(n_ctx - tokens.len() as u32 - 32);
    // classic sampler path: apply the chain to the LAST logits row of the
    // last decode (-1), independent of batch chunking
    let mut tok = sampler.sample(&ctx, -1);
    // Hy-MT3 often skips EOS and rambles to the budget; parse_numbered
    // then throws the excess away (~30 s/page burned on 8 GB cards).
    // Stop as soon as the output carries MORE numbered prefixes than we
    // asked for — the last requested line is finished by then.
    let mut gen_tokens = 0usize;
    let gen_t = std::time::Instant::now();
    let mut gpu_us = 0u128;
    let mut samp_us = 0u128;
    for _ in 0..budget {
        if vocab.is_eog(tok) {
            break;
        }
        out.extend_from_slice(&vocab.detokenize(&[tok], false, false));
        gen_tokens += 1;
        if expect_lines > 0 && gen_tokens % 16 == 0 {
            if aborted() {
                warn!("local-llama: decode aborted mid-chunk by user stop");
                break;
            }
            let s = String::from_utf8_lossy(&out);
            let (npre, tail) = numbered_prefix_stats(&s);
            if npre > expect_lines {
                break;
            }
            // (c) tail runaway: every requested line already has its
            // prefix, and the LAST line keeps growing way past plausible
            // length -> degenerate ramble, stop mid-stream.
            if npre >= expect_lines && tail > 240 {
                warn!("local-llama: tail runaway stop ({tail} bytes past last prefix)");
                break;
            }
        }
        batch.clear();
        batch
            .add(tok, pos, &[0], true)
            .map_err(|e| anyhow::anyhow!("local-llama gen add: {e}"))?;
        pos += 1;
        let t_dec = std::time::Instant::now();
        ctx.decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("local-llama gen decode: {e}"))?;
        gpu_us += t_dec.elapsed().as_micros();
        let t_smp = std::time::Instant::now();
        tok = sampler.sample(&ctx, -1);
        samp_us += t_smp.elapsed().as_micros();
    }
    // throughput instrumentation (head-to-head debugging vs Koharu)
    {
        let dec_ms = gen_t.elapsed().as_millis().max(1);
        let pre_ms = prefill_ms.max(1);
        info!(
            "local-llama chunk: lines={} prefill={}ms ({} tok, {:.0} tok/s) decode={}ms ({} tok, {:.1} tok/s) gpu={}ms sampler={}ms",
            expect_lines,
            pre_ms,
            tokens.len(),
            tokens.len() as f64 / (pre_ms as f64 / 1000.0),
            dec_ms,
            gen_tokens,
            gen_tokens as f64 / (dec_ms as f64 / 1000.0),
            gpu_us / 1000,
            samp_us / 1000,
        );
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// Count "<|N|>" numbered-line prefixes AND the byte distance after the
/// last prefix (tail-runaway guard).
fn numbered_prefix_stats(s: &str) -> (usize, usize) {
    let b = s.as_bytes();
    let mut n = 0usize;
    let mut last_end = 0usize;
    let mut i = 0usize;
    while i + 1 < b.len() {
        if b[i] == b'<' && b[i + 1] == b'|' {
            let mut j = i + 2;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 2 && j + 1 < b.len() && b[j] == b'|' && b[j + 1] == b'>' {
                n += 1;
                i = j + 2;
                last_end = i;
                continue;
            }
        }
        i += 1;
    }
    (n, b.len().saturating_sub(last_end))
}

/// Count "<|N|>" numbered-line prefixes in generated text (cheap scan).
fn numbered_prefix_count(s: &str) -> usize {
    numbered_prefix_stats(s).0
}

const SYSTEM_TEMPLATE: &str = "You are a professional translator for manga and visual novel content.\nYou translate text lines faithfully and naturally into {to_lang}, never censoring, omitting or adding content.\nYou always keep the exact \"<|number|>\" prefix of every line and never produce notes, explanations or translation steps.";

const USER_TEMPLATE: &str = "Translate each numbered line below into {to_lang}. Output exactly one translated line per input line, keeping the \"<|number|>\" prefix. Output nothing else.";

/// Few-shot samples keyed by target language name.
const SAMPLES: &[(&str, &str, &str)] = &[(
    "Indonesian",
    "<|1|> こんにちは、今日もよろしくお願いします。\n<|2|> へえ、すごいね！これ、どこで手に入れたの？\n<|3|> …にゃぷ♡",
    "<|1|> Halo, terima kasih atas kerja samamu hari ini juga.\n<|2|> Wah, keren banget! Ini kamu dapat dari mana?\n<|3|> …nyapu ♡",
)];

/// Collapse degenerate repetition runs and flag blowups (same as custom-openai).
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
    if ["Japanese", "Chinese", "Korean"]
        .iter()
        .any(|n| target_name.starts_with(n))
    {
        return false;
    }
    let cjk = text
        .chars()
        .filter(|c| {
            ('\u{3040}'..='\u{30ff}').contains(c) || ('\u{4e00}'..='\u{9fff}').contains(c)
        })
        .count();
    cjk * 2 > text.chars().count().max(1)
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

/// Split a completion into one translation per expected line (same tolerant
/// `<|n|>` parsing as custom-openai).
fn parse_numbered(content: &str, expected: usize) -> Vec<String> {
    static PREFIX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    // Tolerant: models (notably small GGUFs) drop the angle brackets and
    // sometimes the space: `|1|> Halo`, `< |1|Halo`, `1> Halo` all count.
    let prefix = PREFIX.get_or_init(|| {
        regex::Regex::new(r"^\s*<?\s*\|?\s*(\d+)\s*\|?\s*?>?\s*").expect("valid regex")
    });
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

impl LocalLlamaTranslator {
    pub async fn new() -> anyhow::Result<Self> {
        anyhow::ensure!(
            is_configured(),
            "local-llama: GGUF not found at {:?} (set LOCAL_LLAMA_MODEL)",
            model_path()
        );
        Ok(Self {
            max_tokens: env_or("LOCAL_LLAMA_MAX_TOKENS", 1600_u32),
            temperature: env_or("LOCAL_LLAMA_TEMPERATURE", 0.2_f32),
            lines_per_request: env_or("LOCAL_LLAMA_MAX_LINES", 16_usize).max(1),
        })
    }

    fn lang_name(lang: &Language) -> String {
        lang.to_name()
            .unwrap_or("the target language")
            .to_owned()
    }

    fn build_messages(&self, lines: &[String], to: &Language) -> Vec<(String, String)> {
        self.build_messages_with_samples(lines, to, true)
    }

    fn build_messages_with_samples(
        &self,
        lines: &[String],
        to: &Language,
        include_samples: bool,
    ) -> Vec<(String, String)> {
        let to_lang = Self::lang_name(to);
        let mut system = SYSTEM_TEMPLATE.replace("{to_lang}", &to_lang);
        if let Ok(Some(p)) = INJECTED_PROMPT.read().map(|g| g.clone()) {
            system.push_str("\nAdditional user instructions (follow them): ");
            system.push_str(&p);
        }
        let mut messages = vec![("system".to_owned(), system)];
        let page_ctx = PAGE_CONTEXT.read().map(|g| g.clone()).unwrap_or_default();
        if !page_ctx.is_empty() {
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
            messages.push((
                "system".to_owned(),
                format!(
                    "Reference lines already translated earlier in this chapter. Reuse their terminology, names and tone for matching terms; do NOT translate or repeat these lines:\n{ctx}"
                ),
            ));
        }
        if include_samples {
            if let Some((_, sample_in, sample_out)) =
                SAMPLES.iter().find(|(name, _, _)| *name == to_lang)
            {
                messages.push(("user".to_owned(), sample_in.to_string()));
                messages.push(("assistant".to_owned(), sample_out.to_string()));
            }
        }
        let numbered = lines
            .iter()
            .enumerate()
            .map(|(i, text)| format!("<|{}|> {text}", i + 1))
            .collect::<Vec<_>>()
            .join("\n");
        messages.push((
            "user".to_owned(),
            format!("{}\n\n{numbered}", USER_TEMPLATE.replace("{to_lang}", &to_lang)),
        ));
        messages
    }
}

/// True when a parsed batch merely echoes the few-shot sample output
/// instead of translating the requested lines. Small GGUFs (1.8B) do
/// this often: the first lines come back as the sample's translations,
/// shifting every subsequent line by the sample length.
fn is_sample_echo(parsed: &[String], lines: &[String], to: &Language) -> bool {
    let to_lang = LocalLlamaTranslator::lang_name(to);
    let Some((_, sample_in, sample_out)) =
        SAMPLES.iter().find(|(name, _, _)| *name == to_lang)
    else {
        return false;
    };
    let sample_inputs: Vec<&str> = sample_in.lines().map(|l| l.trim()).collect();
    let sample_inputs_stripped = parse_numbered(sample_in, sample_in.lines().count());
    let sample_outputs = parse_numbered(sample_out, sample_out.lines().count());
    if sample_inputs.is_empty() || parsed.len() < sample_outputs.len() {
        return false;
    }
    // Echo = the first sample_outputs.len() parsed lines match the sample
    // answers verbatim while the requested lines are not the samples.
    if lines.iter().map(|l| l.trim()).collect::<Vec<_>>() == sample_inputs {
        return false;
    }
    let prefix_matches = |want: &[String]| {
        parsed[..want.len()]
            .iter()
            .zip(want.iter())
            .all(|(got, want)| got.trim() == want.trim())
    };
    // Small models echo either the sample answers OR the sample inputs
    // (Japanese lines, mistaken for the request) — both shift the batch.
    prefix_matches(&sample_outputs) || prefix_matches(&sample_inputs_stripped)
}

impl LocalLlamaTranslator {
    /// Generate once; if the result echoes the few-shot samples, retry the
    /// same batch without them (small models parrot the example instead of
    /// translating the real lines).
    async fn generate_batch(
        &self,
        lines: &[String],
        to: &Language,
        include_samples: bool,
    ) -> anyhow::Result<Vec<String>> {
        let parsed = self.generate_once(lines, to, include_samples).await?;
        if include_samples && is_sample_echo(&parsed, lines, to) {
            warn!("few-shot echo detected; retrying batch without samples");
            return self.generate_once(lines, to, false).await;
        }
        Ok(parsed)
    }

    async fn generate_once(
        &self,
        lines: &[String],
        to: &Language,
        include_samples: bool,
    ) -> anyhow::Result<Vec<String>> {
        let messages = self.build_messages_with_samples(lines, to, include_samples);
        // Adaptive budget: the fixed 1600 cap made the model decode ~6x
        // past the end of a 16-line page (real output is one line per
        // input). Size it from the request itself; the numbered-EOS rule
        // in the prompt stops generation at the real end regardless.
        const TOK_PER_CHAR: usize = 2;
        let input_chars: usize = lines.iter().map(|l| l.len()).sum();
        let adaptive = (48 * lines.len().max(1))
            + input_chars * TOK_PER_CHAR
            + 64;
        let max_tokens = (adaptive as u32).clamp(64, self.max_tokens).max(1);
        let temperature = self.temperature;
        let expect_lines = lines.len();
        let content = tokio::task::spawn_blocking(move || {
            generate_blocking(&messages, max_tokens, temperature, expect_lines)
        })
        .await
        .map_err(|e| anyhow::anyhow!("local-llama task join: {e}"))??;
        let parsed = parse_numbered(&content, lines.len());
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

    async fn translate_batch(&self, lines: &[String], to: &Language) -> anyhow::Result<Vec<String>> {
        self.generate_batch(lines, to, true).await
    }

    async fn translate_all(
        &self,
        query: &[String],
        to: &Language,
    ) -> anyhow::Result<TranslationListOutput> {
        let mut out = Vec::with_capacity(query.len());
        let target_name = Self::lang_name(to);
        for (base, chunk) in query.chunks(self.lines_per_request).enumerate() {
            if aborted() {
                warn!("translate_all aborted at chunk base={base}");
                break;
            }
            match self.translate_batch(chunk, to).await {
                Ok(mut translated) => {
                    // Batch-shift guard: on repetitive SFX / short lines the
                    // GGUF sometimes repeats the PREVIOUS line's answer (or
                    // echoes the previous input) instead of translating, and
                    // zip-alignment then silently shifts the batch
                    // (observed: たぷぷっ♡ちゅぷ...♡ got たゅぷ...♡, and
                    // にゅぷっ♡ got the previous output). Blank such lines —
                    // the missing-line path below re-runs them solo.
                    for i in 1..chunk.len() {
                        let cur = translated.get(i).map(|s| s.trim().to_owned()).unwrap_or_default();
                        if cur.is_empty() {
                            continue;
                        }
                        let prev_tr = translated.get(i - 1).map(|s| s.trim().to_owned()).unwrap_or_default();
                        if (!prev_tr.is_empty() && cur == prev_tr) || cur == chunk[i - 1].trim() {
                            warn!("batch shift at line {}: repeated previous output/input; retrying solo", base * self.lines_per_request + i + 1);
                            if let Some(slot) = translated.get_mut(i) {
                                *slot = String::new();
                            }
                        }
                    }
                    for (i, orig) in chunk.iter().enumerate() {
                        if translated.get(i).map_or(true, |t| t.trim().is_empty()) {
                            warn!(
                                "missing translation for line {}",
                                base * self.lines_per_request + i + 1
                            );
                            let solo = match self
                                .translate_batch(std::slice::from_ref(orig), to)
                                .await
                            {
                                Ok(mut t) => t.pop().unwrap_or_default(),
                                Err(err) => {
                                    warn!("solo retry failed: {err}");
                                    String::new()
                                }
                            };
                            let solo = solo.trim().to_owned();
                            if solo.is_empty() || looks_untranslated(&solo, &target_name) {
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
        if env_or("LOCAL_LLAMA_KEEP_ALIVE", "1".to_owned()) == "0" {
            release();
        }
        Ok(TranslationListOutput {
            text: out,
            lang: Some(*to),
        })
    }

    /// One proofread pass over (source, translation) pairs using the same
    /// in-process model as translation: the model sees `<|n|> source ||
    /// translation` lines and returns the same shape with fixes applied.
    /// Lines it mangles or drops keep their original pair.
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
            let messages = vec![
                ("system".to_owned(), PROOFREAD_SYSTEM.to_owned()),
                ("user".to_owned(), numbered),
            ];
            let max_tokens = self.max_tokens;
            let expect_lines = chunk.len();
            let content = tokio::task::spawn_blocking(move || {
                generate_blocking(&messages, max_tokens, 0.1, expect_lines)
            })
            .await
            .map_err(|e| anyhow::anyhow!("local-llama proofread task join: {e}"))?;
            match content {
                Ok(content) => {
                    let lines = parse_numbered(&content, chunk.len());
                    for (i, pair) in chunk.iter().enumerate() {
                        let fixed = lines
                            .get(i)
                            .and_then(|l| split_pair(l))
                            .unwrap_or_else(|| pair.clone());
                        out.push(fixed);
                    }
                }
                Err(err) => {
                    warn!("local-llama proofread batch failed, keeping originals: {err}");
                    out.extend(chunk.iter().cloned());
                }
            }
        }
        Ok(out)
    }
}

#[async_trait::async_trait]
impl AsyncTranslator for LocalLlamaTranslator {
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
    fn parse_numbered_roundtrip() {
        let resp = "<|1|> halo dunia\n<|2|> apa kabar";
        let lines = parse_numbered(resp, 2);
        assert_eq!(lines, vec!["halo dunia".to_string(), "apa kabar".to_string()]);
    }

    #[test]
    fn degenerate_line_flagged() {
        let (_, deg) = sanitize_degenerate(&"・".repeat(20));
        assert!(deg);
    }

    #[test]
    fn parse_numbered_tolerates_dropped_brackets() {
        // small GGUFs drop angle brackets / the space after the marker
        let resp = "|1|> Halo, terima kasih.\n< |2|>Wah, keren banget!\n|3| ...nyapu ♡";
        let lines = parse_numbered(resp, 3);
        assert_eq!(
            lines,
            vec![
                "Halo, terima kasih.".to_string(),
                "Wah, keren banget!".to_string(),
                "...nyapu ♡".to_string()
            ]
        );
    }

    #[test]
    fn sample_echo_detected_only_when_inputs_differ() {
        use interface_translator::Language;
        let inputs = vec!["ただいま".to_string(), "ベッド...行きません?".to_string()];
        let echoed = vec![
            "Halo, terima kasih atas kerja samamu hari ini juga.".to_string(),
            "Wah, keren banget! Ini kamu dapat dari mana?".to_string(),
            "…nyapu ♡".to_string(),
        ];
        assert!(is_sample_echo(&echoed, &inputs, &Language::Indonesian));
        // the samples themselves are not an echo
        let sample_inputs = SAMPLES
            .iter()
            .find(|(name, _, _)| *name == "Indonesian")
            .unwrap()
            .1
            .lines()
            .map(|l| l.trim().to_string())
            .collect::<Vec<_>>();
        assert!(!is_sample_echo(&echoed, &sample_inputs, &Language::Indonesian));
    }

    #[test]
    fn sample_input_echo_detected() {
        // page 22 failure mode: model repeats the sample INPUT (Japanese)
        // lines instead of translating the requested ones
        use interface_translator::Language;
        let inputs = vec!["お...俺も...".to_string(), "秋子さんのおっぱい吸いたいです".to_string()];
        let echoed = vec![
            "こんにちは、今日もよろしくお願いします。".to_string(),
            "へえ、すごいね！これ、どこで手に入れたの？".to_string(),
            "…にゃぷ♡".to_string(),
        ];
        assert!(is_sample_echo(&echoed, &inputs, &Language::Indonesian));
    }
}
