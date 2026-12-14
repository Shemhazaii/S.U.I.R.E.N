use anyhow::anyhow;
use interface_translator::Detector;
use interface_translator::TranslationListOutput;
use log::{info, warn};
use textline_merge::TextBlock;

use crate::{
    settings::{Target, Translation, TranslatorSettings, Translator},
    setup::Models,
};

impl Models {
    pub async fn run_translators(
        &mut self,
        textblocks: Vec<TextBlock>,
        config: &TranslatorSettings,
    ) -> anyhow::Result<Vec<TextBlock>> {
        match &config.target {
            Target::Single(items) => {
                self.run_translator_list(
                    textblocks,
                    items.as_slice(),
                    config.page_context,
                    config.proofread,
                    config.inject_prompt.clone(),
                )
                .await
            }
            Target::Selective(hash_map) => todo!("selective not implemented yet"),
        }
    }

    pub async fn run_translator_list(
        &mut self,
        mut textblocks: Vec<TextBlock>,
        translators: &[Translation],
        page_context: bool,
        proofread: bool,
        inject_prompt: Option<String>,
    ) -> anyhow::Result<Vec<TextBlock>> {
        assert!(!textblocks.is_empty());
        let mut textblocks_use = textblocks
            .iter_mut()
            .filter(|v| !v.skip_translate)
            .collect::<Vec<_>>();

        let texts = textblocks_use
            .iter()
            .map(|v| v.text.clone())
            .collect::<Vec<_>>();
        for tb in &textblocks_use {
            assert!(tb.translations.is_empty());
        }

        let d_str = texts.join(" ");
        let lang = self.lang_detector.detect_language(&d_str);

        let mut texts = TranslationListOutput { text: texts, lang };

        for translator in translators {
            let out = self
                .run_translator_item(texts, translator, page_context, inject_prompt.clone())
                .await?;
            let lang_str = out.lang.map(|v| v.to_name().unwrap()).unwrap_or("unknown");
            for (i, item) in out.text.iter().enumerate() {
                textblocks_use[i]
                    .translations
                    .insert(lang_str.to_owned(), item.to_owned());
            }
            texts = out;
        }

        // Optional proofreading pass: the LLM re-reads each pair and fixes
        // OCR slips / mistranslations. The corrected pairs flow into the
        // render and the cross-page history below.
        if proofread && !textblocks_use.is_empty() {
            let pairs: Vec<(String, String)> = textblocks_use
                .iter()
                .zip(texts.text.iter())
                .map(|(tb, t)| (tb.text.clone(), t.clone()))
                .collect();
            // Proofread with the same backend the job translated with: an
            // in-engine local_llama job reuses the resident in-process
            // model, a custom_openai job reuses its endpoint. Either way no
            // extra inference host is involved (Koharu-style internal pass).
            let in_engine = translators
                .iter()
                .any(|t| matches!(t.translator, crate::settings::Translator::LocalLlama));
            let proofed = if in_engine {
                match local_llama::LocalLlamaTranslator::new().await {
                    Ok(ll) => ll.proofread_pairs(&pairs).await,
                    Err(e) => Err(e),
                }
            } else {
                match custom_openai::CustomOpenAiTranslator::with_config(
                    self.custom_openai_cfg.clone(),
                )
                .await
                {
                    Ok(co) => co.proofread_pairs(&pairs).await,
                    Err(e) => Err(e),
                }
            };
            match proofed {
                Ok(fixed) => {
                        let out_lang: String = texts
                            .lang
                            .map(|l| l.to_name().unwrap_or(""))
                            .unwrap_or_default()
                            .to_owned();
                        let mut src_fixed = 0usize;
                        let mut trg_fixed = 0usize;
                        for (i, (src, trg)) in fixed.into_iter().enumerate() {
                            let old_src = textblocks_use[i].text.clone();
                            let old_trg = texts.text.get(i).cloned().unwrap_or_default();
                            if src != old_src {
                                // keep the pre-proofread pair so the editor
                                // can offer "restore original"
                                textblocks_use[i]
                                    .translations
                                    .insert("src_original".to_owned(), old_src);
                                textblocks_use[i].text = src;
                                src_fixed += 1;
                            }
                            if i < texts.text.len() && trg != old_trg {
                                if !out_lang.is_empty() {
                                    textblocks_use[i].translations.insert(
                                        format!("{out_lang}_original"),
                                        old_trg,
                                    );
                                }
                                texts.text[i] = trg.clone();
                                trg_fixed += 1;
                            }
                            if !out_lang.is_empty() {
                                textblocks_use[i]
                                    .translations
                                    .insert(out_lang.clone(), trg);
                            }
                        }
                        info!(
                            "Proofread: {} pair(s) checked, {} source / {} translation line(s) corrected",
                            pairs.len(),
                            src_fixed,
                            trg_fixed
                        );
                    }
                Err(e) => warn!("proofread pass failed, keeping originals: {e}"),
            }
        }

        // Mirror guard: an inject prompt written for an IMAGE model ("remove
        // all text...", inpaint prompts) makes instruction-following MT models
        // echo the source instead of translating. Translation identical to
        // source on every line is almost never legitimate — say so loudly,
        // with the usual cause named, instead of silently rendering source
        // text into the target bubbles.
        if textblocks_use.len() >= 2 {
            let identical = textblocks_use
                .iter()
                .zip(texts.text.iter())
                .filter(|(tb, t)| {
                    // very short lines (SFX, names) legitimately survive as-is
                    tb.text.trim().chars().count() > 6 && t.trim() == tb.text.trim()
                })
                .count();
            if identical == textblocks_use.len() {
                warn!(
                    "translator output mirrors the source on ALL {identical} line(s) — \
                     the page will stay in the source language. Usual cause: inject prompt \
                     is an image/inpaint instruction rather than a translation instruction."
                );
            }
        }
        let lang_str = texts
            .lang
            .map(|v| v.to_name().unwrap())
            .unwrap_or("unknown");

        for item in textblocks_use.iter_mut() {
            item.translations
                .insert("last_trans".to_owned(), lang_str.to_owned());
        }

        // Grow the cross-page terminology reference (capped so very long
        // chapters keep the history cheap).
        if page_context {
            for (tb, translated) in textblocks_use.iter().zip(texts.text.iter()) {
                if !tb.text.trim().is_empty() && !translated.trim().is_empty() {
                    self.translation_history
                        .push((tb.text.clone(), translated.clone()));
                }
            }
            const HISTORY_CAP: usize = 240;
            let overflow = self.translation_history.len().saturating_sub(HISTORY_CAP);
            if overflow > 0 {
                self.translation_history.drain(..overflow);
            }
        }
        Ok(textblocks)
    }
    pub async fn run_translator_item(
        &mut self,
        input: TranslationListOutput,
        translator_info: &Translation,
        page_context: bool,
        inject_prompt: Option<String>,
    ) -> anyhow::Result<TranslationListOutput> {
        info!("Run Translator: {:?}", translator_info.translator);
        let to = translator_info.target.0;
        // Clone before borrowing the translator map out of self.
        let history: Vec<(String, String)> = if page_context {
            self.translation_history.clone()
        } else {
            Vec::new()
        };
        let translator = {
            let requested = translator_info.translator;
            // Desktop "translate in-engine" mode never starts the :8180
            // sidecar, yet the form may still request CustomOpenAi. Honor
            // the request when it is alive; substitute only when it is dead
            // and the in-engine LocalLlama actually loaded.
            let effective = if requested == Translator::CustomOpenAi
                && self.get_translator_opt(requested).is_none()
                && self.get_translator_opt(Translator::LocalLlama).is_some()
            {
                warn!("CustomOpenAi unavailable — falling back to in-engine local_llama");
                Translator::LocalLlama
            } else {
                requested
            };
            self.get_translator_opt(effective).ok_or_else(|| {
                anyhow::anyhow!(
                    "Translator {:?} not available (engine offline or env not set)",
                    requested
                )
            })?
        };
        // Prompt-capable translators (CustomOpenAi) pick up the earlier
        // pages as a terminology reference; others ignore the slot. Always
        // set (even empty) so a stale page's context never leaks into a page
        // that asked for none.
        if !history.is_empty() {
            info!(
                "Page context: passing {} earlier line(s) to the translator",
                history.len()
            );
        }
        custom_openai::set_page_context(history.clone());
        local_llama::set_page_context(history);
        custom_openai::set_injected_prompt(inject_prompt.clone());
        local_llama::set_injected_prompt(inject_prompt.clone());
        if let Some(p) = &inject_prompt {
            info!("Inject prompt active ({} chars)", p.chars().count());
        }
        // TODO: set fallback language in config
        let from = input.lang.ok_or(anyhow!("Failed to detect language"))?;
        let t = translator
            .translate_vec(&input.text, None, Some(from), &to)
            .await?;
        let d_str = t.text.join(" ");
        let lang = self.lang_detector.detect_language(&d_str);

        Ok(TranslationListOutput { text: t.text, lang })
    }
}
