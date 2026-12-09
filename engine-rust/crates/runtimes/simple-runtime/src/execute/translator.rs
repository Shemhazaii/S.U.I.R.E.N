use anyhow::anyhow;
use interface_translator::Detector;
use interface_translator::TranslationListOutput;
use log::info;
use textline_merge::TextBlock;

use crate::{
    settings::{Target, Translation, TranslatorSettings},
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
                self.run_translator_list(textblocks, items.as_slice(), config.page_context)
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
                .run_translator_item(texts, translator, page_context)
                .await?;
            let lang_str = out.lang.map(|v| v.to_name().unwrap()).unwrap_or("unknown");
            for (i, item) in out.text.iter().enumerate() {
                textblocks_use[i]
                    .translations
                    .insert(lang_str.to_owned(), item.to_owned());
            }
            texts = out;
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
    ) -> anyhow::Result<TranslationListOutput> {
        info!("Run Translator: {:?}", translator_info.translator);
        let to = translator_info.target.0;
        // Clone before borrowing the translator map out of self.
        let history: Vec<(String, String)> = if page_context {
            self.translation_history.clone()
        } else {
            Vec::new()
        };
        let translator = self
            .get_translator_opt(translator_info.translator)
            .ok_or_else(|| anyhow::anyhow!(
                "Translator {:?} not available (engine offline or env not set)",
                translator_info.translator
            ))?;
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
        custom_openai::set_page_context(history);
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
