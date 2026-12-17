//! Hy-MT2 1.8B through llama.cpp (`llama-cpp-2`), greedy decoding.
//!
//! Prompt (English template from the model card, full language names, no system prompt),
//! wrapped in the model's own chat template:
//!
//! ```text
//! Translate the following text into {target_lang}. Note that you should only output the
//! translated result without any additional explanation:\n\n{source_text}
//! ```
//!
//! A glossary adds the card's "Terminology" preamble
//! (`Reference the following translations:\n{a} translates to {b}\n...`).
//! Earlier-sentence context is not used (the card has no template for it that works on
//! a single line).

use crate::langs::hymt_name;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use std::num::NonZeroU32;
use std::path::Path;
use subtext_core::{Error, Result, Translation, TranslationRequest, Translator};

const NAME: &str = "hymt2";
const N_CTX: u32 = 2048;
const MAX_NEW_TOKENS: usize = 512;

fn err(msg: impl std::fmt::Display) -> Error {
    Error::backend("translate", NAME, msg.to_string())
}

/// The user message for one request (before the chat template is applied).
pub fn build_prompt(req: &TranslationRequest) -> Result<String> {
    let target = hymt_name(&req.target)?;
    let mut p = String::new();
    if !req.glossary.is_empty() {
        p.push_str("Reference the following translations:\n");
        for (src, dst) in &req.glossary {
            p.push_str(&format!("{src} translates to {dst}\n"));
        }
        p.push('\n');
    }
    p.push_str(&format!(
        "Translate the following text into {target}. Note that you should only output the translated result without any additional explanation:\n\n{}",
        req.text
    ));
    Ok(p)
}

pub struct HyMtTranslator {
    // Field order matters: the model borrows from nothing here, but drop the model before
    // the backend.
    model: LlamaModel,
    template: LlamaChatTemplate,
    backend: LlamaBackend,
    threads: i32,
}

impl HyMtTranslator {
    /// Loads a GGUF file. `threads` is used for both prompt and token decoding.
    pub fn new(gguf: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let gguf = gguf.as_ref();
        if !gguf.exists() {
            return Err(err(format!(
                "model file {} not found (run crates/subtext-translate/scripts/fetch-models.sh)",
                gguf.display()
            )));
        }
        let mut backend = LlamaBackend::init().map_err(err)?;
        backend.void_logs();
        let model = LlamaModel::load_from_file(&backend, gguf, &LlamaModelParams::default()).map_err(err)?;
        let template = model
            .chat_template(None)
            .map_err(|e| err(format!("model has no chat template: {e}")))?;
        Ok(Self {
            model,
            template,
            backend,
            threads: threads.max(1) as i32,
        })
    }

    /// Loads `hymt2/Hy-MT2-1.8B-Q4_K_M.gguf` from [`crate::default_model_dir`] with
    /// `SUBTEXT_THREADS` threads.
    pub fn from_default() -> Result<Self> {
        Self::new(
            crate::default_model_dir().join("hymt2/Hy-MT2-1.8B-Q4_K_M.gguf"),
            crate::threads_from_env(),
        )
    }

    /// The fully rendered prompt (chat template applied), for debugging.
    pub fn render(&self, req: &TranslationRequest) -> Result<String> {
        let msg = LlamaChatMessage::new("user".into(), build_prompt(req)?).map_err(err)?;
        self.model
            .apply_chat_template(&self.template, &[msg], true)
            .map_err(err)
    }

    fn generate(&mut self, prompt: &str) -> Result<String> {
        let vocab = self.model.vocab();
        // The chat template already contains the BOS token text, so do not add another.
        let tokens = vocab.tokenize(prompt.as_bytes(), false, true);
        if tokens.is_empty() || tokens.len() + 8 >= N_CTX as usize {
            return Err(err(format!(
                "prompt of {} tokens does not fit the context",
                tokens.len()
            )));
        }
        let max_new = MAX_NEW_TOKENS.min(N_CTX as usize - tokens.len() - 1);
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(N_CTX))
            .with_n_batch(N_CTX)
            .with_n_threads(self.threads)
            .with_n_threads_batch(self.threads);
        let mut ctx = self.model.new_context(&self.backend, params).map_err(err)?;

        let mut batch = LlamaBatch::new(tokens.len().max(1), 1);
        let last = tokens.len() as i32 - 1;
        for (i, t) in tokens.iter().enumerate() {
            batch.add(*t, i as i32, &[0], i as i32 == last).map_err(err)?;
        }
        ctx.decode(&mut batch).map_err(err)?;

        let mut sampler = LlamaSampler::greedy();
        let mut out: Vec<u8> = Vec::new();
        let mut idx = batch.n_tokens() - 1;
        for pos in (tokens.len() as i32..).take(max_new) {
            let tok = sampler.sample(&ctx, idx);
            if vocab.is_eog(tok) {
                break;
            }
            out.extend(vocab.token_to_piece(tok, false, None));
            batch.clear();
            batch.add(tok, pos, &[0], true).map_err(err)?;
            ctx.decode(&mut batch).map_err(err)?;
            idx = 0;
        }
        Ok(String::from_utf8_lossy(&out).trim().to_string())
    }
}

impl Translator for HyMtTranslator {
    fn name(&self) -> &str {
        NAME
    }

    fn translate(&mut self, req: &TranslationRequest) -> Result<Translation> {
        if req.text.trim().is_empty() {
            return Ok(Translation { text: String::new() });
        }
        let prompt = self.render(req)?;
        Ok(Translation {
            text: self.generate(&prompt)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use subtext_core::Lang;

    fn req(text: &str, target: &str) -> TranslationRequest {
        TranslationRequest {
            text: text.into(),
            source: None,
            target: Lang::new(target),
            context: vec![],
            glossary: vec![],
        }
    }

    #[test]
    fn prompt_matches_model_card() {
        assert_eq!(
            build_prompt(&req("Hello.", "es")).unwrap(),
            "Translate the following text into Spanish. Note that you should only output the translated result without any additional explanation:\n\nHello."
        );
    }

    #[test]
    fn glossary_uses_terminology_preamble() {
        let mut r = req("Hi Bob.", "fr");
        r.glossary = vec![("Bob".into(), "Robert".into())];
        let p = build_prompt(&r).unwrap();
        assert!(p.starts_with("Reference the following translations:\nBob translates to Robert\n\nTranslate"));
    }

    #[test]
    #[ignore = "needs the Hy-MT2 GGUF, run scripts/fetch-models.sh"]
    fn translates_en_to_es() {
        let mut t = HyMtTranslator::from_default().unwrap();
        let out = t.translate(&req("The weather is nice today.", "es")).unwrap();
        eprintln!("{}", out.text);
        assert!(!out.text.is_empty());
    }
}
