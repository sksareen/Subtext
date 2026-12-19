//! Real translation backends for Subtext, behind the frozen
//! [`subtext_core::Translator`] trait.
//!
//! * [`HyMtTranslator`]: Tencent Hy-MT2 1.8B (GGUF, llama.cpp via `llama-cpp-2`), greedy.
//! * [`NllbTranslator`]: NLLB-200 distilled 600M (ONNX Runtime via `ort`, `tokenizers`),
//!   greedy with a KV cache.
//!
//! Both are heavyweight native dependencies, so they live in this crate only. Model
//! files come from `scripts/fetch-models.sh` (default `bench/models/translate/`).

mod hymt;
mod langs;
mod nllb;

pub use hymt::{build_prompt, HyMtTranslator};
pub use langs::{hymt_name, nllb_code};
pub use nllb::NllbTranslator;

use std::path::PathBuf;

/// Directory the fetch script fills. Override with `SUBTEXT_TRANSLATE_MODELS`.
pub fn default_model_dir() -> PathBuf {
    if let Ok(d) = std::env::var("SUBTEXT_TRANSLATE_MODELS") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    // crates/subtext-translate -> workspace root -> bench/models/translate. Worktrees share
    // models through SUBTEXT_TRANSLATE_MODELS or a symlink; fall back to the shared checkout.
    let local = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../bench/models/translate");
    if local.exists() {
        local
    } else {
        PathBuf::from("/home/user/subtext/bench/models/translate")
    }
}

/// Thread count from `SUBTEXT_THREADS` (default 4).
pub fn threads_from_env() -> usize {
    std::env::var("SUBTEXT_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(4)
}
