//! subtext-hymt: Hy-MT2 1.8B translation for subtext-live, in its own process.
//!
//! `subtext-hymt <model.gguf> <threads>` prints `ready`, then answers each JSON line
//! `{"text": "...", "target": "Spanish"}` on stdin with `{"out": "..."}` (or `{"error": "..."}`).
//!
//! It is a separate binary because llama.cpp and the ONNX Runtime inside sherpa-onnx each carry
//! C++ standard-library template code that corrupts the other's heap when linked into one program.

use std::io::{BufRead, Write};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{anyhow, bail, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;

/// Hy-MT2 1.8B (GGUF, llama.cpp), greedy, with the prompt from its model card. One context is kept
/// and its KV cache cleared per call, so a translation pays no allocation. Metal on Apple Silicon.
pub struct HyMt {
    model: &'static LlamaModel,
    backend: &'static LlamaBackend,
    template: LlamaChatTemplate,
    ctx: Mutex<LlamaContext<'static>>,
}

const HYMT_CTX: u32 = 1024;

impl HyMt {
    pub fn load(gguf: &Path, threads: usize) -> Result<Self> {
        let mut backend = LlamaBackend::init()?;
        backend.void_logs();
        // Leaked on purpose: the translator lives as long as the process, and the context borrows both.
        let backend: &'static LlamaBackend = Box::leak(Box::new(backend));
        let params = LlamaModelParams::default().with_n_gpu_layers(999);
        let model: &'static LlamaModel = Box::leak(Box::new(LlamaModel::load_from_file(backend, gguf, &params)?));
        let template = model
            .chat_template(None)
            .map_err(|e| anyhow!("Hy-MT2 has no chat template: {e}"))?;
        let cparams = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(HYMT_CTX))
            .with_n_batch(HYMT_CTX)
            .with_n_threads(threads as i32)
            .with_n_threads_batch(threads as i32);
        let ctx = model.new_context(backend, cparams)?;
        Ok(Self {
            model,
            backend,
            template,
            ctx: Mutex::new(ctx),
        })
    }

    pub fn translate(&self, text: &str, target_name: &str) -> Result<String> {
        let _ = self.backend;
        let user = format!(
            "Translate the following text into {target_name}. Note that you should only output the translated result without any additional explanation:\n\n{text}"
        );
        let msg = LlamaChatMessage::new("user".into(), user)?;
        let prompt = self.model.apply_chat_template(&self.template, &[msg], true)?;
        let vocab = self.model.vocab();
        // The chat template already contains the BOS token text.
        let tokens = vocab.tokenize(prompt.as_bytes(), false, true);
        if tokens.is_empty() || tokens.len() + 16 >= HYMT_CTX as usize {
            bail!("Hy-MT2 prompt of {} tokens does not fit", tokens.len());
        }
        let max_new = (HYMT_CTX as usize - tokens.len() - 1).min(4 * tokens.len() + 32);
        let mut ctx = self.ctx.lock().unwrap();
        ctx.clear_kv_cache();
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        let last = tokens.len() as i32 - 1;
        for (i, t) in tokens.iter().enumerate() {
            batch.add(*t, i as i32, &[0], i as i32 == last)?;
        }
        ctx.decode(&mut batch)?;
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
            batch.add(tok, pos, &[0], true)?;
            ctx.decode(&mut batch)?;
            idx = 0;
        }
        Ok(String::from_utf8_lossy(&out).trim().to_string())
    }
}

extern "C" {
    fn _exit(code: i32) -> !;
}

fn main() {
    let code = match run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("subtext-hymt: {e:#}");
            1
        }
    };
    let _ = std::io::stdout().flush();
    // Skip C++ static destructors: ggml's Metal device asserts while it is freed at exit
    // (GGML_ASSERT rsets count == 0), which prints a backtrace and leaves a crash report.
    // SAFETY: _exit only ends the process; all output has been flushed above.
    unsafe { _exit(code) }
}

fn run() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let gguf = args
        .next()
        .ok_or_else(|| anyhow!("usage: subtext-hymt <model.gguf> [threads]"))?;
    let threads = args.next().and_then(|t| t.parse().ok()).unwrap_or(4);
    let mt = HyMt::load(Path::new(&gguf), threads)?;
    let mut out = std::io::stdout().lock();
    writeln!(out, "ready")?;
    out.flush()?;
    for line in std::io::stdin().lock().lines() {
        let line = line?;
        let reply = (|| -> Result<String> {
            let v: serde_json::Value = serde_json::from_str(&line)?;
            let text = v["text"].as_str().ok_or_else(|| anyhow!("no text"))?;
            let target = v["target"].as_str().ok_or_else(|| anyhow!("no target"))?;
            if text.trim().is_empty() {
                return Ok(String::new());
            }
            mt.translate(text, target)
        })();
        let msg = match reply {
            Ok(o) => serde_json::json!({ "out": o }),
            Err(e) => serde_json::json!({ "error": e.to_string() }),
        };
        // The engine closing the pipe is how this process is told to stop.
        if writeln!(out, "{msg}").and_then(|_| out.flush()).is_err() {
            break;
        }
    }
    Ok(())
}
