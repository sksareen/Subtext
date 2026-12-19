//! NLLB-200 distilled 600M through ONNX Runtime (`ort`) and `tokenizers`.
//!
//! Uses the Xenova/nllb-200-distilled-600M export (int8 dynamic-quantized):
//! `encoder_model_quantized.onnx` plus `decoder_model_merged_quantized.onnx`, a single
//! decoder graph with an `If` switch (`use_cache_branch`) between the first step (no
//! cache) and later steps (KV cache). Decoding is greedy: the decoder starts with
//! `</s>`, the target language token is forced, then tokens are generated until `</s>`.
//! Cross-attention K/V are computed once (step 0) and reused; only the self-attention
//! K/V grow.

use crate::langs::nllb_code;
use ort::session::Session;
use ort::value::{DynTensor, Tensor};
use std::path::Path;
use subtext_core::{Error, Result, Translation, TranslationRequest, Translator};
use tokenizers::Tokenizer;

const NAME: &str = "nllb";
const EOS: i64 = 2;

fn err(msg: impl std::fmt::Display) -> Error {
    Error::backend("translate", NAME, msg.to_string())
}

fn ort_err(e: impl std::fmt::Display) -> Error {
    err(format!(
        "{e} (is ONNX Runtime available? set ORT_DYLIB_PATH to libonnxruntime, see crates/subtext-ears/scripts/fetch-ort.sh)"
    ))
}

/// One layer's key or value cache: row-major `[1, heads, len, head_dim]`.
#[derive(Clone, Default)]
struct Kv {
    len: usize,
    data: Vec<f32>,
}

pub struct NllbTranslator {
    encoder: Session,
    decoder: Session,
    tokenizer: Tokenizer,
    layers: usize,
    heads: usize,
    head_dim: usize,
    max_new_tokens: usize,
}

impl NllbTranslator {
    /// `dir` holds `encoder_model_quantized.onnx`, `decoder_model_merged_quantized.onnx`,
    /// `tokenizer.json` and `config.json` (see `scripts/fetch-models.sh`).
    pub fn new(dir: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg: serde_json::Value = std::fs::read(dir.join("config.json"))
            .map_err(|e| {
                err(format!(
                    "{}: {e} (run scripts/fetch-models.sh)",
                    dir.join("config.json").display()
                ))
            })
            .and_then(|b| serde_json::from_slice(&b).map_err(err))?;
        let get = |k: &str| {
            cfg[k]
                .as_u64()
                .map(|v| v as usize)
                .ok_or_else(|| err(format!("config.json: missing {k}")))
        };
        let (layers, heads, d_model) = (get("decoder_layers")?, get("decoder_attention_heads")?, get("d_model")?);

        init_ort()?;
        let session = |name: &str| -> Result<Session> {
            let path = dir.join(name);
            if !path.exists() {
                return Err(err(format!(
                    "{} not found (run scripts/fetch-models.sh)",
                    path.display()
                )));
            }
            let build = || -> std::result::Result<Session, Box<dyn std::error::Error>> {
                let mut b = Session::builder()?
                    .with_intra_threads(threads.max(1))?
                    .with_inter_threads(1)?;
                Ok(b.commit_from_file(&path)?)
            };
            build().map_err(ort_err)
        };
        let encoder = session("encoder_model_quantized.onnx")?;
        let decoder = session("decoder_model_merged_quantized.onnx")?;
        let tokenizer =
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| err(format!("tokenizer.json: {e}")))?;
        Ok(Self {
            encoder,
            decoder,
            tokenizer,
            layers,
            heads,
            head_dim: d_model / heads,
            max_new_tokens: 256,
        })
    }

    /// Loads `nllb/` from [`crate::default_model_dir`] with `SUBTEXT_THREADS` threads.
    pub fn from_default() -> Result<Self> {
        Self::new(crate::default_model_dir().join("nllb"), crate::threads_from_env())
    }

    fn lang_id(&self, code: &str) -> Result<i64> {
        self.tokenizer
            .token_to_id(code)
            .map(i64::from)
            .ok_or_else(|| err(format!("tokenizer has no token {code}")))
    }

    fn kv_tensor(&self, kv: &Kv) -> Result<DynTensor> {
        if kv.len == 0 {
            // ORT cannot build zero-length tensors from raw data. At step 0 the graph takes its
            // no-cache branch and ignores the past inputs, so a one-position dummy is fine.
            let dummy = Kv {
                len: 1,
                data: vec![0.0; self.heads * self.head_dim],
            };
            return self.kv_tensor(&dummy);
        }
        Ok(
            Tensor::from_array(([1usize, self.heads, kv.len, self.head_dim], kv.data.clone()))
                .map_err(ort_err)?
                .upcast(),
        )
    }

    fn translate_ids(&mut self, src_ids: Vec<i64>, tgt_lang: i64) -> Result<Vec<u32>> {
        let n = src_ids.len();
        let ids_t = Tensor::from_array(([1usize, n], src_ids)).map_err(ort_err)?;
        let mask_t = Tensor::from_array(([1usize, n], vec![1i64; n])).map_err(ort_err)?;
        let hidden = {
            let out = self
                .encoder
                .run(ort::inputs!["input_ids" => ids_t, "attention_mask" => mask_t])
                .map_err(ort_err)?;
            let (shape, data) = out["last_hidden_state"].try_extract_tensor::<f32>().map_err(ort_err)?;
            (shape.iter().map(|d| *d as usize).collect::<Vec<_>>(), data.to_vec())
        };

        // self_k/v: grow every step. cross_k/v: set at step 0.
        let mut self_kv = vec![Kv::default(); self.layers * 2];
        let mut cross_kv = vec![Kv::default(); self.layers * 2];
        let mut step_ids: Vec<i64> = vec![EOS, tgt_lang];
        let mut generated: Vec<u32> = Vec::new();
        let max_new = self.max_new_tokens.min(2 * n + 16);

        for step in 0..max_new {
            let first = step == 0;
            let mut inputs: Vec<(String, DynTensor)> = vec![
                (
                    "encoder_attention_mask".into(),
                    Tensor::from_array(([1usize, n], vec![1i64; n]))
                        .map_err(ort_err)?
                        .upcast(),
                ),
                (
                    "input_ids".into(),
                    Tensor::from_array(([1usize, step_ids.len()], step_ids.clone()))
                        .map_err(ort_err)?
                        .upcast(),
                ),
                (
                    "encoder_hidden_states".into(),
                    Tensor::from_array((hidden.0.clone(), hidden.1.clone()))
                        .map_err(ort_err)?
                        .upcast(),
                ),
                (
                    "use_cache_branch".into(),
                    Tensor::from_array(([1usize], vec![!first])).map_err(ort_err)?.upcast(),
                ),
            ];
            for l in 0..self.layers {
                for (j, kind) in ["key", "value"].iter().enumerate() {
                    let i = l * 2 + j;
                    inputs.push((
                        format!("past_key_values.{l}.decoder.{kind}"),
                        self.kv_tensor(&self_kv[i])?,
                    ));
                    // Step 0 feeds dummy cross tensors; the cache branch is not taken.
                    inputs.push((
                        format!("past_key_values.{l}.encoder.{kind}"),
                        self.kv_tensor(&cross_kv[i])?,
                    ));
                }
            }
            let out = self.decoder.run(inputs).map_err(ort_err)?;

            let (shape, logits) = out["logits"].try_extract_tensor::<f32>().map_err(ort_err)?;
            let vocab = *shape.last().unwrap_or(&0) as usize;
            let last = &logits[logits.len() - vocab..];
            let next = last
                .iter()
                .enumerate()
                .fold(
                    (0usize, f32::NEG_INFINITY),
                    |b, (i, v)| if *v > b.1 { (i, *v) } else { b },
                )
                .0 as i64;

            for l in 0..self.layers {
                for (j, kind) in ["key", "value"].iter().enumerate() {
                    let i = l * 2 + j;
                    let (s, d) = out[format!("present.{l}.decoder.{kind}").as_str()]
                        .try_extract_tensor::<f32>()
                        .map_err(ort_err)?;
                    self_kv[i] = Kv {
                        len: s[2] as usize,
                        data: d.to_vec(),
                    };
                    if first {
                        let (s, d) = out[format!("present.{l}.encoder.{kind}").as_str()]
                            .try_extract_tensor::<f32>()
                            .map_err(ort_err)?;
                        cross_kv[i] = Kv {
                            len: s[2] as usize,
                            data: d.to_vec(),
                        };
                    }
                }
            }
            if next == EOS {
                break;
            }
            generated.push(next as u32);
            step_ids = vec![next];
        }
        Ok(generated)
    }
}

/// Loads the ONNX Runtime shared library once (same probing as subtext-ears).
fn init_ort() -> Result<()> {
    static INIT: std::sync::OnceLock<std::result::Result<(), String>> = std::sync::OnceLock::new();
    INIT.get_or_init(|| {
        let path = std::env::var("ORT_DYLIB_PATH")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "libonnxruntime.so".into());
        // ort deadlocks on a missing dylib, so probe the file first.
        // SAFETY: loading ONNX Runtime runs its initialisers; ort loads the same library next.
        let lib = unsafe { libloading::Library::new(&path) }
            .map_err(|e| format!("cannot load ONNX Runtime from `{path}`: {e}"))?;
        // SAFETY: only checks that the symbol exists.
        unsafe { lib.get::<unsafe extern "C" fn()>(b"OrtGetApiBase") }
            .map_err(|e| format!("`{path}` is not ONNX Runtime: {e}"))?;
        drop(lib);
        ort::init_from(&path).map_err(|e| e.to_string())?;
        Ok(())
    })
    .clone()
    .map_err(ort_err)
}

impl Translator for NllbTranslator {
    fn name(&self) -> &str {
        NAME
    }

    fn translate(&mut self, req: &TranslationRequest) -> Result<Translation> {
        if req.text.trim().is_empty() {
            return Ok(Translation { text: String::new() });
        }
        let source = req
            .source
            .as_ref()
            .ok_or_else(|| Error::Config("NLLB needs an explicit source language".into()))?;
        let (src_id, tgt_id) = (
            self.lang_id(nllb_code(source)?)?,
            self.lang_id(nllb_code(&req.target)?)?,
        );
        let enc = self
            .tokenizer
            .encode(req.text.trim(), false)
            .map_err(|e| err(format!("tokenize: {e}")))?;
        let mut ids = vec![src_id];
        ids.extend(enc.get_ids().iter().map(|i| *i as i64));
        ids.push(EOS);
        let out = self.translate_ids(ids, tgt_id)?;
        let text = self
            .tokenizer
            .decode(&out, true)
            .map_err(|e| err(format!("detokenize: {e}")))?;
        Ok(Translation {
            text: text.trim().to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use subtext_core::Lang;

    #[test]
    #[ignore = "needs the NLLB ONNX files and ORT_DYLIB_PATH, run scripts/fetch-models.sh"]
    fn translates_en_to_es() {
        let mut t = NllbTranslator::from_default().unwrap();
        let req = TranslationRequest {
            text: "The weather is nice today.".into(),
            source: Some(Lang::new("en")),
            target: Lang::new("es"),
            context: vec![],
            glossary: vec![],
        };
        let out = t.translate(&req).unwrap();
        eprintln!("{}", out.text);
        assert!(!out.text.is_empty());
    }
}
