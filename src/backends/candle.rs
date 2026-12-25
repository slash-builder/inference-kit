//! Candle-backed local inference — **POC scope, not the full MVP integration**.
//!
//! Implements [`InferenceService`] for real: loads a quantized GGUF model
//! (verified via BLAKE3 against the registry's expected hash), runs real
//! autoregressive generation on CPU via `candle-transformers`' quantized
//! Llama implementation, and fills every [`InferenceResponse`] field with
//! genuine values (real token counts, real wall-clock timing).
//!
//! # POC-only exception to "no weights over the network"
//!
//! Model weights are fetched over the network by `scripts/fetch-model.sh`
//! for local developer-machine testing (see README "Local Dev Inference
//! (POC)"). This backend itself never fetches anything — it only reads
//! whatever `ModelMetadata::location` in the catalog points at, exactly like
//! a production backend reading `/usr/share/models/` would. The network
//! fetch is a dev-setup-time concern, not a runtime one.
//!
//! # Known POC limitations
//!
//! - CPU by default. NVIDIA GPU via the opt-in `cuda` feature and
//!   [`DevicePreference`] (see below); no Metal.
//! - Single small model family verified (plain Llama architecture, e.g.
//!   TinyLlama) — not the full model-catalog / quantization-fallback story.
//! - Not wired to a model store or a capability service.
//! - See `LoadedCandleModel` for the KV-cache-across-calls limitation,
//!   which is deliberate and documented there, not an oversight.

use crate::backends::common::{check_vram, device_for, DevicePreference};
use crate::cache::{KvCacheManager, LoadedModel, ModelCache};
use crate::error::{InferenceKitError, Result};
use crate::registry::ModelRegistry;
use crate::service::InferenceService;
use crate::types::{CacheStats, InferenceParams, InferenceResponse, ModelMetadata, SessionId};

use async_trait::async_trait;
use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::quantized_llama::ModelWeights;
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::{Arc, Mutex, RwLock};
use tokenizers::Tokenizer;

/// Everything needed to run inference for one loaded model.
///
/// # Weights are built once and reused (changed from the CPU POC)
///
/// The first version of this backend kept only the raw GGUF bytes and rebuilt
/// a fresh `ModelWeights` on every `infer()`, on the belief that Candle offers
/// no way to reset its internal KV cache between requests. It does, implicitly:
/// in `candle-transformers` 0.9.2 `LayerWeights::forward_attn` discards the
/// stored cache and starts from the new `k`/`v` whenever `index_pos == 0`
/// (see the `if index_pos == 0` branch). Every `infer()` here starts its first
/// forward pass at position 0, so one request can never attend to another's
/// cache, and `tests/candle_cuda.rs` checks this by running A, B, A.
///
/// Rebuilding per call was tolerable on the CPU (a ~2 GB re-parse) but would
/// re-upload the whole model to VRAM on every request on a GPU, so the
/// weights now live in a `Mutex` and requests for one model are serialised.
/// A finished request's key/value tensors stay in memory (VRAM on a GPU) until
/// the next request overwrites them; that residue is the one thing a
/// security review should look at.
struct LoadedCandleModel {
    weights: Mutex<ModelWeights>,
    tokenizer: Tokenizer,
    /// Every token that ends a reply for this model (see `end_token_ids`).
    eos_token_ids: Vec<u32>,
    device: Device,
    device_label: String,
}

/// Real local inference backend using Candle. See module docs.
pub struct CandleInferenceService {
    registry: ModelRegistry,
    commercial_only: bool,
    device_pref: DevicePreference,
    loaded: RwLock<HashMap<String, Arc<LoadedCandleModel>>>,
    model_cache: Mutex<ModelCache>,
    kv_cache: Mutex<KvCacheManager>,
}

impl CandleInferenceService {
    /// Load the model registry from `catalog_path` (see
    /// [`ModelRegistry::load_from_file`]). Call [`InferenceService::load_model`]
    /// before the first [`InferenceService::infer`] call for a given model.
    pub fn new(catalog_path: &str) -> Result<Self> {
        Self::with_device(catalog_path, DevicePreference::Cpu)
    }

    /// Like [`Self::new`], but choose where models run. See [`DevicePreference`]
    /// for the (hard-fail) semantics; the device is resolved per model at
    /// [`InferenceService::load_model`] time, not here, so constructing a
    /// service never touches a GPU.
    pub fn with_device(catalog_path: &str, device: DevicePreference) -> Result<Self> {
        let registry = ModelRegistry::load_from_file(catalog_path)?;
        Ok(Self {
            registry,
            commercial_only: false,
            device_pref: device,
            loaded: RwLock::new(HashMap::new()),
            model_cache: Mutex::new(ModelCache::new()),
            kv_cache: Mutex::new(KvCacheManager::new()),
        })
    }

    /// Human-readable device a loaded model is running on (e.g. `cpu`,
    /// `cuda:0 (NVIDIA GeForce RTX 3060)`), or `None` if it is not loaded.
    pub fn device_of(&self, model_id: &str) -> Option<String> {
        self.loaded
            .read()
            .ok()?
            .get(model_id)
            .map(|m| m.device_label.clone())
    }

    /// Turn the configured [`DevicePreference`] into a concrete device and a
    /// label for it. Fails hard (no silent CPU fallback) unless `Auto`.
    fn resolve_device(&self, model_id: &str) -> Result<(Device, String)> {
        let fail = |reason: String| InferenceKitError::ModelLoadFailed {
            model_id: model_id.to_string(),
            reason,
        };
        device_for(self.device_pref).map_err(fail)
    }

    /// Refuse to load any model that is not known to permit commercial use ([`crate::types::LicenceClass::Commercial`]). Off by default;
    /// the default-model rule in the registry does not apply to a model a caller names, so a product that must ship only commercial
    /// models turns this on.
    pub fn with_commercial_only(mut self) -> Self {
        self.commercial_only = true;
        self
    }

    fn model_meta(&self, model_id: &str) -> Result<ModelMetadata> {
        let m = self.registry.get(model_id).cloned().ok_or_else(|| {
            InferenceKitError::ModelNotFound {
                model_id: model_id.to_string(),
            }
        })?;
        if self.commercial_only {
            self.registry.check_licence(model_id, false)?;
        }
        Ok(m)
    }

    fn tokenizer_path_for(model: &ModelMetadata) -> Result<String> {
        model
            .metadata
            .custom
            .get("tokenizer_path")
            .cloned()
            .ok_or_else(|| InferenceKitError::ModelLoadFailed {
                model_id: model.id.clone(),
                reason: "catalog entry missing metadata.custom.tokenizer_path".to_string(),
            })
    }

    /// The tokenizer's bytes, read once so the bytes that are checked are the bytes that are parsed.
    ///
    /// If the catalog lists a `tokenizer` file (`files:`, with a hash), it is read once and its BLAKE3 must match, like the weights; a
    /// mismatch is `IntegrityCheckFailed`. Otherwise the path in `metadata.custom.tokenizer_path` is used, and **nothing verifies it**:
    /// the catalog carries no hash for that form. List the tokenizer under `files:` to have it verified.
    fn read_tokenizer(model: &ModelMetadata) -> Result<Vec<u8>> {
        let strip = |l: &str| l.strip_prefix("file://").unwrap_or(l).to_string();
        match model.files.iter().find(|f| f.role == "tokenizer") {
            Some(f) => {
                let bytes = std::fs::read(strip(&f.location))?;
                let actual = blake3::hash(&bytes).to_hex().to_string();
                if actual != f.hash {
                    return Err(InferenceKitError::IntegrityCheckFailed {
                        model_id: model.id.clone(),
                        expected: f.hash.clone(),
                        actual,
                    });
                }
                Ok(bytes)
            }
            None => Ok(std::fs::read(Self::tokenizer_path_for(model)?)?),
        }
    }

    /// Parse a fresh `ModelWeights` from an in-memory GGUF byte buffer.
    /// Shared between `load_model` (fail-fast validation) and `infer` (see
    /// [`LoadedCandleModel`]'s doc comment for why this reparses per call).
    fn build_model_weights(
        gguf_bytes: &[u8],
        device: &Device,
        model_id: &str,
    ) -> Result<ModelWeights> {
        let mut cursor = Cursor::new(gguf_bytes);
        let content = gguf_file::Content::read(&mut cursor).map_err(|e| {
            InferenceKitError::ModelLoadFailed {
                model_id: model_id.to_string(),
                reason: format!("gguf parse failed: {e}"),
            }
        })?;
        ModelWeights::from_gguf(content, &mut cursor, device).map_err(|e| {
            InferenceKitError::ModelLoadFailed {
                model_id: model_id.to_string(),
                reason: format!("candle model build failed: {e}"),
            }
        })
    }
}

#[async_trait]
impl InferenceService for CandleInferenceService {
    async fn infer(&self, params: InferenceParams) -> Result<InferenceResponse> {
        params.validate()?;

        let loaded = {
            let guard = self
                .loaded
                .read()
                .map_err(|_| InferenceKitError::Internal {
                    reason: "loaded-model lock poisoned".to_string(),
                })?;
            guard.get(&params.model_id).cloned()
        }
        .ok_or_else(|| InferenceKitError::ModelNotFound {
            model_id: params.model_id.clone(),
        })?;

        let start = std::time::Instant::now();

        // One loaded model serves one request at a time. The first forward pass
        // below starts at `index_pos == 0`, which makes Candle drop whatever
        // KV cache the previous request left (see `LoadedCandleModel`).
        let mut weights = loaded
            .weights
            .lock()
            .map_err(|_| InferenceKitError::Internal {
                reason: "model weights lock poisoned".to_string(),
            })?;

        // Chat-tuned GGUF models (this backend only fetches chat-tuned
        // checkpoints, e.g. TinyLlama-Chat) answer far more coherently when
        // the prompt is wrapped in the template they were fine-tuned on,
        // versus fed as a raw continuation. `chat_template` in the catalog's
        // `metadata.custom` opts a model into this; absent, the prompt is
        // used as-is (raw completion — the trait's baseline contract).
        let model = self.model_meta(&params.model_id)?;
        let formatted_prompt = match model
            .metadata
            .custom
            .get("chat_template")
            .map(String::as_str)
        {
            Some("zephyr") => format!(
                "<|system|>\nYou are a helpful assistant.</s>\n<|user|>\n{}</s>\n<|assistant|>\n",
                params.prompt
            ),
            Some("llama3") => format!(
                "<|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                params.prompt
            ),
            Some("chatml") => format!(
                "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                params.prompt
            ),
            _ => params.prompt.clone(),
        };

        let encoding = loaded
            .tokenizer
            .encode(formatted_prompt.as_str(), true)
            .map_err(|e| InferenceKitError::Internal {
                reason: format!("tokenizer encode failed: {e}"),
            })?;
        let prompt_tokens = encoding.get_ids().to_vec();
        if prompt_tokens.is_empty() {
            return Err(InferenceKitError::InvalidParams {
                reason: "prompt encoded to zero tokens".to_string(),
            });
        }

        // Deterministic seed: a POC demo should be reproducible run-to-run
        // for the same prompt/params, not flaky. Real product use would
        // want per-request entropy; out of scope here.
        let mut logits_processor = LogitsProcessor::new(
            0,
            Some(params.temperature as f64),
            Some(params.top_p as f64),
        );

        let mut generated: Vec<u32> = Vec::new();
        let mut index_pos = 0usize;

        let input = tensor_1x_n(&prompt_tokens, &loaded.device)?;
        let mut logits =
            weights
                .forward(&input, index_pos)
                .map_err(|e| InferenceKitError::Internal {
                    reason: format!("forward failed: {e}"),
                })?;
        index_pos += prompt_tokens.len();

        for _ in 0..params.max_tokens {
            let logits_1d = logits.squeeze(0).map_err(|e| InferenceKitError::Internal {
                reason: e.to_string(),
            })?;
            let next_token =
                logits_processor
                    .sample(&logits_1d)
                    .map_err(|e| InferenceKitError::Internal {
                        reason: e.to_string(),
                    })?;

            if loaded.eos_token_ids.contains(&next_token) {
                break;
            }
            generated.push(next_token);

            let next_input = tensor_1x_n(&[next_token], &loaded.device)?;
            logits = weights.forward(&next_input, index_pos).map_err(|e| {
                InferenceKitError::Internal {
                    reason: format!("forward failed: {e}"),
                }
            })?;
            index_pos += 1;
        }

        let completion =
            loaded
                .tokenizer
                .decode(&generated, true)
                .map_err(|e| InferenceKitError::Internal {
                    reason: format!("tokenizer decode failed: {e}"),
                })?;

        let inference_ms = u32::try_from(start.elapsed().as_millis()).unwrap_or(u32::MAX);
        let session_id = params.session_id.clone().unwrap_or_default();

        // Bookkeeping only (session TTL/lookup) — not real per-app privacy
        // isolation. That's a known, pre-existing gap in cache.rs
        // (KvCacheManager is keyed by SessionId alone, not app_id+session_id),
        // out of scope for this POC. See the cache.rs module doc.
        {
            let mut kv = self
                .kv_cache
                .lock()
                .map_err(|_| InferenceKitError::Internal {
                    reason: "kv-cache lock poisoned".to_string(),
                })?;
            kv.get_or_create(
                session_id.clone(),
                model.hash.clone(),
                "poc-app".to_string(),
            );
        }

        Ok(InferenceResponse {
            completion,
            total_tokens: (prompt_tokens.len() + generated.len()) as u32,
            prompt_tokens: prompt_tokens.len() as u32,
            completion_tokens: generated.len() as u32,
            inference_ms,
            model_version: model.version.clone(),
            quantization: params
                .preferred_quantization
                .clone()
                .unwrap_or_else(|| model.default_quantization.clone()),
            session_id,
            request_id: params
                .request_id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
        })
    }

    async fn load_model(&self, model_id: &str) -> Result<()> {
        let model = self.model_meta(model_id)?;

        // Idempotent: a second load of an already-loaded model is a no-op. (Models
        // are immutable after install, and a rebuild would briefly hold two copies,
        // which on a GPU is how a model that fits once fails to "reload".)
        if self
            .loaded
            .read()
            .map_err(|_| InferenceKitError::Internal {
                reason: "loaded-model lock poisoned".to_string(),
            })?
            .contains_key(model_id)
        {
            return Ok(());
        }

        if model.kind() != crate::modality::RequestKind::TextGeneration {
            return Err(InferenceKitError::ModelLoadFailed {
                model_id: model_id.to_string(),
                reason: format!(
                    "'{model_id}' is a {} model, not a text-generation model",
                    model.kind().as_str()
                ),
            });
        }
        let (device, device_label) = self.resolve_device(model_id)?;
        // Decide whether it fits *before* reading a multi-GB file.
        check_vram(&device, &model)?;

        let path = model
            .location
            .strip_prefix("file://")
            .unwrap_or(model.location.as_str());
        let bytes = std::fs::read(path)?;

        // Verify integrity into the *same* buffer that gets parsed below —
        // no separate re-read between "verified" and "loaded" (no TOCTOU gap).
        let actual_hash = blake3::hash(&bytes).to_hex().to_string();
        if actual_hash != model.hash {
            return Err(InferenceKitError::IntegrityCheckFailed {
                model_id: model_id.to_string(),
                expected: model.hash.clone(),
                actual: actual_hash,
            });
        }

        // Build the weights once, on the target device. This is both the
        // fail-fast "does it parse" check and the instance every `infer()` reuses.
        let weights = Self::build_model_weights(&bytes, &device, model_id)?;

        let tokenizer = Tokenizer::from_bytes(Self::read_tokenizer(&model)?).map_err(|e| {
            InferenceKitError::ModelLoadFailed {
                model_id: model_id.to_string(),
                reason: format!("tokenizer load failed: {e}"),
            }
        })?;
        let eos_token_ids = end_token_ids(&tokenizer);
        if eos_token_ids.is_empty() {
            return Err(InferenceKitError::ModelLoadFailed {
                model_id: model_id.to_string(),
                reason: "tokenizer has none of the known end-of-reply tokens, so generation could not stop"
                    .to_string(),
            });
        }

        // The raw bytes now only back `cache.rs`'s bookkeeping, so hand them over
        // instead of cloning (the weights above already own the tensors).
        {
            let mut cache = self
                .model_cache
                .lock()
                .map_err(|_| InferenceKitError::Internal {
                    reason: "model-cache lock poisoned".to_string(),
                })?;
            cache.insert(LoadedModel::new(actual_hash, bytes));
        }

        let loaded = LoadedCandleModel {
            weights: Mutex::new(weights),
            tokenizer,
            eos_token_ids,
            device,
            device_label,
        };
        self.loaded
            .write()
            .map_err(|_| InferenceKitError::Internal {
                reason: "loaded-model lock poisoned".to_string(),
            })?
            .insert(model_id.to_string(), Arc::new(loaded));

        Ok(())
    }

    async fn unload_model(&self, model_id: &str) -> Result<()> {
        self.loaded
            .write()
            .map_err(|_| InferenceKitError::Internal {
                reason: "loaded-model lock poisoned".to_string(),
            })?
            .remove(model_id);
        // `model_meta` fails for an id that is not in the catalog and, on a commercial-only service, for a model refused for its licence.
        // Neither can have been loaded or cached, so there is nothing to evict and the error is deliberately ignored: unloading stays
        // idempotent and never reports a licence refusal for something that is not there.
        if let Ok(model) = self.model_meta(model_id) {
            let mut cache = self
                .model_cache
                .lock()
                .map_err(|_| InferenceKitError::Internal {
                    reason: "model-cache lock poisoned".to_string(),
                })?;
            cache.remove(&model.hash);
        }
        Ok(())
    }

    async fn cache_stats(&self) -> Result<CacheStats> {
        let model_cache = self
            .model_cache
            .lock()
            .map_err(|_| InferenceKitError::Internal {
                reason: "model-cache lock poisoned".to_string(),
            })?;
        let kv_cache = self
            .kv_cache
            .lock()
            .map_err(|_| InferenceKitError::Internal {
                reason: "kv-cache lock poisoned".to_string(),
            })?;
        Ok(CacheStats {
            models_loaded: model_cache.len() as u32,
            models_size_bytes: model_cache.total_size_bytes(),
            sessions_active: kv_cache.len() as u32,
            cache_size_bytes: kv_cache.total_size_bytes(),
            cache_hit_rate: 0.0, // not tracked in this POC
            timestamp: crate::timestamp::now_rfc3339(),
        })
    }

    async fn end_session(&self, session_id: &SessionId) -> Result<()> {
        self.kv_cache
            .lock()
            .map_err(|_| InferenceKitError::Internal {
                reason: "kv-cache lock poisoned".to_string(),
            })?
            .remove(session_id);
        Ok(())
    }
}

/// Build a `(1, tokens.len())` tensor, the shape `ModelWeights::forward` expects.
fn tensor_1x_n(tokens: &[u32], device: &Device) -> Result<Tensor> {
    Tensor::new(tokens, device)
        .and_then(|t| t.unsqueeze(0))
        .and_then(|t| t.to_dtype(DType::U32))
        .map_err(|e| InferenceKitError::Internal {
            reason: format!("tensor build failed: {e}"),
        })
}

/// Tokens that end a reply, for whichever chat format the model uses. The CPU POC looked up only
/// `</s>` and silently fell back to token id 2, which for Llama-3 is the plain `#` token: it never
/// stopped at `<|eot_id|>` and ran on, inventing further turns, until `max_tokens`.
fn end_token_ids(tokenizer: &Tokenizer) -> Vec<u32> {
    [
        "</s>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|end|>",
    ]
    .iter()
    .filter_map(|t| tokenizer.token_to_id(t))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ModelFile, ModelMetadataExtended};
    use std::collections::HashMap;

    fn model(files: Vec<ModelFile>, tokenizer_path: Option<&str>) -> ModelMetadata {
        let mut custom = HashMap::new();
        if let Some(p) = tokenizer_path {
            custom.insert("tokenizer_path".to_string(), p.to_string());
        }
        ModelMetadata {
            id: "t".into(),
            version: "1".into(),
            os_arch: vec![],
            quantization_variants: vec![],
            default_quantization: String::new(),
            hash: "0".into(),
            size_bytes: 0,
            location: String::new(),
            metadata: ModelMetadataExtended {
                parameters: 0,
                context_window: 0,
                vram_required_mb: 0,
                inference_latency_ms: 0,
                framework: String::new(),
                custom,
            },
            files,
        }
    }

    fn tokenizer_file(path: &str, hash: &str) -> ModelFile {
        ModelFile {
            role: "tokenizer".into(),
            location: format!("file://{path}"),
            hash: hash.into(),
            size_bytes: 0,
        }
    }

    #[test]
    fn a_tokenizer_listed_in_the_catalog_is_hashed_and_a_mismatch_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("tokenizer.json");
        std::fs::write(&p, b"the tokenizer").unwrap();
        let p = p.to_str().unwrap();
        let good = blake3::hash(b"the tokenizer").to_hex().to_string();
        let m = model(vec![tokenizer_file(p, &good)], None);
        assert_eq!(
            CandleInferenceService::read_tokenizer(&m).unwrap(),
            b"the tokenizer"
        );
        // the content changed since the catalog was written
        std::fs::write(p, b"another tokenizer").unwrap();
        assert!(matches!(
            CandleInferenceService::read_tokenizer(&m),
            Err(InferenceKitError::IntegrityCheckFailed { .. })
        ));
    }

    #[test]
    fn a_listed_tokenizer_wins_over_tokenizer_path_and_the_old_form_still_loads_unverified() {
        let d = tempfile::tempdir().unwrap();
        let listed = d.path().join("listed.json");
        let legacy = d.path().join("legacy.json");
        std::fs::write(&listed, b"listed").unwrap();
        std::fs::write(&legacy, b"legacy").unwrap();
        let hash = blake3::hash(b"listed").to_hex().to_string();
        let both = model(
            vec![tokenizer_file(listed.to_str().unwrap(), &hash)],
            Some(legacy.to_str().unwrap()),
        );
        assert_eq!(
            CandleInferenceService::read_tokenizer(&both).unwrap(),
            b"listed"
        );
        let old = model(vec![], Some(legacy.to_str().unwrap()));
        assert_eq!(
            CandleInferenceService::read_tokenizer(&old).unwrap(),
            b"legacy"
        );
        assert!(CandleInferenceService::read_tokenizer(&model(vec![], None)).is_err());
    }
}

#[cfg(test)]
mod licence_tests {
    use super::*;

    /// A one-model catalog on disk. The file the entry points at does not exist, so any load that gets past the licence check fails
    /// with something else, which is how these tests tell "refused for the licence" from "got as far as the weights".
    fn catalog(license: &str) -> (tempfile::TempDir, String) {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("catalog.yaml");
        std::fs::write(
            &path,
            format!(
                r#"version: "1.0"
models:
  - id: "m"
    version: "1.0.0"
    os_arch: ["x86_64"]
    quantization_variants: ["q4"]
    default_quantization: "q4"
    hash: "blake3-abcd1234"
    size_bytes: 1
    location: "file:///does-not-exist"
    metadata:
      parameters: 1
      context_window: 1
      vram_required_mb: 1
      inference_latency_ms: 1
      custom:
        license: "{license}"
"#
            ),
        )
        .unwrap();
        let p = path.to_str().unwrap().to_string();
        (d, p)
    }

    fn refused_for_licence<T: std::fmt::Debug>(r: Result<T>) -> bool {
        matches!(r, Err(InferenceKitError::ModelLoadFailed { reason, .. }) if reason.contains("licence"))
    }

    #[tokio::test]
    async fn a_commercial_only_service_refuses_a_model_that_is_not_known_to_permit_commercial_use()
    {
        for l in ["CC-BY-NC-4.0", "GPL-3.0", ""] {
            let (_d, path) = catalog(l);
            let svc = CandleInferenceService::with_device(&path, DevicePreference::Cpu)
                .unwrap()
                .with_commercial_only();
            assert!(refused_for_licence(svc.load_model("m").await), "{l:?}");
        }
    }

    #[tokio::test]
    async fn without_commercial_only_the_licence_does_not_stop_a_load_and_a_permissive_model_passes_it(
    ) {
        let (_d, path) = catalog("CC-BY-NC-4.0");
        let svc = CandleInferenceService::with_device(&path, DevicePreference::Cpu).unwrap();
        assert!(
            !refused_for_licence(svc.load_model("m").await),
            "the library default is unchanged: no licence check"
        );
        let (_d, path) = catalog("Apache-2.0");
        let svc = CandleInferenceService::with_device(&path, DevicePreference::Cpu)
            .unwrap()
            .with_commercial_only();
        assert!(!refused_for_licence(svc.load_model("m").await));
    }
}
