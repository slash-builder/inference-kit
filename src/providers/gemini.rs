//! Google Gemini (the Developer API: `generateContent` and `batchEmbedContents`) as a [`ProviderAdapter`]. **Tested against mocks only; no key exists yet.**
//!
//! What it does (each point is a wiremock test):
//! - the key is read from the [`CredentialSource`] **on every call** and sent as `x-goog-api-key`; a missing credential means no adapter;
//! - before sending it **reserves the worst-case cost in the [`Ledger`](crate::budget::Ledger)**; if that does not fit, nothing is sent;
//! - a **blocked or filtered answer** (a candidate `finishReason` of `SAFETY`, `RECITATION`, `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, ...,
//!   or a `promptFeedback.blockReason` with no candidate) is a *result*, [`FinishReason::ContentFilter`], and never causes a second hop;
//! - **thinking tokens are billed as output** (`thoughtsTokenCount` is added to the output count) and cached tokens are priced as cache reads;
//! - errors map to classes and **never carry the upstream body or any header**; a daily-quota 429 is `BudgetExceeded` (it will not clear by
//!   retrying), an ordinary rate limit is `RateLimited`, and the 400 that Google returns for a bad key is `Auth`;
//! - **replies are bounded and fail closed**: a reply is read up to [`MAX_RESPONSE_BYTES`](super::MAX_RESPONSE_BYTES) (1 MiB) and no further; a
//!   200 that is over the cap, not a JSON object, or without the documented fields (`candidates[0].finishReason` and its `content.parts`, with
//!   the two exceptions the API makes: a blocked prompt, and a blocked or cut-off candidate that carries no content) is
//!   [`ProviderError::InvalidResponse`], never an `Ok` with empty text. It was answered, so it is charged from its usage if well typed, else
//!   at the reserved worst case;
//! - embeddings go through `batchEmbedContents`; `model_served` records which embedding model produced the vectors, because two Gemini
//!   embedding models have incompatible vector spaces and a silent swap would corrupt an index.
//!
//! **Read before relying on it.** The wire shapes below follow Google's public documentation as summarised by a research memo, **not a live
//! response**: re-check them with a real key. Specific unknowns: whether a 429 carries `Retry-After`, the exact body that tells a per-minute limit
//! from a daily quota, and the full `finishReason` list. And the **data terms depend on the project's billing state, not the key** (an unpaid
//! project's inputs may be used to improve Google's products and read by human reviewers): that is a registry attestation per credential
//! and project, outside this adapter; an unverifiable tier must be treated as the strictest terms.
//!
//! Not in this slice: streaming, function declarations, structured output, images, the Files API, the newer Interactions API, batch mode.

use super::{Budget, ConfigError};
use crate::budget::Usage;
use crate::credentials::CredentialSource;
use crate::egress::{Locality, ProviderInfo};
use crate::modality::{EmbeddingResponse, Output, Request, RequestKind};
use crate::model_card::{Cap, CardSource, ModelCard};
use crate::provider::{FinishReason, ProviderAdapter, ProviderError, ProviderReply};
use crate::types::InferenceResponse;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

/// Why a POST failed, and whether the vendor may nevertheless have billed it.
struct PostFailure {
    err: ProviderError,
    maybe_billed: bool,
}

#[derive(Debug, Clone)]
pub struct GeminiConfig {
    pub provider_id: String,
    pub base_url: String,
    /// Credential NAME, never the key.
    pub credential_name: String,
    /// The model for text requests, for example `gemini-2.5-flash` (configured, never assumed).
    pub model: String,
    /// The model for embedding requests; if `None` the adapter does not offer embeddings.
    pub embedding_model: Option<String>,
    pub default_max_tokens: u32,
    /// The limit on the whole request, reply included. A timeout after the request was sent is charged at the reserved worst case.
    pub timeout: Duration,
    /// The limit on making the connection. A host that does not answer within it is a request that was never sent: released, not charged.
    pub connect_timeout: Duration,
}

impl GeminiConfig {
    pub fn new(credential_name: &str, model: &str) -> Self {
        Self {
            provider_id: "google-gemini".into(),
            base_url: "https://generativelanguage.googleapis.com".into(),
            credential_name: credential_name.into(),
            model: model.into(),
            embedding_model: None,
            default_max_tokens: 1024,
            timeout: Duration::from_secs(120),
            connect_timeout: super::DEFAULT_CONNECT_TIMEOUT,
        }
    }
}

pub struct GeminiAdapter {
    info: ProviderInfo,
    cfg: GeminiConfig,
    /// The base URL as parsed and checked once, when the adapter was built; requests are built from it.
    base: reqwest::Url,
    creds: Arc<dyn CredentialSource>,
    budget: Budget,
    http: reqwest::Client,
}

impl fmt::Debug for GeminiAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiAdapter")
            .field("provider_id", &self.cfg.provider_id)
            .field("model", &self.cfg.model)
            .finish()
    }
}

impl GeminiAdapter {
    /// Build the adapter. **Fails closed** if the credential cannot be loaded now, if the prices cannot cap every kind of request the
    /// adapter offers (text needs an input and an output rate; embeddings, when configured, need the input rate), or if the base URL is
    /// malformed or not `https` (plain http only on a loopback IP literal, [`ConfigError::BadUrl`]).
    pub fn new(
        cfg: GeminiConfig,
        creds: Arc<dyn CredentialSource>,
        budget: Budget,
    ) -> Result<Self, ConfigError> {
        Self::build(cfg, creds, budget, |b| b)
    }

    /// `new`, with a hook on the HTTP client builder (tests use it to keep a proxy in the environment out of the way).
    fn build(
        cfg: GeminiConfig,
        creds: Arc<dyn CredentialSource>,
        budget: Budget,
        tweak: impl FnOnce(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
    ) -> Result<Self, ConfigError> {
        let mut kinds = vec![RequestKind::TextGeneration];
        if cfg.embedding_model.is_some() {
            kinds.push(RequestKind::Embedding);
        }
        budget.validate(&kinds)?;
        let base = crate::remote_url::remote_base(&cfg.base_url)?;
        creds
            .get(&cfg.credential_name)
            .map_err(|_| ConfigError::CredentialUnavailable)?;
        let http = tweak(super::http_builder(cfg.timeout, cfg.connect_timeout))
            .build()
            .map_err(|_| ConfigError::HttpClient)?;
        Ok(Self {
            info: ProviderInfo {
                provider_id: cfg.provider_id.clone(),
                locality: Locality::Saas,
                kinds,
            },
            cfg,
            base,
            creds,
            budget,
            http,
        })
    }

    fn url(&self, path: &str) -> String {
        crate::remote_url::endpoint(&self.base, path)
    }

    fn key(&self) -> Result<String, ProviderError> {
        self.creds
            .get(&self.cfg.credential_name)
            .map(|s| s.expose().to_string())
            .map_err(|_| ProviderError::Auth)
    }

    fn close_failed(&self, r: crate::budget::Reservation, f: &PostFailure) {
        if f.maybe_billed {
            self.budget.ledger.settle_reserved(r);
        } else {
            self.budget.ledger.release(r);
        }
    }

    /// `GET /v1beta/models`, ready to send. The key goes into a sensitive header (a seam so a test can inspect the built request).
    fn models_request(&self, key: &str) -> Result<reqwest::RequestBuilder, ProviderError> {
        Ok(self
            .http
            .get(self.url("/v1beta/models"))
            .header("x-goog-api-key", super::sensitive_header_value(key)?))
    }

    /// A `POST` to `path`, ready to send. The key goes into a sensitive header (a seam so a test can inspect the built request).
    fn post_request(
        &self,
        path: &str,
        key: &str,
        body: Vec<u8>,
    ) -> Result<reqwest::RequestBuilder, ProviderError> {
        Ok(self
            .http
            .post(self.url(path))
            .header("x-goog-api-key", super::sensitive_header_value(key)?)
            .header("content-type", "application/json")
            .body(body))
    }

    /// `GET /v1beta/models` as cards. A model that lists `generateContent` serves text, `embedContent` serves embeddings; capability flags the
    /// listing does not carry stay unknown. Only the first page is read. `today` is `YYYY-MM-DD`.
    pub async fn discover_models(&self, today: &str) -> Result<Vec<ModelCard>, ProviderError> {
        let key = self.key()?;
        let resp = self
            .models_request(&key)?
            .send()
            .await
            .map_err(transport_error)?;
        let status = resp.status().as_u16();
        let retry = retry_after(resp.headers());
        let read = super::read_capped(resp, super::MAX_RESPONSE_BYTES).await;
        if status != 200 {
            // an oversized error body is not read, and one that breaks while it is read is not a network fault: the status alone
            // classifies it
            let body = read
                .ok()
                .flatten()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or(Value::Null);
            return Err(classify(status, retry, &body));
        }
        let bytes = read
            .map_err(transport_error)?
            .ok_or(ProviderError::InvalidResponse)?;
        let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        Ok(parse_models(&self.cfg.provider_id, &body, today))
    }

    /// POST and parse. On failure the error says whether the request may have reached the vendor (`maybe_billed`).
    async fn post(&self, path: &str, body: &Value) -> Result<(u64, Value, u64), PostFailure> {
        let not_sent = |err| PostFailure {
            err,
            maybe_billed: false,
        };
        let key = self.key().map_err(not_sent)?;
        let bytes = serde_json::to_vec(body).map_err(|_| not_sent(ProviderError::Other))?;
        let sent = bytes.len() as u64;
        let transport_failure = |e: reqwest::Error| PostFailure {
            maybe_billed: super::may_have_been_billed(&e),
            err: transport_error(e),
        };
        let resp = self
            .post_request(path, &key, bytes)
            .map_err(not_sent)?
            .send()
            .await
            .map_err(transport_failure)?;
        let status = resp.status().as_u16();
        let retry = retry_after(resp.headers());
        // never more than the cap in memory, announced length or not
        let read = super::read_capped(resp, super::MAX_RESPONSE_BYTES).await;
        if status != 200 {
            // an error status is not billed, except the few a gateway uses when it gave up on a call the vendor may have finished; an
            // oversized error body, or one that breaks while it is read, is not read: the status alone classifies it and decides the
            // charge (only a 200 whose body breaks is charged as possibly billed)
            let parsed: Value = read
                .ok()
                .flatten()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or(Value::Null);
            return Err(PostFailure {
                err: classify(status, retry, &parsed),
                maybe_billed: super::status_may_have_been_billed(status),
            });
        }
        // a 200 whose body breaks while it is read may have been billed
        let bytes = read.map_err(transport_failure)?;
        // a 200 was answered, so it may have been billed; one over the cap is not an answer
        let Some(bytes) = bytes else {
            return Err(PostFailure {
                err: ProviderError::InvalidResponse,
                maybe_billed: true,
            });
        };
        // a 200 that is not a JSON object is not an answer (it was answered, so it may have been billed)
        match serde_json::from_slice::<Value>(&bytes) {
            Ok(v) if v.is_object() => Ok((sent, v, bytes.len() as u64)),
            _ => Err(PostFailure {
                err: ProviderError::InvalidResponse,
                maybe_billed: true,
            }),
        }
    }

    async fn generate(
        &self,
        p: &crate::types::InferenceParams,
    ) -> Result<ProviderReply, ProviderError> {
        let max_tokens = if p.max_tokens == 0 {
            self.cfg.default_max_tokens
        } else {
            p.max_tokens
        };
        let reservation = self.budget.ledger.reserve(
            self.budget
                .pricing
                .worst_case(p.prompt.len() as u64 / 3 + 1, u64::from(max_tokens)),
        )?;
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": p.prompt}]}],
            "generationConfig": {"temperature": p.temperature, "maxOutputTokens": max_tokens},
        });
        let path = format!("/v1beta/models/{}:generateContent", self.cfg.model);
        let (sent, resp, received) = match self.post(&path, &body).await {
            Ok(r) => r,
            Err(f) => {
                self.close_failed(reservation, &f);
                return Err(f.err);
            }
        };
        let u = &resp["usageMetadata"];
        let cached = u["cachedContentTokenCount"].as_u64().unwrap_or(0);
        let usage = Usage {
            // promptTokenCount includes the cached part: bill the cached tokens at the cache-read rate and the rest as input
            input_tokens: u["promptTokenCount"]
                .as_u64()
                .unwrap_or(0)
                .saturating_sub(cached),
            // thinking tokens are billed as output
            output_tokens: u["candidatesTokenCount"]
                .as_u64()
                .unwrap_or(0)
                .saturating_add(u["thoughtsTokenCount"].as_u64().unwrap_or(0)),
            cache_read_tokens: cached,
            cache_write_tokens: 0,
        };
        // The usage is complete when both counts are there. A prompt the service blocked has no candidates and so no candidate count: its
        // output is genuinely zero. Anything else with a count missing is a cost nobody told us, charged at the worst case.
        let blocked_unanswered =
            !resp["promptFeedback"]["blockReason"].is_null() && resp["candidates"][0].is_null();
        if u["promptTokenCount"].is_u64()
            && (u["candidatesTokenCount"].is_u64() || blocked_unanswered)
        {
            self.budget
                .ledger
                .settle(reservation, self.budget.pricing.cost(&usage));
        } else {
            // no usage in a billed reply: charge the worst case, never zero
            self.budget.ledger.settle_reserved(reservation);
        }

        // after any spend is settled above: a reply of the wrong shape was billed all the same
        let (finish, completion) = candidate_answer(&resp)?;
        let served = resp["modelVersion"]
            .as_str()
            .unwrap_or(&self.cfg.model)
            .to_string();
        Ok(ProviderReply {
            output: Output::Text(InferenceResponse {
                completion,
                // the counts are the server's: clamped, never wrapped or truncated
                total_tokens: usage
                    .input_tokens
                    .saturating_add(usage.output_tokens)
                    .saturating_add(usage.cache_read_tokens)
                    .min(u32::MAX as u64) as u32,
                prompt_tokens: usage
                    .input_tokens
                    .saturating_add(usage.cache_read_tokens)
                    .min(u32::MAX as u64) as u32,
                completion_tokens: usage.output_tokens.min(u32::MAX as u64) as u32,
                inference_ms: 0,
                model_version: served.clone(),
                quantization: "n/a (cloud)".into(),
                session_id: Default::default(),
                request_id: String::new(),
            }),
            finish,
            model_served: served,
            bytes_sent: sent,
            bytes_received: received,
        })
    }

    async fn embed(
        &self,
        p: &crate::modality::EmbeddingParams,
    ) -> Result<ProviderReply, ProviderError> {
        let model = self
            .cfg
            .embedding_model
            .as_deref()
            .ok_or(ProviderError::Other)?;
        let requests: Vec<Value> = p.inputs.iter().map(|t| json!({"model": format!("models/{model}"), "content": {"parts": [{"text": t}]}})).collect();
        // a paid embedding call is reserved like a text call; refused before sending if it does not fit
        let reservation = self
            .budget
            .ledger
            .reserve(self.budget.embedding_worst_case(&p.inputs))?;
        let (sent, resp, received) = match self
            .post(
                &format!("/v1beta/models/{model}:batchEmbedContents"),
                &json!({"requests": requests}),
            )
            .await
        {
            Ok(r) => r,
            Err(f) => {
                self.close_failed(reservation, &f);
                return Err(f.err);
            }
        };
        // the batch endpoint reports no usage: the reserved estimate (input at the input rate) is what is charged
        self.budget.ledger.settle_reserved(reservation);
        // fails closed: a missing or non-array `embeddings`, an entry without a `values` array, or any element that is not a finite number
        // is `InvalidResponse`, as is a count or an empty vector that does not match the request
        let mut vectors: Vec<Vec<f32>> = resp
            .get("embeddings")
            .and_then(Value::as_array)
            .ok_or(ProviderError::InvalidResponse)?
            .iter()
            .map(|e| super::finite_f32_vector(e.get("values").unwrap_or(&Value::Null)))
            .collect::<Result<_, _>>()?;
        if vectors.len() != p.inputs.len() || vectors.iter().any(Vec::is_empty) {
            return Err(ProviderError::InvalidResponse);
        }
        if p.normalize {
            for v in &mut vectors {
                super::normalize_in_place(v)?;
            }
        }
        let dimensions = vectors.first().map_or(0, Vec::len);
        Ok(ProviderReply {
            output: Output::Embeddings(EmbeddingResponse {
                vectors,
                dimensions,
                prompt_tokens: 0,
                inference_ms: 0,
                // the model the caller configured: vector spaces differ between Gemini embedding models
                model_version: model.to_string(),
                session_id: Default::default(),
                request_id: String::new(),
            }),
            finish: FinishReason::Stop,
            model_served: model.to_string(),
            bytes_sent: sent,
            bytes_received: received,
        })
    }
}

/// What a `generateContent` reply says: how it finished and its text (thought parts left out). **Fails closed**
/// ([`ProviderError::InvalidResponse`]) on anything that is not the documented shape:
/// - with no candidate, a `promptFeedback.blockReason` that is a string is the one valid reply (the prompt itself was blocked: a
///   content-filter result with no text); without it, `candidates` missing, empty or not an array is invalid;
/// - the first candidate not an object, or its `finishReason` missing or not a string;
/// - `content` not an object, `parts` not an array, a part that is not an object, or a `text` that is not a string;
/// - a normal stop (`STOP`, `OTHER`, unspecified) or a function call with no `parts` at all. A candidate that ended in `MAX_TOKENS` or
///   was blocked (`SAFETY`, `RECITATION`, ...) may carry no content: Gemini omits it, and the empty text is the result.
fn candidate_answer(resp: &Value) -> Result<(FinishReason, String), ProviderError> {
    let bad = ProviderError::InvalidResponse;
    let candidates: &[Value] = match resp.get("candidates") {
        None | Some(Value::Null) => &[],
        Some(Value::Array(a)) => a,
        Some(_) => return Err(bad),
    };
    let Some(cand) = candidates.first() else {
        return match resp
            .get("promptFeedback")
            .and_then(|f| f.get("blockReason"))
        {
            Some(Value::String(_)) => Ok((FinishReason::ContentFilter, String::new())),
            _ => Err(bad),
        };
    };
    let cand = cand.as_object().ok_or(bad.clone())?;
    let reason = cand
        .get("finishReason")
        .and_then(Value::as_str)
        .ok_or(bad.clone())?;
    let parts: Option<&Vec<Value>> = match cand.get("content") {
        None | Some(Value::Null) => None,
        Some(Value::Object(c)) => match c.get("parts") {
            None | Some(Value::Null) => None,
            Some(Value::Array(p)) => Some(p),
            Some(_) => return Err(bad),
        },
        Some(_) => return Err(bad),
    };
    let mut completion = String::new();
    let mut calls_a_function = false;
    for part in parts.map(Vec::as_slice).unwrap_or_default() {
        let part = part.as_object().ok_or(bad.clone())?;
        calls_a_function |= part.contains_key("functionCall");
        match part.get("text") {
            None => {}
            Some(Value::String(t)) if part.get("thought") != Some(&Value::Bool(true)) => {
                completion.push_str(t)
            }
            Some(Value::String(_)) => {}
            Some(_) => return Err(bad),
        }
    }
    let finish = if calls_a_function {
        FinishReason::ToolCalls
    } else {
        match reason {
            "MAX_TOKENS" => FinishReason::Length,
            "STOP" => FinishReason::Stop,
            // SAFETY, RECITATION, BLOCKLIST, PROHIBITED_CONTENT, SPII, IMAGE_SAFETY, LANGUAGE, ...: blocked, not retried elsewhere
            "FINISH_REASON_UNSPECIFIED" | "OTHER" => FinishReason::Stop,
            _ => FinishReason::ContentFilter,
        }
    };
    if parts.is_none() && matches!(finish, FinishReason::Stop | FinishReason::ToolCalls) {
        return Err(bad);
    }
    Ok((finish, completion))
}

fn transport_error(e: reqwest::Error) -> ProviderError {
    if e.is_timeout() {
        ProviderError::Timeout
    } else {
        ProviderError::Network
    }
}

fn retry_after(h: &reqwest::header::HeaderMap) -> Option<u32> {
    h.get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse().ok())
}

pub(crate) fn parse_models(provider_id: &str, body: &Value, today: &str) -> Vec<ModelCard> {
    body["models"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    let name = m["name"]
                        .as_str()?
                        .trim_start_matches("models/")
                        .to_string();
                    let methods: Vec<&str> = m["supportedGenerationMethods"]
                        .as_array()
                        .map(|v| v.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    let mut kinds = Vec::new();
                    if methods.contains(&"generateContent") {
                        kinds.push(RequestKind::TextGeneration);
                    }
                    if methods.contains(&"embedContent") || methods.contains(&"batchEmbedContents")
                    {
                        kinds.push(RequestKind::Embedding);
                    }
                    Some(ModelCard {
                        provider_id: provider_id.to_string(),
                        model_id: name,
                        kinds,
                        max_input_tokens: m["inputTokenLimit"].as_u64(),
                        max_output_tokens: m["outputTokenLimit"].as_u64(),
                        retires_at: None,
                        image_input: Cap::Unknown,
                        structured_outputs: Cap::Unknown,
                        tool_use: Cap::Unknown,
                        source: CardSource::Probed {
                            on: today.to_string(),
                        },
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Map an error response to a class. The body is read only to tell a bad key, a context overflow and a daily quota apart; it is never kept.
pub(crate) fn classify(status: u16, retry_after: Option<u32>, body: &Value) -> ProviderError {
    let message = body["error"]["message"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    let state = body["error"]["status"].as_str().unwrap_or("");
    match status {
        // Google answers a bad API key with 400 INVALID_ARGUMENT, not 401
        400 if message.contains("api key not valid") || message.contains("api key expired") => {
            ProviderError::Auth
        }
        400 if message.contains("token count")
            || message.contains("input token")
            || message.contains("too long") =>
        {
            ProviderError::ContextOverflow
        }
        401 | 403 => ProviderError::Auth,
        402 => ProviderError::BudgetExceeded,
        404 => ProviderError::ModelNotFound,
        // a daily quota will not clear by retrying; an ordinary rate limit will
        429 if message.contains("daily")
            || message.contains("per day")
            || (message.contains("quota") && !message.contains("per minute")) =>
        {
            ProviderError::BudgetExceeded
        }
        429 => ProviderError::RateLimited {
            retry_after_s: retry_after,
        },
        503 => ProviderError::Overloaded,
        504 => ProviderError::Timeout,
        500..=599 if state == "UNAVAILABLE" => ProviderError::Overloaded,
        500..=599 => ProviderError::Unavailable,
        _ => ProviderError::Other,
    }
}

#[async_trait]
impl ProviderAdapter for GeminiAdapter {
    fn info(&self) -> &ProviderInfo {
        &self.info
    }
    fn model_id(&self) -> &str {
        &self.cfg.model
    }
    async fn call(&self, req: &Request) -> Result<ProviderReply, ProviderError> {
        match req {
            Request::Text(p) => self.generate(p).await,
            Request::Embedding(p) => self.embed(p).await,
            _ => Err(ProviderError::Other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::{Ledger, Pricing};
    use crate::credentials::InMemoryCredentials;
    use crate::egress::{
        AgeBand, Label, Policy, ProviderMatch, Purpose, Rule, SourceKind, Subject, VecSink,
    };
    use crate::modality::EmbeddingParams;
    use crate::provider::{run_chain, ChainConfig, ScriptedProvider};
    use crate::types::InferenceParams;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const PRICING: Pricing = Pricing {
        input_micro_per_mtok: 1_000_000,
        output_micro_per_mtok: 4_000_000,
        cache_read_micro_per_mtok: 250_000,
        cache_write_micro_per_mtok: 0,
    };
    const KEY: &str = "AIza-TEST-ONLY-NOT-A-REAL-KEY";

    fn adapter(s: &MockServer, budget: u64) -> (GeminiAdapter, Arc<Ledger>) {
        let ledger = Arc::new(Ledger::new(budget));
        let mut cfg = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg.base_url = s.uri();
        let a = GeminiAdapter::build(
            cfg,
            Arc::new(InMemoryCredentials::with("gemini-api-key", KEY)),
            Budget {
                ledger: ledger.clone(),
                pricing: PRICING,
            },
            |b| b.no_proxy(), // a proxy in the environment must not decide these tests
        )
        .unwrap();
        (a, ledger)
    }
    fn text(prompt: &str) -> Request {
        Request::Text(InferenceParams {
            model_id: "m".into(),
            prompt: prompt.into(),
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 100,
            session_id: None,
            preferred_quantization: None,
            request_id: None,
        })
    }
    fn ok(reason: &str, t: &str) -> Value {
        json!({"candidates":[{"content":{"role":"model","parts":[{"text":t}]},"finishReason":reason}],
               "usageMetadata":{"promptTokenCount":1000,"candidatesTokenCount":200,"thoughtsTokenCount":50,"cachedContentTokenCount":400},
               "modelVersion":"gemini-test-001"})
    }
    async fn serve(s: &MockServer, status: u16, body: Value) {
        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-test:generateContent"))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(s)
            .await;
    }
    fn out(r: &ProviderReply) -> String {
        match &r.output {
            Output::Text(t) => t.completion.clone(),
            o => panic!("{o:?}"),
        }
    }

    /// Each place the key goes into a request header marks it sensitive, so the request's `Debug` output never prints it. (Reverting
    /// one of these to a plain header leaves every wire-level test green, which is why the built request is inspected here.)
    #[test]
    fn every_request_the_adapter_builds_marks_the_key_header_sensitive() {
        let mut cfg = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg.base_url = "http://127.0.0.1:9".to_string();
        let a = GeminiAdapter::new(
            cfg,
            Arc::new(InMemoryCredentials::with("gemini-api-key", KEY)),
            Budget {
                ledger: Arc::new(Ledger::new(1)),
                pricing: PRICING,
            },
        )
        .unwrap();
        for built in [
            a.models_request(KEY).unwrap().build().unwrap(),
            a.post_request("/v1beta/x", KEY, b"{}".to_vec())
                .unwrap()
                .build()
                .unwrap(),
        ] {
            assert!(built
                .headers()
                .get("x-goog-api-key")
                .unwrap()
                .is_sensitive());
            let shown = format!("{built:?} {:?}", built.headers());
            assert!(!shown.contains(KEY), "{shown}");
        }
    }

    /// A redirect would replay the key header and the prompt body to wherever it points: the client must not follow one.
    #[tokio::test]
    async fn a_redirect_is_not_followed_so_the_key_and_prompt_go_nowhere_else() {
        let elsewhere = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200))
            .mount(&elsewhere)
            .await;
        let origin = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(307)
                    .insert_header("location", format!("{}/stolen", elsewhere.uri())),
            )
            .mount(&origin)
            .await;
        let (a, _ledger) = adapter(&origin, 10_000_000);
        assert!(
            a.call(&text("a private prompt")).await.is_err(),
            "a 307 is not a success"
        );
        assert_eq!(origin.received_requests().await.unwrap().len(), 1);
        assert!(
            elsewhere.received_requests().await.unwrap().is_empty(),
            "the redirect target must receive nothing"
        );
    }

    #[tokio::test]
    async fn a_normal_answer_is_settled_with_thinking_as_output_and_cached_tokens_at_the_cache_rate(
    ) {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-test:generateContent"))
            .and(header("x-goog-api-key", KEY))
            .and(body_partial_json(
                json!({"generationConfig":{"maxOutputTokens":100}}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok("STOP", "hello")))
            .expect(1)
            .mount(&s)
            .await;
        let (a, ledger) = adapter(&s, 10_000_000);
        let r = a.call(&text("hi")).await.unwrap();
        assert_eq!(
            (out(&r), r.finish),
            ("hello".to_string(), FinishReason::Stop)
        );
        assert_eq!(r.model_served, "gemini-test-001");
        // prompt 1000 = 400 cached + 600 fresh; output 200 + 50 thinking
        let expected = PRICING.cost(&Usage {
            input_tokens: 600,
            output_tokens: 250,
            cache_read_tokens: 400,
            cache_write_tokens: 0,
        });
        assert_eq!(ledger.spent(), expected);
        assert_eq!(ledger.available(), 10_000_000 - expected);
    }

    #[tokio::test]
    async fn thought_parts_are_not_part_of_the_answer_and_function_calls_are_tool_calls() {
        let s = MockServer::start().await;
        serve(&s, 200, json!({"candidates":[{"content":{"parts":[{"text":"private reasoning","thought":true},{"text":"the answer"}]},"finishReason":"STOP"}],"usageMetadata":{}})).await;
        let (a, _) = adapter(&s, 10_000_000);
        assert_eq!(out(&a.call(&text("q")).await.unwrap()), "the answer");
        let s2 = MockServer::start().await;
        serve(&s2, 200, json!({"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":{}}}]},"finishReason":"STOP"}],"usageMetadata":{}})).await;
        let (a2, _) = adapter(&s2, 10_000_000);
        assert_eq!(
            a2.call(&text("q")).await.unwrap().finish,
            FinishReason::ToolCalls
        );
    }

    #[tokio::test]
    async fn finish_reasons_map_and_blocks_are_content_filter_results() {
        for (reason, want) in [
            ("MAX_TOKENS", FinishReason::Length),
            ("STOP", FinishReason::Stop),
            ("SAFETY", FinishReason::ContentFilter),
            ("RECITATION", FinishReason::ContentFilter),
            ("PROHIBITED_CONTENT", FinishReason::ContentFilter),
            ("OTHER", FinishReason::Stop),
        ] {
            let s = MockServer::start().await;
            serve(&s, 200, ok(reason, "x")).await;
            let (a, _) = adapter(&s, 10_000_000);
            assert_eq!(a.call(&text("q")).await.unwrap().finish, want, "{reason}");
        }
        // the prompt itself was blocked: no candidate, only promptFeedback
        let s = MockServer::start().await;
        serve(&s, 200, json!({"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":5}})).await;
        let (a, _) = adapter(&s, 10_000_000);
        let r = a.call(&text("q")).await.unwrap();
        assert_eq!(
            (r.finish, out(&r)),
            (FinishReason::ContentFilter, String::new())
        );
    }

    #[tokio::test]
    async fn a_blocked_answer_never_leads_to_a_second_hop() {
        let s = MockServer::start().await;
        serve(&s, 200, ok("SAFETY", "")).await;
        let (a, _) = adapter(&s, 10_000_000);
        let fallback =
            ScriptedProvider::new("claude", Locality::Saas, &[RequestKind::TextGeneration]);
        let chain: Vec<Arc<dyn ProviderAdapter>> = vec![Arc::new(a), fallback.clone()];
        let policy = Policy {
            version: 1,
            rules: vec![Rule::allow("all", ProviderMatch::Any, &[])],
        };
        let label = Label::new(
            SourceKind::HouseholdFile,
            &["notes"],
            &[Subject::person("a", AgeBand::Adult)],
        );
        let (reply, _) = run_chain(
            &chain,
            &policy,
            &label,
            &text("q"),
            &ChainConfig::new(Purpose::Answer, 1),
            &VecSink::default(),
        )
        .await
        .unwrap();
        assert_eq!(reply.finish, FinishReason::ContentFilter);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn errors_map_to_classes_release_the_reservation_and_never_carry_the_body() {
        let cases: Vec<(u16, Option<&str>, Value, ProviderError)> = vec![
            (
                400,
                None,
                json!({"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}),
                ProviderError::Auth,
            ),
            (
                400,
                None,
                json!({"error":{"message":"The input token count (300000) exceeds the maximum number of tokens allowed","status":"INVALID_ARGUMENT"}}),
                ProviderError::ContextOverflow,
            ),
            (
                400,
                None,
                json!({"error":{"message":"something else"}}),
                ProviderError::Other,
            ),
            (
                403,
                None,
                json!({"error":{"status":"PERMISSION_DENIED","message":"SECRET-UPSTREAM-TEXT"}}),
                ProviderError::Auth,
            ),
            (
                402,
                None,
                json!({"error":{"message":"Prepay credit balance is depleted"}}),
                ProviderError::BudgetExceeded,
            ),
            (
                404,
                None,
                json!({"error":{"status":"NOT_FOUND","message":"models/x is not found"}}),
                ProviderError::ModelNotFound,
            ),
            (
                429,
                Some("7"),
                json!({"error":{"status":"RESOURCE_EXHAUSTED","message":"Resource has been exhausted (e.g. check quota). per minute"}}),
                ProviderError::RateLimited {
                    retry_after_s: Some(7),
                },
            ),
            (
                429,
                None,
                json!({"error":{"status":"RESOURCE_EXHAUSTED","message":"You exceeded your daily quota"}}),
                ProviderError::BudgetExceeded,
            ),
            (
                503,
                None,
                json!({"error":{"status":"UNAVAILABLE","message":"The model is overloaded"}}),
                ProviderError::Overloaded,
            ),
            (
                504,
                None,
                json!({"error":{"status":"DEADLINE_EXCEEDED"}}),
                ProviderError::Timeout,
            ),
            (
                500,
                None,
                json!({"error":{"status":"INTERNAL"}}),
                ProviderError::Unavailable,
            ),
        ];
        for (status, retry, body, want) in cases {
            let s = MockServer::start().await;
            let mut t = ResponseTemplate::new(status).set_body_json(body);
            if let Some(r) = retry {
                t = t.insert_header("retry-after", r);
            }
            Mock::given(method("POST")).respond_with(t).mount(&s).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert_eq!(a.call(&text("x")).await.unwrap_err(), want, "HTTP {status}");
            if status == 504 {
                // a gateway that gave up on a call the vendor may have finished: charged at the worst case
                let worst = PRICING.worst_case("x".len() as u64 / 3 + 1, 100);
                assert_eq!(ledger.spent(), worst, "HTTP {status}: may have been billed");
            } else {
                assert_eq!(
                    (ledger.available(), ledger.spent()),
                    (10_000_000, 0),
                    "HTTP {status}: an unbilled failure releases the reservation"
                );
            }
        }
        let s = MockServer::start().await;
        serve(
            &s,
            403,
            json!({"error":{"status":"PERMISSION_DENIED","message":"SECRET-UPSTREAM-TEXT"}}),
        )
        .await;
        let (a, _) = adapter(&s, 10_000_000);
        let chain: Vec<Arc<dyn ProviderAdapter>> = vec![Arc::new(a)];
        let policy = Policy {
            version: 1,
            rules: vec![Rule::allow("all", ProviderMatch::Any, &[])],
        };
        let label = Label::new(
            SourceKind::HouseholdFile,
            &["notes"],
            &[Subject::household()],
        );
        let e = run_chain(
            &chain,
            &policy,
            &label,
            &text("x"),
            &ChainConfig::new(Purpose::Answer, 1),
            &VecSink::default(),
        )
        .await
        .unwrap_err();
        let shown = format!("{e} {e:?}");
        assert!(!shown.contains("SECRET") && !shown.contains(KEY), "{shown}");
    }

    #[tokio::test]
    async fn a_call_that_does_not_fit_the_budget_sends_nothing() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok("STOP", "x")))
            .expect(0)
            .mount(&s)
            .await;
        let (a, ledger) = adapter(&s, 10);
        assert_eq!(
            a.call(&text("hello")).await.unwrap_err(),
            ProviderError::BudgetExceeded
        );
        assert_eq!(ledger.available(), 10);
    }

    #[tokio::test]
    async fn embeddings_use_the_batch_endpoint_and_record_which_model_made_them() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1beta/models/embed-test:batchEmbedContents"))
            .and(body_partial_json(json!({"requests":[{"model":"models/embed-test","content":{"parts":[{"text":"a"}]}},{"model":"models/embed-test","content":{"parts":[{"text":"b"}]}}]})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"embeddings":[{"values":[3.0,4.0]},{"values":[0.0,2.0]}]})))
            .expect(1)
            .mount(&s)
            .await;
        let mut cfg = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg.base_url = s.uri();
        cfg.embedding_model = Some("embed-test".into());
        let a = GeminiAdapter::new(
            cfg,
            Arc::new(InMemoryCredentials::with("gemini-api-key", KEY)),
            Budget {
                ledger: Arc::new(Ledger::new(10_000_000)),
                pricing: PRICING,
            },
        )
        .unwrap();
        assert_eq!(
            a.info().kinds,
            vec![RequestKind::TextGeneration, RequestKind::Embedding]
        );
        let r = a
            .call(&Request::Embedding(EmbeddingParams {
                model_id: "x".into(),
                inputs: vec!["a".into(), "b".into()],
                normalize: true,
                session_id: None,
                request_id: None,
            }))
            .await
            .unwrap();
        assert_eq!(r.model_served, "embed-test");
        match r.output {
            Output::Embeddings(e) => {
                assert_eq!(
                    (e.vectors.len(), e.dimensions, e.model_version.as_str()),
                    (2, 2, "embed-test")
                );
                assert!(
                    (e.vectors[0][0] - 0.6).abs() < 1e-6 && (e.vectors[0][1] - 0.8).abs() < 1e-6
                );
            }
            o => panic!("{o:?}"),
        }
        // a short reply is an error, not a silently short result
        let s2 = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"embeddings":[{"values":[1.0]}]})),
            )
            .mount(&s2)
            .await;
        let mut cfg2 = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg2.base_url = s2.uri();
        cfg2.embedding_model = Some("embed-test".into());
        let a2 = GeminiAdapter::new(
            cfg2,
            Arc::new(InMemoryCredentials::with("gemini-api-key", KEY)),
            Budget {
                ledger: Arc::new(Ledger::new(10_000_000)),
                pricing: PRICING,
            },
        )
        .unwrap();
        let two = Request::Embedding(EmbeddingParams {
            model_id: "x".into(),
            inputs: vec!["a".into(), "b".into()],
            normalize: false,
            session_id: None,
            request_id: None,
        });
        assert_eq!(
            a2.call(&two).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
    }

    #[test]
    fn a_missing_credential_means_no_adapter_and_the_key_is_not_in_debug_output() {
        let cfg = GeminiConfig::new("gemini-api-key", "m");
        let b = || Budget {
            ledger: Arc::new(Ledger::new(1)),
            pricing: PRICING,
        };
        assert_eq!(
            GeminiAdapter::new(cfg.clone(), Arc::new(InMemoryCredentials::default()), b()).err(),
            Some(ConfigError::CredentialUnavailable)
        );
        let a = GeminiAdapter::new(
            cfg,
            Arc::new(InMemoryCredentials::with("gemini-api-key", KEY)),
            b(),
        )
        .unwrap();
        assert!(!format!("{a:?}").contains("TEST-ONLY"));
        assert_eq!(a.info().locality, Locality::Saas);
        assert_eq!(
            a.info().kinds,
            vec![RequestKind::TextGeneration],
            "no embedding model configured: no embeddings claimed"
        );
    }

    #[tokio::test]
    async fn model_discovery_maps_methods_to_kinds_and_unknown_means_false() {
        let s = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .and(header("x-goog-api-key", KEY))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"models":[
                {"name":"models/gemini-a","inputTokenLimit":1048576,"outputTokenLimit":65536,"supportedGenerationMethods":["generateContent","countTokens"]},
                {"name":"models/embed-a","inputTokenLimit":2048,"supportedGenerationMethods":["embedContent"]},
                {"name":"models/odd"}]})))
            .mount(&s)
            .await;
        let (a, _) = adapter(&s, 1);
        let cards = a.discover_models("2026-10-11").await.unwrap();
        assert_eq!(cards.len(), 3);
        assert_eq!(
            (
                cards[0].model_id.as_str(),
                cards[0].kinds.clone(),
                cards[0].max_input_tokens
            ),
            (
                "gemini-a",
                vec![RequestKind::TextGeneration],
                Some(1_048_576)
            )
        );
        assert_eq!(cards[1].kinds, vec![RequestKind::Embedding]);
        assert!(
            cards[2].kinds.is_empty() && !cards[2].fits_input(1),
            "a model that lists nothing claims nothing"
        );
        assert!(
            cards
                .iter()
                .all(|c| !c.image_input.is_yes() && !c.tool_use.is_yes()),
            "capabilities the listing does not carry stay unknown"
        );
    }

    // ---- the ledger fails closed ----

    fn gemini_with(
        s: &MockServer,
        ledger: &Arc<Ledger>,
        pricing: Pricing,
        timeout: Duration,
    ) -> Result<GeminiAdapter, ConfigError> {
        let mut cfg = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg.base_url = s.uri();
        cfg.embedding_model = Some("embed-test".into());
        cfg.timeout = timeout;
        GeminiAdapter::build(
            cfg,
            Arc::new(InMemoryCredentials::with("gemini-api-key", KEY)),
            Budget {
                ledger: ledger.clone(),
                pricing,
            },
            |b| b.no_proxy(),
        )
    }
    fn worst_for_hi() -> u64 {
        PRICING.worst_case("hi".len() as u64 / 3 + 1, 100)
    }
    fn embed_req(inputs: &[&str]) -> Request {
        Request::Embedding(EmbeddingParams {
            model_id: "x".into(),
            inputs: inputs.iter().map(|s| (*s).to_string()).collect(),
            normalize: false,
            session_id: None,
            request_id: None,
        })
    }

    #[tokio::test]
    async fn embeddings_are_reserved_and_refused_before_anything_is_sent_when_they_do_not_fit() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"embeddings":[{"values":[1.0]}]})),
            )
            .expect(0)
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(1));
        let a = gemini_with(&s, &ledger, PRICING, Duration::from_secs(5)).unwrap();
        let long = "x".repeat(30_000_000);
        assert_eq!(
            a.call(&embed_req(&[&long])).await.unwrap_err(),
            ProviderError::BudgetExceeded
        );
        assert_eq!(ledger.available(), 1);
    }

    #[tokio::test]
    async fn embeddings_are_charged_their_reserved_estimate_because_the_reply_has_no_usage() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"embeddings":[{"values":[1.0]}]})),
            )
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = gemini_with(&s, &ledger, PRICING, Duration::from_secs(5)).unwrap();
        a.call(&embed_req(&["a"])).await.unwrap();
        let reserved = Budget {
            ledger: ledger.clone(),
            pricing: PRICING,
        }
        .embedding_worst_case(&["a".to_string()]);
        assert!(reserved > 0, "an embedding call is not free");
        assert_eq!(
            ledger.spent(),
            reserved,
            "charged exactly what was reserved"
        );
        assert_eq!(ledger.available(), 10_000_000 - reserved);
    }

    #[tokio::test]
    async fn a_200_without_usage_metadata_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        let mut b = ok("STOP", "hello");
        b.as_object_mut().unwrap().remove("usageMetadata");
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        a.call(&text("hi")).await.unwrap();
        assert_eq!(ledger.spent(), worst_for_hi());
    }

    #[tokio::test]
    async fn a_timeout_after_the_request_was_sent_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(ok("STOP", "late"))
                    .set_delay(Duration::from_secs(5)),
            )
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = gemini_with(&s, &ledger, PRICING, Duration::from_millis(200)).unwrap();
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::Timeout
        );
        assert_eq!(ledger.spent(), worst_for_hi());
    }

    #[tokio::test]
    async fn a_connection_that_was_never_made_is_released_at_no_charge() {
        let ledger = Arc::new(Ledger::new(10_000_000));
        let mut cfg = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg.base_url = "http://127.0.0.1:1".into();
        let a = GeminiAdapter::build(
            cfg,
            Arc::new(InMemoryCredentials::with("gemini-api-key", KEY)),
            Budget {
                ledger: ledger.clone(),
                pricing: PRICING,
            },
            |b| b.no_proxy(),
        )
        .unwrap();
        assert!(a.call(&text("hi")).await.is_err());
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    #[tokio::test]
    async fn an_adapter_whose_prices_cannot_cap_every_kind_it_offers_is_refused() {
        let s = MockServer::start().await;
        let ledger = Arc::new(Ledger::new(1_000_000));
        let t = Duration::from_secs(5);
        let cases = [
            ("all zero", Pricing::default()),
            (
                "no input rate (embeddings would reserve nothing)",
                Pricing {
                    input_micro_per_mtok: 0,
                    ..PRICING
                },
            ),
            (
                "no output rate",
                Pricing {
                    output_micro_per_mtok: 0,
                    ..PRICING
                },
            ),
        ];
        for (name, pricing) in cases {
            assert_eq!(
                gemini_with(&s, &ledger, pricing, t).err(),
                Some(ConfigError::UnpricedProvider),
                "{name}"
            );
        }
        assert!(gemini_with(&s, &ledger, PRICING, t).is_ok());
    }

    #[tokio::test]
    async fn a_200_with_usage_but_no_prompt_count_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        let mut b = ok("STOP", "hello");
        b["usageMetadata"] = json!({"candidatesTokenCount": 1});
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        a.call(&text("hi")).await.unwrap();
        assert_eq!(
            ledger.spent(),
            worst_for_hi(),
            "the prompt count is missing: the cost is unknown, so the worst case is charged"
        );
    }

    fn built_at(base: &str) -> Result<GeminiAdapter, ConfigError> {
        let mut cfg = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg.base_url = base.into();
        GeminiAdapter::new(
            cfg,
            key_source(),
            Budget {
                ledger: Arc::new(Ledger::new(1)),
                pricing: PRICING,
            },
        )
    }

    /// The base URL is parsed and checked once, like the OpenAI-compatible adapter's: it must be https (plain http only on a loopback
    /// IP literal), with no user-info, query or fragment. It was concatenated unchecked before.
    #[test]
    fn the_base_url_must_be_https_and_well_formed() {
        for url in [
            "http://api.example.com",
            "http://localhost:8080",
            "https://user:pw@api.example.com",
            "https://api.example.com/?k=v",
            "https://api.example.com/#f",
            "ftp://api.example.com",
            "not a url",
        ] {
            assert_eq!(built_at(url).err(), Some(ConfigError::BadUrl), "{url}");
        }
        for url in [
            "https://generativelanguage.googleapis.com",
            "https://gateway.example.com/gemini/",
            "http://127.0.0.1:8080",
            "http://[::1]:8080",
        ] {
            assert!(built_at(url).is_ok(), "{url}");
        }
        let a = built_at("https://Gateway.example.com/gemini/").unwrap();
        assert_eq!(
            a.url("/v1beta/models/gemini-test:generateContent"),
            "https://gateway.example.com/gemini/v1beta/models/gemini-test:generateContent"
        );
    }

    #[tokio::test]
    async fn a_connect_timeout_is_a_request_never_sent_and_is_released_at_no_charge() {
        let Some(addr) = super::super::test_support::blackholed_addr() else {
            return;
        };
        let ledger = Arc::new(Ledger::new(10_000_000));
        let mut cfg = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg.base_url = format!("https://{addr}"); // the connect hangs before any TLS; a remote provider must be https
        cfg.timeout = Duration::from_secs(20);
        cfg.connect_timeout = Duration::from_millis(300);
        let a = GeminiAdapter::build(
            cfg,
            Arc::new(InMemoryCredentials::with("gemini-api-key", KEY)),
            Budget {
                ledger: ledger.clone(),
                pricing: PRICING,
            },
            |b| b.no_proxy(),
        )
        .unwrap();
        let started = std::time::Instant::now();
        assert!(a.call(&text("hi")).await.is_err());
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the connect limit, not the overall one, ended the call"
        );
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    #[tokio::test]
    async fn a_redirect_is_an_error_and_the_prompt_never_reaches_the_other_origin() {
        use super::super::test_support::{received, redirector_and_trap};
        for status in [301u16, 302, 307, 308] {
            let (redirector, trap) = redirector_and_trap(status).await;
            let (a, _) = adapter(&redirector, 10_000_000);
            assert!(a.call(&text("a private prompt")).await.is_err(), "{status}");
            assert_eq!(received(&trap).await, 0, "{status}");
            assert!(a.discover_models("2026-01-01").await.is_err(), "{status}");
            assert_eq!(received(&trap).await, 0, "{status}");
        }
    }

    fn gemini_at(
        base: &str,
        creds: Arc<dyn CredentialSource>,
        ledger: &Arc<Ledger>,
        timeout: Duration,
        connect: Duration,
    ) -> GeminiAdapter {
        let mut cfg = GeminiConfig::new("gemini-api-key", "gemini-test");
        cfg.base_url = base.into();
        cfg.embedding_model = Some("embed-test".into());
        cfg.timeout = timeout;
        cfg.connect_timeout = connect;
        GeminiAdapter::build(
            cfg,
            creds,
            Budget {
                ledger: ledger.clone(),
                pricing: PRICING,
            },
            |b| b.no_proxy(),
        )
        .unwrap()
    }
    fn key_source() -> Arc<dyn CredentialSource> {
        Arc::new(InMemoryCredentials::with("gemini-api-key", KEY))
    }

    /// The token counts are the server's: absurd ones saturate (the candidate and thinking counts used to be added with `+`, a panic in
    /// debug and a wrap in release), and the reply's counts are clamped.
    #[tokio::test]
    async fn absurd_reported_counts_saturate_the_cost_and_never_settle_below_the_reservation() {
        let s = MockServer::start().await;
        let mut b = ok("STOP", "hello");
        b["usageMetadata"] = json!({"promptTokenCount": u64::MAX, "candidatesTokenCount": u64::MAX,
                                    "thoughtsTokenCount": u64::MAX, "cachedContentTokenCount": 1});
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        let r = a.call(&text("hi")).await.unwrap();
        assert!(ledger.spent() >= worst_for_hi());
        assert_eq!((ledger.spent(), ledger.remaining()), (u64::MAX, 0));
        match &r.output {
            Output::Text(t) => assert_eq!(
                (t.total_tokens, t.prompt_tokens, t.completion_tokens),
                (u32::MAX, u32::MAX, u32::MAX)
            ),
            o => panic!("{o:?}"),
        }
    }

    #[tokio::test]
    async fn a_reply_with_only_the_prompt_count_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        let mut b = ok("STOP", "hello");
        b["usageMetadata"] = json!({"promptTokenCount": 3});
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        a.call(&text("hi")).await.unwrap();
        assert_eq!(
            ledger.spent(),
            worst_for_hi(),
            "the output count is missing: unknown, so the worst case"
        );
    }

    #[tokio::test]
    async fn a_reply_with_both_counts_is_settled_from_them() {
        let s = MockServer::start().await;
        let mut b = ok("STOP", "hello");
        b["usageMetadata"] = json!({"promptTokenCount": 3, "candidatesTokenCount": 2});
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        a.call(&text("hi")).await.unwrap();
        let used = Usage {
            input_tokens: 3,
            output_tokens: 2,
            ..Usage::default()
        };
        assert_eq!(ledger.spent(), PRICING.cost(&used));
    }

    #[tokio::test]
    async fn a_prompt_the_service_blocked_has_no_candidates_and_is_charged_for_the_prompt_only() {
        let s = MockServer::start().await;
        serve(
            &s,
            200,
            json!({"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":3}}),
        )
        .await;
        let (a, ledger) = adapter(&s, 10_000_000);
        let _ = a.call(&text("hi")).await;
        let used = Usage {
            input_tokens: 3,
            ..Usage::default()
        };
        assert_eq!(
            ledger.spent(),
            PRICING.cost(&used),
            "no output was produced, so none is charged"
        );
    }

    #[tokio::test]
    async fn a_reply_that_breaks_while_its_body_is_read_is_charged_at_the_reserved_worst_case() {
        let ledger = Arc::new(Ledger::new(10_000_000));
        let base = format!(
            "http://{}",
            super::super::test_support::truncated_reply_server()
        );
        let a = gemini_at(
            &base,
            key_source(),
            &ledger,
            Duration::from_secs(5),
            Duration::from_secs(1),
        );
        assert!(a.call(&text("hi")).await.is_err());
        assert_eq!(ledger.spent(), worst_for_hi());
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = gemini_at(
            &base,
            key_source(),
            &ledger,
            Duration::from_secs(5),
            Duration::from_secs(1),
        );
        assert!(a.call(&embed_req(&["a"])).await.is_err());
        assert!(
            ledger.spent() > 0,
            "an embedding whose reply broke is charged too"
        );
    }

    /// An error status whose body breaks while it is read is classified and charged by its status, as if the body were empty (it was
    /// a `Network` error charged at the worst case).
    #[tokio::test]
    async fn an_error_status_whose_body_breaks_is_classified_and_charged_by_its_status() {
        use super::super::test_support::truncated_reply_server_with_status;
        for (status, want, charged) in [
            (401u16, ProviderError::Auth, false),
            (502, ProviderError::Unavailable, true),
        ] {
            let base = format!("http://{}", truncated_reply_server_with_status(status));
            for embed in [false, true] {
                let ledger = Arc::new(Ledger::new(10_000_000));
                let a = gemini_at(
                    &base,
                    key_source(),
                    &ledger,
                    Duration::from_secs(5),
                    Duration::from_secs(1),
                );
                let req = if embed { embed_req(&["a"]) } else { text("hi") };
                assert_eq!(a.call(&req).await.unwrap_err(), want, "{status} {embed}");
                if charged {
                    assert!(ledger.spent() > 0, "{status} {embed}");
                } else {
                    assert_eq!(
                        (ledger.spent(), ledger.available()),
                        (0, 10_000_000),
                        "{status} {embed}: released"
                    );
                }
            }
            let ledger = Arc::new(Ledger::new(10_000_000));
            let a = gemini_at(
                &base,
                key_source(),
                &ledger,
                Duration::from_secs(5),
                Duration::from_secs(1),
            );
            assert_eq!(
                a.discover_models("2026-01-01").await.unwrap_err(),
                want,
                "{status} listing"
            );
        }
    }

    #[tokio::test]
    async fn the_statuses_a_gateway_uses_for_giving_up_are_charged_and_the_others_released() {
        for (status, charged) in [
            (408u16, true),
            (502, true),
            (504, true),
            (500, false),
            (503, false),
            (400, false),
            (429, false),
        ] {
            let s = MockServer::start().await;
            serve(&s, status, json!({"error":{"status":"X"}})).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert!(a.call(&text("hi")).await.is_err());
            let want = if charged { worst_for_hi() } else { 0 };
            assert_eq!(ledger.spent(), want, "HTTP {status}");
            assert_eq!(ledger.available(), 10_000_000 - want, "HTTP {status}");
        }
    }

    #[tokio::test]
    async fn a_credential_that_vanishes_after_the_reservation_releases_it() {
        let s = MockServer::start().await;
        let creds = super::super::test_support::Vanishing::new(KEY);
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = gemini_at(
            &s.uri(),
            creds.clone(),
            &ledger,
            Duration::from_secs(5),
            Duration::from_secs(1),
        );
        creds.vanish();
        assert_eq!(a.call(&text("hi")).await.unwrap_err(), ProviderError::Auth);
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
        assert_eq!(
            a.call(&embed_req(&["a"])).await.unwrap_err(),
            ProviderError::Auth
        );
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    #[tokio::test]
    async fn a_connect_limit_longer_than_the_timeout_still_releases_a_hung_connection() {
        let Some(addr) = super::super::test_support::blackholed_addr() else {
            return;
        };
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = gemini_at(
            &format!("https://{addr}"), // the connect hangs before any TLS; a remote provider must be https
            key_source(),
            &ledger,
            Duration::from_millis(400),
            Duration::from_secs(30),
        );
        assert!(a.call(&text("hi")).await.is_err());
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    #[test]
    fn the_default_connect_timeout_is_applied() {
        assert_eq!(
            GeminiConfig::new("k", "m").connect_timeout,
            Duration::from_secs(10)
        );
    }

    // ------------------------------------------------------------------------------------------------------ bounded replies

    async fn serve_raw(s: &MockServer, route: &str, status: u16, body: String) {
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(
                ResponseTemplate::new(status).set_body_raw(body.into_bytes(), "application/json"),
            )
            .mount(s)
            .await;
    }
    /// `body` padded with trailing whitespace (still valid JSON) to exactly `bytes` bytes.
    fn padded_to(body: &Value, bytes: usize) -> String {
        let body = serde_json::to_string(body).unwrap();
        format!("{body}{}", " ".repeat(bytes - body.len()))
    }
    const CHAT: &str = "/v1beta/models/gemini-test:generateContent";
    const EMBED: &str = "/v1beta/models/embed-test:batchEmbedContents";

    #[tokio::test]
    async fn a_reply_is_read_up_to_1_mib_and_no_further_and_an_over_cap_one_is_charged_as_billed() {
        use crate::providers::MAX_RESPONSE_BYTES;
        let chat = ok("STOP", "fits");
        let emb = json!({"embeddings":[{"values":[1.0]}]});
        let s = MockServer::start().await;
        serve_raw(&s, CHAT, 200, padded_to(&chat, MAX_RESPONSE_BYTES)).await;
        serve_raw(&s, EMBED, 200, padded_to(&emb, MAX_RESPONSE_BYTES)).await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = gemini_with(&s, &ledger, PRICING, Duration::from_secs(5)).unwrap();
        assert_eq!(out(&a.call(&text("hi")).await.unwrap()), "fits");
        assert!(
            a.call(&embed_req(&["a"])).await.is_ok(),
            "exactly the cap is read"
        );
        for over in [MAX_RESPONSE_BYTES + 1, 8 * MAX_RESPONSE_BYTES] {
            let s = MockServer::start().await;
            serve_raw(&s, CHAT, 200, padded_to(&chat, over)).await;
            serve_raw(&s, EMBED, 200, padded_to(&emb, over)).await;
            let ledger = Arc::new(Ledger::new(10_000_000));
            let a = gemini_with(&s, &ledger, PRICING, Duration::from_secs(5)).unwrap();
            assert_eq!(
                a.call(&text("hi")).await.unwrap_err(),
                ProviderError::InvalidResponse,
                "chat {over} bytes"
            );
            assert_eq!(
                ledger.spent(),
                worst_for_hi(),
                "a 200 that came back was possibly billed: never zero"
            );
            assert_eq!(
                a.call(&embed_req(&["a"])).await.unwrap_err(),
                ProviderError::InvalidResponse,
                "embed {over} bytes"
            );
        }
    }

    #[tokio::test]
    async fn an_endless_chunked_reply_without_a_length_is_cut_off_at_the_cap() {
        let base = format!(
            "http://{}",
            super::super::test_support::endless_chunked_server()
        );
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = gemini_at(
            &base,
            key_source(),
            &ledger,
            Duration::from_secs(20),
            Duration::from_secs(1),
        );
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        assert_eq!(ledger.spent(), worst_for_hi());
        assert_eq!(
            a.call(&embed_req(&["a"])).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        assert_eq!(
            a.discover_models("2026-01-01").await.unwrap_err(),
            ProviderError::InvalidResponse
        );
    }

    /// An error body past the cap is not read, so what it says cannot reclassify the call: the status alone does. (Within the cap the
    /// same body says "input token count", a `ContextOverflow`; the test pins that too, so it is the cap that makes the difference.)
    #[tokio::test]
    async fn an_oversized_error_body_is_classified_by_its_status_alone_and_released() {
        use crate::providers::MAX_RESPONSE_BYTES;
        let too_long = |size: usize| {
            let head = r#"{"error":{"status":"INVALID_ARGUMENT","message":"input token count exceeds the limit"},"pad":""#;
            format!("{head}{}\"}}", "x".repeat(size - head.len() - 2))
        };
        for (size, want) in [
            (MAX_RESPONSE_BYTES, ProviderError::ContextOverflow),
            (MAX_RESPONSE_BYTES + 1, ProviderError::Other),
        ] {
            let s = MockServer::start().await;
            serve_raw(&s, CHAT, 400, too_long(size)).await;
            serve_raw(&s, EMBED, 400, too_long(size)).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert_eq!(a.call(&text("hi")).await.unwrap_err(), want, "{size}");
            assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
            Mock::given(method("GET"))
                .and(path("/v1beta/models"))
                .respond_with(
                    ResponseTemplate::new(400)
                        .set_body_raw(too_long(size).into_bytes(), "application/json"),
                )
                .mount(&s)
                .await;
            assert_eq!(
                a.discover_models("2026-01-01").await.unwrap_err(),
                want,
                "{size} listing"
            );
        }
    }

    #[tokio::test]
    async fn a_model_listing_is_read_up_to_1_mib_and_no_further() {
        use crate::providers::MAX_RESPONSE_BYTES;
        let listing = |size: usize| {
            padded_to(
                &json!({"models":[{"name":"models/g","supportedGenerationMethods":["generateContent"]}]}),
                size,
            )
        };
        for (size, fits) in [(MAX_RESPONSE_BYTES, true), (MAX_RESPONSE_BYTES + 1, false)] {
            let s = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path("/v1beta/models"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_raw(listing(size).into_bytes(), "application/json"),
                )
                .mount(&s)
                .await;
            let (a, _) = adapter(&s, 1);
            match a.discover_models("2026-01-01").await {
                Ok(cards) => assert!(fits && cards.len() == 1),
                Err(e) => assert!(!fits && e == ProviderError::InvalidResponse, "{e:?}"),
            }
        }
    }

    // ------------------------------------------------------------------------------------------------------ fail closed on shape

    fn not_an_object() -> Vec<(&'static str, String)> {
        vec![
            (
                "truncated",
                r#"{"candidates":[{"content":{"parts":[{"text":"hal"#.into(),
            ),
            ("not json", "hello".into()),
            ("empty body", String::new()),
            ("null", "null".into()),
            ("array", "[]".into()),
            ("string", r#""an answer""#.into()),
            ("number", "42".into()),
        ]
    }
    /// An object that is not a `generateContent` reply: each is `ok("STOP", "hello")` with one thing wrong, and a usage small enough to
    /// be told from the worst case.
    fn wrong_shape() -> Vec<(&'static str, Value)> {
        let with = |f: &dyn Fn(&mut Value)| {
            let mut b = ok("STOP", "hello");
            b["usageMetadata"] = json!({"promptTokenCount":3,"candidatesTokenCount":2});
            f(&mut b);
            b
        };
        vec![
            ("empty object", json!({})),
            (
                "an error object",
                json!({"error":{"code":400,"message":"x","status":"INVALID_ARGUMENT"}}),
            ),
            (
                "no candidates",
                with(&|b| {
                    b.as_object_mut().unwrap().remove("candidates");
                }),
            ),
            (
                "candidates empty and nothing blocked",
                with(&|b| b["candidates"] = json!([])),
            ),
            ("candidates null", with(&|b| b["candidates"] = Value::Null)),
            (
                "candidates an object",
                with(&|b| {
                    b["candidates"] =
                        json!({"content":{"parts":[{"text":"x"}]},"finishReason":"STOP"})
                }),
            ),
            (
                "candidates a string",
                with(&|b| b["candidates"] = json!("x")),
            ),
            (
                "candidate not an object",
                with(&|b| b["candidates"] = json!(["x"])),
            ),
            (
                "blockReason not a string and no candidate",
                with(&|b| {
                    b["candidates"] = json!([]);
                    b["promptFeedback"] = json!({"blockReason":7});
                }),
            ),
            (
                "no finishReason",
                with(&|b| {
                    b["candidates"][0]
                        .as_object_mut()
                        .unwrap()
                        .remove("finishReason");
                }),
            ),
            (
                "finishReason null",
                with(&|b| b["candidates"][0]["finishReason"] = Value::Null),
            ),
            (
                "finishReason a number",
                with(&|b| b["candidates"][0]["finishReason"] = json!(1)),
            ),
            (
                "a normal stop with no content",
                with(&|b| {
                    b["candidates"][0]
                        .as_object_mut()
                        .unwrap()
                        .remove("content");
                }),
            ),
            (
                "a normal stop with no parts",
                with(&|b| b["candidates"][0]["content"] = json!({"role":"model"})),
            ),
            (
                "content a string",
                with(&|b| b["candidates"][0]["content"] = json!("hello")),
            ),
            (
                "parts an object",
                with(&|b| b["candidates"][0]["content"]["parts"] = json!({"text":"hello"})),
            ),
            (
                "parts a string",
                with(&|b| b["candidates"][0]["content"]["parts"] = json!("hello")),
            ),
            (
                "part not an object",
                with(&|b| b["candidates"][0]["content"]["parts"] = json!(["hello"])),
            ),
            (
                "text null",
                with(&|b| b["candidates"][0]["content"]["parts"] = json!([{"text":null}])),
            ),
            (
                "text a number",
                with(&|b| b["candidates"][0]["content"]["parts"] = json!([{"text":7}])),
            ),
            (
                "a good part then a bad one",
                with(&|b| {
                    b["candidates"][0]["content"]["parts"] = json!([{"text":"ok"},{"text":false}])
                }),
            ),
        ]
    }

    #[tokio::test]
    async fn a_200_that_is_not_json_or_not_an_object_is_invalid_never_an_empty_answer_and_is_charged_the_worst_case(
    ) {
        for (what, body) in not_an_object() {
            let s = MockServer::start().await;
            serve_raw(&s, CHAT, 200, body.clone()).await;
            serve_raw(&s, EMBED, 200, body).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert_eq!(
                a.call(&text("hi")).await.unwrap_err(),
                ProviderError::InvalidResponse,
                "{what}"
            );
            assert_eq!(
                (ledger.spent(), ledger.available()),
                (worst_for_hi(), 10_000_000 - worst_for_hi()),
                "{what}: it was answered, so it may have been billed"
            );
            let ledger = Arc::new(Ledger::new(10_000_000));
            let a = gemini_with(&s, &ledger, PRICING, Duration::from_secs(5)).unwrap();
            assert_eq!(
                a.call(&embed_req(&["a"])).await.unwrap_err(),
                ProviderError::InvalidResponse,
                "{what} embed"
            );
            assert!(
                ledger.spent() > 0,
                "{what} embed: charged as possibly billed"
            );
        }
    }

    #[tokio::test]
    async fn a_200_of_the_wrong_shape_is_invalid_and_settled_from_its_usage_when_it_has_one() {
        let from_usage = PRICING.cost(&Usage {
            input_tokens: 3,
            output_tokens: 2,
            ..Usage::default()
        });
        assert!(from_usage < worst_for_hi(), "premise: the usage is cheaper");
        for (what, body) in wrong_shape() {
            // the charge follows the usage the reply reports (if complete), exactly as for a good reply
            let reports_usage = body["usageMetadata"]["promptTokenCount"].is_u64();
            let s = MockServer::start().await;
            serve(&s, 200, body).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert_eq!(
                a.call(&text("hi")).await.unwrap_err(),
                ProviderError::InvalidResponse,
                "{what}"
            );
            assert_eq!(
                ledger.spent(),
                if reports_usage {
                    from_usage
                } else {
                    worst_for_hi()
                },
                "{what}"
            );
        }
        // a usage that is not well typed is not trusted: the worst case
        let mut b = ok("STOP", "x");
        b["candidates"] = Value::Null;
        b["usageMetadata"] = json!({"promptTokenCount":"3","candidatesTokenCount":2});
        let s = MockServer::start().await;
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        assert_eq!(ledger.spent(), worst_for_hi());
    }

    #[tokio::test]
    async fn a_malformed_200_is_not_final_in_a_chain_but_does_not_become_an_answer() {
        let s = MockServer::start().await;
        serve_raw(&s, CHAT, 200, "not json".into()).await;
        let (a, _) = adapter(&s, 10_000_000);
        let next = ScriptedProvider::new("claude", Locality::Saas, &[RequestKind::TextGeneration]);
        let chain: Vec<Arc<dyn ProviderAdapter>> = vec![Arc::new(a), next.clone()];
        let policy = Policy {
            version: 1,
            rules: vec![Rule::allow("all", ProviderMatch::Any, &[])],
        };
        let label = Label::new(
            SourceKind::HouseholdFile,
            &["notes"],
            &[Subject::person("a", AgeBand::Adult)],
        );
        let (reply, _) = run_chain(
            &chain,
            &policy,
            &label,
            &text("q"),
            &ChainConfig::new(Purpose::Answer, 2),
            &VecSink::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            next.calls(),
            1,
            "the bad reply was an error, so the chain went on"
        );
        assert!(matches!(reply.output, Output::Text(_)));
    }

    /// Every legitimate reply shape still parses: nothing above is stricter than the documented reply.
    #[tokio::test]
    async fn the_legitimate_reply_shapes_still_succeed() {
        let cand = |c: Value| json!({"candidates":[c],"usageMetadata":{}});
        let cases: Vec<(&str, Value, &str, FinishReason)> = vec![
            ("STOP", ok("STOP", "hello"), "hello", FinishReason::Stop),
            (
                "MAX_TOKENS",
                ok("MAX_TOKENS", "cut"),
                "cut",
                FinishReason::Length,
            ),
            (
                "SAFETY with text",
                ok("SAFETY", "x"),
                "x",
                FinishReason::ContentFilter,
            ),
            (
                "SAFETY with empty text",
                ok("SAFETY", ""),
                "",
                FinishReason::ContentFilter,
            ),
            (
                "SAFETY with no content at all (Gemini omits it)",
                cand(json!({"finishReason":"SAFETY","index":0})),
                "",
                FinishReason::ContentFilter,
            ),
            (
                "RECITATION with an empty content object",
                cand(json!({"content":{"role":"model"},"finishReason":"RECITATION"})),
                "",
                FinishReason::ContentFilter,
            ),
            (
                "MAX_TOKENS spent on thinking: content without parts",
                cand(json!({"content":{"role":"model"},"finishReason":"MAX_TOKENS"})),
                "",
                FinishReason::Length,
            ),
            (
                "a function call and no text",
                cand(
                    json!({"content":{"parts":[{"functionCall":{"name":"f","args":{}}}]},"finishReason":"STOP"}),
                ),
                "",
                FinishReason::ToolCalls,
            ),
            (
                "thought parts, text parts and a part of another kind",
                cand(
                    json!({"content":{"parts":[{"text":"hm","thought":true},{"text":"a"},{"inlineData":{"mimeType":"x","data":"y"}},{"text":"b"}]},"finishReason":"STOP"}),
                ),
                "ab",
                FinishReason::Stop,
            ),
            (
                "the prompt was blocked: no candidates at all",
                json!({"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":{"promptTokenCount":5}}),
                "",
                FinishReason::ContentFilter,
            ),
            (
                "the prompt was blocked: an empty candidates array",
                json!({"candidates":[],"promptFeedback":{"blockReason":"OTHER"}}),
                "",
                FinishReason::ContentFilter,
            ),
        ];
        for (what, body, want_text, want_finish) in cases {
            let s = MockServer::start().await;
            serve(&s, 200, body).await;
            let (a, _) = adapter(&s, 10_000_000);
            let r = a
                .call(&text("hi"))
                .await
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(
                (out(&r), r.finish),
                (want_text.to_string(), want_finish),
                "{what}"
            );
        }
    }

    // ------------------------------------------------------------------------------------------------------ embeddings

    async fn embed_with(reply: &str) -> (Result<ProviderReply, ProviderError>, Arc<Ledger>) {
        embed_with_n(reply, false, &["a"]).await
    }
    async fn embed_with_n(
        reply: &str,
        normalize: bool,
        inputs: &[&str],
    ) -> (Result<ProviderReply, ProviderError>, Arc<Ledger>) {
        let s = MockServer::start().await;
        serve_raw(&s, EMBED, 200, reply.to_string()).await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = gemini_with(&s, &ledger, PRICING, Duration::from_secs(5)).unwrap();
        let mut r = embed_req(inputs);
        if let Request::Embedding(p) = &mut r {
            p.normalize = normalize;
        }
        (a.call(&r).await, ledger)
    }
    fn vectors_of(r: ProviderReply) -> Vec<Vec<f32>> {
        match r.output {
            Output::Embeddings(e) => e.vectors,
            o => panic!("{o:?}"),
        }
    }

    #[tokio::test]
    async fn a_malformed_embedding_reply_is_invalid_never_a_short_vector() {
        let cases = [
            ("empty object", r#"{}"#),
            ("embeddings not an array", r#"{"embeddings":{}}"#),
            ("embeddings null", r#"{"embeddings":null}"#),
            ("no values", r#"{"embeddings":[{"x":1}]}"#),
            ("values a string", r#"{"embeddings":[{"values":"1,2"}]}"#),
            ("values null", r#"{"embeddings":[{"values":null}]}"#),
            (
                "a string element",
                r#"{"embeddings":[{"values":[1.0,"2"]}]}"#,
            ),
            (
                "a null element",
                r#"{"embeddings":[{"values":[1.0,null]}]}"#,
            ),
            (
                "a bool element",
                r#"{"embeddings":[{"values":[1.0,true]}]}"#,
            ),
            (
                "a nested element",
                r#"{"embeddings":[{"values":[1.0,[2.0]]}]}"#,
            ),
            // finite as an f64, infinity as an f32
            ("f32 overflow", r#"{"embeddings":[{"values":[1.0,1e308]}]}"#),
            ("empty vector", r#"{"embeddings":[{"values":[]}]}"#),
            ("wrong count", r#"{"embeddings":[]}"#),
            ("truncated", r#"{"embeddings":[{"values":[1.0,"#),
            ("not json", "hello"),
        ];
        for (what, body) in cases {
            let (r, ledger) = embed_with(body).await;
            assert_eq!(r.unwrap_err(), ProviderError::InvalidResponse, "{what}");
            assert!(
                ledger.spent() > 0,
                "{what}: the reply was answered, so it is charged"
            );
        }
        // one bad vector in a batch spoils the batch
        let (r, _) = embed_with_n(
            r#"{"embeddings":[{"values":[1.0]},{"values":[1.0,"x"]}]}"#,
            false,
            &["a", "b"],
        )
        .await;
        assert_eq!(r.unwrap_err(), ProviderError::InvalidResponse);
        // a good one still passes, exactly
        let (r, _) = embed_with(r#"{"embeddings":[{"values":[0.5,-2.0,0.0]}]}"#).await;
        assert_eq!(vectors_of(r.unwrap()), vec![vec![0.5, -2.0, 0.0]]);
    }

    /// The sum of squares of `[1e20, 2e20, 3.0]` overflows an `f32` (1e40 > 3.4e38), which used to give an all-zero vector as a success.
    #[tokio::test]
    async fn normalising_large_components_is_correct_not_all_zeros() {
        let (r, _) = embed_with_n(
            r#"{"embeddings":[{"values":[1e20,2e20,3.0]}]}"#,
            true,
            &["a"],
        )
        .await;
        let v = vectors_of(r.unwrap()).remove(0);
        let norm = (1e40f64 + 4e40 + 9.0).sqrt();
        let want = [1e20 / norm, 2e20 / norm, 3.0 / norm];
        for (got, want) in v.iter().zip(want) {
            assert!(
                (f64::from(*got) - want).abs() <= want * 1e-6,
                "{v:?} vs {want:?}"
            );
        }
        // small components used to underflow the f32 sum to zero and be returned unscaled
        let (r, _) =
            embed_with_n(r#"{"embeddings":[{"values":[1e-30,1e-30]}]}"#, true, &["a"]).await;
        let v = vectors_of(r.unwrap()).remove(0);
        assert!(
            v.iter()
                .all(|x| (x - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6),
            "{v:?}"
        );
        // a genuinely zero vector stays zero
        let (r, _) = embed_with_n(r#"{"embeddings":[{"values":[0.0,0.0]}]}"#, true, &["a"]).await;
        assert_eq!(vectors_of(r.unwrap()), vec![vec![0.0, 0.0]]);
    }
}
