//! The Claude Messages API as a [`ProviderAdapter`]. **First slice: text requests, non-streaming. Tested against mocks only; no key exists yet.**
//!
//! What it does (each point is a wiremock test):
//! - the key is read from the [`CredentialSource`] **on every call** (rotation needs no restart); a missing credential means the adapter is never built;
//! - before sending it **reserves the worst-case cost in the [`Ledger`]**; if that does not fit, nothing is sent (`BudgetExceeded`);
//! - a **refusal** (`stop_reason: "refusal"`, an HTTP 200 that is billed) is a *result*, [`FinishReason::Refusal`];
//! - **two different spend-limit errors** map to `BudgetExceeded`, not `RateLimited`: a 400 "reached your specified API usage limits", and a 429
//!   whose `error.details.error_code` is `enforced_spend_limit_reached` (no `retry-after`);
//! - every other error maps to a class (`Auth`, `RateLimited{retry-after}`, `Overloaded`, `Unavailable`, `Timeout`, `ContextOverflow`, `Network`) and
//!   **never carries the upstream body or any header**;
//! - **replies are bounded and fail closed**: a reply is read up to [`MAX_RESPONSE_BYTES`](super::MAX_RESPONSE_BYTES) (1 MiB) and no further; a
//!   200 that is over the cap, not a JSON object, or without a `content` array of well-formed blocks (a `text` block needs a string `text`)
//!   and a string `stop_reason` is [`ProviderError::InvalidResponse`], never an `Ok` with empty text. It was answered, so it is charged from
//!   its usage if well typed, else at the reserved worst case;
//! - **no embeddings**: Anthropic has no embeddings API, so this adapter's `kinds` is text generation only.
//!
//! Not in this slice: streaming (SSE, including the mid-stream `event: error`), tool definitions, structured output, images, batch, prompt-cache
//! control. Model discovery ([`AnthropicAdapter::discover_models`]) is written against the vendor's documented fields **as summarised by a
//! research memo, not against a live response**: re-check the shape with a real key before relying on any capability flag.

use super::{may_have_been_billed, ConfigError};
use crate::budget::{Ledger, Pricing, Usage};
use crate::credentials::CredentialSource;
use crate::egress::{Locality, ProviderInfo};
use crate::modality::{Output, Request, RequestKind};
use crate::model_card::{Cap, CardSource, ModelCard};
use crate::provider::{FinishReason, ProviderAdapter, ProviderError, ProviderReply};
use crate::types::InferenceResponse;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

const API_VERSION: &str = "2023-06-01";

/// Settings for one Anthropic provider (one credential, one workspace).
#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    /// Provider id as the policy and the audit record see it, for example `"anthropic"`.
    pub provider_id: String,
    pub base_url: String,
    /// The credential's NAME (resolved through the credential source), never the key.
    pub credential_name: String,
    pub model: String,
    /// Declared prices; Anthropic's prices change, so they are configured, never hard-coded.
    pub pricing: Pricing,
    pub default_max_tokens: u32,
    /// The limit on the whole request, reply included. A timeout after the request was sent is charged at the reserved worst case.
    pub timeout: Duration,
    /// The limit on making the connection. A host that does not answer within it is a request that was never sent: released, not charged.
    pub connect_timeout: Duration,
}

impl AnthropicConfig {
    pub fn new(credential_name: &str, model: &str, pricing: Pricing) -> Self {
        Self {
            provider_id: "anthropic".into(),
            base_url: "https://api.anthropic.com".into(),
            credential_name: credential_name.into(),
            model: model.into(),
            pricing,
            default_max_tokens: 1024,
            timeout: Duration::from_secs(120),
            connect_timeout: super::DEFAULT_CONNECT_TIMEOUT,
        }
    }
}

pub struct AnthropicAdapter {
    info: ProviderInfo,
    cfg: AnthropicConfig,
    /// The base URL as parsed and checked once, when the adapter was built; requests are built from it.
    base: reqwest::Url,
    creds: Arc<dyn CredentialSource>,
    ledger: Arc<Ledger>,
    http: reqwest::Client,
}

impl fmt::Debug for AnthropicAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // the credential source is deliberately not printed
        f.debug_struct("AnthropicAdapter")
            .field("provider_id", &self.cfg.provider_id)
            .field("model", &self.cfg.model)
            .finish()
    }
}

impl AnthropicAdapter {
    /// Build the adapter. **Fails closed**: if the credential cannot be loaded now, the input or output price is zero (a ledger could
    /// never cap such a call), or the base URL is malformed or not `https` (plain http only on a loopback IP literal,
    /// [`ConfigError::BadUrl`]), no adapter exists.
    pub fn new(
        cfg: AnthropicConfig,
        creds: Arc<dyn CredentialSource>,
        ledger: Arc<Ledger>,
    ) -> Result<Self, ConfigError> {
        Self::build(cfg, creds, ledger, |b| b)
    }

    /// `new`, with a hook on the HTTP client builder (tests use it to keep a proxy in the environment out of the way).
    fn build(
        cfg: AnthropicConfig,
        creds: Arc<dyn CredentialSource>,
        ledger: Arc<Ledger>,
        tweak: impl FnOnce(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
    ) -> Result<Self, ConfigError> {
        super::validate_pricing(&cfg.pricing, &[RequestKind::TextGeneration])?;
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
                kinds: vec![RequestKind::TextGeneration],
            },
            cfg,
            base,
            creds,
            ledger,
            http,
        })
    }

    /// `GET /v1/models`, ready to send. The key goes into a sensitive header (a seam so a test can inspect the built request).
    fn models_request(&self, key: &str) -> Result<reqwest::RequestBuilder, ProviderError> {
        Ok(self
            .http
            .get(self.url("/v1/models"))
            .header("x-api-key", super::sensitive_header_value(key)?)
            .header("anthropic-version", API_VERSION))
    }

    /// `POST /v1/messages`, ready to send. The key goes into a sensitive header (a seam so a test can inspect the built request).
    fn messages_request(
        &self,
        key: &str,
        body: Vec<u8>,
    ) -> Result<reqwest::RequestBuilder, ProviderError> {
        Ok(self
            .http
            .post(self.url("/v1/messages"))
            .header("x-api-key", super::sensitive_header_value(key)?)
            .header("anthropic-version", API_VERSION)
            .header("content-type", "application/json")
            .body(body))
    }

    fn url(&self, path: &str) -> String {
        crate::remote_url::endpoint(&self.base, path)
    }

    /// `GET /v1/models` as model cards. A flag the response does not carry is `Unknown`, which the router treats as no. `today` is `YYYY-MM-DD`.
    pub async fn discover_models(&self, today: &str) -> Result<Vec<ModelCard>, ProviderError> {
        let key = self
            .creds
            .get(&self.cfg.credential_name)
            .map_err(|_| ProviderError::Auth)?;
        let resp = self
            .models_request(key.expose())?
            .send()
            .await
            .map_err(transport_error)?;
        let status = resp.status().as_u16();
        let retry_after = retry_after(resp.headers());
        let read = super::read_capped(resp, super::MAX_RESPONSE_BYTES).await;
        if status != 200 {
            // an oversized error body is not read, and one that breaks while it is read is not a network fault: the status alone
            // classifies it
            let body = read
                .ok()
                .flatten()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or(Value::Null);
            return Err(classify(status, retry_after, &body));
        }
        let bytes = read
            .map_err(transport_error)?
            .ok_or(ProviderError::InvalidResponse)?;
        let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        Ok(parse_models(&self.cfg.provider_id, &body, today))
    }
}

/// A capability flag may be a plain boolean or an object with `supported`; anything else (or absent) is unknown.
fn cap(v: Option<&Value>) -> Cap {
    match v {
        Some(Value::Bool(b)) => Cap::from_flag(Some(*b)),
        Some(Value::Object(o)) => Cap::from_flag(o.get("supported").and_then(Value::as_bool)),
        _ => Cap::Unknown,
    }
}

pub(crate) fn parse_models(provider_id: &str, body: &Value, today: &str) -> Vec<ModelCard> {
    body.get("data")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    let id = m.get("id")?.as_str()?.to_string();
                    let caps = m.get("capabilities");
                    Some(ModelCard {
                        provider_id: provider_id.to_string(),
                        model_id: id,
                        kinds: vec![RequestKind::TextGeneration],
                        max_input_tokens: m.get("max_input_tokens").and_then(Value::as_u64),
                        max_output_tokens: m.get("max_tokens").and_then(Value::as_u64),
                        retires_at: m
                            .get("retires_at")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        image_input: cap(caps.and_then(|c| c.get("image_input"))),
                        structured_outputs: cap(caps.and_then(|c| c.get("structured_outputs"))),
                        tool_use: cap(caps.and_then(|c| c.get("tool_use"))),
                        source: CardSource::Probed {
                            on: today.to_string(),
                        },
                    })
                })
                .collect()
        })
        .unwrap_or_default()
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

/// Map an error response to a class. Reads the body only to tell the two spend-limit errors and a context overflow apart; **the body itself
/// is never kept**.
pub(crate) fn classify(status: u16, retry_after: Option<u32>, body: &Value) -> ProviderError {
    let err = body.get("error");
    let message = err
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let code = err
        .and_then(|e| e.get("details"))
        .and_then(|d| d.get("error_code"))
        .and_then(Value::as_str)
        .unwrap_or("");
    match status {
        400 if message.contains("usage limit") => ProviderError::BudgetExceeded,
        400 if message.contains("prompt is too long") || message.contains("context") => {
            ProviderError::ContextOverflow
        }
        401 | 403 => ProviderError::Auth,
        402 => ProviderError::BudgetExceeded,
        413 => ProviderError::ContextOverflow,
        429 if code == "enforced_spend_limit_reached" => ProviderError::BudgetExceeded,
        429 => ProviderError::RateLimited {
            retry_after_s: retry_after,
        },
        504 => ProviderError::Timeout,
        529 => ProviderError::Overloaded,
        500..=599 => ProviderError::Unavailable,
        _ => ProviderError::Other,
    }
}

/// What a Messages reply says: its text and why it stopped. **Fails closed** ([`ProviderError::InvalidResponse`]) on anything that is not
/// the documented shape: `content` missing or not an array, a block that is not an object or has no string `type`, a `text` block
/// whose `text` is not a string, or a `stop_reason` that is missing or not a string. Blocks of other types (`tool_use`, `thinking`, ...)
/// carry no text and are skipped, so a tool-use stop with no text block is a valid empty answer.
fn messages_answer(body: &Value) -> Result<(String, &str), ProviderError> {
    let bad = ProviderError::InvalidResponse;
    let blocks = body
        .get("content")
        .and_then(Value::as_array)
        .ok_or(bad.clone())?;
    let stop_reason = body
        .get("stop_reason")
        .and_then(Value::as_str)
        .ok_or(bad.clone())?;
    let mut completion = String::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => completion.push_str(
                block
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or(bad.clone())?,
            ),
            Some(_) => {}
            None => return Err(bad),
        }
    }
    Ok((completion, stop_reason))
}

fn finish_of(stop_reason: &str) -> FinishReason {
    match stop_reason {
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        "refusal" => FinishReason::Refusal,
        // end_turn, stop_sequence, pause_turn and anything new: a normal stop
        _ => FinishReason::Stop,
    }
}

#[async_trait]
impl ProviderAdapter for AnthropicAdapter {
    fn info(&self) -> &ProviderInfo {
        &self.info
    }
    fn model_id(&self) -> &str {
        &self.cfg.model
    }

    async fn call(&self, req: &Request) -> Result<ProviderReply, ProviderError> {
        let Request::Text(p) = req else {
            return Err(ProviderError::Other);
        };
        let key = self
            .creds
            .get(&self.cfg.credential_name)
            .map_err(|_| ProviderError::Auth)?;
        let max_tokens = if p.max_tokens == 0 {
            self.cfg.default_max_tokens
        } else {
            p.max_tokens
        };
        let body = json!({
            "model": self.cfg.model,
            "max_tokens": max_tokens,
            "temperature": p.temperature,
            "messages": [{"role": "user", "content": p.prompt}],
        });
        let bytes = serde_json::to_vec(&body).map_err(|_| ProviderError::Other)?;
        let bytes_sent = bytes.len() as u64;
        // built before the reservation, so a key that is not a valid header value leaves nothing reserved
        let request = self.messages_request(key.expose(), bytes)?;
        // worst case: ~1 token per 3 bytes of prompt (conservative), and the whole output allowance
        let worst = self
            .cfg
            .pricing
            .worst_case(p.prompt.len() as u64 / 3 + 1, u64::from(max_tokens));
        let reservation = self.ledger.reserve(worst)?;

        let sent = request.send().await;
        let resp = match sent {
            Ok(r) => r,
            Err(e) => {
                if may_have_been_billed(&e) {
                    self.ledger.settle_reserved(reservation);
                } else {
                    self.ledger.release(reservation);
                }
                return Err(transport_error(e));
            }
        };
        let status = resp.status().as_u16();
        let retry = retry_after(resp.headers());
        // never more than the cap in memory, announced length or not
        let read = super::read_capped(resp, super::MAX_RESPONSE_BYTES).await;
        if status != 200 {
            // an error status is released, except the few a gateway uses when it gave up on a call the vendor may have finished; an
            // oversized error body, or one that breaks while it is read, is not read: the status alone classifies it and decides the
            // charge (only a 200 whose body breaks is charged as possibly billed)
            if super::status_may_have_been_billed(status) {
                self.ledger.settle_reserved(reservation);
            } else {
                self.ledger.release(reservation);
            }
            let body: Value = read
                .ok()
                .flatten()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .unwrap_or(Value::Null);
            return Err(classify(status, retry, &body));
        }
        let bytes = match read {
            Ok(Some(b)) => b,
            // a 200 was answered, so it may have been billed; one over the cap is not an answer
            Ok(None) => {
                self.ledger.settle_reserved(reservation);
                return Err(ProviderError::InvalidResponse);
            }
            Err(e) => {
                // a 200 was accepted and its reply broke: the vendor may have billed it
                if may_have_been_billed(&e) {
                    self.ledger.settle_reserved(reservation);
                } else {
                    self.ledger.release(reservation);
                }
                return Err(transport_error(e));
            }
        };
        // a 200 was answered, so it may have been billed; one that is not a JSON object is not an answer
        let body: Value = match serde_json::from_slice(&bytes) {
            Ok(v @ Value::Object(_)) => v,
            _ => {
                self.ledger.settle_reserved(reservation);
                return Err(ProviderError::InvalidResponse);
            }
        };

        let usage = Usage {
            input_tokens: body["usage"]["input_tokens"].as_u64().unwrap_or(0),
            output_tokens: body["usage"]["output_tokens"].as_u64().unwrap_or(0),
            cache_read_tokens: body["usage"]["cache_read_input_tokens"]
                .as_u64()
                .unwrap_or(0),
            cache_write_tokens: body["usage"]["cache_creation_input_tokens"]
                .as_u64()
                .unwrap_or(0),
        };
        // a 200 is billed, a refusal included; a 200 that reports no usage is billed at the worst case, never at zero
        if body["usage"]["input_tokens"].is_u64() && body["usage"]["output_tokens"].is_u64() {
            self.ledger
                .settle(reservation, self.cfg.pricing.cost(&usage));
        } else {
            self.ledger.settle_reserved(reservation);
        }
        // after any spend is settled above: a reply of the wrong shape was billed all the same
        let (completion, stop_reason) = messages_answer(&body)?;
        let served = body["model"]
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
                    .min(u32::MAX as u64) as u32,
                prompt_tokens: usage.input_tokens.min(u32::MAX as u64) as u32,
                completion_tokens: usage.output_tokens.min(u32::MAX as u64) as u32,
                inference_ms: 0,
                model_version: served.clone(),
                quantization: "n/a (cloud)".into(),
                session_id: Default::default(),
                request_id: String::new(),
            }),
            finish: finish_of(stop_reason),
            model_served: served,
            bytes_sent,
            bytes_received: bytes.len() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::credentials::{CredentialError, InMemoryCredentials};
    use crate::egress::{
        AgeBand, Label, Policy, ProviderMatch, Purpose, Rule, SourceKind, Subject, VecSink,
    };
    use crate::error::InferenceKitError;
    use crate::provider::{run_chain, ChainConfig, ScriptedProvider};
    use crate::types::InferenceParams;
    use std::sync::Mutex;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    // example prices for the tests only (micro-dollars per million tokens)
    const PRICING: Pricing = Pricing {
        input_micro_per_mtok: 3_000_000,
        output_micro_per_mtok: 15_000_000,
        cache_read_micro_per_mtok: 300_000,
        cache_write_micro_per_mtok: 3_750_000,
    };
    const KEY: &str = "sk-ant-TEST-ONLY-NOT-A-REAL-KEY";

    fn adapter(server: &MockServer, budget: u64) -> (AnthropicAdapter, Arc<Ledger>) {
        let ledger = Arc::new(Ledger::new(budget));
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "claude-test-model", PRICING);
        cfg.base_url = server.uri();
        let a = AnthropicAdapter::build(
            cfg,
            Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY)),
            ledger.clone(),
            |b| b.no_proxy(), // a proxy in the environment must not decide these tests
        )
        .unwrap();
        (a, ledger)
    }
    fn req(prompt: &str) -> Request {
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
    fn ok_body(stop: &str, text: &str) -> Value {
        json!({"id":"msg_1","type":"message","role":"assistant","model":"claude-test-model-2026",
               "content":[{"type":"text","text":text}],"stop_reason":stop,
               "usage":{"input_tokens":1000,"output_tokens":500,"cache_read_input_tokens":2000,"cache_creation_input_tokens":4000}})
    }
    async fn serve(server: &MockServer, status: u16, body: Value) {
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(server)
            .await;
    }
    fn text_of(r: &ProviderReply) -> String {
        match &r.output {
            Output::Text(t) => t.completion.clone(),
            o => panic!("{o:?}"),
        }
    }

    #[tokio::test]
    async fn a_normal_answer_is_settled_from_the_reported_usage_including_cache_fields() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", KEY))
            .and(header("anthropic-version", API_VERSION))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body("end_turn", "hello")))
            .expect(1)
            .mount(&s)
            .await;
        let (a, ledger) = adapter(&s, 10_000_000);
        let r = a.call(&req("hi")).await.unwrap();
        assert_eq!(
            (text_of(&r), r.finish),
            ("hello".to_string(), FinishReason::Stop)
        );
        assert_eq!(
            r.model_served, "claude-test-model-2026",
            "what was actually served is recorded"
        );
        // 1000 in + 500 out + 2000 cache read + 4000 cache write, at the example prices
        let expected = PRICING.cost(&Usage {
            input_tokens: 1000,
            output_tokens: 500,
            cache_read_tokens: 2000,
            cache_write_tokens: 4000,
        });
        assert_eq!(ledger.spent(), expected);
        assert_eq!(
            ledger.available(),
            10_000_000 - expected,
            "the reservation is gone"
        );
        assert!(r.bytes_sent > 0 && r.bytes_received > 0);
    }

    /// Each place the key goes into a request header marks it sensitive, so the request's `Debug` output never prints it. (Reverting
    /// one of these to a plain header leaves every wire-level test green, which is why the built request is inspected here.)
    #[test]
    fn every_request_the_adapter_builds_marks_the_key_header_sensitive() {
        let s_uri = "http://127.0.0.1:9";
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "claude-test-model", PRICING);
        cfg.base_url = s_uri.to_string();
        let a = AnthropicAdapter::new(
            cfg,
            Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY)),
            Arc::new(Ledger::new(1)),
        )
        .unwrap();
        for built in [
            a.models_request(KEY).unwrap().build().unwrap(),
            a.messages_request(KEY, b"{}".to_vec())
                .unwrap()
                .build()
                .unwrap(),
        ] {
            assert!(built.headers().get("x-api-key").unwrap().is_sensitive());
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
            a.call(&req("a private prompt")).await.is_err(),
            "a 307 is not a success"
        );
        assert_eq!(origin.received_requests().await.unwrap().len(), 1);
        assert!(
            elsewhere.received_requests().await.unwrap().is_empty(),
            "the redirect target must receive nothing"
        );
    }

    #[tokio::test]
    async fn a_refusal_is_a_billed_result_not_an_error() {
        let s = MockServer::start().await;
        serve(&s, 200, ok_body("refusal", "I can't help with that.")).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        let r = a.call(&req("hi")).await.unwrap();
        assert_eq!(r.finish, FinishReason::Refusal);
        assert!(ledger.spent() > 0, "a refusal is billed");
    }

    #[tokio::test]
    async fn a_refusal_never_leads_to_a_second_hop_in_a_chain() {
        let s = MockServer::start().await;
        serve(&s, 200, ok_body("refusal", "no")).await;
        let (a, _) = adapter(&s, 10_000_000);
        let fallback =
            ScriptedProvider::new("gemini", Locality::Saas, &[RequestKind::TextGeneration]);
        let chain: Vec<Arc<dyn ProviderAdapter>> = vec![Arc::new(a), fallback.clone()];
        let policy = Policy {
            version: 1,
            rules: vec![Rule::allow("all", ProviderMatch::Any, &[])],
        };
        let label = Label::new(
            SourceKind::HouseholdFile,
            &["notes"],
            &[Subject::person("alice", AgeBand::Adult)],
        );
        let (reply, _) = run_chain(
            &chain,
            &policy,
            &label,
            &req("hi"),
            &ChainConfig::new(Purpose::Answer, 1),
            &VecSink::default(),
        )
        .await
        .unwrap();
        assert_eq!(reply.finish, FinishReason::Refusal);
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn tool_use_and_length_stops_are_mapped() {
        let s = MockServer::start().await;
        serve(&s, 200, ok_body("tool_use", "")).await;
        let (a, _) = adapter(&s, 10_000_000);
        assert_eq!(
            a.call(&req("x")).await.unwrap().finish,
            FinishReason::ToolCalls
        );
        assert_eq!(finish_of("max_tokens"), FinishReason::Length);
        assert_eq!(
            finish_of("model_context_window_exceeded"),
            FinishReason::Length
        );
    }

    #[tokio::test]
    async fn errors_map_to_classes_and_release_the_reservation() {
        let cases: Vec<(u16, Option<&str>, Value, ProviderError)> = vec![
            (
                401,
                None,
                json!({"error":{"type":"authentication_error","message":"invalid x-api-key SECRET-UPSTREAM-TEXT"}}),
                ProviderError::Auth,
            ),
            (
                402,
                None,
                json!({"error":{"type":"billing_error","message":"x"}}),
                ProviderError::BudgetExceeded,
            ),
            (
                429,
                Some("7"),
                json!({"error":{"type":"rate_limit_error","message":"slow down"}}),
                ProviderError::RateLimited {
                    retry_after_s: Some(7),
                },
            ),
            (
                429,
                None,
                json!({"error":{"type":"rate_limit_error","message":"cap","details":{"error_code":"enforced_spend_limit_reached"}}}),
                ProviderError::BudgetExceeded,
            ),
            (
                400,
                None,
                json!({"error":{"type":"invalid_request_error","message":"You have reached your specified API usage limits."}}),
                ProviderError::BudgetExceeded,
            ),
            (
                400,
                None,
                json!({"error":{"type":"invalid_request_error","message":"prompt is too long: 300000 tokens"}}),
                ProviderError::ContextOverflow,
            ),
            (
                400,
                None,
                json!({"error":{"type":"invalid_request_error","message":"something else"}}),
                ProviderError::Other,
            ),
            (
                529,
                None,
                json!({"error":{"type":"overloaded_error","message":"x"}}),
                ProviderError::Overloaded,
            ),
            (
                500,
                None,
                json!({"error":{"type":"api_error","message":"x"}}),
                ProviderError::Unavailable,
            ),
            (
                504,
                None,
                json!({"error":{"type":"timeout_error","message":"x"}}),
                ProviderError::Timeout,
            ),
        ];
        for (status, retry, body, want) in cases {
            let s = MockServer::start().await;
            let mut t = ResponseTemplate::new(status).set_body_json(body);
            if let Some(r) = retry {
                t = t.insert_header("retry-after", r);
            }
            Mock::given(method("POST"))
                .and(path("/v1/messages"))
                .respond_with(t)
                .mount(&s)
                .await;
            let (a, ledger) = adapter(&s, 10_000_000);
            let got = a.call(&req("x")).await.unwrap_err();
            assert_eq!(got, want, "HTTP {status}");
            if status == 504 {
                // a gateway that gave up on a call the vendor may have finished: charged at the worst case
                let worst = PRICING.worst_case("x".len() as u64 / 3 + 1, 100);
                assert_eq!(ledger.spent(), worst, "HTTP {status}: may have been billed");
            } else {
                assert_eq!(
                    ledger.available(),
                    10_000_000,
                    "HTTP {status}: an unbilled failure must release the reservation"
                );
                assert_eq!(ledger.spent(), 0);
            }
        }
    }

    #[tokio::test]
    async fn the_upstream_body_never_reaches_the_caller() {
        let s = MockServer::start().await;
        serve(&s, 401, json!({"error":{"type":"authentication_error","message":"invalid key SECRET-UPSTREAM-TEXT"}})).await;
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
            &req("x"),
            &ChainConfig::new(Purpose::Answer, 1),
            &VecSink::default(),
        )
        .await
        .unwrap_err();
        let shown = format!("{e} {e:?}");
        assert!(matches!(e, InferenceKitError::RemoteBackendError { .. }));
        assert!(!shown.contains("SECRET") && !shown.contains(KEY), "{shown}");
    }

    #[tokio::test]
    async fn a_call_that_does_not_fit_the_budget_sends_nothing() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body("end_turn", "x")))
            .expect(0)
            .mount(&s)
            .await;
        let (a, ledger) = adapter(&s, 10); // 10 micro-dollars: nothing fits
        assert_eq!(
            a.call(&req("hello")).await.unwrap_err(),
            ProviderError::BudgetExceeded
        );
        assert_eq!(ledger.available(), 10);
        // wiremock verifies expect(0) when the server drops
    }

    #[tokio::test]
    async fn a_daily_cap_below_the_worst_case_sends_nothing_even_with_a_large_total_budget() {
        struct Fixed;
        impl crate::budget::Clock for Fixed {
            fn now(&self) -> u64 {
                0
            }
        }
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body("end_turn", "x")))
            .expect(0)
            .mount(&s)
            .await;
        // $10 in total, but only 1,000 micro-dollars a day; the worst case for this call is well above 1,000
        let ledger = Arc::new(Ledger::with_daily_cap(10_000_000, 1_000, Arc::new(Fixed)));
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "claude-test-model", PRICING);
        cfg.base_url = s.uri();
        let a = AnthropicAdapter::new(
            cfg,
            Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY)),
            ledger.clone(),
        )
        .unwrap();
        assert_eq!(
            a.call(&req("hello")).await.unwrap_err(),
            ProviderError::BudgetExceeded
        );
        assert_eq!((ledger.available(), ledger.spent()), (1_000, 0));
    }

    #[tokio::test]
    async fn a_missing_credential_means_no_adapter_and_the_key_is_read_per_call() {
        let s = MockServer::start().await;
        let ledger = Arc::new(Ledger::new(1));
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "m", PRICING);
        cfg.base_url = s.uri();
        assert!(
            AnthropicAdapter::new(
                cfg.clone(),
                Arc::new(InMemoryCredentials::default()),
                ledger
            )
            .is_err(),
            "fail closed"
        );

        // rotation: the header carries whatever the source returns NOW
        struct Rotating(Mutex<String>);
        impl CredentialSource for Rotating {
            fn get(&self, _: &str) -> Result<crate::credentials::Secret, CredentialError> {
                Ok(crate::credentials::Secret::new(
                    self.0.lock().unwrap().clone(),
                ))
            }
        }
        let src = Arc::new(Rotating(Mutex::new("key-one".into())));
        Mock::given(method("POST"))
            .and(header("x-api-key", "key-two"))
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_body("end_turn", "rotated")))
            .expect(1)
            .mount(&s)
            .await;
        let a = AnthropicAdapter::new(cfg, src.clone(), Arc::new(Ledger::new(10_000_000))).unwrap();
        *src.0.lock().unwrap() = "key-two".into();
        assert_eq!(text_of(&a.call(&req("x")).await.unwrap()), "rotated");
    }

    #[test]
    fn anthropic_offers_no_embeddings_and_the_debug_output_has_no_key() {
        let ledger = Arc::new(Ledger::new(1));
        let cfg = AnthropicConfig::new("anthropic-api-key", "m", PRICING);
        let a = AnthropicAdapter::new(
            cfg,
            Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY)),
            ledger,
        )
        .unwrap();
        assert_eq!(a.info().kinds, vec![RequestKind::TextGeneration]);
        assert_eq!(a.info().locality, Locality::Saas);
        assert!(!format!("{a:?}").contains("TEST-ONLY"));
    }

    #[tokio::test]
    async fn model_discovery_builds_cards_and_unknown_means_false() {
        let s = MockServer::start().await;
        let list = json!({"data":[
            {"id":"claude-a","max_input_tokens":200000,"max_tokens":8192,"retires_at":"2027-01-01","capabilities":{"image_input":{"supported":true},"structured_outputs":false}},
            {"id":"claude-b"}
        ]});
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(list))
            .mount(&s)
            .await;
        let (a, _) = adapter(&s, 1);
        let cards = a.discover_models("2026-10-11").await.unwrap();
        assert_eq!(cards.len(), 2);
        assert_eq!(
            (
                cards[0].image_input,
                cards[0].structured_outputs,
                cards[0].tool_use
            ),
            (Cap::Yes, Cap::No, Cap::Unknown)
        );
        assert!(cards[0].fits_input(200_000) && !cards[0].fits_input(200_001));
        assert_eq!(
            cards[0].source,
            CardSource::Probed {
                on: "2026-10-11".into()
            }
        );
        assert!(
            !cards[1].image_input.is_yes() && !cards[1].fits_input(1),
            "a card with no facts claims nothing"
        );
    }

    // ---- the ledger fails closed ----

    /// What the adapter reserves for `req("hi")` (max_tokens 100) at the test prices.
    fn worst_for_hi() -> u64 {
        PRICING.worst_case("hi".len() as u64 / 3 + 1, 100)
    }

    #[tokio::test]
    async fn a_200_without_usage_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        let mut b = ok_body("end_turn", "hello");
        b.as_object_mut().unwrap().remove("usage");
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        a.call(&req("hi")).await.unwrap();
        assert_eq!(
            ledger.spent(),
            worst_for_hi(),
            "unknown usage is charged at the worst case, not at zero"
        );
        assert_eq!(ledger.available(), 10_000_000 - worst_for_hi());
    }

    /// The token counts are the server's: absurd ones saturate the cost (never a wrap to a few micro-dollars, never a panic) and are
    /// clamped in the reply.
    #[tokio::test]
    async fn absurd_reported_counts_saturate_the_cost_and_never_settle_below_the_reservation() {
        let s = MockServer::start().await;
        let mut b = ok_body("end_turn", "hello");
        b["usage"] = json!({"input_tokens": u64::MAX, "output_tokens": u64::MAX,
                            "cache_read_input_tokens": u64::MAX, "cache_creation_input_tokens": u64::MAX});
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        let r = a.call(&req("hi")).await.unwrap();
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
    async fn a_timeout_after_the_request_was_sent_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(ok_body("end_turn", "late"))
                    .set_delay(Duration::from_secs(5)),
            )
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "claude-test-model", PRICING);
        cfg.base_url = s.uri();
        cfg.timeout = Duration::from_millis(200);
        let a = AnthropicAdapter::build(
            cfg,
            Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY)),
            ledger.clone(),
            |b| b.no_proxy(),
        )
        .unwrap();
        assert_eq!(
            a.call(&req("hi")).await.unwrap_err(),
            ProviderError::Timeout
        );
        assert_eq!(
            ledger.spent(),
            worst_for_hi(),
            "the vendor may still bill a call that timed out"
        );
    }

    #[tokio::test]
    async fn a_connection_that_was_never_made_is_released_at_no_charge() {
        let ledger = Arc::new(Ledger::new(10_000_000));
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "claude-test-model", PRICING);
        // nothing listens on this loopback port
        cfg.base_url = "http://127.0.0.1:1".into();
        let a = AnthropicAdapter::build(
            cfg,
            Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY)),
            ledger.clone(),
            |b| b.no_proxy(),
        )
        .unwrap();
        assert!(a.call(&req("hi")).await.is_err());
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    fn build_with(pricing: Pricing) -> Result<AnthropicAdapter, ConfigError> {
        AnthropicAdapter::new(
            AnthropicConfig::new("anthropic-api-key", "m", pricing),
            Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY)),
            Arc::new(Ledger::new(1_000_000)),
        )
    }

    #[test]
    fn an_adapter_whose_prices_cannot_cap_a_text_call_is_refused() {
        // all zero, or either rate missing: the worst case of some call would be free
        let cases = [
            ("all zero", Pricing::default()),
            (
                "no input rate",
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
                build_with(pricing).err(),
                Some(ConfigError::UnpricedProvider),
                "{name}"
            );
        }
        assert!(build_with(PRICING).is_ok());
    }

    #[test]
    fn a_missing_credential_is_a_config_error() {
        let r = AnthropicAdapter::new(
            AnthropicConfig::new("anthropic-api-key", "m", PRICING),
            Arc::new(InMemoryCredentials::default()),
            Arc::new(Ledger::new(1_000_000)),
        );
        assert_eq!(r.err(), Some(ConfigError::CredentialUnavailable));
    }

    #[tokio::test]
    async fn a_200_with_only_part_of_the_usage_is_settled_at_the_reserved_worst_case() {
        for keep in ["input_tokens", "output_tokens"] {
            let s = MockServer::start().await;
            let mut b = ok_body("end_turn", "hello");
            let usage = b["usage"].as_object_mut().unwrap();
            usage.retain(|k, _| k == keep);
            serve(&s, 200, b).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            a.call(&req("hi")).await.unwrap();
            assert_eq!(
                ledger.spent(),
                worst_for_hi(),
                "only `{keep}` reported: the rest is unknown, so the worst case is charged"
            );
        }
    }

    fn built_at(base: &str) -> Result<AnthropicAdapter, ConfigError> {
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "claude-test-model", PRICING);
        cfg.base_url = base.into();
        AnthropicAdapter::new(cfg, key_source(), Arc::new(Ledger::new(1)))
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
            "https://api.anthropic.com",
            "https://gateway.example.com/anthropic/",
            "http://127.0.0.1:8080",
            "http://[::1]:8080",
        ] {
            assert!(built_at(url).is_ok(), "{url}");
        }
        // requests go to the parsed base
        let a = built_at("https://API.example.com/anthropic/").unwrap();
        assert_eq!(
            a.url("/v1/messages"),
            "https://api.example.com/anthropic/v1/messages"
        );
    }

    #[tokio::test]
    async fn a_connect_timeout_is_a_request_never_sent_and_is_released_at_no_charge() {
        let Some(addr) = super::super::test_support::blackholed_addr() else {
            return;
        };
        let ledger = Arc::new(Ledger::new(10_000_000));
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "claude-test-model", PRICING);
        cfg.base_url = format!("https://{addr}"); // the connect hangs before any TLS; a remote provider must be https
        cfg.timeout = Duration::from_secs(20);
        cfg.connect_timeout = Duration::from_millis(300);
        let a = AnthropicAdapter::build(
            cfg,
            Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY)),
            ledger.clone(),
            |b| b.no_proxy(),
        )
        .unwrap();
        let started = std::time::Instant::now();
        assert!(a.call(&req("hi")).await.is_err());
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
            assert!(a.call(&req("a private prompt")).await.is_err(), "{status}");
            assert_eq!(received(&trap).await, 0, "{status}");
            assert!(a.discover_models("2026-01-01").await.is_err(), "{status}");
            assert_eq!(received(&trap).await, 0, "{status}");
        }
    }

    fn adapter_at(
        base: &str,
        creds: Arc<dyn CredentialSource>,
        ledger: &Arc<Ledger>,
        timeout: Duration,
        connect: Duration,
    ) -> AnthropicAdapter {
        let mut cfg = AnthropicConfig::new("anthropic-api-key", "claude-test-model", PRICING);
        cfg.base_url = base.into();
        cfg.timeout = timeout;
        cfg.connect_timeout = connect;
        AnthropicAdapter::build(cfg, creds, ledger.clone(), |b| b.no_proxy()).unwrap()
    }
    fn key_source() -> Arc<dyn CredentialSource> {
        Arc::new(InMemoryCredentials::with("anthropic-api-key", KEY))
    }

    #[tokio::test]
    async fn a_reply_that_breaks_while_its_body_is_read_is_charged_at_the_reserved_worst_case() {
        let ledger = Arc::new(Ledger::new(10_000_000));
        let base = format!(
            "http://{}",
            super::super::test_support::truncated_reply_server()
        );
        let a = adapter_at(
            &base,
            key_source(),
            &ledger,
            Duration::from_secs(5),
            Duration::from_secs(1),
        );
        assert!(a.call(&req("hi")).await.is_err());
        assert_eq!(
            ledger.spent(),
            worst_for_hi(),
            "the request was accepted: it may have been billed"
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
            let ledger = Arc::new(Ledger::new(10_000_000));
            let a = adapter_at(
                &base,
                key_source(),
                &ledger,
                Duration::from_secs(5),
                Duration::from_secs(1),
            );
            assert_eq!(a.call(&req("hi")).await.unwrap_err(), want, "{status}");
            assert_eq!(
                (ledger.spent(), ledger.available()),
                if charged {
                    (worst_for_hi(), 10_000_000 - worst_for_hi())
                } else {
                    (0, 10_000_000)
                },
                "{status}: the status rule decides the charge"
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
            (529, false),
            (400, false),
            (429, false),
        ] {
            let s = MockServer::start().await;
            serve(&s, status, json!({"error":{"type":"x","message":"x"}})).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert!(a.call(&req("hi")).await.is_err());
            let want = if charged { worst_for_hi() } else { 0 };
            assert_eq!(ledger.spent(), want, "HTTP {status}");
            assert_eq!(ledger.available(), 10_000_000 - want, "HTTP {status}");
        }
    }

    #[tokio::test]
    async fn a_credential_that_vanishes_before_the_call_costs_nothing() {
        let s = MockServer::start().await;
        let creds = super::super::test_support::Vanishing::new(KEY);
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = adapter_at(
            &s.uri(),
            creds.clone(),
            &ledger,
            Duration::from_secs(5),
            Duration::from_secs(1),
        );
        creds.vanish();
        assert_eq!(a.call(&req("hi")).await.unwrap_err(), ProviderError::Auth);
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    #[tokio::test]
    async fn a_connect_limit_longer_than_the_timeout_still_releases_a_hung_connection() {
        let Some(addr) = super::super::test_support::blackholed_addr() else {
            return;
        };
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = adapter_at(
            &format!("https://{addr}"), // the connect hangs before any TLS; a remote provider must be https
            key_source(),
            &ledger,
            Duration::from_millis(400),
            Duration::from_secs(30),
        );
        assert!(a.call(&req("hi")).await.is_err());
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    #[test]
    fn the_default_connect_timeout_is_applied() {
        assert_eq!(
            AnthropicConfig::new("k", "m", PRICING).connect_timeout,
            Duration::from_secs(10)
        );
    }

    // ------------------------------------------------------------------------------------------------------ bounded replies

    async fn serve_raw(s: &MockServer, status: u16, body: String) {
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(status).set_body_raw(body.into_bytes(), "application/json"),
            )
            .mount(s)
            .await;
    }
    /// A valid reply padded with trailing whitespace (still valid JSON) to exactly `bytes` bytes.
    fn padded_to(bytes: usize) -> String {
        let body = serde_json::to_string(&ok_body("end_turn", "fits")).unwrap();
        format!("{body}{}", " ".repeat(bytes - body.len()))
    }

    #[tokio::test]
    async fn a_reply_is_read_up_to_1_mib_and_no_further_and_an_over_cap_one_is_charged_as_billed() {
        use crate::providers::MAX_RESPONSE_BYTES;
        let s = MockServer::start().await;
        serve_raw(&s, 200, padded_to(MAX_RESPONSE_BYTES)).await;
        let (a, _) = adapter(&s, 10_000_000);
        assert_eq!(
            text_of(&a.call(&req("hi")).await.unwrap()),
            "fits",
            "exactly the cap is read"
        );
        for over in [MAX_RESPONSE_BYTES + 1, 8 * MAX_RESPONSE_BYTES] {
            let s = MockServer::start().await;
            serve_raw(&s, 200, padded_to(over)).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert_eq!(
                a.call(&req("hi")).await.unwrap_err(),
                ProviderError::InvalidResponse,
                "{over} bytes"
            );
            assert_eq!(
                ledger.spent(),
                worst_for_hi(),
                "a 200 that came back was possibly billed: never zero"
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
        let a = adapter_at(
            &base,
            key_source(),
            &ledger,
            Duration::from_secs(20),
            Duration::from_secs(1),
        );
        assert_eq!(
            a.call(&req("hi")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        assert_eq!(ledger.spent(), worst_for_hi());
        assert_eq!(
            a.discover_models("2026-01-01").await.unwrap_err(),
            ProviderError::InvalidResponse
        );
    }

    /// An error body past the cap is not read, so what it says cannot reclassify the call: the status alone does. (Within the cap the
    /// same body says "prompt is too long", a `ContextOverflow`; the test pins that too, so it is the cap that makes the difference.)
    #[tokio::test]
    async fn an_oversized_error_body_is_classified_by_its_status_alone_and_released() {
        use crate::providers::MAX_RESPONSE_BYTES;
        let too_long = |size: usize| {
            let head = r#"{"error":{"type":"invalid_request_error","message":"prompt is too long"},"pad":""#;
            format!("{head}{}\"}}", "x".repeat(size - head.len() - 2))
        };
        for (size, want) in [
            (MAX_RESPONSE_BYTES, ProviderError::ContextOverflow),
            (MAX_RESPONSE_BYTES + 1, ProviderError::Other),
        ] {
            let s = MockServer::start().await;
            serve_raw(&s, 400, too_long(size)).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert_eq!(a.call(&req("hi")).await.unwrap_err(), want, "{size}");
            assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
            Mock::given(method("GET"))
                .and(path("/v1/models"))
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
        let listing = |pad: usize| {
            let head = r#"{"data":[{"id":"claude-a"}]}"#;
            format!("{head}{}", " ".repeat(pad - head.len()))
        };
        let s = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_raw(listing(MAX_RESPONSE_BYTES).into_bytes(), "application/json"),
            )
            .mount(&s)
            .await;
        let (a, _) = adapter(&s, 1);
        assert_eq!(a.discover_models("2026-01-01").await.unwrap().len(), 1);
        let s = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                listing(MAX_RESPONSE_BYTES + 1).into_bytes(),
                "application/json",
            ))
            .mount(&s)
            .await;
        let (a, _) = adapter(&s, 1);
        assert_eq!(
            a.discover_models("2026-01-01").await.unwrap_err(),
            ProviderError::InvalidResponse
        );
    }

    // ------------------------------------------------------------------------------------------------------ fail closed on shape

    /// A reply that is not a JSON object, whatever it is: raw bodies.
    fn not_an_object() -> Vec<(&'static str, String)> {
        vec![
            (
                "truncated",
                r#"{"content":[{"type":"text","text":"hal"#.into(),
            ),
            ("not json", "hello".into()),
            ("empty body", String::new()),
            ("null", "null".into()),
            ("array", "[]".into()),
            ("string", r#""an answer""#.into()),
            ("number", "42".into()),
        ]
    }
    /// An object that is not a Messages reply: each is `ok_body` with one thing wrong.
    fn wrong_shape() -> Vec<(&'static str, Value)> {
        let with = |f: &dyn Fn(&mut Value)| {
            let mut b = ok_body("end_turn", "hello");
            b["usage"] = json!({"input_tokens":3,"output_tokens":2});
            f(&mut b);
            b
        };
        vec![
            ("empty object", json!({})),
            (
                "an error object",
                json!({"type":"error","error":{"type":"x","message":"x"}}),
            ),
            (
                "no content",
                with(&|b| {
                    b.as_object_mut().unwrap().remove("content");
                }),
            ),
            ("content null", with(&|b| b["content"] = Value::Null)),
            ("content a string", with(&|b| b["content"] = json!("hello"))),
            (
                "content an object",
                with(&|b| b["content"] = json!({"type":"text","text":"hello"})),
            ),
            (
                "block not an object",
                with(&|b| b["content"] = json!(["hello"])),
            ),
            (
                "block without a type",
                with(&|b| b["content"] = json!([{"text":"hello"}])),
            ),
            (
                "block type not a string",
                with(&|b| b["content"] = json!([{"type":1,"text":"hello"}])),
            ),
            (
                "text block without text",
                with(&|b| b["content"] = json!([{"type":"text"}])),
            ),
            (
                "text null",
                with(&|b| b["content"] = json!([{"type":"text","text":null}])),
            ),
            (
                "text a number",
                with(&|b| b["content"] = json!([{"type":"text","text":7}])),
            ),
            (
                "a good block then a bad one",
                with(&|b| b["content"] = json!([{"type":"text","text":"ok"},{"type":"text"}])),
            ),
            (
                "no stop_reason",
                with(&|b| {
                    b.as_object_mut().unwrap().remove("stop_reason");
                }),
            ),
            (
                "stop_reason null",
                with(&|b| b["stop_reason"] = Value::Null),
            ),
            (
                "stop_reason a number",
                with(&|b| b["stop_reason"] = json!(1)),
            ),
            (
                "stop_reason an object",
                with(&|b| b["stop_reason"] = json!({"x":1})),
            ),
        ]
    }

    #[tokio::test]
    async fn a_200_that_is_not_json_or_not_an_object_is_invalid_never_an_empty_answer_and_is_charged_the_worst_case(
    ) {
        for (what, body) in not_an_object() {
            let s = MockServer::start().await;
            serve_raw(&s, 200, body).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert_eq!(
                a.call(&req("hi")).await.unwrap_err(),
                ProviderError::InvalidResponse,
                "{what}"
            );
            assert_eq!(
                (ledger.spent(), ledger.available()),
                (worst_for_hi(), 10_000_000 - worst_for_hi()),
                "{what}: it was answered, so it may have been billed"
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
            // the charge follows the usage the reply reports (if well typed), exactly as for a good reply
            let reports_usage = body["usage"]["input_tokens"].is_u64();
            let s = MockServer::start().await;
            serve(&s, 200, body).await;
            let (a, ledger) = adapter(&s, 10_000_000);
            assert_eq!(
                a.call(&req("hi")).await.unwrap_err(),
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
        let mut b = ok_body("end_turn", "x");
        b["content"] = Value::Null;
        b["usage"] = json!({"input_tokens":"1000","output_tokens":500});
        let s = MockServer::start().await;
        serve(&s, 200, b).await;
        let (a, ledger) = adapter(&s, 10_000_000);
        assert_eq!(
            a.call(&req("hi")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        assert_eq!(ledger.spent(), worst_for_hi());
    }

    #[tokio::test]
    async fn a_malformed_200_is_not_final_in_a_chain_but_does_not_become_an_answer() {
        // run_chain used to treat the empty Ok as the final answer and never try the next provider
        let s = MockServer::start().await;
        serve_raw(&s, 200, "not json".into()).await;
        let (a, _) = adapter(&s, 10_000_000);
        let next = ScriptedProvider::new("gemini", Locality::Saas, &[RequestKind::TextGeneration]);
        let chain: Vec<Arc<dyn ProviderAdapter>> = vec![Arc::new(a), next.clone()];
        let policy = Policy {
            version: 1,
            rules: vec![Rule::allow("all", ProviderMatch::Any, &[])],
        };
        let label = Label::new(
            SourceKind::HouseholdFile,
            &["notes"],
            &[Subject::person("alice", AgeBand::Adult)],
        );
        let (reply, _) = run_chain(
            &chain,
            &policy,
            &label,
            &req("hi"),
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
        let cases: Vec<(&str, Value, &str, FinishReason)> = vec![
            (
                "end_turn",
                ok_body("end_turn", "hello"),
                "hello",
                FinishReason::Stop,
            ),
            (
                "stop_sequence",
                ok_body("stop_sequence", "a"),
                "a",
                FinishReason::Stop,
            ),
            (
                "max_tokens",
                ok_body("max_tokens", "cut"),
                "cut",
                FinishReason::Length,
            ),
            (
                "refusal",
                ok_body("refusal", "no"),
                "no",
                FinishReason::Refusal,
            ),
            (
                "tool_use with an empty text block",
                ok_body("tool_use", ""),
                "",
                FinishReason::ToolCalls,
            ),
            (
                "tool_use with no text block at all",
                {
                    let mut b = ok_body("tool_use", "");
                    b["content"] = json!([{"type":"tool_use","id":"t","name":"f","input":{}}]);
                    b
                },
                "",
                FinishReason::ToolCalls,
            ),
            (
                "thinking then text, and an unknown block type",
                {
                    let mut b = ok_body("end_turn", "");
                    b["content"] = json!([{"type":"thinking","thinking":"hm","signature":"s"},{"type":"text","text":"a"},{"type":"future_block"},{"type":"text","text":"b"}]);
                    b
                },
                "ab",
                FinishReason::Stop,
            ),
            (
                "a refusal with no content blocks",
                {
                    let mut b = ok_body("refusal", "");
                    b["content"] = json!([]);
                    b
                },
                "",
                FinishReason::Refusal,
            ),
        ];
        for (what, body, want_text, want_finish) in cases {
            let s = MockServer::start().await;
            serve(&s, 200, body).await;
            let (a, _) = adapter(&s, 10_000_000);
            let r = a
                .call(&req("hi"))
                .await
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert_eq!(
                (text_of(&r), r.finish),
                (want_text.to_string(), want_finish),
                "{what}"
            );
        }
    }
}
