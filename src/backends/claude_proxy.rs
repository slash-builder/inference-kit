//! Claude (Anthropic) cloud proxy backend — **experimental, not yet ruled
//! on, off by default**.
//!
//! Implements [`InferenceService`] for real by proxying `infer()` to
//! Anthropic's public Messages API (`POST /v1/messages`) over HTTPS. No
//! model weights transit the network — only prompt/completion text — but
//! that text *is* real user data leaving the household boundary to a
//! third-party cloud service, which is exactly the scope
//! `ai-kit-unified-design.md`'s decision memos #2 ("remote fallback scope
//! ... does it include Quickring cloud hub?") and #9 ("hub relay
//! authentication") leave open. **Neither memo has a DJ ruling yet.**
//!
//! # Why build this now, if it's unruled
//!
//! Apple's Foundation Models framework (as of its WWDC 2026 update) adopts
//! the same shape this backend follows: a single `LanguageModelSession`-style
//! call site that can be bound to the on-device model, Apple's own Private
//! Cloud Compute, or a third-party cloud provider, via a
//! provider/fallback parameter — with no change to call-site logic. That is
//! genuinely validating precedent *for the pattern* (trait-based backend
//! swap, uniform call site) and is why this backend is implemented as "just
//! another `InferenceService` impl" rather than a special case. It is cited
//! here as precedent for the *shape*, not copied from — Apple's framework is
//! Swift/on-device-first and shares no code or wire format with this crate.
//!
//! Caveat on that citation: a live web search run as part of building this
//! backend could not independently corroborate the specific claim that
//! Apple's Foundation Models framework exposes a documented
//! provider/fallback parameter naming Anthropic Claude or Google Gemini as
//! bindable third-party providers (searches surfaced WWDC 2026 coverage of
//! Apple licensing Google's Gemini model specifically to power Siri, a
//! narrower and different integration than a general developer-facing
//! multi-provider framework parameter). Treat the precedent above as the
//! task's premise, not as independently verified by this implementation —
//! flagged here rather than silently presented as confirmed fact.
//!
//! # Not yet ruled on — do not ship beyond a dev POC without sign-off
//!
//! Sending household prompt text to a third-party API is a real data-egress
//! decision. This is explicitly a `v0.2+`/experimental feature, exactly like
//! `candle.rs`'s own POC exception to invariant #2 is scoped and flagged.
//! **A real household-product ship needs a security-engineer/DJ privacy
//! ruling first** — this backend does not imply that ruling has happened.
//! Concretely:
//!
//! - Off by default: gated behind the `claude-proxy` feature, so default
//!   `cargo build`/`cargo test`/`cargo clippy` (what Jenkins runs) never
//!   touch it.
//! - Inert even when compiled in: [`ClaudeProxyInferenceService::new`]
//!   fails fast on an empty `api_key`, so simply enabling the feature does
//!   not cause any prompt to leave the device.
//! - No audit-trail wiring here (invariant #5 territory) — a real ship needs
//!   that decided and implemented at the integration layer, not assumed.
//!
//! # Known limitations (single-shot only, by design)
//!
//! This backend implements exactly the trait's existing shape — a single
//! prompt in, a single completion out. It deliberately does **not** support:
//! streaming responses, tool use / function calling, or multi-turn
//! conversation (each `infer()` call is a fresh, independent Messages API
//! request with a single `user` message — no conversation history is
//! threaded across calls). Extending the trait to cover any of those is a
//! separate, larger design conversation, out of scope here.

use crate::error::{AiKitError, Result};
use crate::service::InferenceService;
use crate::types::{CacheStats, InferenceParams, InferenceResponse};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Default Anthropic API base URL, used when [`ClaudeProxyConfig::base_url`] is `None`.
const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";

/// Anthropic Messages API version header value this backend was built against.
const ANTHROPIC_VERSION: &str = "2023-06-01";

/// Configuration for [`ClaudeProxyInferenceService`].
#[derive(Clone)]
pub struct ClaudeProxyConfig {
    /// Anthropic API key. Must be non-empty — see
    /// [`ClaudeProxyInferenceService::new`].
    pub api_key: String,

    /// Override for the Anthropic API base URL. `None` uses
    /// `DEFAULT_BASE_URL` (`https://api.anthropic.com`). Exists so tests (and any future self-hosted
    /// proxy in front of Anthropic) can point this at something other than
    /// the real Anthropic API.
    ///
    /// Checked like the Anthropic provider adapter's: it must parse, be `http(s)` with no
    /// user-info, query or fragment, and be **`https`** unless the host is a loopback IP literal
    /// (`http://127.0.0.1:8080`, `http://[::1]:8080`; `localhost` is not excepted). Anything else
    /// is [`AiKitError::InvalidParams`] from [`ClaudeProxyInferenceService::new`], because the
    /// request carries the key and the prompt and plain http would hand both to anyone on the path.
    pub base_url: Option<String>,
}

impl std::fmt::Debug for ClaudeProxyConfig {
    /// Manual impl: never print `api_key` in full — this is a secret that
    /// ends up in logs/panics otherwise.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClaudeProxyConfig")
            .field("api_key", &"<redacted>")
            .field("base_url", &self.base_url)
            .finish()
    }
}

/// Cloud proxy backend binding [`InferenceService`] to Anthropic's Messages
/// API. See module docs for scope, precedent, and the open-ruling caveat.
pub struct ClaudeProxyInferenceService {
    api_key: String,
    /// The base URL as parsed and checked once at construction; request URLs are built from it, never from the configured string.
    base: reqwest::Url,
    client: reqwest::Client,
}

impl ClaudeProxyInferenceService {
    /// Construct a new proxy backend.
    ///
    /// Fails fast with [`AiKitError::InvalidParams`] if `api_key` is empty —
    /// this is the "inert even with the feature compiled in" gate described
    /// in the module doc: enabling `--features claude-proxy` alone cannot
    /// cause any prompt to leave the device, an explicit key is also
    /// required.
    ///
    /// Also fails with [`AiKitError::InvalidParams`] for a `base_url` that is not acceptable (see
    /// [`ClaudeProxyConfig::base_url`]); the URL is not echoed in the error, as it may hold a credential.
    pub fn new(config: ClaudeProxyConfig) -> Result<Self> {
        if config.api_key.trim().is_empty() {
            return Err(AiKitError::InvalidParams {
                reason: "ClaudeProxyConfig.api_key must not be empty (this backend is inert \
                         without an explicit key, even when the claude-proxy feature is compiled in)"
                    .to_string(),
            });
        }

        let base = crate::remote_url::remote_base(config.base_url.as_deref().unwrap_or(DEFAULT_BASE_URL))
            .map_err(|_| AiKitError::InvalidParams {
                reason: "ClaudeProxyConfig.base_url must be an https URL with no user-info, query or \
                         fragment (http is accepted only for a loopback IP literal such as 127.0.0.1)"
                    .to_string(),
            })?;

        // no redirects: the request carries the key and the prompt, and a redirect would replay both to wherever it points
        let client = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| AiKitError::RemoteBackendError {
                backend: "claude".to_string(),
                reason: format!("failed to build HTTP client: {e}"),
            })?;

        Ok(Self {
            api_key: config.api_key,
            base,
            client,
        })
    }
}

impl ClaudeProxyInferenceService {
    /// `POST url` with the key in a sensitive header, ready to send (a seam so a test can inspect the built request).
    fn request(&self, url: &str, body: &MessagesRequest<'_>) -> Result<reqwest::RequestBuilder> {
        let key =
            crate::sensitive_header::sensitive_header_value(&self.api_key).ok_or_else(|| {
                AiKitError::RemoteBackendError {
                    backend: "claude".to_string(),
                    reason: "the API key is not a valid HTTP header value".to_string(),
                }
            })?;
        Ok(self
            .client
            .post(url)
            .header("x-api-key", key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("content-type", "application/json")
            .json(body))
    }
}

/// Request body for `POST /v1/messages`.
#[derive(Debug, Serialize)]
struct MessagesRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    messages: Vec<MessageParam<'a>>,
}

#[derive(Debug, Serialize)]
struct MessageParam<'a> {
    role: &'a str,
    content: &'a str,
}

/// Successful response body shape from `POST /v1/messages`.
#[derive(Debug, Deserialize)]
struct MessagesResponse {
    #[serde(default)]
    content: Vec<ContentBlock>,
    usage: Option<Usage>,
    /// Anthropic's own echo of the model that served the request. Not used
    /// for [`InferenceResponse::model_version`] — see `infer()`'s doc
    /// comment on that choice — kept here (and via `#[derive(Debug)]`, read)
    /// for future diagnostic use rather than discarded at parse time.
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ContentBlock {
    #[serde(rename = "type")]
    block_type: String,
    #[serde(default)]
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Usage {
    input_tokens: u32,
    output_tokens: u32,
}

/// The most characters of the vendor's error type that are reported.
const MAX_ERROR_TYPE_LEN: usize = 64;

/// The vendor's error TYPE token from an error response body (`{"type":"error","error":{"type":"authentication_error", ...}}`), if the body
/// parses and has one that is a short ASCII identifier (letters, digits, `_`, `-`, `.`). Never the message and never any other part of the
/// body: it can echo fragments of the prompt, and this text ends up in logs. A body that is not JSON, has no such field, or whose type is
/// not an identifier (a vendor or a proxy putting free text there) yields `None`.
fn error_type_token(body: &[u8]) -> Option<String> {
    let v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let t = v.get("error")?.get("type")?.as_str()?;
    let ok = !t.is_empty()
        && t.len() <= MAX_ERROR_TYPE_LEN
        && t.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.'));
    ok.then(|| t.to_string())
}

#[async_trait]
impl InferenceService for ClaudeProxyInferenceService {
    async fn infer(&self, params: InferenceParams) -> Result<InferenceResponse> {
        params.validate()?;

        // `preferred_quantization` doesn't apply to a stateless remote proxy
        // — there is no local weight file to quantize. Per the task's
        // instruction, `Some(_)` here is silently ignored rather than
        // erroring (it simply doesn't mean anything in this backend), and
        // `InferenceResponse::quantization` below always reports the literal
        // "n/a (cloud proxy)" rather than pretending to honor it.

        let body = MessagesRequest {
            model: &params.model_id,
            max_tokens: params.max_tokens,
            temperature: params.temperature,
            top_p: params.top_p,
            messages: vec![MessageParam {
                role: "user",
                content: &params.prompt,
            }],
        };

        let url = crate::remote_url::endpoint(&self.base, "/v1/messages");

        let start = std::time::Instant::now();
        let response = self.request(&url, &body)?.send().await.map_err(|e| {
            AiKitError::RemoteBackendError {
                backend: "claude".to_string(),
                reason: format!("HTTP request to {url} failed: {e}"),
            }
        })?;
        let inference_ms = u32::try_from(start.elapsed().as_millis()).unwrap_or(u32::MAX);

        let status = response.status();
        let bytes = response
            .bytes()
            .await
            .map_err(|e| AiKitError::RemoteBackendError {
                backend: "claude".to_string(),
                reason: format!("failed to read response body: {e}"),
            })?;

        if !status.is_success() {
            // the status, and the vendor's error type when there is one: never the message or the raw body, which can carry the prompt
            let reason = match error_type_token(&bytes) {
                Some(kind) => format!("HTTP {status}: {kind}"),
                None => format!("HTTP {status}"),
            };
            return Err(AiKitError::RemoteBackendError {
                backend: "claude".to_string(),
                reason,
            });
        }

        let parsed: MessagesResponse =
            serde_json::from_slice(&bytes).map_err(|e| AiKitError::RemoteBackendError {
                backend: "claude".to_string(),
                reason: format!("response did not match expected Messages API shape: {e}"),
            })?;

        // Realistic to have more than one text block; concatenate them all.
        let completion: String = parsed
            .content
            .iter()
            .filter(|block| block.block_type == "text")
            .filter_map(|block| block.text.as_deref())
            .collect::<Vec<_>>()
            .join("");

        let usage = parsed.usage.ok_or_else(|| AiKitError::RemoteBackendError {
            backend: "claude".to_string(),
            reason: "response missing usage object".to_string(),
        })?;

        let session_id = params.session_id.clone().unwrap_or_default();

        Ok(InferenceResponse {
            completion,
            // the counts are the server's: saturate, never overflow (a panic in debug, a wrap in release)
            total_tokens: usage.input_tokens.saturating_add(usage.output_tokens),
            prompt_tokens: usage.input_tokens,
            completion_tokens: usage.output_tokens,
            inference_ms,
            // Echo the caller's requested model_id rather than the
            // response's own `model` field: `params.model_id` is guaranteed
            // non-empty by `validate()` above, so this is never ambiguous,
            // and it reflects what the *caller* asked for (consistent with
            // how `CandleInferenceService` reports `model.version` from its
            // own registry lookup, not from anything the backend invents).
            model_version: params.model_id.clone(),
            // There is no quantization concept for a cloud proxy — don't
            // fake one.
            quantization: "n/a (cloud proxy)".to_string(),
            session_id,
            request_id: params
                .request_id
                .clone()
                .unwrap_or_else(|| uuid::Uuid::new_v4().to_string()),
        })
    }

    async fn load_model(&self, model_id: &str) -> Result<()> {
        // Nothing to load — this backend is a stateless remote proxy. Only
        // validate that a model_id was actually given; deliberately does
        // *not* maintain a local allowlist of known Claude model names
        // (e.g. "claude-opus-4", "claude-sonnet-4-5") since that list would
        // just go stale as Anthropic ships new models. Anthropic's own API
        // is the source of truth for whether a model_id is valid — an
        // invalid one surfaces as a `RemoteBackendError` from `infer()`.
        if model_id.trim().is_empty() {
            return Err(AiKitError::InvalidParams {
                reason: "model_id cannot be empty".to_string(),
            });
        }
        Ok(())
    }

    async fn unload_model(&self, _model_id: &str) -> Result<()> {
        // No-op: nothing was loaded.
        Ok(())
    }

    async fn cache_stats(&self) -> Result<CacheStats> {
        // Cache stats are meaningless for a stateless remote proxy — there
        // is nothing loaded and nothing cached locally. Returns a
        // zeroed-out snapshot rather than an error so callers that poll
        // `cache_stats()` across a mixed set of backends don't need special
        // handling for this one.
        Ok(CacheStats {
            models_loaded: 0,
            models_size_bytes: 0,
            sessions_active: 0,
            cache_size_bytes: 0,
            cache_hit_rate: 0.0,
            timestamp: chrono::Utc::now().to_rfc3339(),
        })
    }

    async fn end_session(&self, _session_id: &crate::types::SessionId) -> Result<()> {
        // No-op: no local session state is kept by this backend.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::InferenceParams;
    use serde_json::json;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn params(prompt: &str) -> InferenceParams {
        InferenceParams {
            model_id: "claude-sonnet-4-5".to_string(),
            prompt: prompt.to_string(),
            temperature: 0.7,
            top_p: 0.95,
            max_tokens: 100,
            session_id: None,
            preferred_quantization: None,
            request_id: None,
        }
    }

    fn service_for(mock: &MockServer, api_key: &str) -> ClaudeProxyInferenceService {
        ClaudeProxyInferenceService::new(ClaudeProxyConfig {
            api_key: api_key.to_string(),
            base_url: Some(mock.uri()),
        })
        .expect("valid config should construct")
    }

    /// The key header is marked sensitive at the call site, so the request's `Debug` output never prints the key.
    #[test]
    fn the_key_header_is_sensitive_and_does_not_show_in_debug_output() {
        let service = ClaudeProxyInferenceService::new(ClaudeProxyConfig {
            api_key: "sk-test-DEBUG-KEY".to_string(),
            base_url: None,
        })
        .unwrap();
        let body = MessagesRequest {
            model: "m",
            max_tokens: 1,
            temperature: 0.0,
            top_p: 1.0,
            messages: vec![],
        };
        let req = service
            .request("http://127.0.0.1:9/v1/messages", &body)
            .unwrap()
            .build()
            .unwrap();
        assert!(req.headers().get("x-api-key").unwrap().is_sensitive());
        let shown = format!("{req:?} {:?}", req.headers());
        assert!(!shown.contains("sk-test-DEBUG-KEY"), "{shown}");
    }

    /// A redirect would replay the key header and the prompt body to wherever it points: the client must not follow one.
    #[tokio::test]
    async fn a_redirect_is_not_followed_so_the_key_and_prompt_go_nowhere_else() {
        let elsewhere = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
            .mount(&elsewhere)
            .await;
        let origin = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(307)
                    .insert_header("location", format!("{}/v1/messages", elsewhere.uri())),
            )
            .mount(&origin)
            .await;

        let service = service_for(&origin, "sk-test-key");
        let result = service.infer(params("a private prompt")).await;
        assert!(result.is_err(), "a 307 is not a success");
        assert_eq!(origin.received_requests().await.unwrap().len(), 1);
        assert!(
            elsewhere.received_requests().await.unwrap().is_empty(),
            "the redirect target must receive nothing"
        );
    }

    #[test]
    fn empty_api_key_is_rejected_at_construction() {
        let result = ClaudeProxyInferenceService::new(ClaudeProxyConfig {
            api_key: String::new(),
            base_url: None,
        });
        assert!(matches!(result, Err(AiKitError::InvalidParams { .. })));
    }

    #[test]
    fn whitespace_only_api_key_is_rejected_at_construction() {
        let result = ClaudeProxyInferenceService::new(ClaudeProxyConfig {
            api_key: "   ".to_string(),
            base_url: None,
        });
        assert!(matches!(result, Err(AiKitError::InvalidParams { .. })));
    }

    #[test]
    fn default_base_url_is_used_when_none() {
        let service = ClaudeProxyInferenceService::new(ClaudeProxyConfig {
            api_key: "sk-test".to_string(),
            base_url: None,
        })
        .unwrap();
        assert_eq!(service.base.as_str(), "https://api.anthropic.com/");
    }

    #[tokio::test]
    async fn infer_success_round_trip() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(header("x-api-key", "sk-test-key"))
            .and(header("anthropic-version", ANTHROPIC_VERSION))
            .and(header("content-type", "application/json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "msg_01abc",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [
                    {"type": "text", "text": "Paris "},
                    {"type": "text", "text": "is the capital of France."}
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 12, "output_tokens": 8}
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let service = service_for(&mock_server, "sk-test-key");
        let response = service
            .infer(params("What is the capital of France?"))
            .await
            .expect("infer should succeed");

        assert_eq!(response.completion, "Paris is the capital of France.");
        assert_eq!(response.prompt_tokens, 12);
        assert_eq!(response.completion_tokens, 8);
        assert_eq!(response.total_tokens, 20);
        assert_eq!(response.model_version, "claude-sonnet-4-5");
        assert_eq!(response.quantization, "n/a (cloud proxy)");
        assert!(!response.request_id.is_empty());
    }

    /// The counts are the server's: a total that does not fit a `u32` saturates (the `+` panicked in debug and wrapped in release).
    #[tokio::test]
    async fn reported_counts_whose_sum_overflows_saturate_the_total() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{"type": "text", "text": "x"}],
                "usage": {"input_tokens": u32::MAX, "output_tokens": 8}
            })))
            .mount(&mock_server)
            .await;
        let response = service_for(&mock_server, "sk-test-key")
            .infer(params("q"))
            .await
            .expect("infer should succeed");
        assert_eq!(response.total_tokens, u32::MAX);
        assert_eq!(response.prompt_tokens, u32::MAX);
        assert_eq!(response.completion_tokens, 8);
    }

    #[tokio::test]
    async fn infer_sends_exact_request_body_shape() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .and(wiremock::matchers::body_json(json!({
                "model": "claude-sonnet-4-5",
                "max_tokens": 100,
                "temperature": 0.7,
                "top_p": 0.95,
                "messages": [{"role": "user", "content": "Hello there"}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{"type": "text", "text": "Hi!"}],
                "usage": {"input_tokens": 3, "output_tokens": 2},
                "model": "claude-sonnet-4-5"
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let service = service_for(&mock_server, "sk-test-key");
        let response = service
            .infer(params("Hello there"))
            .await
            .expect("infer should succeed with matching body");
        assert_eq!(response.completion, "Hi!");
    }

    #[tokio::test]
    async fn infer_maps_non_2xx_to_remote_backend_error() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({
                "type": "error",
                "error": {
                    "type": "authentication_error",
                    "message": "invalid x-api-key"
                }
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let service = service_for(&mock_server, "sk-bad-key");
        let err = service
            .infer(params("Hello"))
            .await
            .expect_err("non-2xx should error");

        match err {
            AiKitError::RemoteBackendError { backend, reason } => {
                assert_eq!(backend, "claude");
                assert!(reason.contains("401"), "{reason}");
                assert!(reason.contains("authentication_error"), "{reason}");
                assert!(!reason.contains("invalid x-api-key"), "{reason}");
            }
            other => panic!("expected RemoteBackendError, got {other:?}"),
        }
    }

    const CANARY: &str = "CANARY-PROMPT-FRAGMENT-7f3a";

    /// What an error from `infer()` shows to a reader of logs: its `Display` and its `Debug`.
    fn shown(err: &AiKitError) -> String {
        format!("{err} | {err:?}")
    }

    /// An error body may echo the prompt (a message such as "your prompt ... is too long", a gateway's HTML page): none of it may reach the
    /// error, whatever the shape of the body. Only the status and the vendor's error type may.
    #[tokio::test]
    async fn an_upstream_error_body_never_reaches_the_error() {
        let bodies: Vec<(u16, Vec<u8>, &str)> = vec![
            // the vendor's shape: type reported, message dropped
            (
                400,
                serde_json::to_vec(
                    &json!({"type":"error","error":{"type":"invalid_request_error",
                    "message": format!("prompt: {CANARY}")}}),
                )
                .unwrap(),
                "invalid_request_error",
            ),
            // the shape without a message, with other fields that echo the prompt
            (
                429,
                serde_json::to_vec(&json!({"error":{"type":"rate_limit_error"},"echo":CANARY}))
                    .unwrap(),
                "rate_limit_error",
            ),
            // not JSON at all
            (
                502,
                format!("<html>bad gateway for {CANARY}</html>").into_bytes(),
                "",
            ),
            // JSON without an error type
            (
                500,
                serde_json::to_vec(&json!({"message": CANARY})).unwrap(),
                "",
            ),
            // a type that is free text, not an identifier: not reported
            (
                400,
                serde_json::to_vec(&json!({"error":{"type": format!("bad prompt {CANARY}"),
                    "message": CANARY}}))
                .unwrap(),
                "",
            ),
            // a type that is an identifier but long enough to carry text: not reported
            (
                400,
                serde_json::to_vec(&json!({"error":{"type": CANARY.repeat(4)}})).unwrap(),
                "",
            ),
            // a type that is not a string
            (
                400,
                serde_json::to_vec(&json!({"error":{"type": [CANARY]}})).unwrap(),
                "",
            ),
        ];
        for (status, body, token) in bodies {
            let mock_server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(status).set_body_bytes(body.clone()))
                .mount(&mock_server)
                .await;
            let err = service_for(&mock_server, "sk-test-key")
                .infer(params("a private prompt"))
                .await
                .expect_err("non-2xx should error");
            let text = shown(&err);
            assert!(
                !text.contains(CANARY),
                "{}: {text}",
                String::from_utf8_lossy(&body)
            );
            assert!(text.contains(&status.to_string()), "{text}");
            match err {
                AiKitError::RemoteBackendError { backend, reason } => {
                    assert_eq!(backend, "claude");
                    // exactly the status (and the type when it is a short identifier), nothing else
                    let expected = if token.is_empty() {
                        format!("HTTP {}", ResponseStatus(status))
                    } else {
                        format!("HTTP {}: {token}", ResponseStatus(status))
                    };
                    assert_eq!(reason, expected);
                }
                other => panic!("expected RemoteBackendError, got {other:?}"),
            }
        }
    }

    /// `reqwest::StatusCode`'s `Display` ("429 Too Many Requests"), for the expected text above.
    struct ResponseStatus(u16);
    impl std::fmt::Display for ResponseStatus {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{}", reqwest::StatusCode::from_u16(self.0).unwrap())
        }
    }

    #[test]
    fn the_error_type_is_reported_only_as_a_short_ascii_identifier() {
        let body = |t: &str| serde_json::to_vec(&json!({"error":{"type":t}})).unwrap();
        assert_eq!(
            error_type_token(&body("overloaded_error")).as_deref(),
            Some("overloaded_error")
        );
        assert_eq!(
            error_type_token(&body("a.b-c_9")).as_deref(),
            Some("a.b-c_9")
        );
        for bad in [
            "",
            "has space",
            "new\nline",
            "caf\u{e9}",
            "quote\"",
            &"x".repeat(MAX_ERROR_TYPE_LEN + 1),
        ] {
            assert_eq!(error_type_token(&body(bad)), None, "{bad:?}");
        }
        assert_eq!(
            error_type_token(&body(&"x".repeat(MAX_ERROR_TYPE_LEN))).map(|t| t.len()),
            Some(MAX_ERROR_TYPE_LEN)
        );
        assert_eq!(error_type_token(b"not json"), None);
        assert_eq!(error_type_token(b"[]"), None);
        assert_eq!(error_type_token(br#"{"error":"x"}"#), None);
    }

    fn config_with(base_url: &str) -> Result<ClaudeProxyInferenceService> {
        ClaudeProxyInferenceService::new(ClaudeProxyConfig {
            api_key: "sk-test".to_string(),
            base_url: Some(base_url.to_string()),
        })
    }

    /// The key and the prompt must not cross a network in the clear, and the URL must be the one that was checked.
    #[test]
    fn a_base_url_that_is_not_https_or_not_plain_is_refused() {
        for bad in [
            "http://api.anthropic.com",
            "http://example.com:8080",
            "http://localhost:8080",
            "http://[::ffff:127.0.0.1]:8080",
            "http://10.0.0.5:8080",
            "ftp://api.anthropic.com",
            "https://user:pw@api.anthropic.com",
            "https://api.anthropic.com?x=1",
            "https://api.anthropic.com#frag",
            "https://127.0.0.1@evil.example",
            "not a url",
            "",
        ] {
            assert!(
                matches!(config_with(bad), Err(AiKitError::InvalidParams { .. })),
                "{bad:?} must be refused"
            );
        }
    }

    #[test]
    fn https_and_a_loopback_ip_literal_are_accepted() {
        for ok in [
            "https://api.anthropic.com",
            "https://gateway.example.com:8443/anthropic",
            "http://127.0.0.1:8080",
            "http://127.0.0.2",
            "http://[::1]:8080",
        ] {
            assert!(config_with(ok).is_ok(), "{ok:?} must be accepted");
        }
    }

    #[test]
    fn a_refused_base_url_is_not_echoed_in_the_error() {
        let err = config_with("https://user:CANARY-SECRET@api.anthropic.com")
            .err()
            .expect("user-info is refused");
        assert!(!shown(&err).contains("CANARY-SECRET"), "{}", shown(&err));
    }

    /// The request URL is built from the parsed base, so a trailing slash does not double and a path prefix is kept.
    #[tokio::test]
    async fn the_request_url_is_built_from_the_parsed_base() {
        let mock_server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/proxy/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .expect(1)
            .mount(&mock_server)
            .await;
        let service = config_with(&format!("{}/proxy/", mock_server.uri())).unwrap();
        service.infer(params("q")).await.expect("should reach it");
    }

    #[tokio::test]
    async fn infer_maps_malformed_response_body_to_remote_backend_error() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json at all"))
            .expect(1)
            .mount(&mock_server)
            .await;

        let service = service_for(&mock_server, "sk-test-key");
        let err = service
            .infer(params("Hello"))
            .await
            .expect_err("malformed body should error");

        assert!(matches!(err, AiKitError::RemoteBackendError { .. }));
    }

    #[tokio::test]
    async fn infer_maps_missing_usage_to_remote_backend_error() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{"type": "text", "text": "Hi!"}]
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let service = service_for(&mock_server, "sk-test-key");
        let err = service
            .infer(params("Hello"))
            .await
            .expect_err("missing usage should error");

        match err {
            AiKitError::RemoteBackendError { reason, .. } => {
                assert!(reason.contains("usage"));
            }
            other => panic!("expected RemoteBackendError, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn load_model_validates_non_empty_id_only() {
        let mock_server = MockServer::start().await;
        let service = service_for(&mock_server, "sk-test-key");

        assert!(service.load_model("claude-sonnet-4-5").await.is_ok());
        assert!(matches!(
            service.load_model("").await,
            Err(AiKitError::InvalidParams { .. })
        ));
    }

    #[tokio::test]
    async fn unload_model_and_end_session_are_no_ops() {
        let mock_server = MockServer::start().await;
        let service = service_for(&mock_server, "sk-test-key");

        assert!(service.unload_model("anything").await.is_ok());
        assert!(service
            .end_session(&crate::types::SessionId::new())
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn cache_stats_is_a_zeroed_stub() {
        let mock_server = MockServer::start().await;
        let service = service_for(&mock_server, "sk-test-key");

        let stats = service.cache_stats().await.unwrap();
        assert_eq!(stats.models_loaded, 0);
        assert_eq!(stats.models_size_bytes, 0);
        assert_eq!(stats.sessions_active, 0);
        assert_eq!(stats.cache_size_bytes, 0);
        assert_eq!(stats.cache_hit_rate, 0.0);
    }

    #[tokio::test]
    async fn preferred_quantization_is_ignored_not_errored() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })))
            .mount(&mock_server)
            .await;

        let service = service_for(&mock_server, "sk-test-key");
        let mut p = params("Hello");
        p.preferred_quantization = Some("q4".to_string());

        let response = service.infer(p).await.expect("should not error");
        assert_eq!(response.quantization, "n/a (cloud proxy)");
    }
}
