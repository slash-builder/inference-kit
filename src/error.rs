//! Error types and Result type for Inference Kit.
//!
//! # Design Notes
//!
//! Inference Kit errors map to the `ErrorCode` enum of the Message Kit wire protocol, for protocol-level errors.
//! See: <https://github.com/slash-builder/message-kit/blob/main/proto/quickring/v1/quickring.proto>

use thiserror::Error;

/// Result type for Inference Kit operations.
pub type Result<T> = std::result::Result<T, InferenceKitError>;

/// The former name of [`InferenceKitError`]. It is the same type, so code that names `AiKitError` (in a `use`, a pattern, an `impl`
/// or a signature) keeps compiling. It will be removed in a later release.
#[deprecated(since = "0.2.0", note = "renamed InferenceKitError")]
pub type AiKitError = InferenceKitError;

/// Inference Kit error types.
///
/// Maps to `quickring.v1.ErrorCode` enum in Message Kit protocol:
/// - `MODEL_NOT_FOUND = 20`
/// - `INFERENCE_TIMEOUT = 21`
/// - `CACHE_EVICTED = 22`
/// - `QUANTIZATION_UNSUPPORTED = 23`
/// - `INFERENCE_OOM = 24`
#[derive(Debug, Error)]
pub enum InferenceKitError {
    /// Model requested but not found in registry or OS image.
    #[error("Model not found: {model_id}")]
    ModelNotFound { model_id: String },

    /// Inference operation timed out.
    #[error("Inference timeout on model {model_id} after {timeout_ms}ms")]
    InferenceTimeout { model_id: String, timeout_ms: u32 },

    /// KV cache for session was evicted due to memory pressure or TTL.
    #[error("KV cache evicted for session {session_id}")]
    CacheEvicted { session_id: String },

    /// Requested quantization variant is not available locally.
    ///
    /// The caller must handle the fallback explicitly (a remote tier, or accepting a lower quantization). An implicit
    /// downgrade would violate the caller's accuracy expectations.
    #[error(
        "Quantization {quantization} not available for model {model_id}; available: {available:?}"
    )]
    QuantizationUnsupported {
        model_id: String,
        quantization: String,
        available: Vec<String>,
    },

    /// Inference out of memory (model too large for device, or cache exhausted).
    #[error("Out of memory inferencing on model {model_id} (required: {required_mb}MB, available: {available_mb}MB)")]
    InferenceOom {
        model_id: String,
        required_mb: u32,
        available_mb: u32,
    },

    /// No configured backend provides the requested request kind (or none the caller may use).
    #[error("Request kind '{request_kind}' is not available: {reason}")]
    UnsupportedKind {
        request_kind: String,
        reason: String,
    },

    /// A request exceeded a per-kind size limit (see `modality::limits`). Rejected up front, before anything is loaded or sent.
    #[error("Request too large: {limit_name} is {actual}, the limit is {limit}")]
    RequestTooLarge {
        limit_name: String,
        limit: u64,
        actual: u64,
    },

    /// The only tier that could serve this request is the cloud, and the content is private.
    /// The caller must mark the content shareable (and be allowed to) for it to run.
    #[error(
        "Request kind '{request_kind}' can only run in the cloud tier and the content is private"
    )]
    RequiresShareable { request_kind: String },

    /// Nothing configured, credentialed and healthy could serve this request, and the cause is not the content's label (that is
    /// [`InferenceKitError::RequiresShareable`]). `reason` names the filters that excluded every provider (for example `Budget, Health`);
    /// it never names a provider, a model or any content.
    #[error("No eligible provider for '{request_kind}': {reason}")]
    NoEligibleProvider {
        request_kind: String,
        reason: String,
    },

    /// Model integrity verification failed (BLAKE3 hash mismatch).
    #[error("Model integrity check failed for {model_id}: expected hash {expected}, got {actual}")]
    IntegrityCheckFailed {
        model_id: String,
        expected: String,
        actual: String,
    },

    /// Model could not be loaded into memory (corrupt file, missing permissions, etc).
    #[error("Failed to load model {model_id}: {reason}")]
    ModelLoadFailed { model_id: String, reason: String },

    /// Invalid inference parameters (e.g., negative temperature, max_tokens = 0).
    #[error("Invalid inference parameters: {reason}")]
    InvalidParams { reason: String },

    /// Session cache state is inconsistent (internal error).
    #[error("Session cache inconsistency for {session_id}: {reason}")]
    CacheInconsistency { session_id: String, reason: String },

    /// RequestKind grant check failed or is missing.
    ///
    /// Inference Kit trusts the capability check made at the call boundary by the host runtime. This error should
    /// only occur if that check was not enforced (a design violation).
    #[error("Request kind '{request_kind}' is not granted (app '{app_id}', model '{model_id}')")]
    CapabilityDenied {
        app_id: String,
        model_id: String,
        /// The request kind that was refused (`RequestKind::as_str()`), for the audit record.
        request_kind: String,
    },

    /// A remote proxy backend (e.g. the `claude-proxy` feature's Anthropic
    /// binding) failed: network/transport failure, a non-2xx HTTP response,
    /// or a response body that didn't match the expected shape.
    ///
    /// Distinct from [`InferenceKitError::Internal`] on purpose: this is an
    /// *external* dependency failing, not an Inference Kit bug, and callers
    /// (Message Kit transport, dashboards) may want to treat the two
    /// differently (e.g. retry/backoff heuristics for the former only).
    #[error("Remote backend '{backend}' request failed: {reason}")]
    RemoteBackendError { backend: String, reason: String },

    /// Generic internal error.
    #[error("Internal error: {reason}")]
    Internal { reason: String },

    /// IO error (file access, etc).
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// YAML parsing error.
    #[error("YAML parse error: {0}")]
    YamlError(#[from] serde_saphyr::Error),

    /// JSON parsing error.
    #[error("JSON parse error: {0}")]
    JsonError(#[from] serde_json::Error),
}

/// Error codes for the inference wire contract (`hearth.inference.v1`), as proposed for the Hearth wire protocol.
///
/// These are carried in an `InferenceError` payload, never in the fabric `RError`/`ErrorCode`: that space is the
/// fabric's, and the numbers the earlier design used (20-24) are already `TOPIC_INVALID`..`SUBSCRIBE_RATE_LIMITED` there.
/// Values are provisional until the proto is ratified; do not hard-code them elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
#[non_exhaustive]
pub enum InferenceErrorCode {
    Unspecified = 0,
    ModelNotFound = 1,
    Timeout = 2,
    CacheEvicted = 3,
    QuantizationUnsupported = 4,
    Oom = 5,
    InvalidParams = 6,
    /// No tier on this device can do the requested kind of work.
    RequestKindUnsupported = 7,
    /// Only the cloud could do it and the content is private.
    RequiresShareable = 8,
    VerificationFailed = 9,
    RemoteBackendFailed = 10,
    Cancelled = 11,
    ContentUnavailable = 12,
    /// Integrity or load failure. The message must not include hashes.
    ModelUnavailable = 13,
    Internal = 15,
    /// A request exceeded a per-kind size limit (`{limit_name, limit}` belong in the details). Provisional.
    RequestTooLarge = 16,
    // --- from the /inference mount review (2026-10-11); all provisional, numbers not ratified ---
    /// The host is busy and the request cannot be queued. Callers see only "unavailable, retry later", never why
    /// (the reason, e.g. a VR session or an owner at the desktop, is shown to the host's owner only).
    HostBusy = 17,
    /// No job has this id (for this caller). Different from [`InferenceErrorCode::JobExpired`].
    JobUnknown = 18,
    /// The job existed but its retention window has passed.
    JobExpired = 19,
    /// The model is known but not downloaded (a system-UI download, never an app message).
    ModelNotInstalled = 20,
    /// This user has not accepted the model's licence (acceptance is a system-UI action, per user).
    LicenceNotAccepted = 21,
    /// Nothing configured, credentialed and healthy can serve this request.
    NoEligibleProvider = 22,
}

impl InferenceKitError {
    /// The wire error code for this error (see [`InferenceErrorCode`]).
    ///
    /// `CapabilityDenied` is a Score Kit grant failure that should be enforced at the Message Kit boundary and never
    /// reach inference; if it does, it is reported as `Internal` so it raises an alert, not as a permissions answer.
    pub fn to_inference_error_code(&self) -> InferenceErrorCode {
        use InferenceErrorCode as C;
        match self {
            InferenceKitError::ModelNotFound { .. } => C::ModelNotFound,
            InferenceKitError::InferenceTimeout { .. } => C::Timeout,
            InferenceKitError::CacheEvicted { .. } => C::CacheEvicted,
            InferenceKitError::QuantizationUnsupported { .. } => C::QuantizationUnsupported,
            InferenceKitError::InferenceOom { .. } => C::Oom,
            InferenceKitError::InvalidParams { .. } => C::InvalidParams,
            InferenceKitError::UnsupportedKind { .. } => C::RequestKindUnsupported,
            InferenceKitError::RequiresShareable { .. } => C::RequiresShareable,
            InferenceKitError::NoEligibleProvider { .. } => C::NoEligibleProvider,
            InferenceKitError::RequestTooLarge { .. } => C::RequestTooLarge,
            InferenceKitError::RemoteBackendError { .. } => C::RemoteBackendFailed,
            InferenceKitError::ModelLoadFailed { .. }
            | InferenceKitError::IntegrityCheckFailed { .. } => C::ModelUnavailable,
            _ => C::Internal,
        }
    }

    /// Map to a fabric `ErrorCode`.
    ///
    /// # Deprecated: this mapping is wrong
    /// The fabric `ErrorCode` numbers 20-24 are `TOPIC_INVALID`, `TOPIC_UNAUTHORIZED`, `SUBSCRIPTION_NOT_FOUND`,
    /// `PUBLISH_RATE_LIMITED` and `SUBSCRIBE_RATE_LIMITED`; 13 is `ENVELOPE_TOO_LARGE`; 90 is the ops-alert `INTERNAL`. So
    /// a remote peer could trigger an ops alert, and a grant failure looked like an oversized message. Kept only so existing
    /// callers compile; use [`InferenceKitError::to_inference_error_code`].
    #[deprecated(note = "collides with the fabric ErrorCode space; use to_inference_error_code")]
    pub fn to_error_code(&self) -> i32 {
        match self {
            InferenceKitError::ModelNotFound { .. } => 20,
            InferenceKitError::InferenceTimeout { .. } => 21,
            InferenceKitError::CacheEvicted { .. } => 22,
            InferenceKitError::QuantizationUnsupported { .. } => 23,
            InferenceKitError::InferenceOom { .. } => 24,
            InferenceKitError::CapabilityDenied { .. } => 13,
            _ => 90,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_codes_cover_every_router_outcome() {
        use InferenceErrorCode as C;
        let cases = [
            (
                InferenceKitError::ModelNotFound {
                    model_id: "m".into(),
                },
                C::ModelNotFound,
            ),
            (
                InferenceKitError::InferenceOom {
                    model_id: "m".into(),
                    required_mb: 2,
                    available_mb: 1,
                },
                C::Oom,
            ),
            (
                InferenceKitError::InvalidParams { reason: "r".into() },
                C::InvalidParams,
            ),
            (
                InferenceKitError::UnsupportedKind {
                    request_kind: "image_generation".into(),
                    reason: "r".into(),
                },
                C::RequestKindUnsupported,
            ),
            (
                InferenceKitError::RequestTooLarge {
                    limit_name: "image_pixels".into(),
                    limit: 1,
                    actual: 2,
                },
                C::RequestTooLarge,
            ),
            (
                InferenceKitError::RequiresShareable {
                    request_kind: "image_understanding".into(),
                },
                C::RequiresShareable,
            ),
            (
                InferenceKitError::RemoteBackendError {
                    backend: "b".into(),
                    reason: "r".into(),
                },
                C::RemoteBackendFailed,
            ),
            (
                InferenceKitError::ModelLoadFailed {
                    model_id: "m".into(),
                    reason: "r".into(),
                },
                C::ModelUnavailable,
            ),
            (
                InferenceKitError::IntegrityCheckFailed {
                    model_id: "m".into(),
                    expected: "a".into(),
                    actual: "b".into(),
                },
                C::ModelUnavailable,
            ),
            (
                InferenceKitError::Internal { reason: "r".into() },
                C::Internal,
            ),
        ];
        for (err, want) in cases {
            assert_eq!(err.to_inference_error_code(), want, "{err}");
        }
    }

    #[test]
    fn a_grant_failure_is_reported_as_internal_not_as_a_permissions_answer() {
        let e = InferenceKitError::CapabilityDenied {
            app_id: "a".into(),
            model_id: "m".into(),
            request_kind: "image_generation".into(),
        };
        assert_eq!(e.to_inference_error_code(), InferenceErrorCode::Internal);
    }

    #[test]
    #[allow(deprecated)]
    fn the_deprecated_fabric_mapping_is_still_the_old_one() {
        // Documented as wrong; pinned so nobody "fixes" it silently and breaks a caller that already depends on it.
        let e = InferenceKitError::CapabilityDenied {
            app_id: "a".into(),
            model_id: "m".into(),
            request_kind: "image_generation".into(),
        };
        assert_eq!(e.to_error_code(), 13);
    }
}
