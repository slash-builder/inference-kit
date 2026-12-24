//! Inference Kit: local-first inference orchestration.
//!
//! # Overview
//!
//! One inference API over local models and, only when you opt in, cloud providers. The default build is
//! local-only and sends nothing anywhere. When you opt in to a cloud provider, the privacy gate, the egress policy and
//! the spend ledger apply to calls made through [`EgressRouter`] (or [`provider::run_chain`]); see "Cloud features and
//! data egress" below for what bypasses them. Models are immutable, hash-verified resources.
//!
//! The crate provides a model registry (a YAML catalog with BLAKE3-verified files), the [`InferenceService`] trait,
//! Candle backends for text, image and embedding requests (feature `candle`, CPU by default and CUDA behind `cuda`),
//! a router and planner that choose between local and cloud tiers, and an egress layer (policy, credential sources,
//! spend ledger and provider adapters) for the opt-in cloud features.
//!
//! # Core Design Principles
//!
//! 1. **Models are immutable resources**: referenced by catalog entry and verified by BLAKE3 hash on load.
//! 2. **No weights over the network at runtime**: the only download is the explicit developer fetch script,
//!    outside any production path.
//! 3. **Trait-based API**: callers see [`InferenceService`], never a framework type.
//! 4. **KV cache isolation**: per session, never reused across callers.
//! 5. **Private by default** in the router: through [`EgressRouter`], [`HybridInferenceService`] and
//!    [`MultiHybridService`], content never reaches a cloud tier unless the caller marks it shareable.
//! 6. **Inference only**: no training, fine-tuning or backpropagation.
//!
//! # Cloud features and data egress
//!
//! `claude-proxy`, `provider-anthropic`, `provider-gemini` and `provider-openai-compat` can send prompt text to a
//! third party. They are off by default and each is inert without an explicit credential.
//!
//! The privacy gate, the egress policy (default deny) and the audit record are applied by [`EgressRouter`] and
//! [`provider::run_chain`], and only there; the spend ledger is applied by the provider adapters when they are built
//! with a budget. Two things **bypass** the gate and the policy:
//!
//! - calling [`provider::ProviderAdapter::call`] on an adapter directly (it neither checks the policy nor the privacy
//!   label; the adapter's own ledger, credential source and size limits still apply);
//! - `ClaudeProxyInferenceService` (feature `claude-proxy`), which takes a raw API key string and has no privacy gate,
//!   no policy check, no spend ledger, no credential source and no audit record.
//!
//! Route cloud calls through [`EgressRouter`] unless you have a reason not to. Read the module documentation of the
//! adapter you enable.

#[cfg(any(feature = "candle-base", feature = "claude-proxy"))]
pub mod backends;
pub mod budget;
pub mod cache;
#[cfg(any(test, feature = "conformance"))]
pub mod conformance;
pub mod credentials;
pub mod egress;
#[doc(hidden)]
pub mod env;
pub mod error;
pub mod hybrid;
pub mod kit_service;
mod licence;
pub mod modality;
pub mod model_card;
pub mod planner;
pub mod provider;
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub mod providers;
pub mod registry;
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini",
    feature = "claude-proxy"
))]
mod remote_url;
pub mod routed;
pub mod router;
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-gemini",
    feature = "claude-proxy"
))]
mod sensitive_header;
pub mod service;
pub mod structured;
#[cfg(any(feature = "text", feature = "claude-proxy"))]
mod timestamp;
pub mod types;
mod yaml;

// Re-export key types at crate root
#[cfg(feature = "embedding")]
pub use backends::CandleEmbeddingService;
#[cfg(feature = "image")]
pub use backends::CandleImageService;
#[cfg(feature = "text")]
pub use backends::CandleInferenceService;
#[cfg(feature = "candle-base")]
pub use backends::{describe_cuda_devices, DevicePreference};
#[cfg(feature = "claude-proxy")]
pub use backends::{ClaudeProxyConfig, ClaudeProxyInferenceService};
#[allow(deprecated)]
pub use error::AiKitError;
pub use error::{InferenceKitError, Result};
pub use hybrid::{
    classify, ClassPolicy, Decision, HybridInferenceService, Plan, Privacy, RoutePolicy,
    RouteRequest, RouteStats, RouteTrace, Router, TaskClass, Tier, Verifier,
};
pub use modality::{
    AudioFormat, EmbeddingParams, EmbeddingResponse, GeneratedImage, ImageGenParams,
    ImageUnderstandingParams, Output, OutputCheck, Request, RequestKind, RequestService,
    SpeechParams, TextService, TranscriptResponse,
};
pub use routed::{MultiHybridService, RoutedRequest};
pub use router::{Call, EgressRouter, EgressRouterBuilder, RouteOutcome};
pub use service::InferenceService;
pub use types::{InferenceParams, InferenceResponse, ModelFile, ModelMetadata};

/// Library version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
