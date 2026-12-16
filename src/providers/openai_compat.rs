//! An adapter for any OpenAI-compatible server: Ollama, the llama.cpp server, a gateway. **Chat completions and embeddings.**
//!
//! One adapter, three very different places it can point, and the difference is **where the content goes**, so it is declared, not guessed:
//!
//! - [`Locality::Device`]: this machine. The base URL **must be a loopback address**; anything else is refused when the adapter is built
//!   (a server reachable from the network is not "this device").
//! - [`Locality::Home`]: another machine in the household. Allowed on a private (LAN) address; the egress policy still sees it as staying
//!   in the home.
//! - [`Locality::Saas`]: a third party. Requires a credential **name** and a spend budget ([`Ledger`](crate::budget::Ledger) + [`Pricing`](crate::budget::Pricing)); the content leaves
//!   the home, so the egress policy must allow it hop by hop.
//!
//! A credential, when there is one, is read through the [`CredentialSource`] on every call and sent as a bearer token; a local server needs
//! none. Errors are classes only, never the upstream body. An OpenAI-style `message.refusal` is a *result* ([`FinishReason::Refusal`]),
//! and a `content_filter` finish ends the chain too.
//!
//! **Silent truncation.** Ollama cuts an over-long prompt to about half its context and answers normally. With
//! [`OpenAiCompatConfig::context_tokens`] declared the adapter refuses what it can recognise as such; that is a partial guard (it
//! does not catch code, JSON or CJK between one and two contexts long, nor a cached repeat), and the field's documentation says exactly
//! what it does and does not catch. Set the server's context explicitly, or use an engine that answers an over-long prompt with an error.
//!
//! **Remote-proxied models.** A local Ollama also lists "cloud" models (`kimi-k2.6:cloud`, `gpt-oss:120b-cloud`) that it only forwards
//! to ollama.com. The address is loopback, so the locality check passes, but the content leaves the home. The adapter therefore reports
//! such a provider as [`Locality::Saas`] (so the egress policy needs an explicit allow rule for it, default deny), labels such models
//! Saas when listing them ([`OpenAiCompatAdapter::model_locality`], [`OpenAiCompatAdapter::list_models_with_locality`]), and **refuses
//! to send** to one ([`ProviderError::EgressRefused`]) unless the caller opted in with
//! [`OpenAiCompatAdapter::allow_remote_proxied_models`], which it should do only when its egress policy holds such a rule. The opt-in takes
//! a spend [`Budget`]: a call to a proxied model reserves and settles through its ledger like a Saas call, and a call to a local model on
//! the same adapter is not charged to it.
//!
//! **Such models are recognised by name only** ([`crate::egress::is_remote_proxied_model`]: Ollama's `:cloud` and `-cloud` tags). A
//! cloud model copied or aliased under another name (`ollama cp`, a Modelfile `FROM x:cloud`) is **not** recognised: the adapter treats
//! it as local and sends to it. Reading the server's model metadata to tell is a follow-up. Do not declare an Ollama server that can
//! pull cloud models as `Device` or `Home` where that matters.
//!
//! **Bounded replies.** A chat or embedding reply is read up to [`MAX_RESPONSE_BYTES`] (1 MiB) and no further, whether or not it
//! announces its length; a longer one, or one that is not the JSON object the endpoint promises (missing `choices`/`message`/`data`,
//! content that is not a string, a vector entry that is not a number) is [`ProviderError::InvalidResponse`], never an empty answer.
//!
//! **Reasoning, switched off and checked.** Engines disagree about whether a reasoning model thinks by default, and how to switch it
//! off: one engine thinks unless the request says otherwise, another only when its chat template is told to. With
//! [`OpenAiCompatConfig::reasoning`] set to [`Reasoning::Off`] the adapter asks for no reasoning in every request and **checks every
//! reply**: a reply that carries reasoning anyway is [`ProviderError::ReasoningNotOff`], never an answer. Thinking that nobody asked
//! for costs tens of times the time per request and changes the answers, so it is treated as a wrong setting, not a detail.
//!
//! **Probing the declared context.** A server that starts and answers short prompts has not shown that it can take a long one: memory for
//! a full prompt is allocated when the prompt arrives, so a configuration copied from another machine (or one sharing its graphics card
//! with a desktop) can fail only then, mid-request. [`OpenAiCompatAdapter::probe_context`] sends two small prompts to measure bytes per
//! token, then one prompt that fills most of [`OpenAiCompatConfig::context_tokens`], and reports whether the server read all of it, cut
//! it, or failed. Run it once after the server starts (the warm-up), not per request; it sends filler text only and is refused for a
//! third-party provider.
//!
//! **Engines.** The adapter speaks to any engine with this API, so the engine is a deployment choice, not a code dependency. What does
//! not carry over between engines or machines: speed (the same model and card can differ by more than 2x between engines, and by as much
//! again with the host's CPU and bus), byte-exact output (greedy decoding still differs in spacing and code fences between engines and
//! between settings of one engine; parse with [`crate::structured::json_payload`], do not compare bytes), and tuning (a memory layout
//! tuned on one machine can run out of memory on another). Pin the model by digest, declare the context, switch reasoning off, and probe.
//!
//! Not in this slice: streaming, tool calls, images, structured output, capacity probing beyond [`OpenAiCompatAdapter::probe_context`]
//! (`/api/ps`). Tested against wiremock; two `#[ignore]` tests run against real servers (a local Ollama, and any OpenAI-compatible
//! server for the reasoning switch and the probe).

use crate::budget::Usage;
use crate::credentials::CredentialSource;
use crate::egress::{effective_locality, Locality, ProviderInfo};
use crate::modality::{EmbeddingResponse, Output, Request, RequestKind};
use crate::model_card::{Cap, CardSource, ModelCard};
use crate::provider::{FinishReason, ProviderAdapter, ProviderError, ProviderReply};
use crate::types::InferenceResponse;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::fmt;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use super::read_capped;
pub use super::{Budget, ConfigError, MAX_RESPONSE_BYTES};
use crate::remote_url::{check_remote_scheme, check_shape, host_of, parse_base};

#[derive(Debug, Clone)]
pub struct OpenAiCompatConfig {
    pub provider_id: String,
    /// For example `http://127.0.0.1:11434` (Ollama). The adapter appends `/v1/...`.
    pub base_url: String,
    pub locality: Locality,
    /// The model for chat requests.
    pub model: String,
    /// The model for embedding requests; if `None` the adapter does not offer embeddings.
    pub embedding_model: Option<String>,
    /// Credential NAME, if the server needs a bearer token (a local server usually does not).
    pub credential_name: Option<String>,
    pub default_max_tokens: u32,
    /// The limit on the whole request, reply included. For a remote provider, a timeout after the request was sent is charged at the
    /// reserved worst case.
    pub timeout: Duration,
    /// The context, in tokens per request, that the server was started with, if known. `None` (or 0) turns the guards below off.
    ///
    /// Servers such as Ollama cut an over-long prompt to about half the context and answer normally, reporting the CUT length as the
    /// prompt size (2,050 for a 4,096 context; seen with Ollama 0.35.1 and 0.40.13 on Linux, Windows and macOS). The adapter cannot see
    /// the cut, so when this is set it applies three checks and answers `ContextOverflow` to what they catch:
    ///
    /// 1. **Before sending**: a prompt of more than 8 bytes per context token (over `8 * context_tokens` bytes) is refused unsent.
    /// 2. **On the reply**: the reported prompt length is within 16 tokens of half the context, is at least 256, and the prompt is longer
    ///    than 8 bytes per *reported* token (`looks_cut_to_half`). Any spend has already been settled by then: the call was made
    ///    and paid for, and the answer is dropped.
    /// 3. **On the reply**: the reported prompt and completion lengths together exceed the context by more than 16 tokens. The server
    ///    cannot hold that many, so it shifted its window during generation and discarded the start of the prompt.
    ///
    /// **This is a partial guard, not a proof.** What it cannot catch:
    /// - A cut prompt that is not very long in bytes. Check 2 compares bytes with the CUT token count, so it needs more than
    ///   `4 * context_tokens` bytes (16.4 KB for 4,096); a prompt between 1x and 2x the context in tokens is caught only if it is
    ///   English-like prose. Code and JSON (about 3 bytes per token, cut from 12 KB) and Chinese, Japanese or Korean text (about 2 to 3
    ///   bytes per token, cut from 8 KB) are answered unflagged up to roughly 1.3x to 2x the context. These cannot be told from an honest
    ///   prompt of about half the context: the same reported length, a similar byte count.
    /// - A reply that omits `usage.prompt_tokens`, or reports a count that is not the prompt's (a server that caches the prompt prefix
    ///   reports only the part it processed, so a repeat of the same over-long prompt can show 0): check 2 never refuses on missing
    ///   data, only check 1 applies.
    /// - A declared context that is not the one the server runs with. If it is smaller, honest replies can be refused.
    ///
    /// The robust remedy is on the server: set its context explicitly and large enough (for Ollama, `num_ctx` or `OLLAMA_CONTEXT_LENGTH`),
    /// or use an engine that answers an over-long prompt with an error (the llama.cpp server returns HTTP 400, which this adapter maps to
    /// `ContextOverflow` without any of the above).
    ///
    /// **API note:** adding this public field breaks code that builds `OpenAiCompatConfig` with a struct literal. Start from
    /// `OpenAiCompatConfig::ollama(..)` and assign the fields you need. Setting it also means `call` can return `ContextOverflow` for a
    /// reply that used to be returned as an answer.
    pub context_tokens: Option<u32>,
    /// The limit on making the connection. A host that does not answer within it is a request that was never sent: released, not charged.
    pub connect_timeout: Duration,
    /// Whether the model may reason before it answers. [`Reasoning::ServerDefault`] (the default) sends nothing and checks nothing, as
    /// before. [`Reasoning::Off`] asks for no reasoning and refuses a reply that reasons anyway ([`ProviderError::ReasoningNotOff`]).
    ///
    /// **API note:** like `context_tokens`, adding this public field breaks code that builds `OpenAiCompatConfig` with a struct literal.
    pub reasoning: Reasoning,
}

/// Whether a reasoning ("thinking") model may reason before it answers. See [`OpenAiCompatConfig::reasoning`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Reasoning {
    /// Send no reasoning setting and accept whatever the server does. Some engines think by default for some models.
    #[default]
    ServerDefault,
    /// Ask for no reasoning (`"chat_template_kwargs": {"enable_thinking": false}`, which the llama.cpp server and several other engines
    /// pass to the model's chat template; `enable_thinking` is the variable Qwen- and GLM-style templates read, and a model family whose
    /// template uses another switch will keep thinking, and be refused) and **check every reply**: reasoning in a `reasoning_content` or `reasoning` field, or a
    /// non-empty `<think>` block opening the content, is [`ProviderError::ReasoningNotOff`]. An empty `<think></think>` block, which
    /// some templates emit when thinking is off, is removed from the answer. A server whose template ignores the switch is caught by
    /// the check, not trusted. Meant for a local or home server; a third-party API may reject the extra field.
    ///
    /// **A server with its own switch may not honour this one.** Then every reply from a thinking model is refused (fail closed, and
    /// counted against the provider's health), which is loud but correct. Ollama, for one, documents its own `think` setting; with
    /// Ollama prefer a model that does not think, or keep [`Reasoning::ServerDefault`] and switch thinking off on the server.
    Off,
}

impl OpenAiCompatConfig {
    /// Defaults for a local Ollama.
    pub fn ollama(model: &str) -> Self {
        Self {
            provider_id: "ollama".into(),
            base_url: "http://127.0.0.1:11434".into(),
            locality: Locality::Device,
            model: model.into(),
            embedding_model: None,
            credential_name: None,
            default_max_tokens: 1024,
            timeout: Duration::from_secs(300),
            context_tokens: None,
            connect_timeout: super::DEFAULT_CONNECT_TIMEOUT,
            reasoning: Reasoning::ServerDefault,
        }
    }

    /// Defaults for a local llama.cpp server (`llama-server`) started with `-c context_tokens` (its own default port, 8080).
    ///
    /// The context is required because it is what the server was started with and the adapter cannot ask for it; the llama.cpp server
    /// answers an over-long prompt with HTTP 400, which the adapter maps to [`ProviderError::ContextOverflow`], so the truncation guards
    /// of [`OpenAiCompatConfig::context_tokens`] are a second line here, not the only one. Reasoning is [`Reasoning::Off`]: switch it
    /// back to [`Reasoning::ServerDefault`] only for a model you want to think. Run [`OpenAiCompatAdapter::probe_context`] once after the
    /// server starts.
    pub fn llama_cpp(model: &str, context_tokens: u32) -> Self {
        Self {
            provider_id: "llama.cpp".into(),
            base_url: "http://127.0.0.1:8080".into(),
            context_tokens: Some(context_tokens),
            reasoning: Reasoning::Off,
            ..Self::ollama(model)
        }
    }
}

pub struct OpenAiCompatAdapter {
    info: ProviderInfo,
    cfg: OpenAiCompatConfig,
    /// The base URL as parsed once, when the adapter was built; the only form requests are built from.
    base: reqwest::Url,
    creds: Option<Arc<dyn CredentialSource>>,
    budget: Option<Budget>,
    http: reqwest::Client,
    /// The spend budget of a caller that opted in to sending to a remote-proxied model through a Device or Home address
    /// ([`OpenAiCompatAdapter::allow_remote_proxied_models`]). `None` (the default) means no opt-in: such a model is refused. It meters
    /// only calls to a proxied model; calls to a local model on the same adapter use `budget`, as before.
    proxied_budget: Option<Budget>,
}

impl fmt::Debug for OpenAiCompatAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatAdapter")
            .field("provider_id", &self.cfg.provider_id)
            .field("locality", &self.cfg.locality)
            .field("model", &self.cfg.model)
            .finish()
    }
}

/// Why a POST failed, and whether the vendor may nevertheless have billed it.
struct PostFailure {
    err: ProviderError,
    maybe_billed: bool,
}

/// More bytes per token than any ordinary text has (English prose is about 4, code about 3, CJK 2 to 3). A prompt with fewer bytes than
/// `tokens * this` could honestly have been that many tokens; one with more could not have been that short. Not a proof: long runs of
/// padding or whitespace tokenise to few tokens and can exceed it.
const MAX_PLAUSIBLE_BYTES_PER_TOKEN: u64 = 8;
/// How far from `context / 2` a reported prompt length may be and still look like a cut (Ollama reports `context / 2 + 2`).
const CUT_WINDOW_TOKENS: u64 = 16;
/// Below this a reported length is too common in honest prompts to mean anything.
const MIN_CUT_TOKENS: u64 = 256;
/// Tokens the reported prompt and completion may exceed the context by before a window shift is concluded (the last sampled token is
/// not fed back, so the sum can honestly reach `context + 1`).
const SHIFT_SLACK_TOKENS: u64 = 16;

/// True if the prompt is so long in bytes that it cannot have fit the context, whatever it is made of: more than
/// [`MAX_PLAUSIBLE_BYTES_PER_TOKEN`] bytes for every token of the context. Decided before anything is sent, so it needs nothing from the
/// reply (it also catches a repeat of a prompt the server has cached, which reports a short count). For 4,096 that is over 32 KB, about
/// twice the context in English prose and more for code or CJK, so most prompts that are cut are **not** caught by it.
fn exceeds_any_honest_context(prompt_bytes: u64, context_tokens: u32) -> bool {
    prompt_bytes > u64::from(context_tokens) * MAX_PLAUSIBLE_BYTES_PER_TOKEN
}

/// True if a reported prompt length is the signature of a prompt silently cut to about half the context: Ollama's llama.cpp runner runs
/// with context shift on, keeps roughly `ctx / 2` tokens (2,050 for 4,096) and answers normally. Seen on Linux, Windows and macOS with
/// Ollama 0.35.1 and 0.40.13. Three conditions must all hold, so an honest prompt is not refused just because its length happens to be
/// near half the context: the reported length is at least 256, it is within 16 tokens of `ctx / 2`, **and** the prompt that was sent is
/// too long, in bytes, to have honestly been that short (more than 8 bytes per reported token).
///
/// The last condition is against the CUT count, not the original one, so it needs more than `4 * ctx` bytes: a cut prompt shorter than
/// that (code, JSON or CJK between one and two contexts long) is **not** recognised, because it looks like an honest prompt of about half
/// the context. A false refusal throws away a reply that was already paid for, so the guard prefers to miss.
fn looks_cut_to_half(prompt_tokens: u64, context_tokens: u32, prompt_bytes: u64) -> bool {
    let half = u64::from(context_tokens) / 2;
    prompt_tokens >= MIN_CUT_TOKENS
        && prompt_tokens.abs_diff(half) <= CUT_WINDOW_TOKENS
        && prompt_bytes / MAX_PLAUSIBLE_BYTES_PER_TOKEN > prompt_tokens
}

/// True if the reported prompt and completion lengths cannot both have fit the context: the server shifted its window mid-generation and
/// dropped the start of the prompt (a prompt that fits, with a completion that does not). Exact when the declared context is the real
/// one; says nothing if either count is missing.
fn shifted_during_generation(
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    context_tokens: u32,
) -> bool {
    match (prompt_tokens, completion_tokens) {
        (Some(p), Some(c)) => p.saturating_add(c) > u64::from(context_tokens) + SHIFT_SLACK_TOKENS,
        _ => false,
    }
}

fn is_loopback(host: &str) -> bool {
    // one trailing dot is the root label (`localhost.`); `localhost..` is not a name that resolves, so it is not accepted
    host.strip_suffix('.').unwrap_or(host) == "localhost"
        || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Is this address one the household owns: private (RFC 1918), unique-local (fc00::/7) or loopback? 169.254.0.0/16 (link-local, which
/// includes the cloud metadata address) is not: it is refused, not trusted. Nor is 100.64.0.0/10 (carrier-grade NAT); that is how it was
/// before, and it is not changed here.
fn ip_is_home(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_private() || v4.is_loopback(),
        IpAddr::V6(v6) => v6.is_loopback() || (v6.segments()[0] & 0xfe00) == 0xfc00,
    }
}

fn is_private(host: &str) -> bool {
    match host.parse::<IpAddr>() {
        Ok(ip) => ip_is_home(ip),
        // a name: only the usual home-network suffixes count as the household. This is a claim about the name, not about where it points:
        // the address is checked when the name is resolved to connect (see [`ClassResolver`]).
        Err(_) => {
            let d = host.strip_suffix('.').unwrap_or(host);
            d == "localhost"
                || d.ends_with(".local")
                || d.ends_with(".lan")
                || d.ends_with(".home.arpa")
        }
    }
}

/// Which addresses a Device or Home provider's name may resolve to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AddrClass {
    /// Device: loopback only.
    Loopback,
    /// Home: private, unique-local or loopback (see [`ip_is_home`]).
    Home,
}

impl AddrClass {
    /// The class a provider of this locality is held to; a remote provider is held to none (it is meant to leave the home).
    fn of(locality: Locality) -> Option<Self> {
        match locality {
            Locality::Device => Some(AddrClass::Loopback),
            Locality::Home => Some(AddrClass::Home),
            _ => None,
        }
    }

    fn allows(self, ip: IpAddr) -> bool {
        match self {
            AddrClass::Loopback => ip.is_loopback(),
            AddrClass::Home => ip_is_home(ip),
        }
    }
}

/// How a host name is turned into addresses. The system resolver in production; tests substitute their own so no real DNS is involved.
type Lookup = Arc<dyn Fn(&str) -> std::io::Result<Vec<IpAddr>> + Send + Sync>;

fn system_lookup() -> Lookup {
    Arc::new(|host: &str| {
        use std::net::ToSocketAddrs;
        (host, 0u16)
            .to_socket_addrs()
            .map(|it| it.map(|a| a.ip()).collect())
    })
}

/// The DNS resolver of a Device or Home client. A name that merely ends in `.lan` or `.local` (or is `localhost.`, which some resolvers do
/// not answer from the hosts file) says nothing about where it points, so the classification of the name is **not trusted**: the name is
/// resolved here, at connect time, and **every** address it resolves to must be in the allowed class, or the connection is refused. There is
/// no resolution at construction, so there is no window between a check and a use for DNS to change in (no rebinding), and a name with a
/// mixed answer is refused, not tried address by address. A host given as an IP literal never reaches the resolver; it was classified as
/// written.
struct ClassResolver {
    class: AddrClass,
    lookup: Lookup,
}

impl reqwest::dns::Resolve for ClassResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let (class, lookup) = (self.class, self.lookup.clone());
        let host = name.as_str().to_string();
        Box::pin(async move {
            let ips = tokio::task::spawn_blocking(move || lookup(&host))
                .await
                .map_err(|e| Box::new(e) as Box<dyn std::error::Error + Send + Sync>)??;
            if ips.is_empty() || !ips.iter().all(|ip| class.allows(*ip)) {
                // the addresses are not in the message: only the fact that the name does not stay where it was declared to
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "the name does not resolve to an address in the provider's locality",
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            let addrs: Vec<std::net::SocketAddr> = ips
                .into_iter()
                .map(|ip| std::net::SocketAddr::new(ip, 0))
                .collect();
            Ok(Box::new(addrs.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

impl OpenAiCompatAdapter {
    /// Build the adapter. **Fails closed** on a locality that does not match the address, a SaaS (or unspecified) provider without a budget,
    /// a provider that leaves the home whose prices cannot cap every kind of request it offers (text needs an input and an output rate;
    /// embeddings, when configured, need the input rate), and a credential that cannot be loaded.
    pub fn new(
        cfg: OpenAiCompatConfig,
        creds: Option<Arc<dyn CredentialSource>>,
        budget: Option<Budget>,
    ) -> Result<Self, ConfigError> {
        Self::build(cfg, creds, budget, |b| b)
    }

    /// `new`, with a hook on the HTTP client builder (tests use it to keep a proxy in the environment out of the way).
    fn build(
        cfg: OpenAiCompatConfig,
        creds: Option<Arc<dyn CredentialSource>>,
        budget: Option<Budget>,
        tweak: impl FnOnce(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
    ) -> Result<Self, ConfigError> {
        Self::build_with_lookup(cfg, creds, budget, system_lookup(), tweak)
    }

    /// `build`, with the function that resolves host names (tests give a fake one, so no real DNS is involved).
    fn build_with_lookup(
        cfg: OpenAiCompatConfig,
        creds: Option<Arc<dyn CredentialSource>>,
        budget: Option<Budget>,
        lookup: Lookup,
        tweak: impl FnOnce(reqwest::ClientBuilder) -> reqwest::ClientBuilder,
    ) -> Result<Self, ConfigError> {
        let mut kinds = vec![RequestKind::TextGeneration];
        if cfg.embedding_model.is_some() {
            kinds.push(RequestKind::Embedding);
        }
        if let Some(b) = &budget {
            if cfg.locality.leaves_home() {
                b.validate(&kinds)?;
            }
        }
        let base = parse_base(&cfg.base_url)?;
        let host = host_of(&base)?;
        match cfg.locality {
            Locality::Device if !is_loopback(&host) => {
                return Err(ConfigError::DeviceMustBeLoopback)
            }
            Locality::Home if !is_private(&host) => return Err(ConfigError::HomeMustBePrivate),
            Locality::Saas
                if cfg.credential_name.is_none() || budget.is_none() || creds.is_none() =>
            {
                return Err(ConfigError::SaasNeedsCredentialAndBudget)
            }
            // an unspecified locality is the strictest case (remote), so it carries the same requirements
            Locality::Unspecified
                if cfg.credential_name.is_none() || budget.is_none() || creds.is_none() =>
            {
                return Err(ConfigError::SaasNeedsCredentialAndBudget)
            }
            _ => {}
        }
        // after the locality check, so a host hidden behind user-info is reported as the wrong place, not just as a malformed URL
        check_shape(&base)?;
        // a provider that leaves the home is reached over https (plain http only on a loopback IP literal)
        check_remote_scheme(&base, cfg.locality)?;
        if let (Some(name), Some(c)) = (&cfg.credential_name, &creds) {
            c.get(name)
                .map_err(|_| ConfigError::CredentialUnavailable)?;
        }
        let mut builder = super::http_builder(cfg.timeout, cfg.connect_timeout);
        if let Some(class) = AddrClass::of(cfg.locality) {
            // a Device or Home provider must be reached directly: an `HTTP(S)_PROXY` in the environment would otherwise carry household
            // content off the machine while the locality check had passed
            builder = builder.no_proxy();
            // and the name must really point where the locality says, checked when it is resolved to connect
            builder = builder.dns_resolver(Arc::new(ClassResolver { class, lookup }));
        }
        let http = tweak(builder)
            .build()
            .map_err(|_| ConfigError::HttpClient)?;
        // where the content really goes: a Device or Home server asked for a model it only proxies elsewhere sends it out of the home
        let locality = std::iter::once(cfg.model.as_str())
            .chain(cfg.embedding_model.as_deref())
            .map(|m| effective_locality(cfg.locality, m))
            .find(|l| *l != cfg.locality)
            .unwrap_or(cfg.locality);
        Ok(Self {
            info: ProviderInfo {
                provider_id: cfg.provider_id.clone(),
                locality,
                kinds,
            },
            cfg,
            base,
            creds,
            budget,
            http,
            proxied_budget: None,
        })
    }

    /// Opt in to sending to a [remote-proxied](crate::egress::is_remote_proxied_model) model (an Ollama `:cloud` model) through this Device or Home
    /// provider. Without it every such request is refused with [`ProviderError::EgressRefused`] before anything is sent.
    ///
    /// The opt-in **must come with a spend `budget`**: a call to a proxied model is paid for by a third party like any other remote call, so
    /// it reserves from `budget.ledger` before it is sent and settles from the reply's usage afterwards, exactly as a [`Locality::Saas`]
    /// provider's call does. The prices are validated the way [`OpenAiCompatAdapter::new`] validates a remote provider's (text needs an
    /// input and an output rate; embeddings, when configured, need the input rate), and a zero rate is [`ConfigError::UnpricedProvider`].
    /// Calls to a local model on the same adapter are **not** charged to `budget` (they use the budget given to `new`, if any).
    ///
    /// This does **not** make the provider local: it is still reported as [`Locality::Saas`], so through
    /// [`crate::provider::run_chain`] the egress policy must also hold an explicit allow rule for it. Call this only when it does.
    ///
    /// On a provider that already leaves the home ([`Locality::Saas`], [`Locality::Unspecified`]) there is nothing to opt in to, and its own
    /// budget (required by `new`) meters every call; `budget` is then ignored.
    pub fn allow_remote_proxied_models(mut self, budget: Budget) -> Result<Self, ConfigError> {
        budget.validate(&self.info.kinds)?;
        if !self.cfg.locality.leaves_home() {
            self.proxied_budget = Some(budget);
        }
        Ok(self)
    }

    /// Where content sent to `model_id` through this provider goes: [`Locality::Saas`] for a remote-proxied model on a Device or Home
    /// server, the declared locality otherwise.
    pub fn model_locality(&self, model_id: &str) -> Locality {
        effective_locality(self.cfg.locality, model_id)
    }

    /// The budget that meters a call to `model_id`, or a refusal. A model whose content would leave the home through a provider declared
    /// local is refused ([`ProviderError::EgressRefused`]) unless the caller opted in, and then it is metered by the opt-in's budget, so
    /// every call whose computed locality leaves the home has one. Any other model uses the adapter's own budget, if it has one. Decided
    /// before anything is reserved or sent.
    fn budget_for(&self, model_id: &str) -> Result<Option<&Budget>, ProviderError> {
        if self.model_locality(model_id) != self.cfg.locality {
            return self
                .proxied_budget
                .as_ref()
                .map(Some)
                .ok_or(ProviderError::EgressRefused);
        }
        Ok(self.budget.as_ref())
    }

    /// The URL of an endpoint, derived from the base URL that was parsed and classified when the adapter was built: the scheme, host and
    /// port are the ones the locality check saw, and only the path is added. The base string is never parsed a second time.
    fn url(&self, path: &str) -> reqwest::Url {
        let mut u = self.base.clone();
        let full = format!("{}{}", u.path().trim_end_matches('/'), path);
        u.set_path(&full);
        u
    }

    fn auth(&self) -> Result<Option<String>, ProviderError> {
        match (&self.cfg.credential_name, &self.creds) {
            (Some(name), Some(c)) => c
                .get(name)
                .map(|s| Some(s.expose().to_string()))
                .map_err(|_| ProviderError::Auth),
            _ => Ok(None),
        }
    }

    fn transport(&self, e: reqwest::Error) -> ProviderError {
        if e.is_timeout() {
            ProviderError::Timeout
        } else if e.is_connect() && !self.cfg.locality.leaves_home() {
            // a local or household server that is not listening is "not available", not a network fault
            ProviderError::Unavailable
        } else {
            ProviderError::Network
        }
    }

    /// `GET /v1/models` as cards. Capacity facts are not in this endpoint, so they stay unknown. `today` is `YYYY-MM-DD`.
    /// Fails closed exactly like [`OpenAiCompatAdapter::list_models`].
    pub async fn discover_models(&self, today: &str) -> Result<Vec<ModelCard>, ProviderError> {
        Ok(self
            .list_models()
            .await?
            .into_iter()
            .map(|id| ModelCard {
                provider_id: self.cfg.provider_id.clone(),
                model_id: id,
                kinds: self.info.kinds.clone(),
                max_input_tokens: None,
                max_output_tokens: None,
                retires_at: None,
                image_input: Cap::Unknown,
                structured_outputs: Cap::Unknown,
                tool_use: Cap::Unknown,
                source: CardSource::Probed {
                    on: today.to_string(),
                },
            })
            .collect())
    }

    /// The model ids the server lists at `GET /v1/models` (`{"data": [{"id": ..}, ..]}`), in the server's order.
    ///
    /// The request goes through the same client as a call, so it gets the same guarantees: no redirect is followed (a 3xx is an error),
    /// a Device or Home provider bypasses any proxy in the environment and its host name must resolve inside its locality. The reply
    /// is **bounded** ([`MAX_LISTING_BYTES`], [`MAX_LISTED_MODELS`], [`MAX_MODEL_ID_BYTES`]) and **fails closed**: a body that is too
    /// large, is not JSON, or has any entry without a plain, non-empty string id is `ProviderError::Other`, never a partial list.
    pub async fn list_models(&self) -> Result<Vec<String>, ProviderError> {
        let body = self.get_listing("/v1/models").await?;
        model_ids(&body, "data", "id")
    }

    /// [`OpenAiCompatAdapter::list_models`], each id with where content sent to it goes ([`OpenAiCompatAdapter::model_locality`]): a
    /// remote-proxied model on a local server is [`Locality::Saas`], not the server's locality.
    pub async fn list_models_with_locality(
        &self,
    ) -> Result<Vec<(String, Locality)>, ProviderError> {
        Ok(self.with_locality(self.list_models().await?))
    }

    /// [`OpenAiCompatAdapter::list_ollama_models`], each id with where content sent to it goes.
    pub async fn list_ollama_models_with_locality(
        &self,
    ) -> Result<Vec<(String, Locality)>, ProviderError> {
        Ok(self.with_locality(self.list_ollama_models().await?))
    }

    /// [`OpenAiCompatAdapter::discover_models`], each card with where content sent to its model goes.
    pub async fn discover_models_with_locality(
        &self,
        today: &str,
    ) -> Result<Vec<(ModelCard, Locality)>, ProviderError> {
        Ok(self
            .discover_models(today)
            .await?
            .into_iter()
            .map(|c| {
                let l = self.model_locality(&c.model_id);
                (c, l)
            })
            .collect())
    }

    fn with_locality(&self, ids: Vec<String>) -> Vec<(String, Locality)> {
        ids.into_iter()
            .map(|id| {
                let l = self.model_locality(&id);
                (id, l)
            })
            .collect()
    }

    /// The models an Ollama server has pulled, from its native `GET /api/tags` (`{"models": [{"name": ..}, ..]}`). Same transport rules
    /// and the same bounds as [`OpenAiCompatAdapter::list_models`].
    pub async fn list_ollama_models(&self) -> Result<Vec<String>, ProviderError> {
        let body = self.get_listing("/api/tags").await?;
        model_ids(&body, "models", "name")
    }

    /// GET a model listing and parse it, reading at most [`MAX_LISTING_BYTES`] of the reply.
    async fn get_listing(&self, path: &str) -> Result<Value, ProviderError> {
        let mut rb = self.http.get(self.url(path));
        if let Some(k) = self.auth()? {
            rb = rb.bearer_auth(k);
        }
        let resp = rb.send().await.map_err(|e| self.transport(e))?;
        let status = resp.status().as_u16();
        let retry = retry_after(resp.headers());
        let read = read_capped(resp, MAX_LISTING_BYTES).await;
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
            .map_err(|e| self.transport(e))?
            .ok_or(ProviderError::Other)?;
        serde_json::from_slice(&bytes).map_err(|_| ProviderError::Other)
    }

    /// Is the server answering? (`GET /v1/models`)
    pub async fn health(&self) -> bool {
        self.discover_models("").await.is_ok()
    }

    /// Add the request fields that [`OpenAiCompatConfig::reasoning`] calls for.
    fn apply_reasoning(&self, body: &mut Value) {
        if self.cfg.reasoning == Reasoning::Off {
            body["chat_template_kwargs"] = json!({"enable_thinking": false});
        }
    }

    /// Send one prompt that fills about 90% of the declared context (less a short reply) and report whether the server read all of it.
    /// Run it once after the server starts, as the warm-up: it shows whether the declared context survives a full prompt, which a
    /// health check and short prompts do not (a server can load, answer short prompts, and then run out of memory on the first long
    /// one, because memory for a long prompt is allocated when it arrives).
    ///
    /// The adapter has no tokenizer, so the probe **calibrates first**: it sends two small filler prompts (about 1 KB and 4 KB) and takes
    /// the bytes per token from the *difference* in the prompt lengths the server reports, which cancels the chat template's fixed
    /// overhead (clamped to 1.5 to 8 bytes per token, so no prompt is ever larger than 8 bytes per declared token). It then sends **one**
    /// full-size prompt sized from that, and that prompt gives the verdict: a read of at least 85% of the target is
    /// [`ProbeVerdict::Fits`]; a refusal as too long is [`ProviderError::ContextOverflow`] (after one retry, shorter, in case the
    /// tokenizer is denser on the long text than on the small samples); a short read is [`ProbeVerdict::Cut`]; any other error is
    /// [`ProbeVerdict::Failed`]. So a typical server reads two small prompts and one full one (at most [`PROBE_ATTEMPTS`] prompts are
    /// sent, and at most two of them full-size), where sizing from a guess needed a second full read. If calibration cannot be done (the
    /// server reports no counts, the two counts do not differ, or the declared context is too small to hold the larger sample) the
    /// probe falls back to a starting estimate of 5 bytes per token, and then a short read can also mean the estimate was off.
    ///
    /// Every prompt is filler text with a unique first line, so a server's prefix cache cannot answer it from memory (and the llama.cpp
    /// server is also asked not to cache it). On slow hardware the one full read still takes a minute or more. Nothing is charged: it is
    /// refused ([`ProbeVerdict::NotProbed`]) for a third-party provider and for a model a local server only proxies to one, and without
    /// a declared context there is nothing to probe. The calibrated design is tested against fake servers, and was run once against a real
    /// llama.cpp server (a working layout: `Fits`; a layout that ran out of graphics memory on a full prompt: `Failed`); a server that
    /// cuts above its real context (Ollama) was tested against the fake server only.
    pub async fn probe_context(&self) -> ContextProbe {
        let mut probe = ContextProbe {
            context_tokens: self.cfg.context_tokens.filter(|c| *c > 0),
            target_tokens: 0,
            prompt_tokens: None,
            attempts: 0,
            seconds: None,
            verdict: ProbeVerdict::NotProbed(NotProbedReason::NoDeclaredContext),
        };
        let Some(ctx) = probe.context_tokens else {
            return probe;
        };
        if ctx > PROBE_MAX_CONTEXT {
            probe.verdict = ProbeVerdict::NotProbed(NotProbedReason::ContextTooLarge);
            return probe;
        }
        // Anything whose content would leave the home is never probed: a Saas or Unspecified provider, and a model a local server only
        // proxies to a remote service, whether or not the caller opted in to sending to it.
        if self.model_locality(&self.cfg.model).leaves_home() {
            probe.verdict = ProbeVerdict::NotProbed(NotProbedReason::LeavesHome);
            return probe;
        }
        probe.target_tokens = ((f64::from(ctx) * PROBE_FILL) as u64)
            .saturating_sub(u64::from(PROBE_REPLY_TOKENS) + 64);
        if probe.target_tokens < 64 {
            probe.verdict = ProbeVerdict::NotProbed(NotProbedReason::ContextTooSmall);
            return probe;
        }
        let target = probe.target_tokens as f64;

        // Calibrate: two small prompts, bytes per token from the difference of their reported lengths. The larger sample must fit the
        // declared context even at the densest tokenizer the clamp allows (about 2,700 tokens), or calibration is skipped.
        let mut raw_bytes_per_token = PROBE_START_BYTES_PER_TOKEN;
        let densest_sample_tokens =
            (PROBE_CALIBRATION_LARGE as f64 / PROBE_MIN_BYTES_PER_TOKEN) as u64;
        if densest_sample_tokens + u64::from(PROBE_REPLY_TOKENS) + 64 <= u64::from(ctx) {
            let mut points: Vec<(usize, u64)> = Vec::with_capacity(2);
            for filler_bytes in [PROBE_CALIBRATION_SMALL, PROBE_CALIBRATION_LARGE] {
                probe.attempts += 1;
                match self.probe_prompt(filler_bytes, probe.attempts).await {
                    // a count of 0 or none cannot calibrate; stop sending samples
                    Ok(r) => match r.prompt_tokens.filter(|t| *t > 0) {
                        Some(t) => points.push((r.content_len, t)),
                        None => break,
                    },
                    // A prompt far inside the declared context was refused or failed: the server is down, or its real context is tiny.
                    // A full-size prompt would only say the same, after a long read.
                    Err(e) => {
                        probe.verdict = ProbeVerdict::Failed(e);
                        return probe;
                    }
                }
            }
            if let [(len_a, tok_a), (len_b, tok_b)] = points[..] {
                if tok_b > tok_a && len_b > len_a {
                    raw_bytes_per_token = (len_b - len_a) as f64 / (tok_b - tok_a) as f64;
                }
            }
        }
        // the filler's true density may be outside the bounds; the prompt is sized within them
        let bytes_per_token =
            raw_bytes_per_token.clamp(PROBE_MIN_BYTES_PER_TOKEN, PROBE_MAX_BYTES_PER_TOKEN);

        // The full-size prompt. One refusal as too long may be retried once, shorter (the long text can be denser than the samples).
        let mut filler_bytes = (target * bytes_per_token) as usize;
        let mut overflowed = false;
        loop {
            probe.attempts += 1;
            match self.probe_prompt(filler_bytes, probe.attempts).await {
                Ok(r) => {
                    probe.seconds = Some(r.seconds);
                    probe.prompt_tokens = r.prompt_tokens;
                    let Some(read) = r.prompt_tokens.filter(|t| *t > 0) else {
                        probe.verdict = ProbeVerdict::Unmeasured;
                        return probe;
                    };
                    probe.verdict = if read as f64 >= PROBE_ENOUGH * target {
                        ProbeVerdict::Fits
                    } else if overflowed {
                        // refused a longer prompt, read this shorter one short of the target: the real context is smaller than declared
                        ProbeVerdict::Failed(ProviderError::ContextOverflow)
                    } else if raw_bytes_per_token > PROBE_MAX_BYTES_PER_TOKEN
                        && read as f64
                            >= PROBE_ENOUGH * (r.content_len as f64 / raw_bytes_per_token)
                    {
                        // read in full, but the filler is so sparse for this tokenizer that the 8-bytes-per-token bound could not
                        // reach the target: the probe cannot say, and nothing was cut
                        ProbeVerdict::Unmeasured
                    } else {
                        ProbeVerdict::Cut
                    };
                    return probe;
                }
                Err(ProviderError::ContextOverflow) if !overflowed => {
                    overflowed = true;
                    let shorter = ((filler_bytes as f64 * PROBE_RETRY_SHRINK) as usize)
                        .max((target * PROBE_MIN_BYTES_PER_TOKEN) as usize);
                    if shorter >= filler_bytes {
                        probe.verdict = ProbeVerdict::Failed(ProviderError::ContextOverflow);
                        return probe;
                    }
                    filler_bytes = shorter;
                }
                Err(e) => {
                    probe.verdict = ProbeVerdict::Failed(e);
                    return probe;
                }
            }
        }
    }

    /// Send one probe prompt of about `filler_bytes` bytes of filler under a unique first line, and report how long the prompt was
    /// (in bytes), the prompt length the server reported, and how long the request took. `seq` varies the filler between prompts.
    async fn probe_prompt(
        &self,
        filler_bytes: usize,
        seq: u32,
    ) -> Result<ProbeReply, ProviderError> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let prompt = format!(
            "Context probe {nonce}.\n{}\n\nReply with the single word OK.",
            probe_filler(filler_bytes, nonce as u64 ^ u64::from(seq))
        );
        let content_len = prompt.len();
        let mut body = json!({
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": PROBE_REPLY_TOKENS,
            "temperature": 0.0,
            "stream": false,
            "cache_prompt": false,
        });
        self.apply_reasoning(&mut body);
        let started = std::time::Instant::now();
        let (_, resp, _) = self
            .post("/v1/chat/completions", &body)
            .await
            .map_err(|f| f.err)?;
        Ok(ProbeReply {
            content_len,
            prompt_tokens: resp["usage"]["prompt_tokens"].as_u64(),
            seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// POST and parse. On failure the error says whether the request may have reached the vendor (`maybe_billed`): a connection that was
    /// never made, or a refusal to even build the request, cannot have been.
    async fn post(&self, path: &str, body: &Value) -> Result<(u64, Value, u64), PostFailure> {
        let not_sent = |err| PostFailure {
            err,
            maybe_billed: false,
        };
        let bytes = serde_json::to_vec(body).map_err(|_| not_sent(ProviderError::Other))?;
        let sent = bytes.len() as u64;
        let mut rb = self
            .http
            .post(self.url(path))
            .header("content-type", "application/json")
            .body(bytes);
        if let Some(k) = self.auth().map_err(not_sent)? {
            rb = rb.bearer_auth(k);
        }
        let transport_failure = |e: reqwest::Error| PostFailure {
            maybe_billed: super::may_have_been_billed(&e),
            err: self.transport(e),
        };
        let resp = rb.send().await.map_err(transport_failure)?;
        let status = resp.status().as_u16();
        let retry = retry_after(resp.headers());
        // never more than the cap in memory, announced length or not
        let read = read_capped(resp, MAX_RESPONSE_BYTES).await;
        if status != 200 {
            // an error status is not billed, except the few a gateway uses when it gave up on a call the vendor may have finished; an
            // oversized error body, or one that breaks while it is read, is not read: the status alone classifies it and decides the
            // charge (only a 200 whose body breaks is charged as possibly billed)
            let parsed = read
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
        // a 200 was answered, so it may have been billed; one that is too large, not JSON or not an object is not an answer
        let invalid = PostFailure {
            err: ProviderError::InvalidResponse,
            maybe_billed: true,
        };
        let Some(bytes) = bytes else {
            return Err(invalid);
        };
        match serde_json::from_slice::<Value>(&bytes) {
            Ok(v) if v.is_object() => Ok((sent, v, bytes.len() as u64)),
            _ => Err(invalid),
        }
    }

    async fn chat(
        &self,
        p: &crate::types::InferenceParams,
    ) -> Result<ProviderReply, ProviderError> {
        let budget = self.budget_for(&self.cfg.model)?;
        let max_tokens = if p.max_tokens == 0 {
            self.cfg.default_max_tokens
        } else {
            p.max_tokens
        };
        // A prompt that cannot fit is refused before anything is reserved or sent.
        let context = self.cfg.context_tokens.filter(|c| *c > 0);
        if let Some(ctx) = context {
            if exceeds_any_honest_context(p.prompt.len() as u64, ctx) {
                return Err(ProviderError::ContextOverflow);
            }
        }
        let reservation = match budget {
            Some(b) => Some(
                b.ledger.reserve(
                    b.pricing
                        .worst_case(p.prompt.len() as u64 / 3 + 1, u64::from(max_tokens)),
                )?,
            ),
            None => None,
        };
        let mut body = json!({
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": p.prompt}],
            "max_tokens": max_tokens,
            "temperature": p.temperature,
            "stream": false,
        });
        self.apply_reasoning(&mut body);
        let (sent, resp, received) = match self.post("/v1/chat/completions", &body).await {
            Ok(r) => r,
            Err(f) => {
                if let (Some(b), Some(r)) = (budget, reservation) {
                    if f.maybe_billed {
                        b.ledger.settle_reserved(r);
                    } else {
                        b.ledger.release(r);
                    }
                }
                return Err(f.err);
            }
        };
        let usage = Usage {
            input_tokens: resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
            output_tokens: resp["usage"]["completion_tokens"].as_u64().unwrap_or(0),
            ..Usage::default()
        };
        if let (Some(b), Some(r)) = (budget, reservation) {
            if resp["usage"]["prompt_tokens"].is_u64()
                && resp["usage"]["completion_tokens"].is_u64()
            {
                b.ledger.settle(r, b.pricing.cost(&usage));
            } else {
                // no usage in a billed reply: charge the worst case, never zero
                b.ledger.settle_reserved(r);
            }
        }
        // A server that cuts an over-long prompt and answers anyway (Ollama) reports the CUT length, and one that shifts its window
        // while generating reports counts that do not fit. Refuse, after any spend is settled above. Missing counts never refuse.
        if let Some(ctx) = context {
            let prompt_tokens = resp["usage"]["prompt_tokens"].as_u64();
            let completion_tokens = resp["usage"]["completion_tokens"].as_u64();
            if prompt_tokens.is_some_and(|t| looks_cut_to_half(t, ctx, p.prompt.len() as u64))
                || shifted_during_generation(prompt_tokens, completion_tokens, ctx)
            {
                return Err(ProviderError::ContextOverflow);
            }
        }
        let (finish, text) = chat_answer(&resp)?;
        // Reasoning that was switched off but came back anyway is refused, after any spend is settled above.
        // A refusal or a filter is a result that ends the chain; it is never turned into an error that would send the prompt on.
        let text = match self.cfg.reasoning {
            Reasoning::Off
                if !matches!(finish, FinishReason::Refusal | FinishReason::ContentFilter) =>
            {
                without_reasoning(&resp, text)?
            }
            _ => text,
        };
        let served = resp["model"]
            .as_str()
            .unwrap_or(&self.cfg.model)
            .to_string();
        let total_tokens = usage
            .input_tokens
            .saturating_add(usage.output_tokens)
            .min(u32::MAX as u64) as u32;
        Ok(ProviderReply {
            output: Output::Text(InferenceResponse {
                completion: text.to_string(),
                total_tokens,
                prompt_tokens: usage.input_tokens.min(u32::MAX as u64) as u32,
                completion_tokens: usage.output_tokens.min(u32::MAX as u64) as u32,
                inference_ms: 0,
                model_version: served.clone(),
                quantization: "n/a (server)".into(),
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
        let budget = self.budget_for(model)?;
        // a remote embedding call is paid for like a chat call: reserve first, refuse before sending if it does not fit
        let reservation = match budget {
            Some(b) => Some(b.ledger.reserve(b.embedding_worst_case(&p.inputs))?),
            None => None,
        };
        let posted = self
            .post(
                "/v1/embeddings",
                &json!({"model": model, "input": p.inputs}),
            )
            .await;
        let (sent, resp, received) = match posted {
            Ok(r) => r,
            Err(f) => {
                if let (Some(b), Some(r)) = (budget, reservation) {
                    if f.maybe_billed {
                        b.ledger.settle_reserved(r);
                    } else {
                        b.ledger.release(r);
                    }
                }
                return Err(f.err);
            }
        };
        // settle from the reply's usage when it has one, else at the reserved estimate
        if let (Some(b), Some(r)) = (budget, reservation) {
            match resp["usage"]["prompt_tokens"].as_u64() {
                Some(t) => b.ledger.settle(
                    r,
                    b.pricing.cost(&Usage {
                        input_tokens: t,
                        ..Usage::default()
                    }),
                ),
                None => b.ledger.settle_reserved(r),
            }
        }
        let mut vectors = embedding_vectors(&resp)?;
        if vectors.len() != p.inputs.len() || vectors.iter().any(Vec::is_empty) {
            return Err(ProviderError::InvalidResponse);
        }
        if p.normalize {
            for v in &mut vectors {
                super::normalize_in_place(v)?;
            }
        }
        let served = resp["model"].as_str().unwrap_or(model).to_string();
        let dimensions = vectors.first().map_or(0, Vec::len);
        Ok(ProviderReply {
            output: Output::Embeddings(EmbeddingResponse {
                vectors,
                dimensions,
                prompt_tokens: resp["usage"]["prompt_tokens"]
                    .as_u64()
                    .unwrap_or(0)
                    .min(u32::MAX as u64) as u32,
                inference_ms: 0,
                model_version: served.clone(),
                session_id: Default::default(),
                request_id: String::new(),
            }),
            finish: FinishReason::Stop,
            model_served: served,
            bytes_sent: sent,
            bytes_received: received,
        })
    }
}

/// The most prompts one [`OpenAiCompatAdapter::probe_context`] sends: two small calibration prompts, the full-size prompt, and one
/// shorter retry of it if the server refused it as too long. A typical server is sent three, of which one is full-size.
pub const PROBE_ATTEMPTS: u32 = 4;
/// The largest declared context the probe will fill (2,097,152 tokens; at most 8 bytes per token, a 16 MiB prompt).
pub const PROBE_MAX_CONTEXT: u32 = 2_097_152;
/// The share of the declared context the probe's prompt aims to fill.
const PROBE_FILL: f64 = 0.9;
/// The share of the probe's target that counts as "read it all" (the target is an estimate; the server's count is exact).
const PROBE_ENOUGH: f64 = 0.85;
/// The probe's reply: one word is enough to show the server answered.
const PROBE_REPLY_TOKENS: u32 = 8;
/// The filler's starting estimate: used only when calibration could not be done (no counts, equal counts, a context too small).
const PROBE_START_BYTES_PER_TOKEN: f64 = 5.0;
/// The two calibration prompts: about this many bytes of filler each.
const PROBE_CALIBRATION_SMALL: usize = 1024;
const PROBE_CALIBRATION_LARGE: usize = 4096;
/// A full-size prompt the server refused as too long is retried once at this share of its length.
const PROBE_RETRY_SHRINK: f64 = 0.8;
/// The bounds on the calibrated figure. The upper one is the 8 bytes per token that `chat` also treats as the most an honest prompt can
/// need, so a probe prompt is never larger than 8 x the declared context in bytes.
const PROBE_MIN_BYTES_PER_TOKEN: f64 = 1.5;
const PROBE_MAX_BYTES_PER_TOKEN: f64 = 8.0;

/// What one probe prompt came back with.
struct ProbeReply {
    /// The prompt's length in bytes.
    content_len: usize,
    /// The prompt length the server reported.
    prompt_tokens: Option<u64>,
    seconds: f64,
}

/// What [`OpenAiCompatAdapter::probe_context`] found.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ContextProbe {
    /// The declared context ([`OpenAiCompatConfig::context_tokens`]), if any.
    pub context_tokens: Option<u32>,
    /// The prompt length the probe aimed for: about 90% of the context, less the reply and the chat template. 0 if not probed.
    pub target_tokens: u64,
    /// The prompt length the server reported for the full-size prompt it answered (not the small calibration prompts). `None` if it
    /// answered none.
    pub prompt_tokens: Option<u64>,
    /// Prompts actually sent, calibration included: at most [`PROBE_ATTEMPTS`].
    pub attempts: u32,
    /// Wall-clock seconds of the full-size prompt it answered. `prompt_tokens / seconds` is a lower bound on the server's reading speed (it
    /// includes the network and the short reply).
    pub seconds: Option<f64>,
    pub verdict: ProbeVerdict,
}

/// The outcome of [`OpenAiCompatAdapter::probe_context`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProbeVerdict {
    /// The server read a prompt of at least 85% of the target (about 75% of the declared context) and answered. It shows the server
    /// takes a long prompt without failing; it does not show that its context is exactly the declared one (one up to about a quarter
    /// smaller can also pass).
    Fits,
    /// The server answered the full-size prompt, but reported far fewer prompt tokens than the calibration said it was sent: it cuts
    /// long prompts (Ollama does, when it runs with a smaller context than the one declared, and it can read prompts in full below that
    /// context). Fix the server's context; until then, answers to long prompts from it are not answers to what was asked. When
    /// calibration could not be done and the probe used its starting estimate, a prompt of unusually sparse filler can also read short.
    Cut,
    /// The server failed on a probe prompt. [`ProviderError::ContextOverflow`] means it refused a prompt the declared context should
    /// hold, also after one shorter retry, or read the shorter retry short (its real context is smaller). [`ProviderError::Network`] or [`ProviderError::Unavailable`] from a
    /// server that was up usually means it crashed on the prompt, most often out of memory: reduce what it keeps on the graphics card
    /// (cache, batch size, context) and probe again. [`ProviderError::Timeout`] means a full read took longer than
    /// [`OpenAiCompatConfig::timeout`] (slow hardware): raise the timeout for the probe, or expect long prompts to time out too.
    Failed(ProviderError),
    /// The server answered but the probe cannot tell whether it read a full prompt: it did not report a prompt length for it, or the
    /// filler is so sparse for this tokenizer (over 8 bytes per token) that the probe's size bound kept it short of the target.
    Unmeasured,
    /// Not probed, and why. Nothing was sent.
    NotProbed(NotProbedReason),
}

/// Why [`OpenAiCompatAdapter::probe_context`] sent nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NotProbedReason {
    /// [`OpenAiCompatConfig::context_tokens`] is not set: there is no claim to check.
    NoDeclaredContext,
    /// The content would leave the home: a Saas or Unspecified provider, or a model a local server only proxies to a remote service
    /// (even after [`OpenAiCompatAdapter::allow_remote_proxied_models`]). The probe would send filler to a third party.
    LeavesHome,
    /// The declared context is too small for a meaningful probe (under about 150 tokens).
    ContextTooSmall,
    /// The declared context is larger than [`PROBE_MAX_CONTEXT`], almost certainly a mistake; the probe would build a prompt of many
    /// megabytes.
    ContextTooLarge,
}

/// `text` with any reasoning removed, or [`ProviderError::ReasoningNotOff`] if the reply reasoned. Used when reasoning was switched off.
fn without_reasoning(resp: &Value, text: String) -> Result<String, ProviderError> {
    let message = &resp["choices"][0]["message"];
    for field in ["reasoning_content", "reasoning"] {
        match message.get(field) {
            None | Some(Value::Null) => {}
            Some(Value::String(s)) if s.trim().is_empty() => {}
            Some(Value::Array(a)) if a.is_empty() => {}
            Some(Value::Object(o)) if o.is_empty() => {}
            Some(Value::Bool(false)) => {}
            Some(_) => return Err(ProviderError::ReasoningNotOff),
        }
    }
    let Some(rest) = text.trim_start().strip_prefix("<think>") else {
        // A template that opens the block itself (in the prompt) leaves only the closing tag in the reply: reasoning, a line holding
        // just `</think>`, then the answer. An answer that merely mentions the tag (inline, or after an opening tag) is not that.
        if closes_unopened_think_block(&text) {
            return Err(ProviderError::ReasoningNotOff);
        }
        return Ok(text);
    };
    match rest.find("</think>") {
        // an empty block is what some templates emit when thinking is off: drop it, keep the answer
        Some(end) if rest[..end].trim().is_empty() => {
            Ok(rest[end + "</think>".len()..].trim_start().to_string())
        }
        // a block with reasoning in it, or one that never closed (the reply ran out while reasoning)
        _ => Err(ProviderError::ReasoningNotOff),
    }
}

/// Does `text` hold a line that is only `</think>`, with no `<think>` anywhere before it? (Reasoning whose opening tag was in the
/// prompt.)
fn closes_unopened_think_block(text: &str) -> bool {
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        if line.trim() == "</think>" {
            return !text[..offset].contains("<think>");
        }
        offset += line.len();
    }
    false
}

/// About `bytes` bytes of plain English words (all ASCII), varied by `seed` so two probes never send the same text.
fn probe_filler(bytes: usize, seed: u64) -> String {
    const WORDS: [&str; 32] = [
        "garden", "window", "river", "paper", "morning", "station", "letter", "harbor", "kitchen",
        "forest", "silver", "market", "winter", "candle", "bridge", "pocket", "meadow", "ladder",
        "orange", "basket", "thunder", "pillow", "marble", "lantern", "canyon", "feather",
        "button", "valley", "copper", "ribbon", "shadow", "island",
    ];
    let mut out = String::with_capacity(bytes + 16);
    let mut x = seed | 1;
    while out.len() < bytes {
        // xorshift64: cheap, deterministic, good enough to vary the words
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.push_str(WORDS[(x % WORDS.len() as u64) as usize]);
        out.push_str(if x.is_multiple_of(13) { ". " } else { " " });
    }
    out.truncate(bytes);
    out
}

/// What a chat completion reply says: how it finished and its text. **Fails closed** ([`ProviderError::InvalidResponse`]) on anything
/// that is not the documented shape: `choices` missing, not an array or empty; the first choice or its `message` not an object; a
/// `finish_reason` or `refusal` present but not a string; or `content` that is not a string. The one exception is a `content_filter`
/// finish, whose content may be `null`: the filter is the result (it ends the chain), and its text is empty because there is none.
fn chat_answer(resp: &Value) -> Result<(FinishReason, String), ProviderError> {
    let bad = ProviderError::InvalidResponse;
    let choice = resp
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .filter(|c| c.is_object())
        .ok_or(bad.clone())?;
    let message = choice
        .get("message")
        .filter(|m| m.is_object())
        .ok_or(bad.clone())?;
    let finish_reason = match choice.get("finish_reason") {
        None | Some(Value::Null) => "stop",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(bad),
    };
    match message.get("refusal") {
        None | Some(Value::Null) => {}
        Some(Value::String(r)) if !r.is_empty() => return Ok((FinishReason::Refusal, r.clone())),
        Some(Value::String(_)) => {}
        Some(_) => return Err(bad),
    }
    let finish = match finish_reason {
        "length" => FinishReason::Length,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        _ => FinishReason::Stop,
    };
    match message.get("content") {
        Some(Value::String(t)) => Ok((finish, t.clone())),
        None | Some(Value::Null) if finish == FinishReason::ContentFilter => {
            Ok((finish, String::new()))
        }
        _ => Err(bad),
    }
}

/// The vectors of an embeddings reply (`{"data": [{"embedding": [f, ..]}, ..]}`). **Fails closed** ([`ProviderError::InvalidResponse`])
/// on a missing or non-array `data`, an entry without an `embedding` array, or any element that is not a finite number: a vector is never
/// silently shortened.
fn embedding_vectors(resp: &Value) -> Result<Vec<Vec<f32>>, ProviderError> {
    resp.get("data")
        .and_then(Value::as_array)
        .ok_or(ProviderError::InvalidResponse)?
        .iter()
        .map(|d| super::finite_f32_vector(d.get("embedding").unwrap_or(&Value::Null)))
        .collect()
}

/// The most of a model listing that is read. A large Ollama `/api/tags` entry is well under 1 KB, so this is room for about a thousand
/// models; anything bigger is not a listing this adapter trusts.
pub const MAX_LISTING_BYTES: usize = 1 << 20;
/// The most entries a model listing may have.
pub const MAX_LISTED_MODELS: usize = 4096;
/// The longest model id accepted from a listing.
pub const MAX_MODEL_ID_BYTES: usize = 256;

/// The ids in `body[list][*][field]`. Fails closed: a missing or non-array list, too many entries, or any entry whose id is not a non-empty
/// string of at most [`MAX_MODEL_ID_BYTES`] without control characters makes the whole listing `ProviderError::Other`.
fn model_ids(body: &Value, list: &str, field: &str) -> Result<Vec<String>, ProviderError> {
    let entries = body[list].as_array().ok_or(ProviderError::Other)?;
    if entries.len() > MAX_LISTED_MODELS {
        return Err(ProviderError::Other);
    }
    entries
        .iter()
        .map(|m| match m[field].as_str() {
            Some(id)
                if !id.is_empty()
                    && id.len() <= MAX_MODEL_ID_BYTES
                    && !id.chars().any(char::is_control) =>
            {
                Ok(id.to_string())
            }
            _ => Err(ProviderError::Other),
        })
        .collect()
}

fn retry_after(h: &reqwest::header::HeaderMap) -> Option<u32> {
    h.get("retry-after")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse().ok())
}

/// Map an error response to a class. The body is read only to tell a missing model and a context overflow apart; it is never kept.
pub(crate) fn classify(status: u16, retry_after: Option<u32>, body: &Value) -> ProviderError {
    let message = body["error"]["message"]
        .as_str()
        .or_else(|| body["error"].as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match status {
        400 if message.contains("context")
            || message.contains("too long")
            || message.contains("maximum") =>
        {
            ProviderError::ContextOverflow
        }
        401 | 403 => ProviderError::Auth,
        402 => ProviderError::BudgetExceeded,
        404 if message.contains("model") => ProviderError::ModelNotFound,
        413 => ProviderError::ContextOverflow,
        429 => ProviderError::RateLimited {
            retry_after_s: retry_after,
        },
        503 | 529 => ProviderError::Overloaded,
        504 => ProviderError::Timeout,
        500..=599 => ProviderError::Unavailable,
        _ => ProviderError::Other,
    }
}

#[async_trait]
impl ProviderAdapter for OpenAiCompatAdapter {
    fn info(&self) -> &ProviderInfo {
        &self.info
    }
    fn model_id(&self) -> &str {
        &self.cfg.model
    }
    async fn call(&self, req: &Request) -> Result<ProviderReply, ProviderError> {
        match req {
            Request::Text(p) => self.chat(p).await,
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
    use crate::model_card::ModelCard;
    use crate::provider::{run_chain, ChainConfig};
    use crate::types::InferenceParams;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn cfg(server: &MockServer) -> OpenAiCompatConfig {
        let mut c = OpenAiCompatConfig::ollama("test-model");
        c.base_url = server.uri(); // wiremock binds 127.0.0.1
        c
    }
    fn text(prompt: &str) -> Request {
        Request::Text(InferenceParams {
            model_id: "m".into(),
            prompt: prompt.into(),
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 50,
            session_id: None,
            preferred_quantization: None,
            request_id: None,
        })
    }
    fn chat_ok(content: &str, finish: &str) -> Value {
        json!({"id":"c1","model":"test-model:served","choices":[{"index":0,"message":{"role":"assistant","content":content},"finish_reason":finish}],
               "usage":{"prompt_tokens":7,"completion_tokens":3}})
    }
    async fn serve(s: &MockServer, status: u16, body: Value) {
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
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

    fn chat_reporting(prompt_tokens: u64) -> Value {
        chat_reporting_both(prompt_tokens, 3)
    }
    fn chat_reporting_both(prompt_tokens: u64, completion_tokens: u64) -> Value {
        json!({"id":"c1","model":"test-model:served","choices":[{"index":0,"message":{"role":"assistant","content":"an answer"},"finish_reason":"stop"}],
               "usage":{"prompt_tokens":prompt_tokens,"completion_tokens":completion_tokens}})
    }

    /// English-like prose of about `bytes` bytes (about 4 to 5 bytes per token).
    fn prose(bytes: usize) -> String {
        let sentence = "The household notes were filed under their own heading. ";
        sentence
            .repeat(bytes / sentence.len() + 1)
            .chars()
            .take(bytes)
            .collect()
    }
    /// A JSON document of `bytes` bytes: about 3 bytes per token.
    fn json_doc(bytes: usize) -> String {
        let row = r#"{"id":1234,"kind":"entry","tags":["a","b"],"ok":true},"#;
        format!("[{}]", row.repeat(bytes / row.len() + 1))
            .chars()
            .take(bytes)
            .collect()
    }
    /// Chinese text of `chars` characters: 3 bytes each in UTF-8, about 2 to 3 bytes per token.
    fn cjk(chars: usize) -> String {
        "家庭记录按各自的标题归档。"
            .chars()
            .cycle()
            .take(chars)
            .collect()
    }

    /// An adapter against `s` declaring `ctx`, and what it answered to `prompt`.
    async fn answer(
        s: &MockServer,
        ctx: Option<u32>,
        prompt: &str,
    ) -> Result<ProviderReply, ProviderError> {
        let mut c = cfg(s);
        c.context_tokens = ctx;
        // `no_proxy`: a proxy in the environment must not stand between the test and its loopback mock
        OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy())
            .unwrap()
            .call(&text(prompt))
            .await
    }
    async fn answering(reply: Value) -> MockServer {
        let s = MockServer::start().await;
        serve(&s, 200, reply).await;
        s
    }

    #[test]
    fn the_fixtures_have_the_byte_lengths_the_tests_say_they_have() {
        for n in [1usize, 12_000, 16_400, 32_769, 184_000] {
            assert_eq!(prose(n).len(), n);
            assert_eq!(json_doc(n).len(), n);
        }
        assert_eq!(cjk(5000).len(), 15_000);
    }

    // ---- the decisions, as plain functions ----

    #[test]
    fn the_window_around_half_the_context_is_exactly_16_tokens_wide_at_every_context_size() {
        let huge = 100_000_000;
        for ctx in [1024u32, 2048, 4096, 4097, 8192, 32_768, 131_072] {
            let half = u64::from(ctx) / 2;
            for off in 0..=16u64 {
                assert!(
                    looks_cut_to_half(half + off, ctx, huge),
                    "ctx {ctx}: half + {off}"
                );
                assert!(
                    looks_cut_to_half(half - off, ctx, huge),
                    "ctx {ctx}: half - {off}"
                );
            }
            assert!(!looks_cut_to_half(half + 17, ctx, huge), "ctx {ctx}: +17");
            assert!(!looks_cut_to_half(half - 17, ctx, huge), "ctx {ctx}: -17");
        }
    }

    #[test]
    fn a_reported_length_under_256_is_never_a_cut() {
        // the floor binds only where the window reaches below it: contexts of about 512 and under
        for (ctx, reported, want) in [
            (510u32, 255u64, false), // in the window, under the floor
            (510, 256, true),
            (500, 250, false),
            (500, 256, true),
            (512, 256, true),
            (256, 128, false),
            (64, 32, false),
        ] {
            assert_eq!(
                looks_cut_to_half(reported, ctx, 1_000_000),
                want,
                "ctx {ctx}, reported {reported}"
            );
        }
    }

    #[test]
    fn the_prompt_must_be_longer_than_8_bytes_per_reported_token() {
        // 2,050 reported: 16,400 bytes is the most an honest 2,050-token prompt can have at 8 per token
        assert!(!looks_cut_to_half(2050, 4096, 16_400));
        assert!(!looks_cut_to_half(2050, 4096, 16_407));
        assert!(looks_cut_to_half(2050, 4096, 16_408));
        assert!(!looks_cut_to_half(2050, 4096, 0));
    }

    #[test]
    fn a_prompt_of_over_8_bytes_per_context_token_is_over_the_context() {
        assert!(!exceeds_any_honest_context(32_768, 4096));
        assert!(exceeds_any_honest_context(32_769, 4096));
        assert!(!exceeds_any_honest_context(0, 4096));
        assert!(exceeds_any_honest_context(17, 2));
    }

    #[test]
    fn counts_that_cannot_both_fit_the_context_mean_the_window_shifted() {
        assert!(!shifted_during_generation(Some(3000), Some(1096), 4096));
        assert!(!shifted_during_generation(Some(3000), Some(1112), 4096)); // exactly 16 over
        assert!(shifted_during_generation(Some(3000), Some(1113), 4096));
        assert!(!shifted_during_generation(None, Some(9999), 4096));
        assert!(!shifted_during_generation(Some(9999), None, 4096));
        assert!(!shifted_during_generation(None, None, 4096));
        assert!(shifted_during_generation(
            Some(u64::MAX),
            Some(u64::MAX),
            4096
        ));
    }

    // ---- the guard against a prompt cut to half the context ----

    /// An honest prompt whose real length happens to be about half the context must still be answered: it is short in bytes, so it could
    /// honestly have been that many tokens.
    #[tokio::test]
    async fn an_honest_prompt_that_is_about_half_the_context_is_an_answer() {
        let s = answering(chat_reporting(2050)).await;
        let honest = "word ".repeat(1600); // 8,000 bytes: could well be 2,050 tokens
        let r = answer(&s, Some(4096), &honest)
            .await
            .expect("an honest prompt was refused");
        assert_eq!(out(&r), "an answer");
        // even a dense one: 16,400 bytes is 8 bytes for every one of 2,050 tokens
        assert!(answer(&s, Some(4096), &prose(16_400)).await.is_ok());
    }

    /// Ollama keeps about half the context of an over-long prompt, answers normally (finish "stop") and reports the CUT prompt length:
    /// 2,050 for a 4,096 context, on every platform and version tried (2026-11-21). The locked rule is that overflow is a hard error.
    #[tokio::test]
    async fn a_prose_prompt_cut_to_about_half_the_declared_context_is_an_overflow_not_an_answer() {
        // 20 KB of prose is about 4,400 tokens, over a 4,096 context
        for reported in [2032u64, 2040, 2048, 2050, 2060, 2064] {
            let s = answering(chat_reporting(reported)).await;
            let got = answer(&s, Some(4096), &prose(20_000)).await;
            assert!(
                matches!(got, Err(ProviderError::ContextOverflow)),
                "{reported} prompt tokens against a 4096 context must be refused, got {got:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_long_prompt_reporting_a_length_just_outside_the_window_is_an_answer() {
        for reported in [2031u64, 2065, 255, 4096] {
            let s = answering(chat_reporting(reported)).await;
            assert!(
                answer(&s, Some(4096), &prose(20_000)).await.is_ok(),
                "{reported}"
            );
        }
    }

    #[tokio::test]
    async fn the_guard_follows_the_declared_context_size() {
        // (context, the cut length Ollama reports, a prompt of about 1.4 contexts of prose)
        for (ctx, cut, bytes) in [
            (2048u32, 1026u64, 11_500usize),
            (4096, 2050, 23_000),
            (8192, 4098, 46_000),
            (32_768, 16_386, 184_000),
        ] {
            let s = answering(chat_reporting(cut)).await;
            let got = answer(&s, Some(ctx), &prose(bytes)).await;
            assert!(
                matches!(got, Err(ProviderError::ContextOverflow)),
                "ctx {ctx}: {got:?}"
            );
            // the same report against a different declared context is not a cut
            assert!(answer(&s, Some(ctx * 2 + 4096), &prose(bytes))
                .await
                .is_ok());
        }
    }

    #[tokio::test]
    async fn ordinary_prompt_lengths_are_answers_even_with_a_declared_context() {
        for reported in [7u64, 300, 511, 1500, 1900, 2100, 2500, 3900, 4096] {
            let s = answering(chat_reporting(reported)).await;
            let r = answer(&s, Some(4096), "hi")
                .await
                .unwrap_or_else(|e| panic!("{reported} tokens was refused: {e:?}"));
            assert_eq!(out(&r), "an answer");
        }
    }

    /// The limit, stated as tests: a cut prompt that is not very long in bytes looks exactly like an honest prompt of about half the context,
    /// so it is answered. Code and JSON (about 3 bytes per token) and CJK (about 2 to 3) between one and two contexts long fall here.
    /// If someone makes the guard catch these, they must show an honest prompt is still answered: both are the same `(2050, bytes)`.
    #[tokio::test]
    async fn known_miss_dense_prompts_cut_to_half_are_not_recognised() {
        let s = answering(chat_reporting(2050)).await;
        // JSON of 12,000 bytes is about 4,000 tokens: right at the context, and cut
        assert!(answer(&s, Some(4096), &json_doc(12_000)).await.is_ok());
        // 16,000 bytes of JSON is about 5,300 tokens (1.3x the context), cut to 2,050, still under the 16.4 KB line
        assert!(answer(&s, Some(4096), &json_doc(16_000)).await.is_ok());
        // 5,000 Chinese characters: 15,000 bytes, about 5,000 to 7,500 tokens
        assert!(answer(&s, Some(4096), &cjk(5000)).await.is_ok());
        // an honest 2,050-token prompt of the same shape is, of course, an answer too
        assert!(answer(&s, Some(4096), &json_doc(6_000)).await.is_ok());
    }

    /// The same kinds of prompt are caught once they are long enough in bytes to be too long for 2,050 tokens at 8 bytes per token.
    #[tokio::test]
    async fn dense_prompts_far_over_the_context_are_refused() {
        let s = answering(chat_reporting(2050)).await;
        for (what, prompt) in [
            ("json 24 KB (about 8,000 tokens)", json_doc(24_000)),
            ("cjk 7,000 characters (21 KB)", cjk(7000)),
        ] {
            let got = answer(&s, Some(4096), &prompt).await;
            assert!(
                matches!(got, Err(ProviderError::ContextOverflow)),
                "{what}: {got:?}"
            );
        }
    }

    /// With no declared context nothing can be told, so nothing is refused, however long the prompt.
    #[tokio::test]
    async fn without_a_declared_context_a_cut_prompt_cannot_be_told_from_a_short_one() {
        let s = answering(chat_reporting(2050)).await;
        assert!(answer(&s, None, &prose(20_000)).await.is_ok());
        assert!(answer(&s, None, &prose(100_000)).await.is_ok());
        // a declared context of 0 is "not declared", not "everything overflows"
        assert!(answer(&s, Some(0), &prose(20_000)).await.is_ok());
    }

    // ---- before sending ----

    #[tokio::test]
    async fn a_prompt_over_8_bytes_per_context_token_is_refused_before_it_is_sent() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_reporting(7)))
            .expect(0)
            .mount(&s)
            .await;
        let got = answer(&s, Some(4096), &prose(8 * 4096 + 1)).await;
        assert!(
            matches!(got, Err(ProviderError::ContextOverflow)),
            "{got:?}"
        );
    }

    #[tokio::test]
    async fn a_prompt_of_exactly_8_bytes_per_context_token_is_sent() {
        let s = answering(chat_reporting(7)).await;
        assert!(answer(&s, Some(4096), &prose(8 * 4096)).await.is_ok());
    }

    #[tokio::test]
    async fn a_refusal_before_sending_reserves_and_charges_nothing() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_reporting(7)))
            .expect(0)
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas_ctx(&s, &ledger, Some(4096)).unwrap();
        assert_eq!(
            a.call(&text(&prose(40_000))).await.unwrap_err(),
            ProviderError::ContextOverflow
        );
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    // ---- what the reply does not say ----

    /// A server that caches the prompt prefix may report a short count, or none, for a repeat of the same over-long prompt: the window
    /// check has nothing to go on and must not refuse on missing data. Only the bytes can still refuse.
    #[tokio::test]
    async fn a_reply_with_a_missing_or_zero_prompt_count_is_never_refused_by_the_window_check() {
        let replies = [
            chat_reporting(0),
            json!({"model":"m","choices":[{"message":{"content":"x"},"finish_reason":"stop"}]}),
            json!({"model":"m","choices":[{"message":{"content":"x"},"finish_reason":"stop"}],"usage":{"completion_tokens":3}}),
            json!({"model":"m","choices":[{"message":{"content":"x"},"finish_reason":"stop"}],"usage":{"prompt_tokens":null,"completion_tokens":3}}),
        ];
        for reply in replies {
            let s = answering(reply.clone()).await;
            // 20 KB: over the context, under the pre-flight line, so it is sent and what comes back is all there is to go on
            assert!(
                answer(&s, Some(4096), &prose(20_000)).await.is_ok(),
                "{reply}"
            );
            // 40 KB: refused on its length alone, whatever a reply might say
            let s = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(200).set_body_json(reply.clone()))
                .expect(0)
                .mount(&s)
                .await;
            assert!(matches!(
                answer(&s, Some(4096), &prose(40_000)).await,
                Err(ProviderError::ContextOverflow)
            ));
        }
    }

    // ---- the window shifts while generating ----

    #[tokio::test]
    async fn a_prompt_that_fits_but_a_completion_that_does_not_is_an_overflow() {
        // 3,000 + 1,200 = 4,200 against 4,096: the server must have dropped the start of the prompt
        let s = answering(chat_reporting_both(3000, 1200)).await;
        let got = answer(&s, Some(4096), "a short prompt").await;
        assert!(
            matches!(got, Err(ProviderError::ContextOverflow)),
            "{got:?}"
        );
        // right up to the context (and the slack of the last sampled token) is an answer
        for completion in [96u64, 1096, 1112] {
            let s = answering(chat_reporting_both(3000, completion)).await;
            assert!(
                answer(&s, Some(4096), "a short prompt").await.is_ok(),
                "{completion}"
            );
        }
        // with no declared context it is not looked at
        let s = answering(chat_reporting_both(3000, 1200)).await;
        assert!(answer(&s, None, "a short prompt").await.is_ok());
    }

    // ---- the money is already spent ----

    #[tokio::test]
    async fn a_refused_reply_has_already_been_paid_for_and_the_spend_is_settled() {
        let replies = [
            ("cut to half", chat_reporting(2050), prose(20_000)),
            (
                "window shifted",
                chat_reporting_both(3000, 1200),
                "hi".to_string(),
            ),
        ];
        for (what, reply, prompt) in replies {
            let s = answering(reply.clone()).await;
            let ledger = Arc::new(Ledger::new(10_000_000));
            let a = saas_ctx(&s, &ledger, Some(4096)).unwrap();
            assert_eq!(
                a.call(&text(&prompt)).await.unwrap_err(),
                ProviderError::ContextOverflow,
                "{what}"
            );
            let usage = Usage {
                input_tokens: reply["usage"]["prompt_tokens"].as_u64().unwrap(),
                output_tokens: reply["usage"]["completion_tokens"].as_u64().unwrap(),
                ..Usage::default()
            };
            assert!(PAID.cost(&usage) > 0);
            assert_eq!(ledger.spent(), PAID.cost(&usage), "{what}");
            assert_eq!(ledger.available(), 10_000_000 - ledger.spent(), "{what}");
        }
    }

    #[tokio::test]
    async fn a_local_chat_answer_maps_text_usage_and_what_was_served() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(
                json!({"model":"test-model","stream":false,"max_tokens":50}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_ok("hello there", "stop")))
            .expect(1)
            .mount(&s)
            .await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        let r = a.call(&text("hi")).await.unwrap();
        assert_eq!(
            (out(&r), r.finish),
            ("hello there".to_string(), FinishReason::Stop)
        );
        assert_eq!(r.model_served, "test-model:served");
        assert!(r.bytes_sent > 0 && r.bytes_received > 0);
        match r.output {
            Output::Text(t) => assert_eq!((t.prompt_tokens, t.completion_tokens), (7, 3)),
            _ => unreachable!(),
        }
        // a local server needs no credential: no Authorization header is sent
        let reqs = s.received_requests().await.unwrap();
        assert!(reqs[0].headers.get("authorization").is_none());
    }

    #[tokio::test]
    async fn finish_reasons_refusals_and_filters_are_results() {
        for (finish, want) in [
            ("length", FinishReason::Length),
            ("tool_calls", FinishReason::ToolCalls),
            ("content_filter", FinishReason::ContentFilter),
            ("stop", FinishReason::Stop),
        ] {
            let s = MockServer::start().await;
            serve(&s, 200, chat_ok("x", finish)).await;
            let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
            assert_eq!(a.call(&text("q")).await.unwrap().finish, want, "{finish}");
        }
        let s = MockServer::start().await;
        serve(&s, 200, json!({"model":"m","choices":[{"message":{"role":"assistant","content":null,"refusal":"I can't do that"},"finish_reason":"stop"}],"usage":{}})).await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        let r = a.call(&text("q")).await.unwrap();
        assert_eq!(
            (r.finish, out(&r)),
            (FinishReason::Refusal, "I can't do that".to_string())
        );
        assert!(r.finish != FinishReason::Stop);
    }

    #[tokio::test]
    async fn errors_map_to_classes_and_never_carry_the_body() {
        let cases = [
            (
                404,
                json!({"error":{"message":"model 'nope' not found, try pulling it first"}}),
                ProviderError::ModelNotFound,
            ),
            (
                401,
                json!({"error":{"message":"bad key SECRET-UPSTREAM-TEXT"}}),
                ProviderError::Auth,
            ),
            (
                429,
                json!({"error":{"message":"slow"}}),
                ProviderError::RateLimited {
                    retry_after_s: None,
                },
            ),
            (
                400,
                json!({"error":{"message":"request exceeds the maximum context length"}}),
                ProviderError::ContextOverflow,
            ),
            (500, json!({"error":"boom"}), ProviderError::Unavailable),
            (503, json!({}), ProviderError::Overloaded),
            (418, json!({}), ProviderError::Other),
        ];
        for (status, body, want) in cases {
            let s = MockServer::start().await;
            serve(&s, status, body).await;
            let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
            assert_eq!(a.call(&text("q")).await.unwrap_err(), want, "HTTP {status}");
        }
        // through the executor: the upstream text never reaches the caller
        let s = MockServer::start().await;
        serve(&s, 401, json!({"error":{"message":"SECRET-UPSTREAM-TEXT"}})).await;
        let a: Arc<dyn ProviderAdapter> =
            Arc::new(OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap());
        let label = Label::new(
            SourceKind::HouseholdFile,
            &["notes"],
            &[Subject::person("a", AgeBand::Adult)],
        );
        let e = run_chain(
            &[a],
            &Policy::default(),
            &label,
            &text("q"),
            &ChainConfig::new(Purpose::Answer, 1),
            &VecSink::default(),
        )
        .await
        .unwrap_err();
        assert!(!format!("{e} {e:?}").contains("SECRET"));
    }

    #[tokio::test]
    async fn a_local_provider_needs_no_policy_rule_but_a_stopped_server_is_unavailable_not_a_network_fault(
    ) {
        // a closed port on loopback: connection refused. Linux and macOS refuse at once; Windows retransmits the SYN first and
        // reports the refusal only after several seconds. The deadlines are generous so that every platform reaches the
        // refusal, which is what is being classified (a connect that merely times out is `Timeout`, see the connect-timeout test).
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = "http://127.0.0.1:9".into();
        c.timeout = Duration::from_secs(30);
        c.connect_timeout = Duration::from_secs(30);
        let a = OpenAiCompatAdapter::new(c, None, None).unwrap();
        assert_eq!(
            a.call(&text("q")).await.unwrap_err(),
            ProviderError::Unavailable
        );
        assert!(!a.health().await);
        // the egress policy lets a Device provider run with no rules at all
        let s = MockServer::start().await;
        serve(&s, 200, chat_ok("ok", "stop")).await;
        let live: Arc<dyn ProviderAdapter> =
            Arc::new(OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap());
        let label = Label::new(
            SourceKind::HouseholdFile,
            &["health"],
            &[Subject::person("kid", AgeBand::Minor)],
        );
        let (reply, _) = run_chain(
            &[live],
            &Policy::default(),
            &label,
            &text("q"),
            &ChainConfig::new(Purpose::Answer, 1),
            &VecSink::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            out(&reply),
            "ok",
            "private content may be answered by a provider on this device"
        );
    }

    #[test]
    fn the_locality_must_match_the_address() {
        let mk = |url: &str, loc: Locality| {
            let mut c = OpenAiCompatConfig::ollama("m");
            c.base_url = url.into();
            c.locality = loc;
            OpenAiCompatAdapter::new(c, None, None).err()
        };
        assert_eq!(
            mk("http://10.0.1.20:11434", Locality::Device),
            Some(ConfigError::DeviceMustBeLoopback)
        );
        assert_eq!(
            mk("http://example.com", Locality::Device),
            Some(ConfigError::DeviceMustBeLoopback)
        );
        assert!(mk("http://localhost:11434", Locality::Device).is_none());
        assert!(mk("http://[::1]:11434", Locality::Device).is_none());
        assert!(mk("http://127.0.0.1:1/v1", Locality::Device).is_none());
        assert!(mk("http://10.0.50.205:11434", Locality::Home).is_none());
        assert!(mk("http://studio.local:11434", Locality::Home).is_none());
        assert_eq!(
            mk("http://8.8.8.8:11434", Locality::Home),
            Some(ConfigError::HomeMustBePrivate)
        );
        assert_eq!(mk("not a url", Locality::Device), Some(ConfigError::BadUrl));
        // a host that merely CONTAINS "localhost" is not loopback
        assert_eq!(
            mk("http://localhost.evil.example", Locality::Device),
            Some(ConfigError::DeviceMustBeLoopback)
        );
        // user-info tricks: the real host is after the @
        assert_eq!(
            mk("http://127.0.0.1@evil.example/", Locality::Device),
            Some(ConfigError::DeviceMustBeLoopback)
        );
    }

    #[test]
    fn a_remote_provider_must_come_with_a_credential_and_a_budget() {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = "https://api.example.com".into();
        c.locality = Locality::Saas;
        assert_eq!(
            OpenAiCompatAdapter::new(c.clone(), None, None).err(),
            Some(ConfigError::SaasNeedsCredentialAndBudget)
        );
        c.credential_name = Some("key".into());
        let b = || {
            Some(Budget {
                ledger: Arc::new(Ledger::new(1_000_000)),
                pricing: Pricing {
                    input_micro_per_mtok: 1_000_000,
                    output_micro_per_mtok: 2_000_000,
                    ..Pricing::default()
                },
            })
        };
        assert_eq!(
            OpenAiCompatAdapter::new(
                c.clone(),
                Some(Arc::new(InMemoryCredentials::default())),
                b()
            )
            .err(),
            Some(ConfigError::CredentialUnavailable)
        );
        assert!(OpenAiCompatAdapter::new(
            c.clone(),
            Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
            b()
        )
        .is_ok());
        c.locality = Locality::Unspecified;
        assert_eq!(
            OpenAiCompatAdapter::new(c, None, None).err(),
            Some(ConfigError::SaasNeedsCredentialAndBudget),
            "an unspecified locality is treated as remote"
        );
    }

    #[tokio::test]
    async fn a_credential_is_sent_as_a_bearer_token_and_the_remote_budget_is_enforced() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("authorization", "Bearer sk-live-TEST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_ok("paid", "stop")))
            .expect(1)
            .mount(&s)
            .await;
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = s.uri();
        c.locality = Locality::Saas; // (the mock listens on loopback; locality is a declaration for SaaS, address rules apply to Device/Home only)
        c.credential_name = Some("key".into());
        let ledger = Arc::new(Ledger::new(10_000_000));
        let pricing = Pricing {
            input_micro_per_mtok: 1_000_000,
            output_micro_per_mtok: 2_000_000,
            ..Pricing::default()
        };
        let a = OpenAiCompatAdapter::new(
            c.clone(),
            Some(Arc::new(InMemoryCredentials::with("key", "sk-live-TEST"))),
            Some(Budget {
                ledger: ledger.clone(),
                pricing,
            }),
        )
        .unwrap();
        assert_eq!(out(&a.call(&text("hello")).await.unwrap()), "paid");
        assert_eq!(
            ledger.spent(),
            pricing.cost(&Usage {
                input_tokens: 7,
                output_tokens: 3,
                ..Usage::default()
            })
        );
        assert!(!format!("{a:?}").contains("sk-live"));
        // a budget that cannot cover the worst case: nothing is sent
        let s2 = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_ok("x", "stop")))
            .expect(0)
            .mount(&s2)
            .await;
        c.base_url = s2.uri();
        let tiny = Arc::new(Ledger::new(1));
        let a2 = OpenAiCompatAdapter::new(
            c,
            Some(Arc::new(InMemoryCredentials::with("key", "sk-live-TEST"))),
            Some(Budget {
                ledger: tiny,
                pricing,
            }),
        )
        .unwrap();
        assert_eq!(
            a2.call(&text("hello")).await.unwrap_err(),
            ProviderError::BudgetExceeded
        );
    }

    #[tokio::test]
    async fn embeddings_are_mapped_checked_and_normalised_on_request() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .and(body_partial_json(json!({"model":"embed-model","input":["a","b"]})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"model":"embed-model","data":[{"embedding":[3.0,4.0]},{"embedding":[0.0,2.0]}],"usage":{"prompt_tokens":4}})))
            .mount(&s)
            .await;
        let mut c = cfg(&s);
        c.embedding_model = Some("embed-model".into());
        let a = OpenAiCompatAdapter::new(c, None, None).unwrap();
        assert_eq!(
            a.info().kinds,
            vec![RequestKind::TextGeneration, RequestKind::Embedding]
        );
        let req = |normalize| {
            Request::Embedding(EmbeddingParams {
                model_id: "x".into(),
                inputs: vec!["a".into(), "b".into()],
                normalize,
                session_id: None,
                request_id: None,
            })
        };
        match a.call(&req(true)).await.unwrap().output {
            Output::Embeddings(e) => {
                assert_eq!((e.vectors.len(), e.dimensions), (2, 2));
                assert!(
                    (e.vectors[0][0] - 0.6).abs() < 1e-6 && (e.vectors[0][1] - 0.8).abs() < 1e-6,
                    "unit length: {:?}",
                    e.vectors[0]
                );
            }
            o => panic!("{o:?}"),
        }
        match a.call(&req(false)).await.unwrap().output {
            Output::Embeddings(e) => assert_eq!(e.vectors[0], vec![3.0, 4.0]),
            o => panic!("{o:?}"),
        }
        // without an embedding model the adapter does not claim the kind
        let s2 = MockServer::start().await;
        assert_eq!(
            OpenAiCompatAdapter::new(cfg(&s2), None, None)
                .unwrap()
                .info()
                .kinds,
            vec![RequestKind::TextGeneration]
        );
        // a reply with the wrong number of vectors is an error, not a silently short result
        let s3 = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"data":[{"embedding":[1.0]}]})),
            )
            .mount(&s3)
            .await;
        let mut c3 = cfg(&s3);
        c3.embedding_model = Some("e".into());
        assert_eq!(
            OpenAiCompatAdapter::new(c3, None, None)
                .unwrap()
                .call(&req(false))
                .await
                .unwrap_err(),
            ProviderError::InvalidResponse
        );
    }

    #[tokio::test]
    async fn model_discovery_lists_the_servers_models_with_unknown_capacity() {
        let s = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"object":"list","data":[{"id":"qwen2.5:7b"},{"id":"gemma4:12b"}]}),
            ))
            .mount(&s)
            .await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        let cards = a.discover_models("2026-10-11").await.unwrap();
        assert_eq!(
            cards
                .iter()
                .map(|c| c.model_id.as_str())
                .collect::<Vec<_>>(),
            vec!["qwen2.5:7b", "gemma4:12b"]
        );
        assert!(
            cards
                .iter()
                .all(|c| c.max_input_tokens.is_none() && !c.fits_input(1)),
            "capacity is not in this endpoint, so it is unknown, not assumed"
        );
        assert!(a.health().await);
    }

    /// Against a REAL local Ollama started with a 4,096-token context (its default). Prose of 6 bytes per context token is about 1.3
    /// contexts: Ollama cuts it to about half and answers normally, and the reply check must refuse it. A short prompt must still be
    /// answered; a prompt of over 8 bytes per context token is refused before it is sent. Dense prompts of the same token length (JSON) are
    /// only printed, not asserted: they are the documented miss.
    /// `AI_KIT_OLLAMA_MODEL` (default `qwen2.5:7b`) must be installed; `AI_KIT_OLLAMA_CTX` is the context the server runs with (default 4096).
    #[tokio::test]
    #[ignore = "needs a running Ollama with the model installed"]
    async fn a_real_ollama_cut_prompt_is_refused_when_the_context_is_declared() {
        let model = std::env::var("AI_KIT_OLLAMA_MODEL").unwrap_or_else(|_| "qwen2.5:7b".into());
        let url =
            std::env::var("AI_KIT_OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
        let ctx: u32 = std::env::var("AI_KIT_OLLAMA_CTX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096);
        let mut c = OpenAiCompatConfig::ollama(&model);
        c.base_url = url;
        c.context_tokens = Some(ctx);
        let a = OpenAiCompatAdapter::new(c, None, None).unwrap();
        assert!(a.health().await, "Ollama is not answering");
        let r = a
            .call(&text("Reply with exactly the single word: pong"))
            .await
            .unwrap();
        println!("short prompt answered: {:?}", out(&r));

        let ctx_bytes = ctx as usize;
        // over 4 bytes per context token (so the reply check can see it) and under 8 (so it is sent): about 1.3 contexts of prose
        let long = prose(ctx_bytes * 6);
        let got = a.call(&text(&long)).await;
        println!(
            "prose, {} bytes: {:?}",
            long.len(),
            got.as_ref().map(|r| match &r.output {
                Output::Text(t) => t.prompt_tokens,
                _ => 0,
            })
        );
        assert!(
            matches!(got, Err(ProviderError::ContextOverflow)),
            "a cut prompt must be refused, not answered"
        );

        // over 8 bytes per context token: refused without being sent
        let huge = prose(ctx_bytes * 9);
        assert!(matches!(
            a.call(&text(&huge)).await,
            Err(ProviderError::ContextOverflow)
        ));

        // the documented miss: dense text about 1.3 contexts long is cut and answered
        let dense = json_doc(ctx_bytes * 4);
        let got = a.call(&text(&dense)).await;
        println!(
            "json, {} bytes (not asserted; expected to be answered): {:?}",
            dense.len(),
            got.as_ref().map(|r| match &r.output {
                Output::Text(t) => t.prompt_tokens,
                _ => 0,
            })
        );
    }

    /// Against a REAL local Ollama. `AI_KIT_OLLAMA_MODEL` (default `qwen2.5:7b`) must be installed.
    #[tokio::test]
    #[ignore = "needs a running Ollama with the model installed"]
    async fn a_real_local_ollama_answers_through_the_adapter() {
        let model = std::env::var("AI_KIT_OLLAMA_MODEL").unwrap_or_else(|_| "qwen2.5:7b".into());
        let url =
            std::env::var("AI_KIT_OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
        let mut c = OpenAiCompatConfig::ollama(&model);
        c.base_url = url;
        let a = OpenAiCompatAdapter::new(c, None, None).unwrap();
        assert!(a.health().await, "Ollama is not answering");
        let cards = a.discover_models("2026-10-11").await.unwrap();
        assert!(
            cards.iter().any(|c| c.model_id == model),
            "model {model} not installed: {:?}",
            cards.iter().map(|c| &c.model_id).collect::<Vec<_>>()
        );
        let r = a
            .call(&text("Reply with exactly the single word: pong"))
            .await
            .unwrap();
        println!(
            "served by {}: {:?} ({:?}), {} bytes sent",
            r.model_served,
            out(&r),
            r.finish,
            r.bytes_sent
        );
        assert!(out(&r).to_lowercase().contains("pong"), "{:?}", out(&r));
    }

    /// The whole stack, live: a real local Ollama and a (scripted) cloud provider behind the planner. Private content with no egress rule must be
    /// answered locally, the cloud must never be called, and the plan must say why it was left out.
    #[tokio::test]
    #[ignore = "needs a running Ollama with the model installed"]
    async fn live_private_content_is_answered_locally_through_the_planner_and_the_cloud_is_never_called(
    ) {
        use crate::egress::Locality;
        use crate::planner::{Entry, Filter, PlanRequest, ProviderSet};
        use crate::provider::ScriptedProvider;
        let model = std::env::var("AI_KIT_OLLAMA_MODEL").unwrap_or_else(|_| "qwen2.5:7b".into());
        let mut c = OpenAiCompatConfig::ollama(&model);
        c.base_url =
            std::env::var("AI_KIT_OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".into());
        let ollama = Arc::new(OpenAiCompatAdapter::new(c, None, None).unwrap());
        let mut cards = ollama.discover_models("2026-10-11").await.unwrap();
        let mut card = cards
            .drain(..)
            .find(|c| c.model_id == model)
            .expect("model not installed");
        card.max_input_tokens = Some(8192); // Ollama's model list does not say; the owner declares it
        let cloud = ScriptedProvider::new("cloud", Locality::Saas, &[RequestKind::TextGeneration]);
        let mut set = ProviderSet::new();
        set.add(
            Entry::new(
                cloud.clone(),
                ModelCard {
                    provider_id: "cloud".into(),
                    model_id: "cloud-model".into(),
                    ..card.clone()
                },
            )
            .with_prior(0.99),
        );
        set.add(Entry::new(ollama, card).with_prior(0.5));

        let label = Label::new(
            SourceKind::HouseholdFile,
            &["health"],
            &[Subject::person("kid", AgeBand::Minor)],
        );
        let mut pr = PlanRequest::new(RequestKind::TextGeneration, &label, Purpose::Answer, 1);
        pr.input_tokens = 20;
        pr.max_output_tokens = 20;
        let sink = VecSink::default();
        let (result, record, plan) = set
            .run(
                &pr,
                &text("Reply with exactly the single word: pong"),
                &Policy::default(),
                &sink,
            )
            .await;
        let reply = result.expect("the local model should answer");
        println!(
            "plan: {:?}; answered by {}: {:?}",
            plan.hops.iter().map(|h| &h.provider_id).collect::<Vec<_>>(),
            reply.model_served,
            out(&reply)
        );
        assert!(out(&reply).to_lowercase().contains("pong"));
        assert_eq!(
            cloud.calls(),
            0,
            "private content with no egress rule must never reach the cloud"
        );
        assert!(
            plan.rejected
                .iter()
                .any(|r| r.provider_id == "cloud" && r.filter == Filter::Egress),
            "{:?}",
            plan.rejected
        );
        assert!(record.attempts.iter().all(|a| !a.locality.leaves_home()));
        assert!(
            sink.0.lock().unwrap().is_empty(),
            "a purely local answer needs no egress audit record"
        );
    }

    // ---- the ledger fails closed ----

    const PAID: Pricing = Pricing {
        input_micro_per_mtok: 1_000_000,
        output_micro_per_mtok: 2_000_000,
        cache_read_micro_per_mtok: 0,
        cache_write_micro_per_mtok: 0,
    };

    fn saas(
        s: &MockServer,
        ledger: &Arc<Ledger>,
        pricing: Pricing,
        timeout: Duration,
    ) -> Result<OpenAiCompatAdapter, ConfigError> {
        saas_with(s, ledger, pricing, timeout, None)
    }
    /// A paid adapter that declares its context.
    fn saas_ctx(
        s: &MockServer,
        ledger: &Arc<Ledger>,
        ctx: Option<u32>,
    ) -> Result<OpenAiCompatAdapter, ConfigError> {
        saas_with(s, ledger, PAID, Duration::from_secs(5), ctx)
    }
    fn saas_with(
        s: &MockServer,
        ledger: &Arc<Ledger>,
        pricing: Pricing,
        timeout: Duration,
        ctx: Option<u32>,
    ) -> Result<OpenAiCompatAdapter, ConfigError> {
        let mut c = cfg(s);
        c.context_tokens = ctx;
        c.locality = Locality::Saas;
        c.credential_name = Some("key".into());
        c.embedding_model = Some("embed-model".into());
        c.timeout = timeout;
        OpenAiCompatAdapter::build(
            c,
            Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
            Some(Budget {
                ledger: ledger.clone(),
                pricing,
            }),
            |b| b.no_proxy(), // a proxy in the environment must not decide these tests
        )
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
    fn chat_worst() -> u64 {
        PAID.worst_case("hi".len() as u64 / 3 + 1, 50)
    }

    #[tokio::test]
    async fn saas_embeddings_are_reserved_and_refused_before_anything_is_sent_when_they_do_not_fit()
    {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    json!({"data":[{"embedding":[1.0]}],"usage":{"prompt_tokens":1}}),
                ),
            )
            .expect(0)
            .mount(&s)
            .await;
        // one micro-dollar cannot cover the worst case of a long input
        let ledger = Arc::new(Ledger::new(1));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        let long = "x".repeat(30_000_000);
        assert_eq!(
            a.call(&embed_req(&[&long])).await.unwrap_err(),
            ProviderError::BudgetExceeded
        );
        assert_eq!(ledger.available(), 1);
    }

    #[tokio::test]
    async fn saas_embeddings_are_settled_from_the_reported_usage() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"data":[{"embedding":[1.0]}],"usage":{"prompt_tokens":2000}}),
            ))
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        a.call(&embed_req(&["a"])).await.unwrap();
        assert_eq!(
            ledger.spent(),
            PAID.cost(&Usage {
                input_tokens: 2000,
                ..Usage::default()
            })
        );
        assert_eq!(ledger.available(), 10_000_000 - ledger.spent());
    }

    #[tokio::test]
    async fn a_chat_200_without_usage_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        serve(
            &s,
            200,
            json!({"model":"m","choices":[{"message":{"content":"x"},"finish_reason":"stop"}]}),
        )
        .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        a.call(&text("hi")).await.unwrap();
        assert_eq!(ledger.spent(), chat_worst());
    }

    /// A 200 that parses as an object but has the wrong shape is still a 200: it is settled from its `usage` when it carries one (and at
    /// the reserved worst case when it does not), and the call fails with `InvalidResponse`. Only an over-cap or unparseable 200 is
    /// charged at the worst case regardless. This pins the documented behaviour; it is not a guard against a lying server.
    #[tokio::test]
    async fn a_wrong_shape_200_that_carries_usage_is_settled_from_that_usage() {
        let s = MockServer::start().await;
        serve(
            &s,
            200,
            json!({"model":"m","usage":{"prompt_tokens":7,"completion_tokens":3}}),
        )
        .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        let from_usage = PAID.cost(&Usage {
            input_tokens: 7,
            output_tokens: 3,
            ..Usage::default()
        });
        assert_ne!(from_usage, chat_worst(), "premise: the two charges differ");
        assert_eq!(ledger.spent(), from_usage);

        // the same for embeddings: a reply with usage and no vectors
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"data":"nope","usage":{"prompt_tokens":5}})),
            )
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        assert_eq!(
            a.call(&embed_req(&["a"])).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        assert_eq!(
            ledger.spent(),
            PAID.cost(&Usage {
                input_tokens: 5,
                ..Usage::default()
            })
        );

        // without usage it is the worst case
        let s = MockServer::start().await;
        serve(&s, 200, json!({"model":"m"})).await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        assert_eq!(ledger.spent(), chat_worst());
    }

    /// The token counts are the server's. Before the cost saturated, `u64::MAX` of each wrapped the cost to a few micro-dollars in a
    /// release build (spent 3 against a reservation of 101) and panicked in a debug build.
    #[tokio::test]
    async fn absurd_reported_chat_counts_saturate_the_cost_and_never_settle_below_the_reservation()
    {
        let s = MockServer::start().await;
        serve(&s, 200, chat_reporting_both(u64::MAX, u64::MAX)).await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        let r = a.call(&text("hi")).await.unwrap();
        assert!(ledger.spent() >= chat_worst());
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
    async fn absurd_reported_embedding_counts_saturate_the_cost_and_clamp_the_reply() {
        for (reported, want_spent) in [(u64::MAX, u64::MAX), ((1u64 << 32) + 5, (1u64 << 32) + 5)] {
            let s = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/embeddings"))
                .respond_with(ResponseTemplate::new(200).set_body_json(
                    json!({"data":[{"embedding":[1.0]}],"usage":{"prompt_tokens":reported}}),
                ))
                .mount(&s)
                .await;
            let ledger = Arc::new(Ledger::new(10_000_000));
            let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
            let r = a.call(&embed_req(&["a"])).await.unwrap();
            assert!(ledger.spent() >= embed_worst(&ledger, &["a"]), "{reported}");
            assert_eq!(ledger.spent(), want_spent, "{reported}");
            match &r.output {
                // 2^32 + 5 used to be truncated to 5
                Output::Embeddings(e) => assert_eq!(e.prompt_tokens, u32::MAX, "{reported}"),
                o => panic!("{o:?}"),
            }
        }
    }

    #[tokio::test]
    async fn a_chat_timeout_after_the_request_was_sent_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(chat_ok("late", "stop"))
                    .set_delay(Duration::from_secs(5)),
            )
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_millis(200)).unwrap();
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::Timeout
        );
        assert_eq!(ledger.spent(), chat_worst());
    }

    #[tokio::test]
    async fn a_chat_connection_that_was_never_made_is_released_at_no_charge() {
        let s = MockServer::start().await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let mut c = cfg(&s);
        c.locality = Locality::Saas;
        c.base_url = "http://127.0.0.1:1".into();
        c.credential_name = Some("key".into());
        let a = OpenAiCompatAdapter::build(
            c,
            Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
            Some(Budget {
                ledger: ledger.clone(),
                pricing: PAID,
            }),
            |b| b.no_proxy(),
        )
        .unwrap();
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::Network
        );
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    /// A remote provider config with or without an embedding model, for the construction tests.
    fn remote(
        locality: Locality,
        embeds: bool,
        pricing: Pricing,
    ) -> Result<OpenAiCompatAdapter, ConfigError> {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = "https://api.example.com".into();
        c.locality = locality;
        c.credential_name = Some("key".into());
        c.embedding_model = embeds.then(|| "embed-model".to_string());
        OpenAiCompatAdapter::new(
            c,
            Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
            Some(Budget {
                ledger: Arc::new(Ledger::new(1_000_000)),
                pricing,
            }),
        )
    }

    fn remote_at(url: &str, locality: Locality) -> Result<OpenAiCompatAdapter, ConfigError> {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = url.into();
        c.locality = locality;
        c.credential_name = Some("key".into());
        OpenAiCompatAdapter::new(
            c,
            Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
            Some(Budget {
                ledger: Arc::new(Ledger::new(1_000_000)),
                pricing: PAID,
            }),
        )
    }

    /// A provider that leaves the home must be https: plain http would hand the credential and the content to anyone on the path. The one
    /// exception is a loopback IP literal (the bytes never leave the machine: tests, a local gateway). Device and Home may use http.
    #[test]
    fn a_provider_that_leaves_the_home_must_use_https_except_on_a_loopback_ip_literal() {
        for locality in [Locality::Saas, Locality::Unspecified] {
            for url in [
                "http://api.example.com",
                "http://api.example.com:443/v1",
                "http://8.8.8.8",
                "http://10.0.0.10:11434",
                // a loopback name is resolved, so it is not visible in the URL that it stays on this machine
                "http://localhost:8080",
                // fail closed on the mapped spelling; write 127.0.0.1
                "http://[::ffff:127.0.0.1]:8080",
            ] {
                assert_eq!(
                    remote_at(url, locality).err(),
                    Some(ConfigError::BadUrl),
                    "{locality:?} {url}"
                );
            }
            for url in [
                "https://api.example.com",
                "https://api.example.com/v1/",
                "https://localhost:8443",
                "http://127.0.0.1:8080",
                "http://127.1.2.3:8080",
                "http://[::1]:8080",
            ] {
                assert!(remote_at(url, locality).is_ok(), "{locality:?} {url}");
            }
        }
        // a local or household provider may use plain http (nothing leaves the home)
        assert!(adapter_at("http://127.0.0.1:11434", Locality::Device).is_ok());
        assert!(adapter_at("http://10.0.0.10:11434", Locality::Home).is_ok());
    }

    #[test]
    fn a_remote_provider_whose_prices_cannot_cap_every_kind_it_offers_is_refused() {
        let no_input = Pricing {
            input_micro_per_mtok: 0,
            ..PAID
        };
        let no_output = Pricing {
            output_micro_per_mtok: 0,
            ..PAID
        };
        for locality in [Locality::Saas, Locality::Unspecified] {
            for embeds in [false, true] {
                for (name, pricing) in [
                    ("all zero", Pricing::default()),
                    ("no input rate", no_input),
                    ("no output rate", no_output),
                ] {
                    assert_eq!(
                        remote(locality, embeds, pricing).err(),
                        Some(ConfigError::UnpricedProvider),
                        "{locality:?}, embeddings {embeds}, {name}"
                    );
                }
                assert!(remote(locality, embeds, PAID).is_ok());
            }
        }
    }

    #[test]
    fn a_device_provider_is_not_made_to_declare_prices() {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.embedding_model = Some("embed-model".into());
        let budget = Budget {
            ledger: Arc::new(Ledger::new(1)),
            pricing: Pricing::default(),
        };
        assert!(OpenAiCompatAdapter::new(c, None, Some(budget)).is_ok());
    }

    #[tokio::test]
    async fn an_embedding_200_without_usage_is_settled_at_the_reserved_worst_case() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"data":[{"embedding":[1.0]}]})),
            )
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        a.call(&embed_req(&["some text to embed"])).await.unwrap();
        let reserved = Budget {
            ledger: ledger.clone(),
            pricing: PAID,
        }
        .embedding_worst_case(&["some text to embed".to_string()]);
        assert!(reserved > 0);
        assert_eq!(
            ledger.spent(),
            reserved,
            "no usage reported: the worst case"
        );
        assert_eq!(ledger.available(), 10_000_000 - reserved);
    }

    #[tokio::test]
    async fn an_embedding_200_with_usage_but_no_prompt_count_is_settled_at_the_worst_case() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    json!({"data":[{"embedding":[1.0]}],"usage":{"total_tokens":1}}),
                ),
            )
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
        a.call(&embed_req(&["some text to embed"])).await.unwrap();
        let reserved = Budget {
            ledger: ledger.clone(),
            pricing: PAID,
        }
        .embedding_worst_case(&["some text to embed".to_string()]);
        assert_eq!(ledger.spent(), reserved);
    }

    #[tokio::test]
    async fn a_chat_200_with_only_part_of_the_usage_is_settled_at_the_reserved_worst_case() {
        for usage in [json!({"prompt_tokens": 1}), json!({"completion_tokens": 1})] {
            let s = MockServer::start().await;
            serve(
                &s,
                200,
                json!({"model":"m","choices":[{"message":{"content":"x"},"finish_reason":"stop"}],"usage":usage}),
            )
            .await;
            let ledger = Arc::new(Ledger::new(10_000_000));
            let a = saas(&s, &ledger, PAID, Duration::from_secs(5)).unwrap();
            a.call(&text("hi")).await.unwrap();
            assert_eq!(ledger.spent(), chat_worst(), "usage {usage}");
        }
    }

    #[tokio::test]
    async fn a_connect_timeout_is_a_request_never_sent_and_is_released_at_no_charge() {
        let Some(addr) = super::super::test_support::blackholed_addr() else {
            return;
        };
        let s = MockServer::start().await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let mut c = cfg(&s);
        c.locality = Locality::Saas;
        c.base_url = format!("https://{addr}"); // the connect hangs before any TLS; a remote provider must be https
        c.credential_name = Some("key".into());
        c.timeout = Duration::from_secs(20);
        c.connect_timeout = Duration::from_millis(300);
        let a = OpenAiCompatAdapter::build(
            c,
            Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
            Some(Budget {
                ledger: ledger.clone(),
                pricing: PAID,
            }),
            |b| b.no_proxy(),
        )
        .unwrap();
        let started = std::time::Instant::now();
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::Timeout
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the connect limit, not the overall one, ended the call"
        );
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    // ---- the locality check must agree with the URL parser that actually connects ----

    /// Build a Device or Home adapter and also report which host the HTTP client will really connect to.
    fn locality_of(url: &str, loc: Locality) -> (Option<ConfigError>, Option<String>) {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = url.into();
        c.locality = loc;
        let real_host = reqwest::Url::parse(url)
            .ok()
            .and_then(|u| u.host_str().map(str::to_string));
        (OpenAiCompatAdapter::new(c, None, None).err(), real_host)
    }

    #[test]
    fn a_url_that_hides_a_remote_host_behind_a_loopback_lookalike_is_not_device() {
        for url in [
            // '#', '?' and '\' end the authority for the parser reqwest uses, so the host is the remote one
            "http://remote.example#@127.0.0.1",
            "http://remote.example?x=@127.0.0.1",
            "http://remote.example\\@127.0.0.1/",
            "http://remote.example#@[::1]:11434",
        ] {
            let (err, real_host) = locality_of(url, Locality::Device);
            assert_eq!(
                real_host.as_deref(),
                Some("remote.example"),
                "premise: reqwest connects to the remote host for {url}"
            );
            assert_eq!(
                err,
                Some(ConfigError::DeviceMustBeLoopback),
                "{url} must not pass as a Device (loopback) provider"
            );
        }
    }

    #[test]
    fn a_url_that_hides_a_public_host_behind_a_private_lookalike_is_not_home() {
        let (err, real_host) = locality_of("http://8.8.8.8#@10.0.0.10", Locality::Home);
        assert_eq!(real_host.as_deref(), Some("8.8.8.8"));
        assert_eq!(err, Some(ConfigError::HomeMustBePrivate));
    }

    #[test]
    fn a_base_url_with_user_info_a_query_a_fragment_or_a_foreign_scheme_is_refused() {
        for url in [
            "http://user:pw@127.0.0.1:11434",
            "http://127.0.0.1:11434/?token=x",
            "http://127.0.0.1:11434/#frag",
            "ftp://127.0.0.1/",
            "file:///etc/hosts",
        ] {
            let (err, _) = locality_of(url, Locality::Device);
            assert_eq!(err, Some(ConfigError::BadUrl), "{url}");
        }
    }

    #[test]
    fn hosts_are_classified_from_the_parsed_host() {
        // every spelling the URL parser resolves to loopback is loopback, and nothing else is
        for url in [
            "http://127.0.0.1:1",
            "http://127.1:1",
            "http://2130706433:1",
            "http://LOCALHOST:1",
            "http://localhost.:1",
            "http://[::1]:1",
        ] {
            assert_eq!(locality_of(url, Locality::Device).0, None, "{url}");
        }
        for url in [
            "http://127.0.0.1.evil.example",
            "http://[::2]:1",
            "http://localhost..:1",
        ] {
            assert_eq!(
                locality_of(url, Locality::Device).0,
                Some(ConfigError::DeviceMustBeLoopback),
                "{url}"
            );
        }
    }

    // ---- no redirects, no proxy, one parse ----

    #[tokio::test]
    async fn a_redirect_is_an_error_and_the_prompt_never_reaches_the_other_origin() {
        use super::super::test_support::{received, redirector_and_trap};
        for status in [301u16, 302, 303, 307, 308] {
            for locality in [Locality::Device, Locality::Home, Locality::Saas] {
                let (redirector, trap) = redirector_and_trap(status).await;
                let a = if locality == Locality::Saas {
                    saas(
                        &redirector,
                        &Arc::new(Ledger::new(10_000_000)),
                        PAID,
                        Duration::from_secs(5),
                    )
                    .unwrap()
                } else {
                    let mut c = cfg(&redirector);
                    c.locality = locality;
                    OpenAiCompatAdapter::new(c, None, None).unwrap()
                };
                assert_eq!(
                    a.call(&text("a private prompt")).await.unwrap_err(),
                    ProviderError::Other,
                    "{status} {locality:?}: a redirect is not a reply"
                );
                assert_eq!(
                    received(&trap).await,
                    0,
                    "{status} {locality:?}: nothing may be delivered to the redirect target"
                );
                assert_eq!(
                    received(&redirector).await,
                    1,
                    "{status} {locality:?}: not retried either"
                );
                assert!(
                    !a.health().await,
                    "{status} {locality:?}: a model listing is not redirected either"
                );
                assert_eq!(received(&trap).await, 0);
            }
        }
    }

    /// The proxy test runs the real adapter in a child process, so the proxy variables are the child's own and no other test can see them
    /// (changing the environment of a running test binary is a data race). The parent starts a listener that stands in for the proxy.
    const PROXY_TEST: &str = "providers::openai_compat::tests::a_device_or_home_provider_ignores_a_proxy_in_the_environment";

    #[tokio::test]
    async fn a_device_or_home_provider_ignores_a_proxy_in_the_environment() {
        match std::env::var("IK_PROXY_TEST_ROLE").as_deref() {
            Ok("control") => {
                // proves the child's environment really does send a plain client to the proxy
                let s = MockServer::start().await;
                serve(&s, 200, chat_ok("x", "stop")).await;
                let _ = reqwest::Client::new().post(s.uri()).send().await;
                return;
            }
            Ok("saas") => {
                // a remote provider is not forced direct: it honours the environment's proxy like any client
                let s = MockServer::start().await;
                serve(&s, 200, chat_ok("x", "stop")).await;
                let mut c = cfg(&s);
                c.locality = Locality::Saas;
                c.credential_name = Some("key".into());
                let a = OpenAiCompatAdapter::new(
                    c,
                    Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
                    Some(Budget {
                        ledger: Arc::new(Ledger::new(10_000_000)),
                        pricing: PAID,
                    }),
                )
                .unwrap();
                let _ = a.call(&text("hi")).await;
                return;
            }
            Ok("adapters") => {
                let s = MockServer::start().await;
                serve(&s, 200, chat_ok("direct", "stop")).await;
                for locality in [Locality::Device, Locality::Home] {
                    let mut c = cfg(&s);
                    c.locality = locality;
                    // the real constructor: nothing is tweaked
                    let a = OpenAiCompatAdapter::new(c, None, None).unwrap();
                    assert!(
                        a.call(&text("hi")).await.is_ok(),
                        "{locality:?} must reach the server directly"
                    );
                }
                return;
            }
            _ => {}
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let proxy = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (seen_t, stop_t) = (seen.clone(), stop.clone());
        let addr = listener.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop_t.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                if conn.is_ok() {
                    seen_t.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
        });
        let run = |role: &str| {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", PROXY_TEST, "--nocapture", "--test-threads=1"])
                .env("IK_PROXY_TEST_ROLE", role)
                .env("HTTP_PROXY", &proxy)
                .env("http_proxy", &proxy)
                .env("ALL_PROXY", &proxy)
                .env("all_proxy", &proxy)
                .env_remove("NO_PROXY")
                .env_remove("no_proxy")
                .output()
                .unwrap();
            (
                out.status.success(),
                String::from_utf8_lossy(&out.stdout).into_owned(),
            )
        };
        let (control_ok, _) = run("control");
        let via_proxy = seen.swap(0, std::sync::atomic::Ordering::SeqCst);
        let (adapters_ok, log) = run("adapters");
        let adapters_via_proxy = seen.swap(0, std::sync::atomic::Ordering::SeqCst);
        let (saas_ok, _) = run("saas");
        let saas_via_proxy = seen.load(std::sync::atomic::Ordering::SeqCst);
        stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(addr);
        t.join().unwrap();
        assert!(control_ok && saas_ok);
        assert!(
            saas_via_proxy > 0,
            "a SaaS provider is not forced direct: it still goes through the environment's proxy"
        );
        assert!(
            via_proxy > 0,
            "control: a plain client in that environment does use the proxy, so the test can tell"
        );
        assert_eq!(
            adapters_via_proxy, 0,
            "Device and Home must not use the proxy"
        );
        assert!(
            adapters_ok,
            "the child's calls must succeed directly: {log}"
        );
    }

    fn adapter_at(url: &str, locality: Locality) -> Result<OpenAiCompatAdapter, ConfigError> {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = url.into();
        c.locality = locality;
        OpenAiCompatAdapter::new(c, None, None)
    }

    #[test]
    fn request_urls_are_built_from_the_one_parsed_base() {
        let url = |base: &str, path: &str| {
            adapter_at(base, Locality::Device)
                .unwrap()
                .url(path)
                .to_string()
        };
        assert_eq!(
            url("http://127.0.0.1:11434", "/v1/models"),
            "http://127.0.0.1:11434/v1/models"
        );
        assert_eq!(
            url("http://127.0.0.1:11434/", "/v1/models"),
            "http://127.0.0.1:11434/v1/models"
        );
        assert_eq!(
            url("http://localhost:8080/api/", "/v1/embeddings"),
            "http://localhost:8080/api/v1/embeddings"
        );
        // a spelling the parser normalises is requested in its normal form: the host that was classified is the host that is connected to
        assert_eq!(
            url("http://0x7f.1:9", "/v1/models"),
            "http://127.0.0.1:9/v1/models"
        );
        assert_eq!(
            url("http://LocalHost.:9", "/v1/models"),
            "http://localhost.:9/v1/models"
        );
    }

    /// Every URL the constructor accepts, parsed again the way the client parses a request URL, must have the host the check classified.
    #[test]
    fn what_is_checked_is_what_is_requested() {
        let device = [
            "http://127.0.0.1:1",
            "http://0x7f.1:1",
            "http://%31%32%37.0.0.1:1",
            "http://127.1:1",
            "http://2130706433:1",
            "http://[::1]:1",
            "http://LocalHost.:1",
            // full-width letters: the parser maps the name to ASCII `localhost`
            "http://\u{ff4c}\u{ff4f}\u{ff43}\u{ff41}\u{ff4c}\u{ff48}\u{ff4f}\u{ff53}\u{ff54}:1",
        ];
        let home = [
            "http://nas.lan.:1",
            "http://NAS.LAN:1",
            "http://nas.home.arpa.:1",
            "http://studio.local:1",
            "http://10.0.0.10:1",
            "http://10.0.0.5:1",
        ];
        for (urls, locality) in [(&device[..], Locality::Device), (&home[..], Locality::Home)] {
            for u in urls {
                let a = adapter_at(u, locality).unwrap_or_else(|e| panic!("{u}: {e}"));
                let request = a.url("/v1/models");
                let again = reqwest::Url::parse(request.as_str()).unwrap();
                let host = host_of(&again).unwrap();
                assert_eq!(
                    request, again,
                    "{u}: the request URL survives a second parse unchanged"
                );
                assert_eq!(host_of(&a.base).unwrap(), host, "{u}");
                let ok = match locality {
                    Locality::Device => is_loopback(&host),
                    _ => is_private(&host),
                };
                assert!(
                    ok,
                    "{u}: the host that is requested ({host}) is the one that was classified"
                );
            }
        }
    }

    #[test]
    fn spellings_that_are_not_what_they_look_like_are_refused() {
        // a mapped IPv6 address is loopback to the connecting stack but is refused here: fail closed, spell it `127.0.0.1`
        for u in [
            "http://[::ffff:127.0.0.1]:1",
            // Cyrillic `o`: a different name, not `localhost`
            "http://l\u{43e}calhost:1",
            "http://l%6Fcalhost.evil.example:1",
            "http://127.0.0.1%2eevil.example:1",
            "http://localhost..:1",
        ] {
            assert_eq!(
                adapter_at(u, Locality::Device).err(),
                Some(ConfigError::DeviceMustBeLoopback),
                "{u} must not be a Device"
            );
        }
        for u in [
            "http://nas.lan..:1",
            "http://lan.:1",
            "http://nas.lan.evil.example:1",
            "http://[::ffff:10.0.0.10]:1",
            "http://8.8.8.8:1",
        ] {
            assert_eq!(
                adapter_at(u, Locality::Home).err(),
                Some(ConfigError::HomeMustBePrivate),
                "{u} must not be Home"
            );
        }
    }

    #[test]
    fn link_local_addresses_are_not_home() {
        // 169.254.0.0/16 includes the cloud metadata address; it is not a household machine
        for u in [
            "http://169.254.169.254:1",
            "http://169.254.1.1:1",
            "http://[fe80::1]:1",
        ] {
            assert_eq!(
                adapter_at(u, Locality::Home).err(),
                Some(ConfigError::HomeMustBePrivate),
                "{u}"
            );
        }
        assert!(adapter_at("http://172.16.0.1:1", Locality::Home).is_ok());
        // The third RFC 1918 block, built from octets so no address literal for it appears in the source.
        let lan = std::net::Ipv4Addr::new(192, 168, 0, 10);
        assert!(adapter_at(&format!("http://{lan}:1"), Locality::Home).is_ok());
        assert!(adapter_at(&format!("http://[::ffff:{lan}]:1"), Locality::Home).is_err());
    }

    fn saas_at(
        base: &str,
        creds: Arc<dyn CredentialSource>,
        ledger: &Arc<Ledger>,
        timeout: Duration,
        connect: Duration,
    ) -> OpenAiCompatAdapter {
        let mut c = OpenAiCompatConfig::ollama("test-model");
        c.base_url = base.into();
        c.locality = Locality::Saas;
        c.credential_name = Some("key".into());
        c.embedding_model = Some("embed-model".into());
        c.timeout = timeout;
        c.connect_timeout = connect;
        OpenAiCompatAdapter::build(
            c,
            Some(creds),
            Some(Budget {
                ledger: ledger.clone(),
                pricing: PAID,
            }),
            |b| b.no_proxy(),
        )
        .unwrap()
    }
    fn key_source() -> Arc<dyn CredentialSource> {
        Arc::new(InMemoryCredentials::with("key", "sk-test"))
    }
    fn embed_worst(ledger: &Arc<Ledger>, inputs: &[&str]) -> u64 {
        Budget {
            ledger: ledger.clone(),
            pricing: PAID,
        }
        .embedding_worst_case(&inputs.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[tokio::test]
    async fn a_reply_that_breaks_while_its_body_is_read_is_charged_for_chat_and_embeddings() {
        let base = format!(
            "http://{}",
            super::super::test_support::truncated_reply_server()
        );
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas_at(
            &base,
            key_source(),
            &ledger,
            Duration::from_secs(5),
            Duration::from_secs(1),
        );
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::Network
        );
        assert_eq!(ledger.spent(), chat_worst());
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas_at(
            &base,
            key_source(),
            &ledger,
            Duration::from_secs(5),
            Duration::from_secs(1),
        );
        assert_eq!(
            a.call(&embed_req(&["hi"])).await.unwrap_err(),
            ProviderError::Network
        );
        assert_eq!(ledger.spent(), embed_worst(&ledger, &["hi"]));
    }

    /// An error status whose body breaks while it is read is classified and charged by its status, as if the body were empty. Before,
    /// it was a `Network` error charged at the worst case: a 401 cut off mid-body cost a reservation.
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
                let a = saas_at(
                    &base,
                    key_source(),
                    &ledger,
                    Duration::from_secs(5),
                    Duration::from_secs(1),
                );
                let (req, worst) = if embed {
                    (embed_req(&["hi"]), embed_worst(&ledger, &["hi"]))
                } else {
                    (text("hi"), chat_worst())
                };
                assert_eq!(a.call(&req).await.unwrap_err(), want, "{status} {embed}");
                assert_eq!(
                    ledger.spent(),
                    if charged { worst } else { 0 },
                    "{status} {embed}: the status rule decides the charge"
                );
                assert_eq!(ledger.available(), 10_000_000 - ledger.spent());
            }
            // a listing is never charged, and is classified the same way
            let ledger = Arc::new(Ledger::new(10_000_000));
            let a = saas_at(
                &base,
                key_source(),
                &ledger,
                Duration::from_secs(5),
                Duration::from_secs(1),
            );
            assert_eq!(a.list_models().await.unwrap_err(), want, "{status} listing");
        }
    }

    #[tokio::test]
    async fn an_error_status_is_released_unless_it_is_one_a_gateway_uses_for_giving_up() {
        for (status, charged, want_err) in [
            (408u16, true, ProviderError::Other),
            (502, true, ProviderError::Unavailable),
            (504, true, ProviderError::Timeout),
            (400, false, ProviderError::Other),
            (401, false, ProviderError::Auth),
            (
                429,
                false,
                ProviderError::RateLimited {
                    retry_after_s: None,
                },
            ),
            (500, false, ProviderError::Unavailable),
            (503, false, ProviderError::Overloaded),
        ] {
            for embed in [false, true] {
                let s = MockServer::start().await;
                Mock::given(method("POST"))
                    .respond_with(
                        ResponseTemplate::new(status)
                            .set_body_json(json!({"error":{"message":"x"}})),
                    )
                    .mount(&s)
                    .await;
                let ledger = Arc::new(Ledger::new(10_000_000));
                let a = saas_at(
                    &s.uri(),
                    key_source(),
                    &ledger,
                    Duration::from_secs(5),
                    Duration::from_secs(1),
                );
                let r = if embed {
                    embed_req(&["hi"])
                } else {
                    text("hi")
                };
                assert_eq!(
                    a.call(&r).await.unwrap_err(),
                    want_err,
                    "HTTP {status}, embeddings {embed}"
                );
                let worst = if embed {
                    embed_worst(&ledger, &["hi"])
                } else {
                    chat_worst()
                };
                let want = if charged { worst } else { 0 };
                assert_eq!(ledger.spent(), want, "HTTP {status}, embeddings {embed}");
                assert_eq!(
                    ledger.available(),
                    10_000_000 - want,
                    "HTTP {status}, embeddings {embed}"
                );
            }
        }
    }

    #[tokio::test]
    async fn an_embedding_that_timed_out_after_it_was_sent_is_charged_and_one_never_connected_is_released(
    ) {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(5)))
            .mount(&s)
            .await;
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas_at(
            &s.uri(),
            key_source(),
            &ledger,
            Duration::from_millis(300),
            Duration::from_millis(100),
        );
        assert_eq!(
            a.call(&embed_req(&["hi"])).await.unwrap_err(),
            ProviderError::Timeout
        );
        assert_eq!(ledger.spent(), embed_worst(&ledger, &["hi"]));

        let ledger = Arc::new(Ledger::new(10_000_000));
        // A closed loopback port. This test requires `Network` (a refused connection is a network fault), not `Timeout` (a
        // deadline expired). Windows reports the refusal only after several seconds (SYN retransmits), so the deadlines are
        // generous: a short connect timeout would end the attempt first and turn the refusal into `Timeout` there. Either
        // way nothing was sent, which the ledger assertion below checks.
        let a = saas_at(
            "http://127.0.0.1:1",
            key_source(),
            &ledger,
            Duration::from_secs(30),
            Duration::from_secs(30),
        );
        assert_eq!(
            a.call(&embed_req(&["hi"])).await.unwrap_err(),
            ProviderError::Network
        );
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    #[tokio::test]
    async fn a_credential_that_vanishes_after_the_reservation_releases_it() {
        let s = MockServer::start().await;
        let creds = super::super::test_support::Vanishing::new("sk-test");
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas_at(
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
            a.call(&embed_req(&["hi"])).await.unwrap_err(),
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
        let a = saas_at(
            &format!("https://{addr}"), // the connect hangs before any TLS; a remote provider must be https
            key_source(),
            &ledger,
            Duration::from_millis(400),
            Duration::from_secs(30),
        );
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::Timeout
        );
        assert_eq!((ledger.spent(), ledger.available()), (0, 10_000_000));
    }

    #[test]
    fn the_default_connect_timeout_is_applied() {
        assert_eq!(
            OpenAiCompatConfig::ollama("m").connect_timeout,
            Duration::from_secs(10)
        );
    }

    // ---- names are checked where they resolve, at connect time ----

    fn fake_lookup(
        table: &'static [(&'static str, &'static [&'static str])],
        calls: &Arc<std::sync::atomic::AtomicUsize>,
    ) -> Lookup {
        let calls = calls.clone();
        Arc::new(move |host: &str| {
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            match table.iter().find(|(n, _)| *n == host) {
                Some((_, ips)) => Ok(ips.iter().map(|i| i.parse().unwrap()).collect()),
                None => Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "no such name",
                )),
            }
        })
    }

    /// An adapter of the real constructor path, only with the resolver's name lookup replaced.
    fn named(
        host: &str,
        server: &MockServer,
        locality: Locality,
        lookup: Lookup,
    ) -> OpenAiCompatAdapter {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.locality = locality;
        c.base_url = format!("http://{host}:{}", server.address().port());
        c.timeout = Duration::from_secs(5);
        OpenAiCompatAdapter::build_with_lookup(c, None, None, lookup, |b| b).unwrap()
    }

    async fn answers(s: &MockServer) {
        serve(s, 200, chat_ok("ok", "stop")).await;
    }

    #[tokio::test]
    async fn a_home_name_that_resolves_to_a_private_address_is_used() {
        static T: &[(&str, &[&str])] = &[
            ("nas.lan", &["127.0.0.1"]),
            ("nas.lan.", &["127.0.0.1"]),
            ("x.local.", &["::1"]),
        ];
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let s = MockServer::start().await;
        answers(&s).await;
        for host in ["nas.lan", "nas.lan."] {
            let before = calls.load(std::sync::atomic::Ordering::SeqCst);
            let a = named(host, &s, Locality::Home, fake_lookup(T, &calls));
            assert_eq!(
                calls.load(std::sync::atomic::Ordering::SeqCst),
                before,
                "no lookup at construction"
            );
            assert!(a.call(&text("hi")).await.is_ok(), "{host}");
        }
        assert!(
            calls.load(std::sync::atomic::Ordering::SeqCst) >= 2,
            "resolved when connecting"
        );
    }

    #[tokio::test]
    async fn a_name_that_resolves_outside_the_locality_is_refused_and_nothing_is_sent() {
        // `evil.lan` and `x.local.` pass the name check; where they point decides
        static T: &[(&str, &[&str])] = &[
            ("evil.lan", &["8.8.8.8"]),
            ("x.local.", &["2606:4700::1111"]),
            ("mixed.lan", &["127.0.0.1", "8.8.8.8"]),
            ("mixed6.lan", &["::1", "2606:4700::1111"]),
            ("meta.lan", &["169.254.169.254"]),
            ("empty.lan", &[]),
            ("localhost.", &["93.184.216.34"]),
            ("lan-for-device.lan", &["10.0.1.5"]),
        ];
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        // a server that is reachable on loopback: a mixed answer must be refused even though one address would have worked
        let s = MockServer::start().await;
        answers(&s).await;
        for host in [
            "evil.lan",
            "x.local.",
            "mixed.lan",
            "mixed6.lan",
            "meta.lan",
            "empty.lan",
            "unknown.lan",
        ] {
            let a = named(host, &s, Locality::Home, fake_lookup(T, &calls));
            assert_eq!(
                a.call(&text("hi")).await.unwrap_err(),
                ProviderError::Unavailable,
                "{host}"
            );
        }
        // Device: loopback only. `localhost.` that does not resolve to loopback, and a private (non-loopback) answer, are refused
        for host in ["localhost.", "lan-for-device.lan"] {
            // (the second needs a Device name; the name check is by the base URL, so use the one that is accepted for Device)
            let name = if host == "localhost." {
                host
            } else {
                "localhost"
            };
            static D: &[(&str, &[&str])] = &[
                ("localhost", &["10.0.1.5"]),
                ("localhost.", &["93.184.216.34"]),
            ];
            let a = named(name, &s, Locality::Device, fake_lookup(D, &calls));
            assert_eq!(
                a.call(&text("hi")).await.unwrap_err(),
                ProviderError::Unavailable,
                "{name}"
            );
        }
        assert_eq!(
            s.received_requests().await.unwrap().len(),
            0,
            "nothing was sent to anything"
        );
    }

    #[tokio::test]
    async fn a_device_name_that_resolves_to_loopback_is_used() {
        static T: &[(&str, &[&str])] = &[("localhost.", &["127.0.0.1", "::1"])];
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let s = MockServer::start().await;
        answers(&s).await;
        let a = named("localhost.", &s, Locality::Device, fake_lookup(T, &calls));
        assert!(a.call(&text("hi")).await.is_ok());
    }

    #[tokio::test]
    async fn an_ip_literal_host_never_reaches_the_resolver() {
        static T: &[(&str, &[&str])] = &[];
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let s = MockServer::start().await;
        answers(&s).await;
        for locality in [Locality::Device, Locality::Home] {
            let a = named("127.0.0.1", &s, locality, fake_lookup(T, &calls));
            assert!(a.call(&text("hi")).await.is_ok());
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_remote_provider_resolves_names_normally() {
        // the class resolver is for Device and Home only: a SaaS name is not subject to it. A remote provider must be https, and a
        // name gets no plain-http exception, so the name points at a bare TCP listener: the connection it accepts proves the system
        // resolver resolved `localhost` (the TLS handshake then fails, which is not what is tested here).
        use std::sync::atomic::{AtomicUsize, Ordering};
        static T: &[(&str, &[&str])] = &[];
        let calls = Arc::new(AtomicUsize::new(0));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
        let port = listener.local_addr().expect("local address").port();
        let accepted = Arc::new(AtomicUsize::new(0));
        let counter = accepted.clone();
        std::thread::spawn(move || {
            while let Ok((conn, _)) = listener.accept() {
                counter.fetch_add(1, Ordering::SeqCst);
                drop(conn);
            }
        });
        let mut c = OpenAiCompatConfig::ollama("test-model");
        c.locality = Locality::Saas;
        c.credential_name = Some("key".into());
        c.base_url = format!("https://localhost:{port}");
        let a = OpenAiCompatAdapter::build_with_lookup(
            c,
            Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
            Some(Budget {
                ledger: Arc::new(Ledger::new(10_000_000)),
                pricing: PAID,
            }),
            fake_lookup(T, &calls),
            |b| b.no_proxy(),
        )
        .unwrap();
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::Network,
            "no TLS server listens"
        );
        assert!(
            accepted.load(Ordering::SeqCst) >= 1,
            "`localhost` was resolved and connected to"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "the fake lookup is not installed for a remote provider"
        );
    }

    #[test]
    fn unique_local_addresses_are_home_and_nothing_else_near_them_is() {
        for u in [
            "http://[fd00::1]:1",
            "http://[fc00::1]:1",
            "http://[fdff:ffff::1]:1",
        ] {
            assert!(adapter_at(u, Locality::Home).is_ok(), "{u}");
        }
        for u in [
            "http://[fe00::1]:1",
            "http://[fb00::1]:1",
            "http://[fe80::1]:1",
            "http://[2001:db8::1]:1",
            "http://100.64.0.1:1",
        ] {
            assert_eq!(
                adapter_at(u, Locality::Home).err(),
                Some(ConfigError::HomeMustBePrivate),
                "{u}"
            );
        }
    }

    #[test]
    fn a_user_name_alone_or_a_password_alone_is_refused() {
        for u in [
            "http://user@127.0.0.1:1",
            "http://:secret@127.0.0.1:1",
            "http://user:@127.0.0.1:1",
        ] {
            assert_eq!(
                adapter_at(u, Locality::Device).err(),
                Some(ConfigError::BadUrl),
                "{u}"
            );
        }
    }

    /// What the resolver itself says about a name, without connecting anywhere (so private, non-loopback answers can be tried).
    /// What the resolver says for a name whose answer is not all inside the class it was built for.
    const OUT_OF_CLASS: &str = "the name does not resolve to an address in the provider's locality";

    async fn resolved(
        class: AddrClass,
        name: &str,
        ips: &'static [&'static str],
    ) -> Result<Vec<IpAddr>, String> {
        use reqwest::dns::Resolve;
        let lookup: Lookup =
            Arc::new(move |_| Ok(ips.iter().map(|i| i.parse().unwrap()).collect()));
        let r = ClassResolver { class, lookup };
        r.resolve(name.parse().unwrap())
            .await
            .map(|addrs| addrs.map(|a| a.ip()).collect())
            .map_err(|e| e.to_string())
    }

    #[tokio::test]
    async fn the_resolver_allows_exactly_the_class_of_the_locality() {
        // Home: private, unique-local, loopback
        for ips in [
            &["10.0.1.5"][..],
            &["10.0.0.1", "172.16.0.9"],
            &["fd00::1"],
            &["fc00::1", "127.0.0.1"],
        ] {
            let ips: &'static [&'static str] = Box::leak(ips.to_vec().into_boxed_slice());
            assert!(
                resolved(AddrClass::Home, "nas.lan", ips).await.is_ok(),
                "{ips:?}"
            );
        }
        // Device: loopback only, so a private address is refused for it (and one non-loopback address anywhere refuses the whole answer)
        assert!(
            resolved(AddrClass::Loopback, "localhost.", &["127.0.0.1", "::1"])
                .await
                .is_ok()
        );
        for ips in [
            &["10.0.1.5"][..],
            &["127.0.0.1", "10.0.1.5"],
            &["fd00::1"],
            &[],
        ] {
            let ips: &'static [&'static str] = Box::leak(ips.to_vec().into_boxed_slice());
            assert_eq!(
                resolved(AddrClass::Loopback, "localhost.", ips).await,
                Err(OUT_OF_CLASS.to_string()),
                "{ips:?}"
            );
        }
        // Home still refuses public, link-local and CGNAT answers
        for ips in [
            &["8.8.8.8"][..],
            &["169.254.169.254"],
            &["100.64.0.1"],
            &["fe80::1"],
            &["10.0.1.5", "1.1.1.1"],
            &[],
        ] {
            let ips: &'static [&'static str] = Box::leak(ips.to_vec().into_boxed_slice());
            assert_eq!(
                resolved(AddrClass::Home, "nas.lan", ips).await,
                Err(OUT_OF_CLASS.to_string()),
                "{ips:?}"
            );
        }
    }

    #[test]
    fn each_locality_is_held_to_its_own_class() {
        assert_eq!(AddrClass::of(Locality::Device), Some(AddrClass::Loopback));
        assert_eq!(AddrClass::of(Locality::Home), Some(AddrClass::Home));
        assert_eq!(AddrClass::of(Locality::Saas), None);
        assert_eq!(AddrClass::of(Locality::Unspecified), None);
    }

    // ---- every household suffix is checked where it resolves, never trusted for the suffix alone ----

    #[tokio::test]
    async fn household_suffixes_are_used_only_when_they_resolve_inside_the_home() {
        static T: &[(&str, &[&str])] = &[
            // private, unique-local or loopback: used
            ("nas.local", &["127.0.0.1"]),
            ("nas.lan", &["127.0.0.1"]),
            ("nas.home.arpa", &["127.0.0.1"]),
            // public: refused
            ("pub.local", &["93.184.216.34"]),
            ("pub.lan", &["93.184.216.34"]),
            ("pub.home.arpa", &["93.184.216.34"]),
            ("pub6.home.arpa", &["2606:4700::1111"]),
            ("cgnat.local", &["100.64.0.1"]),
            ("meta.home.arpa", &["169.254.169.254"]),
            ("mixed.local", &["127.0.0.1", "93.184.216.34"]),
            ("none.local", &[]),
            // the unresolvable names (`gone.*`) are not in the table: the lookup fails
        ];
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let s = MockServer::start().await;
        answers(&s).await;
        for host in ["nas.local", "nas.lan", "nas.home.arpa"] {
            let a = named(host, &s, Locality::Home, fake_lookup(T, &calls));
            assert!(a.call(&text("hi")).await.is_ok(), "{host}");
        }
        let used = s.received_requests().await.unwrap().len();
        assert_eq!(used, 3);
        for host in [
            "pub.local",
            "pub.lan",
            "pub.home.arpa",
            "pub6.home.arpa",
            "cgnat.local",
            "meta.home.arpa",
            "mixed.local",
            "none.local",
            "gone.local",
            "gone.lan",
            "gone.home.arpa",
        ] {
            let a = named(host, &s, Locality::Home, fake_lookup(T, &calls));
            assert_eq!(
                a.call(&text("hi")).await.unwrap_err(),
                ProviderError::Unavailable,
                "{host}: fails closed"
            );
            assert_eq!(
                a.list_models().await.unwrap_err(),
                ProviderError::Unavailable,
                "{host}: listing too"
            );
        }
        assert_eq!(
            s.received_requests().await.unwrap().len(),
            used,
            "nothing reached the server through a name that resolves outside the home or not at all"
        );
    }

    #[test]
    fn a_suffix_is_only_a_suffix_after_a_dot() {
        // `evillocal`, `notlan`, `lan` or `local` alone are not household names; nor is a suffix in the middle
        for u in [
            "http://evillocal:1",
            "http://notlan:1",
            "http://local:1",
            "http://lan:1",
            "http://home.arpa.evil.example:1",
            "http://nas.local.evil.example:1",
        ] {
            assert_eq!(
                adapter_at(u, Locality::Home).err(),
                Some(ConfigError::HomeMustBePrivate),
                "{u}"
            );
        }
    }

    // ---- model listings: bounded and fail closed ----

    async fn listing(s: &MockServer, p: &str, status: u16, body: Value) {
        Mock::given(method("GET"))
            .and(path(p))
            .respond_with(ResponseTemplate::new(status).set_body_json(body))
            .mount(s)
            .await;
    }

    #[tokio::test]
    async fn list_models_reads_the_openai_and_the_ollama_listing() {
        let s = MockServer::start().await;
        listing(
            &s,
            "/v1/models",
            200,
            json!({"object":"list","data":[{"id":"qwen2.5:7b","object":"model"},{"id":"gemma4:12b"}]}),
        )
        .await;
        listing(
            &s,
            "/api/tags",
            200,
            json!({"models":[{"name":"llama3.2:3b","model":"llama3.2:3b","size":2019393189,"details":{"family":"llama"}}]}),
        )
        .await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        assert_eq!(a.list_models().await.unwrap(), ["qwen2.5:7b", "gemma4:12b"]);
        assert_eq!(a.list_ollama_models().await.unwrap(), ["llama3.2:3b"]);
        // an empty listing is a valid answer, not an error
        let e = MockServer::start().await;
        listing(&e, "/v1/models", 200, json!({"data": []})).await;
        let a = OpenAiCompatAdapter::new(cfg(&e), None, None).unwrap();
        assert!(a.list_models().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_malformed_listing_fails_closed_and_is_never_partial() {
        let long = "m".repeat(MAX_MODEL_ID_BYTES + 1);
        let too_many: Vec<Value> = (0..=MAX_LISTED_MODELS)
            .map(|i| json!({"id": format!("m{i}")}))
            .collect();
        for body in [
            json!(null),
            json!([]),
            json!({}),
            json!({"data": {}}),
            json!({"data": "qwen"}),
            json!({"data": [{"id": "ok"}, {"name": "no id"}]}),
            json!({"data": [{"id": "ok"}, {"id": 7}]}),
            json!({"data": [{"id": "ok"}, {"id": ""}]}),
            json!({"data": [{"id": "ok"}, {"id": "a\nb"}]}),
            json!({"data": [{"id": "ok"}, {"id": "a\u{0}b"}]}),
            json!({"data": [{"id": long}]}),
            json!({"data": too_many}),
        ] {
            let s = MockServer::start().await;
            listing(&s, "/v1/models", 200, body.clone()).await;
            let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
            assert_eq!(a.list_models().await, Err(ProviderError::Other), "{body}");
            assert_eq!(
                a.discover_models("2026-12-02").await.unwrap_err(),
                ProviderError::Other,
                "{body}"
            );
            assert!(!a.health().await);
        }
        // not JSON at all
        let s = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_string("<html>login</html>"))
            .mount(&s)
            .await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        assert_eq!(a.list_ollama_models().await, Err(ProviderError::Other));
        // Ollama's shape on the OpenAI path, and the other way round
        let s = MockServer::start().await;
        listing(&s, "/v1/models", 200, json!({"models":[{"name":"x"}]})).await;
        listing(&s, "/api/tags", 200, json!({"data":[{"id":"x"}]})).await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        assert_eq!(a.list_models().await, Err(ProviderError::Other));
        assert_eq!(a.list_ollama_models().await, Err(ProviderError::Other));
    }

    #[tokio::test]
    async fn an_oversized_listing_is_refused() {
        // valid JSON, one byte over the cap
        let pad = MAX_LISTING_BYTES - r#"{"data":[],"pad":""}"#.len() + 1;
        let big = json!({"data": [], "pad": "x".repeat(pad)});
        assert_eq!(
            serde_json::to_vec(&big).unwrap().len(),
            MAX_LISTING_BYTES + 1
        );
        let s = MockServer::start().await;
        listing(&s, "/v1/models", 200, big).await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        assert_eq!(a.list_models().await, Err(ProviderError::Other));
        // exactly at the cap is read
        let fits = json!({"data": [], "pad": "x".repeat(pad - 1)});
        let s = MockServer::start().await;
        listing(&s, "/v1/models", 200, fits).await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        assert!(a.list_models().await.unwrap().is_empty());
    }

    /// The most a listing may hold, exactly: 4096 entries are accepted, 4097 are refused, on both listing endpoints. (The ids are short,
    /// so 4096 of them fit under [`MAX_LISTING_BYTES`]: it is the entry count that is under test, not the byte cap.)
    #[tokio::test]
    async fn a_listing_of_exactly_the_entry_limit_is_accepted_and_one_more_is_refused() {
        let entries = |n: usize, field: &str| -> Vec<Value> {
            (0..n).map(|i| json!({ field: format!("m{i}") })).collect()
        };
        let s = MockServer::start().await;
        listing(
            &s,
            "/v1/models",
            200,
            json!({"data": entries(MAX_LISTED_MODELS, "id")}),
        )
        .await;
        listing(
            &s,
            "/api/tags",
            200,
            json!({"models": entries(MAX_LISTED_MODELS, "name")}),
        )
        .await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        let want: Vec<String> = (0..MAX_LISTED_MODELS).map(|i| format!("m{i}")).collect();
        assert_eq!(a.list_models().await.unwrap(), want);
        assert_eq!(a.list_ollama_models().await.unwrap(), want);
        assert_eq!(a.discover_models("2026-12-09").await.unwrap().len(), 4096);

        let s = MockServer::start().await;
        listing(
            &s,
            "/v1/models",
            200,
            json!({"data": entries(MAX_LISTED_MODELS + 1, "id")}),
        )
        .await;
        listing(
            &s,
            "/api/tags",
            200,
            json!({"models": entries(MAX_LISTED_MODELS + 1, "name")}),
        )
        .await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        assert_eq!(a.list_models().await, Err(ProviderError::Other));
        assert_eq!(a.list_ollama_models().await, Err(ProviderError::Other));
    }

    /// The longest id, exactly: 256 bytes are accepted, 257 are refused, on both listing endpoints. The limit is in **bytes**, so a
    /// 257-byte id of 129 characters is refused, which a count of characters would let through.
    #[tokio::test]
    async fn a_model_id_of_exactly_the_length_limit_is_accepted_and_one_more_byte_is_refused() {
        assert_eq!(MAX_MODEL_ID_BYTES, 256);
        let at_limit = [
            "m".repeat(MAX_MODEL_ID_BYTES),
            // 128 two-byte characters: 256 bytes
            "\u{e9}".repeat(MAX_MODEL_ID_BYTES / 2),
        ];
        for id in &at_limit {
            assert_eq!(id.len(), MAX_MODEL_ID_BYTES);
            let s = MockServer::start().await;
            listing(&s, "/v1/models", 200, json!({"data": [{"id": id}]})).await;
            listing(&s, "/api/tags", 200, json!({"models": [{"name": id}]})).await;
            let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
            assert_eq!(a.list_models().await.unwrap(), [id.as_str()]);
            assert_eq!(a.list_ollama_models().await.unwrap(), [id.as_str()]);
        }
        let over = [
            "m".repeat(MAX_MODEL_ID_BYTES + 1),
            // 128 two-byte characters and one more byte: 129 characters, 257 bytes
            format!("{}a", "\u{e9}".repeat(MAX_MODEL_ID_BYTES / 2)),
        ];
        for id in &over {
            assert_eq!(id.len(), MAX_MODEL_ID_BYTES + 1);
            let s = MockServer::start().await;
            listing(&s, "/v1/models", 200, json!({"data": [{"id": id}]})).await;
            listing(&s, "/api/tags", 200, json!({"models": [{"name": id}]})).await;
            let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
            assert_eq!(a.list_models().await, Err(ProviderError::Other));
            assert_eq!(a.list_ollama_models().await, Err(ProviderError::Other));
        }
    }

    /// A server that answers every request with `body` as a **chunked** reply (no length announced), in chunks of `chunk` bytes, so
    /// only the running total in `read_capped` can enforce the cap. Returns `host:port`.
    fn chunked_server_serving(body: Vec<u8>, chunk: usize) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
        let addr = listener.local_addr().expect("local address").to_string();
        std::thread::spawn(move || {
            while let Ok((mut conn, _)) = listener.accept() {
                let mut buf = [0u8; 65536];
                let _ = conn.read(&mut buf);
                let head = b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n";
                // a refused reply makes the client hang up part way: the write errors are the expected end of it
                let _ = conn.write_all(head);
                for part in body.chunks(chunk) {
                    let mut framed = format!("{:x}\r\n", part.len()).into_bytes();
                    framed.extend_from_slice(part);
                    framed.extend_from_slice(b"\r\n");
                    if conn.write_all(&framed).is_err() {
                        return;
                    }
                }
                let _ = conn.write_all(b"0\r\n\r\n");
            }
        });
        addr
    }

    /// A chunked reply of **valid JSON** is held to the cap by the running total alone: exactly `MAX_RESPONSE_BYTES` is read, one byte
    /// more is `InvalidResponse`. The body is valid JSON either way (padded with trailing whitespace), so if the per-chunk check in
    /// `read_capped` were removed, the over-cap reply would be read whole and parsed as an answer, and this test would fail.
    #[tokio::test]
    async fn a_chunked_reply_of_valid_json_is_read_up_to_the_cap_and_refused_one_byte_past_it() {
        // a chunk size that does not divide the cap, so the last chunk is the one that crosses it
        const CHUNK: usize = 10_000;
        assert_ne!(MAX_RESPONSE_BYTES % CHUNK, 0);
        let pad_to = |head: &str, bytes: usize| -> Vec<u8> {
            assert!(head.len() <= bytes);
            format!("{head}{}", " ".repeat(bytes - head.len())).into_bytes()
        };
        let chat = serde_json::to_string(&chat_ok("fits", "stop")).unwrap();
        let embedding = r#"{"data":[{"embedding":[1.0]}]}"#;
        let listing_head = r#"{"data":[{"id":"fits"}]}"#;
        let adapter_for = |body: Vec<u8>| {
            let mut c = OpenAiCompatConfig::ollama("m");
            c.base_url = format!("http://{}", chunked_server_serving(body, CHUNK));
            c.embedding_model = Some("e".into());
            c.timeout = Duration::from_secs(20);
            OpenAiCompatAdapter::new(c, None, None).unwrap()
        };

        // exactly the cap: read, parsed and answered
        let a = adapter_for(pad_to(&chat, MAX_RESPONSE_BYTES));
        assert_eq!(out(&a.call(&text("q")).await.unwrap()), "fits");
        let a = adapter_for(pad_to(embedding, MAX_RESPONSE_BYTES));
        let reply = a.call(&embed_req(&["q"])).await.unwrap();
        match reply.output {
            Output::Embeddings(e) => assert_eq!(e.vectors, [vec![1.0f32]]),
            o => panic!("{o:?}"),
        }
        let a = adapter_for(pad_to(listing_head, MAX_LISTING_BYTES));
        assert_eq!(a.list_models().await.unwrap(), ["fits"]);

        // one byte past it: refused, as the class of an untrustworthy reply, never as a transport fault
        let a = adapter_for(pad_to(&chat, MAX_RESPONSE_BYTES + 1));
        assert_eq!(
            a.call(&text("q")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        let a = adapter_for(pad_to(embedding, MAX_RESPONSE_BYTES + 1));
        assert_eq!(
            a.call(&embed_req(&["q"])).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        // a listing over the cap is `Other`, like every refused listing
        let a = adapter_for(pad_to(listing_head, MAX_LISTING_BYTES + 1));
        assert_eq!(a.list_models().await, Err(ProviderError::Other));
    }

    #[tokio::test]
    async fn an_endless_chunked_listing_is_cut_off_at_the_cap() {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = format!(
            "http://{}",
            super::super::test_support::endless_chunked_server()
        );
        c.timeout = Duration::from_secs(20);
        let a = OpenAiCompatAdapter::new(c, None, None).unwrap();
        assert_eq!(a.list_models().await, Err(ProviderError::Other));
        assert_eq!(a.list_ollama_models().await, Err(ProviderError::Other));
    }

    #[tokio::test]
    async fn a_listing_is_never_redirected() {
        use super::super::test_support::{received, redirector_and_trap};
        for status in [301u16, 302, 303, 307, 308] {
            for locality in [Locality::Device, Locality::Home, Locality::Saas] {
                let (redirector, trap) = redirector_and_trap(status).await;
                let a = if locality == Locality::Saas {
                    saas(
                        &redirector,
                        &Arc::new(Ledger::new(10_000_000)),
                        PAID,
                        Duration::from_secs(5),
                    )
                    .unwrap()
                } else {
                    let mut c = cfg(&redirector);
                    c.locality = locality;
                    OpenAiCompatAdapter::new(c, None, None).unwrap()
                };
                assert_eq!(
                    a.list_models().await,
                    Err(ProviderError::Other),
                    "{status} {locality:?}"
                );
                assert_eq!(
                    a.list_ollama_models().await,
                    Err(ProviderError::Other),
                    "{status} {locality:?}"
                );
                assert_eq!(received(&redirector).await, 2);
                assert_eq!(received(&trap).await, 0, "{status} {locality:?}");
            }
        }
    }

    #[tokio::test]
    async fn a_listing_error_status_is_classified_and_the_key_is_sent() {
        let s = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("authorization", "Bearer sk-test"))
            .respond_with(
                ResponseTemplate::new(401).set_body_json(json!({"error":{"message":"bad key"}})),
            )
            .mount(&s)
            .await;
        let a = saas(
            &s,
            &Arc::new(Ledger::new(10_000_000)),
            PAID,
            Duration::from_secs(5),
        )
        .unwrap();
        assert_eq!(a.list_models().await, Err(ProviderError::Auth));
        // an error status with an oversized body is still classified by its status
        let s = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(503).set_body_string("x".repeat(MAX_LISTING_BYTES + 1)),
            )
            .mount(&s)
            .await;
        let a = OpenAiCompatAdapter::new(cfg(&s), None, None).unwrap();
        assert_eq!(a.list_models().await, Err(ProviderError::Overloaded));
    }

    // ---- Sprint 2 / Slice 1.1b: remote-proxied (Ollama `:cloud`) models and bounded, fail-closed chat replies ----

    const CLOUD_IDS: [&str; 6] = [
        "kimi-k2.6:cloud",
        "kimi-k2.6:CLOUD",
        "kimi-k2.6:Cloud",
        "  kimi-k2.6:cloud  ",
        "gpt-oss:120b-cloud",
        "qwen3-coder:480B-CLOUD",
    ];

    /// A Device (or Home) adapter on the loopback mock `s`, for chat `model`.
    fn local_for(s: &MockServer, locality: Locality, model: &str) -> OpenAiCompatAdapter {
        let mut c = cfg(s);
        c.locality = locality;
        c.model = model.into();
        OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy()).unwrap()
    }

    /// A budget for a remote-proxied model's calls: `micro` micro-dollars at the `PAID` prices.
    fn proxied_budget(micro: u64) -> (Arc<Ledger>, Budget) {
        let ledger = Arc::new(Ledger::new(micro));
        let b = Budget {
            ledger: ledger.clone(),
            pricing: PAID,
        };
        (ledger, b)
    }

    #[tokio::test]
    async fn a_cloud_proxied_model_on_a_loopback_server_is_refused_before_anything_is_sent() {
        for model in CLOUD_IDS {
            for locality in [Locality::Device, Locality::Home] {
                let s = answering(chat_ok("leaked", "stop")).await;
                let a = local_for(&s, locality, model);
                assert_eq!(a.info().locality, Locality::Saas, "{model:?} {locality:?}");
                assert_eq!(
                    a.call(&text("private household notes")).await.unwrap_err(),
                    ProviderError::EgressRefused,
                    "{model:?} {locality:?}"
                );
                assert_eq!(
                    s.received_requests().await.unwrap().len(),
                    0,
                    "{model:?} {locality:?}: nothing may reach the server"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_cloud_proxied_embedding_model_is_refused_and_marks_the_provider_saas() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"data":[{"embedding":[1.0,0.0]}],"usage":{"prompt_tokens":1}}),
            ))
            .mount(&s)
            .await;
        let mut c = cfg(&s);
        c.embedding_model = Some("nomic-embed:CLOUD ".into());
        let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy()).unwrap();
        assert_eq!(a.info().locality, Locality::Saas);
        assert_eq!(
            a.call(&embed_req(&["secret"])).await.unwrap_err(),
            ProviderError::EgressRefused
        );
        assert_eq!(s.received_requests().await.unwrap().len(), 0);
    }

    #[tokio::test]
    async fn a_local_model_on_the_same_server_is_still_device_and_answers() {
        for model in ["llama3.2:3b", "cloud:7b", "cloudy", "qwen3:8b-cloudless"] {
            let s = answering(chat_ok("hi", "stop")).await;
            let a = local_for(&s, Locality::Device, model);
            assert_eq!(a.info().locality, Locality::Device, "{model}");
            assert_eq!(out(&a.call(&text("q")).await.unwrap()), "hi", "{model}");
        }
    }

    #[tokio::test]
    async fn the_opt_in_to_a_proxied_model_refuses_prices_that_cannot_cap_a_call() {
        let s = MockServer::start().await;
        for pricing in [
            Pricing::default(),
            Pricing {
                input_micro_per_mtok: 1_000_000,
                ..Pricing::default()
            },
            Pricing {
                output_micro_per_mtok: 2_000_000,
                ..Pricing::default()
            },
        ] {
            let b = Budget {
                ledger: Arc::new(Ledger::new(10_000_000)),
                pricing,
            };
            assert!(
                matches!(
                    local_for(&s, Locality::Device, "kimi-k2.6:cloud")
                        .allow_remote_proxied_models(b),
                    Err(ConfigError::UnpricedProvider)
                ),
                "{pricing:?}"
            );
        }
        // an embedding model on the adapter needs the input rate as well
        let mut c = cfg(&s);
        c.model = "kimi-k2.6:cloud".into();
        c.embedding_model = Some("nomic-embed".into());
        let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy()).unwrap();
        let b = Budget {
            ledger: Arc::new(Ledger::new(10_000_000)),
            pricing: Pricing {
                output_micro_per_mtok: 2_000_000,
                ..Pricing::default()
            },
        };
        assert!(matches!(
            a.allow_remote_proxied_models(b),
            Err(ConfigError::UnpricedProvider)
        ));
    }

    #[tokio::test]
    async fn a_proxied_model_without_the_opt_in_is_still_refused_and_nothing_is_charged() {
        let s = answering(chat_ok("leaked", "stop")).await;
        let a = local_for(&s, Locality::Home, "kimi-k2.6:cloud");
        assert_eq!(
            a.call(&text("q")).await.unwrap_err(),
            ProviderError::EgressRefused
        );
        assert!(s.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_call_to_a_proxied_model_after_the_opt_in_is_reserved_settled_and_charged() {
        for locality in [Locality::Device, Locality::Home] {
            let s = answering(chat_ok("from the cloud", "stop")).await;
            let (ledger, b) = proxied_budget(10_000_000);
            let a = local_for(&s, locality, "kimi-k2.6:cloud")
                .allow_remote_proxied_models(b)
                .unwrap();
            assert_eq!(a.info().locality, Locality::Saas);
            let r = a.call(&text("hi")).await.unwrap();
            assert_eq!(out(&r), "from the cloud");
            // settled from the reply's usage (7 in, 3 out), not left reserved and not free
            let cost = PAID.cost(&Usage {
                input_tokens: 7,
                output_tokens: 3,
                ..Usage::default()
            });
            assert!(cost > 0);
            assert_eq!(ledger.spent(), cost, "{locality:?}");
            assert_eq!(ledger.available(), 10_000_000 - cost, "{locality:?}");
        }
    }

    #[tokio::test]
    async fn a_call_to_a_proxied_model_that_does_not_fit_the_budget_is_refused_before_it_is_sent() {
        let s = answering(chat_ok("from the cloud", "stop")).await;
        // one micro-dollar cannot cover the worst case of 50 output tokens
        let (ledger, b) = proxied_budget(1);
        let a = local_for(&s, Locality::Device, "kimi-k2.6:cloud")
            .allow_remote_proxied_models(b)
            .unwrap();
        assert_eq!(
            a.call(&text("hi")).await.unwrap_err(),
            ProviderError::BudgetExceeded
        );
        assert!(s.received_requests().await.unwrap().is_empty());
        assert_eq!(ledger.spent(), 0);
        assert_eq!(ledger.available(), 1);
    }

    #[tokio::test]
    async fn a_failed_call_to_a_proxied_model_releases_its_reservation() {
        let s = MockServer::start().await;
        serve(&s, 401, json!({"error":"no"})).await;
        let (ledger, b) = proxied_budget(10_000_000);
        let a = local_for(&s, Locality::Device, "kimi-k2.6:cloud")
            .allow_remote_proxied_models(b)
            .unwrap();
        assert!(a.call(&text("hi")).await.is_err());
        assert_eq!(ledger.spent(), 0);
        assert_eq!(ledger.available(), 10_000_000);
    }

    #[tokio::test]
    async fn a_local_model_on_the_same_adapter_is_not_charged_to_the_opt_in_budget() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"data":[{"embedding":[1.0,0.0]}],"usage":{"prompt_tokens":2000}}),
            ))
            .mount(&s)
            .await;
        serve(&s, 200, chat_ok("from the cloud", "stop")).await;
        let mut c = cfg(&s);
        c.model = "kimi-k2.6:cloud".into();
        c.embedding_model = Some("nomic-embed".into());
        let (ledger, b) = proxied_budget(10_000_000);
        let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy())
            .unwrap()
            .allow_remote_proxied_models(b)
            .unwrap();
        // the local embedding model answers and costs nothing, even with a usage figure that would cost money
        let r = a.call(&embed_req(&["household note"])).await.unwrap();
        assert!(matches!(r.output, Output::Embeddings(_)));
        assert_eq!(ledger.spent(), 0);
        assert_eq!(ledger.available(), 10_000_000);
        // the proxied chat model on the same adapter is charged
        a.call(&text("hi")).await.unwrap();
        assert!(ledger.spent() > 0);
    }

    #[tokio::test]
    async fn a_proxied_embedding_model_after_the_opt_in_is_charged_and_the_local_chat_model_is_not()
    {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"data":[{"embedding":[1.0,0.0]}],"usage":{"prompt_tokens":2000}}),
            ))
            .mount(&s)
            .await;
        serve(&s, 200, chat_ok("local", "stop")).await;
        let mut c = cfg(&s);
        c.embedding_model = Some("embed-model:cloud".into());
        let (ledger, b) = proxied_budget(10_000_000);
        let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy())
            .unwrap()
            .allow_remote_proxied_models(b)
            .unwrap();
        a.call(&text("hi")).await.unwrap();
        assert_eq!(ledger.spent(), 0, "the local chat model is free");
        a.call(&embed_req(&["household note"])).await.unwrap();
        assert_eq!(
            ledger.spent(),
            PAID.cost(&Usage {
                input_tokens: 2000,
                ..Usage::default()
            })
        );
    }

    #[tokio::test]
    async fn through_the_executor_a_cloud_proxied_model_needs_an_explicit_saas_rule_and_the_opt_in()
    {
        let label = Label::new(
            SourceKind::HouseholdFile,
            &["notes"],
            &[Subject::person("a", AgeBand::Adult)],
        );
        let run = |a: OpenAiCompatAdapter, p: Policy| {
            let label = label.clone();
            async move {
                let a: Arc<dyn ProviderAdapter> = Arc::new(a);
                let sink = VecSink::default();
                let r = run_chain(
                    &[a],
                    &p,
                    &label,
                    &text("private"),
                    &ChainConfig::new(Purpose::Answer, 1),
                    &sink,
                )
                .await;
                let recs = sink.0.lock().unwrap().clone();
                (r, recs)
            }
        };
        let explicit = Policy {
            version: 7,
            rules: vec![Rule::allow(
                "ollama-cloud",
                ProviderMatch::Id("ollama".into()),
                &["notes"],
            )],
        };
        for model in CLOUD_IDS {
            // default policy: denied by the policy, the server never sees it, the denial is audited as a SaaS hop
            let s = answering(chat_ok("leaked", "stop")).await;
            let (r, recs) = run(local_for(&s, Locality::Device, model), Policy::default()).await;
            assert!(
                matches!(r, Err(crate::InferenceKitError::RequiresShareable { .. })),
                "{model:?}: {r:?}"
            );
            assert_eq!(s.received_requests().await.unwrap().len(), 0, "{model:?}");
            assert_eq!(recs[0].attempts[0].locality, Locality::Saas);
            // a rule alone does not make the adapter send: it still refuses without the caller's opt-in
            let s = answering(chat_ok("leaked", "stop")).await;
            let (r, _) = run(local_for(&s, Locality::Device, model), explicit.clone()).await;
            assert_eq!(
                r.as_ref().err().map(|e| e.to_string()),
                Some("Remote backend 'chain' request failed: egress_refused".to_string()),
                "{model:?}: {r:?}"
            );
            assert_eq!(s.received_requests().await.unwrap().len(), 0, "{model:?}");
        }
        // the rule AND the opt-in: sent, and recorded as a remote hop under that rule
        let s = answering(chat_ok("from the cloud", "stop")).await;
        let a = local_for(&s, Locality::Device, "kimi-k2.6:cloud")
            .allow_remote_proxied_models(proxied_budget(10_000_000).1)
            .unwrap();
        assert_eq!(
            a.info().locality,
            Locality::Saas,
            "the opt-in does not make it local"
        );
        let (r, recs) = run(a, explicit).await;
        let (reply, rec) = r.unwrap();
        assert_eq!(out(&reply), "from the cloud");
        assert_eq!(rec.attempts[0].locality, Locality::Saas);
        assert_eq!(rec.attempts[0].rules, vec![("ollama-cloud".to_string(), 1)]);
        assert_eq!(recs.len(), 1, "a remote hop is audited");
        // the opt-in alone, with the default policy, is still denied by the policy
        let s = answering(chat_ok("leaked", "stop")).await;
        let a = local_for(&s, Locality::Device, "kimi-k2.6:cloud")
            .allow_remote_proxied_models(proxied_budget(10_000_000).1)
            .unwrap();
        let (r, _) = run(a, Policy::default()).await;
        assert!(
            matches!(r, Err(crate::InferenceKitError::RequiresShareable { .. })),
            "{r:?}"
        );
        assert_eq!(s.received_requests().await.unwrap().len(), 0);
    }

    #[tokio::test]
    async fn listed_cloud_proxied_models_are_labelled_saas_not_device() {
        let s = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"models":[
                {"name":"llama3.2:3b"},{"name":"kimi-k2.6:cloud"},{"name":"gpt-oss:120b-CLOUD"},{"name":"cloud:7b"}]})))
            .mount(&s)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"data":[{"id":"llama3.2:3b"},{"id":"kimi-k2.6:cloud"}]})),
            )
            .mount(&s)
            .await;
        for locality in [Locality::Device, Locality::Home] {
            let a = local_for(&s, locality, "llama3.2:3b");
            assert_eq!(a.info().locality, locality);
            assert_eq!(
                a.list_ollama_models_with_locality().await.unwrap(),
                vec![
                    ("llama3.2:3b".to_string(), locality),
                    ("kimi-k2.6:cloud".to_string(), Locality::Saas),
                    ("gpt-oss:120b-CLOUD".to_string(), Locality::Saas),
                    ("cloud:7b".to_string(), locality),
                ]
            );
            assert_eq!(
                a.list_models_with_locality().await.unwrap(),
                vec![
                    ("llama3.2:3b".to_string(), locality),
                    ("kimi-k2.6:cloud".to_string(), Locality::Saas),
                ]
            );
            let cards = a.discover_models_with_locality("2026-12-02").await.unwrap();
            assert_eq!(
                cards
                    .iter()
                    .map(|(c, l)| (c.model_id.as_str(), *l))
                    .collect::<Vec<_>>(),
                vec![
                    ("llama3.2:3b", locality),
                    ("kimi-k2.6:cloud", Locality::Saas)
                ]
            );
        }
    }

    /// A 200 reply of exactly `bytes` bytes: a valid chat answer padded with trailing whitespace (still valid JSON).
    fn chat_padded_to(bytes: usize) -> String {
        let body = serde_json::to_string(&chat_ok("fits", "stop")).unwrap();
        assert!(body.len() <= bytes);
        format!("{body}{}", " ".repeat(bytes - body.len()))
    }

    async fn serve_raw(s: &MockServer, route: &str, status: u16, body: String) {
        Mock::given(method("POST"))
            .and(path(route))
            .respond_with(
                ResponseTemplate::new(status).set_body_raw(body.into_bytes(), "application/json"),
            )
            .mount(s)
            .await;
    }

    #[tokio::test]
    async fn a_chat_reply_is_read_up_to_1_mib_and_no_further() {
        assert_eq!(MAX_RESPONSE_BYTES, 1 << 20);
        assert_eq!(MAX_RESPONSE_BYTES, MAX_LISTING_BYTES);
        let s = MockServer::start().await;
        serve_raw(
            &s,
            "/v1/chat/completions",
            200,
            chat_padded_to(MAX_RESPONSE_BYTES),
        )
        .await;
        let a = local_for(&s, Locality::Device, "test-model");
        assert_eq!(
            out(&a.call(&text("q")).await.unwrap()),
            "fits",
            "exactly the cap is read"
        );
        // one byte over, announced by Content-Length
        let s = MockServer::start().await;
        serve_raw(
            &s,
            "/v1/chat/completions",
            200,
            chat_padded_to(MAX_RESPONSE_BYTES + 1),
        )
        .await;
        let a = local_for(&s, Locality::Device, "test-model");
        assert_eq!(
            a.call(&text("q")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        // a huge one
        let s = MockServer::start().await;
        serve_raw(
            &s,
            "/v1/chat/completions",
            200,
            chat_padded_to(8 * MAX_RESPONSE_BYTES),
        )
        .await;
        let a = local_for(&s, Locality::Device, "test-model");
        assert_eq!(
            a.call(&text("q")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
    }

    #[tokio::test]
    async fn an_endless_chunked_chat_or_embedding_reply_without_a_length_is_cut_off_at_the_cap() {
        let mut c = OpenAiCompatConfig::ollama("m");
        c.base_url = format!(
            "http://{}",
            super::super::test_support::endless_chunked_server()
        );
        c.embedding_model = Some("e".into());
        c.timeout = Duration::from_secs(20);
        let a = OpenAiCompatAdapter::new(c, None, None).unwrap();
        assert_eq!(
            a.call(&text("q")).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
        assert_eq!(
            a.call(&embed_req(&["q"])).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
    }

    #[tokio::test]
    async fn an_oversized_saas_reply_was_answered_so_it_is_charged_at_the_reserved_worst_case() {
        let base = format!(
            "http://{}",
            super::super::test_support::endless_chunked_server()
        );
        let ledger = Arc::new(Ledger::new(10_000_000));
        let a = saas_at(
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
        assert_eq!(
            ledger.spent(),
            chat_worst(),
            "never zero for a reply that came back"
        );
    }

    #[tokio::test]
    async fn a_malformed_chat_reply_is_invalid_never_an_empty_answer() {
        let cases: Vec<(&str, String)> = vec![
            (
                "truncated",
                r#"{"choices":[{"message":{"content":"hal"#.into(),
            ),
            ("not json", "hello".into()),
            ("empty body", String::new()),
            ("empty object", "{}".into()),
            ("null", "null".into()),
            ("array", "[]".into()),
            ("string", r#""an answer""#.into()),
            ("no choices", r#"{"model":"m","usage":{}}"#.into()),
            ("choices empty", r#"{"choices":[]}"#.into()),
            (
                "choices not array",
                r#"{"choices":{"message":{"content":"x"}}}"#.into(),
            ),
            ("choice not object", r#"{"choices":["x"]}"#.into()),
            (
                "no message",
                r#"{"choices":[{"finish_reason":"stop"}]}"#.into(),
            ),
            ("message string", r#"{"choices":[{"message":"x"}]}"#.into()),
            (
                "no content",
                r#"{"choices":[{"message":{"role":"assistant"}}]}"#.into(),
            ),
            (
                "content null",
                r#"{"choices":[{"message":{"content":null},"finish_reason":"stop"}]}"#.into(),
            ),
            (
                "content number",
                r#"{"choices":[{"message":{"content":42}}]}"#.into(),
            ),
            (
                "content array",
                r#"{"choices":[{"message":{"content":["x"]}}]}"#.into(),
            ),
            (
                "content object",
                r#"{"choices":[{"message":{"content":{"text":"x"}}}]}"#.into(),
            ),
            (
                "content bool",
                r#"{"choices":[{"message":{"content":true}}]}"#.into(),
            ),
            (
                "finish number",
                r#"{"choices":[{"message":{"content":"x"},"finish_reason":7}]}"#.into(),
            ),
            (
                "refusal number",
                r#"{"choices":[{"message":{"content":"x","refusal":5}}]}"#.into(),
            ),
            (
                "tool call no content",
                r#"{"choices":[{"message":{"content":null},"finish_reason":"tool_calls"}]}"#.into(),
            ),
        ];
        for (what, body) in cases {
            let s = MockServer::start().await;
            serve_raw(&s, "/v1/chat/completions", 200, body).await;
            let a = local_for(&s, Locality::Device, "test-model");
            let r = a.call(&text("q")).await;
            assert_eq!(
                r.as_ref().err(),
                Some(&ProviderError::InvalidResponse),
                "{what}: {r:?}"
            );
        }
        // what is well-formed stays an answer: an explicit empty string, and a content filter with no content
        for (body, finish) in [
            (
                r#"{"choices":[{"message":{"content":""},"finish_reason":"length"}]}"#,
                FinishReason::Length,
            ),
            (
                r#"{"choices":[{"message":{"content":null},"finish_reason":"content_filter"}]}"#,
                FinishReason::ContentFilter,
            ),
            (
                r#"{"choices":[{"message":{"content":"x","refusal":null}}]}"#,
                FinishReason::Stop,
            ),
        ] {
            let s = MockServer::start().await;
            serve_raw(&s, "/v1/chat/completions", 200, body.into()).await;
            let a = local_for(&s, Locality::Device, "test-model");
            assert_eq!(a.call(&text("q")).await.unwrap().finish, finish, "{body}");
        }
    }

    #[tokio::test]
    async fn a_malformed_embedding_reply_is_invalid_never_a_short_vector() {
        let cases = [
            ("empty object", "{}"),
            ("data not array", r#"{"data":{}}"#),
            ("no embedding", r#"{"data":[{"index":0}]}"#),
            ("embedding string", r#"{"data":[{"embedding":"1,2"}]}"#),
            ("a string element", r#"{"data":[{"embedding":[1.0,"2"]}]}"#),
            ("a null element", r#"{"data":[{"embedding":[1.0,null]}]}"#),
            ("empty vector", r#"{"data":[{"embedding":[]}]}"#),
            ("wrong count", r#"{"data":[]}"#),
            ("truncated", r#"{"data":[{"embedding":[1.0,"#),
        ];
        for (what, body) in cases {
            let s = MockServer::start().await;
            serve_raw(&s, "/v1/embeddings", 200, body.into()).await;
            let mut c = cfg(&s);
            c.embedding_model = Some("e".into());
            let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy()).unwrap();
            assert_eq!(
                a.call(&embed_req(&["q"])).await.unwrap_err(),
                ProviderError::InvalidResponse,
                "{what}"
            );
        }
        // a finite f64 value that overflows f32 to infinity must fail closed, never return Inf/NaN
        let overflow: Value = serde_json::json!({"data": [{"embedding": [1.0, 1e308]}]});
        assert_eq!(
            embedding_vectors(&overflow),
            Err(ProviderError::InvalidResponse)
        );

        // an oversized embedding reply, announced
        let s = MockServer::start().await;
        let big = format!(
            r#"{{"data":[{{"embedding":[1.0]}}]}}{}"#,
            " ".repeat(MAX_RESPONSE_BYTES)
        );
        serve_raw(&s, "/v1/embeddings", 200, big).await;
        let mut c = cfg(&s);
        c.embedding_model = Some("e".into());
        let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy()).unwrap();
        assert_eq!(
            a.call(&embed_req(&["q"])).await.unwrap_err(),
            ProviderError::InvalidResponse
        );
    }

    #[tokio::test]
    async fn an_oversized_error_body_is_classified_by_its_status_alone() {
        let s = MockServer::start().await;
        serve_raw(
            &s,
            "/v1/chat/completions",
            503,
            "x".repeat(2 * MAX_RESPONSE_BYTES),
        )
        .await;
        let a = local_for(&s, Locality::Device, "test-model");
        assert_eq!(
            a.call(&text("q")).await.unwrap_err(),
            ProviderError::Overloaded
        );
    }

    // ---------------------------------------------------------------------------------------------------- reasoning switched off

    fn adapter_with(
        s: &MockServer,
        edit: impl FnOnce(&mut OpenAiCompatConfig),
    ) -> OpenAiCompatAdapter {
        let mut c = cfg(s);
        edit(&mut c);
        OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy()).unwrap()
    }
    fn reasoning_off(c: &mut OpenAiCompatConfig) {
        c.reasoning = Reasoning::Off;
    }
    fn chat_with_message(message: Value) -> Value {
        json!({"id":"c1","model":"test-model:served","choices":[{"index":0,"message":message,"finish_reason":"stop"}],
               "usage":{"prompt_tokens":7,"completion_tokens":3}})
    }

    #[test]
    fn the_llama_cpp_preset_declares_its_context_and_switches_reasoning_off() {
        let c = OpenAiCompatConfig::llama_cpp("qwen", 32768);
        assert_eq!(c.provider_id, "llama.cpp");
        assert_eq!(c.base_url, "http://127.0.0.1:8080");
        assert_eq!(c.context_tokens, Some(32768));
        assert_eq!(c.reasoning, Reasoning::Off);
        assert_eq!(c.locality, Locality::Device);
        // the Ollama preset is unchanged: it sends no reasoning setting
        assert_eq!(
            OpenAiCompatConfig::ollama("m").reasoning,
            Reasoning::ServerDefault
        );
    }

    #[tokio::test]
    async fn reasoning_off_asks_the_chat_template_for_no_thinking() {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(
                json!({"chat_template_kwargs": {"enable_thinking": false}}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_ok("fine", "stop")))
            .expect(1)
            .mount(&s)
            .await;
        let r = adapter_with(&s, reasoning_off)
            .call(&text("q"))
            .await
            .unwrap();
        assert_eq!(out(&r), "fine");
    }

    #[tokio::test]
    async fn the_server_default_sends_no_reasoning_setting_and_checks_nothing() {
        let s = answering(chat_with_message(
            json!({"role":"assistant","content":"answer","reasoning_content":"I thought about it"}),
        ))
        .await;
        let r = adapter_with(&s, |_| {}).call(&text("q")).await.unwrap();
        assert_eq!(out(&r), "answer");
        let sent: Value =
            serde_json::from_slice(&s.received_requests().await.unwrap()[0].body).unwrap();
        assert!(sent.get("chat_template_kwargs").is_none());
    }

    #[tokio::test]
    async fn a_reply_that_reasons_anyway_is_refused_not_answered() {
        for message in [
            json!({"role":"assistant","content":"answer","reasoning_content":"Let me think."}),
            json!({"role":"assistant","content":"answer","reasoning":"Let me think."}),
            json!({"role":"assistant","content":"answer","reasoning":{"summary":"thought"}}),
            json!({"role":"assistant","content":"<think>Let me think.</think>\nanswer"}),
            json!({"role":"assistant","content":"  <think>\nstill thinking when the reply ran out"}),
        ] {
            let s = answering(chat_with_message(message.clone())).await;
            assert_eq!(
                adapter_with(&s, reasoning_off)
                    .call(&text("q"))
                    .await
                    .unwrap_err(),
                ProviderError::ReasoningNotOff,
                "{message}"
            );
        }
    }

    #[tokio::test]
    async fn empty_reasoning_fields_and_an_empty_think_block_are_not_reasoning() {
        for (message, want) in [
            (
                json!({"role":"assistant","content":"answer","reasoning_content":""}),
                "answer",
            ),
            (
                json!({"role":"assistant","content":"answer","reasoning_content":null,"reasoning":"  "}),
                "answer",
            ),
            (
                json!({"role":"assistant","content":"<think>\n\n</think>\n\nanswer"}),
                "answer",
            ),
            (
                json!({"role":"assistant","content":"the word <think> later in an answer is fine"}),
                "the word <think> later in an answer is fine",
            ),
        ] {
            let s = answering(chat_with_message(message.clone())).await;
            let r = adapter_with(&s, reasoning_off)
                .call(&text("q"))
                .await
                .unwrap();
            assert_eq!(out(&r), want, "{message}");
        }
    }

    #[test]
    fn reasoning_not_off_is_its_own_class_counts_against_health_and_is_not_retried() {
        let e = ProviderError::ReasoningNotOff;
        assert_eq!(e.class(), "reasoning_not_off");
        assert!(!e.retryable());
        assert!(crate::planner::counts_against_health(&e));
    }

    // ---------------------------------------------------------------------------------------------------- probing the declared context

    /// What a fake server does with a prompt longer than its real context.
    enum Above {
        /// Answer HTTP 400 (as the llama.cpp server does).
        Refuse,
        /// Report at most this many prompt tokens, whatever the context (as Ollama does when it cuts to its own context).
        CutAt(u64),
        /// Read in full up to the real context; above it, report half of it (a server that cuts only when the prompt is too long).
        HalfOfRealContext,
    }

    /// A fake server that reads the prompt and reports `bytes / bytes_per_token + overhead` prompt tokens (the overhead stands for the
    /// chat template), and does `above` with a prompt of more than `real_context` tokens.
    struct Reads {
        bytes_per_token: f64,
        overhead: u64,
        real_context: u64,
        above: Above,
    }
    impl Reads {
        fn refusing(bytes_per_token: f64, real_context: u64) -> Self {
            Self {
                bytes_per_token,
                overhead: 0,
                real_context,
                above: Above::Refuse,
            }
        }
        fn cutting_at(bytes_per_token: f64, cut_to: u64) -> Self {
            Self {
                bytes_per_token,
                overhead: 0,
                real_context: u64::MAX,
                above: Above::CutAt(cut_to),
            }
        }
        fn cutting_above(bytes_per_token: f64, real_context: u64) -> Self {
            Self {
                bytes_per_token,
                overhead: 0,
                real_context,
                above: Above::HalfOfRealContext,
            }
        }
        fn with_overhead(mut self, overhead: u64) -> Self {
            self.overhead = overhead;
            self
        }
    }
    fn overflow_response() -> ResponseTemplate {
        ResponseTemplate::new(400).set_body_json(
            json!({"error":{"code":400,"message":"the request exceeds the available context size","type":"exceed_context_size_error"}}),
        )
    }
    impl wiremock::Respond for Reads {
        fn respond(&self, req: &wiremock::Request) -> ResponseTemplate {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let bytes = body["messages"][0]["content"].as_str().unwrap().len() as f64;
            let tokens = (bytes / self.bytes_per_token) as u64 + self.overhead;
            let reported = match self.above {
                Above::CutAt(cut) => tokens.min(cut),
                Above::HalfOfRealContext if tokens > self.real_context => self.real_context / 2,
                Above::Refuse if tokens > self.real_context => return overflow_response(),
                _ => tokens,
            };
            ResponseTemplate::new(200).set_body_json(chat_reporting(reported))
        }
    }
    async fn probing(
        reads: impl wiremock::Respond + 'static,
        ctx: Option<u32>,
    ) -> (MockServer, ContextProbe) {
        let s = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(reads)
            .mount(&s)
            .await;
        let a = adapter_with(&s, |c| c.context_tokens = ctx);
        let p = a.probe_context().await;
        (s, p)
    }
    /// The length in bytes of each probe prompt the server received, in order.
    async fn prompt_sizes(s: &MockServer) -> Vec<usize> {
        s.received_requests()
            .await
            .unwrap()
            .iter()
            .map(|r| {
                let b: Value = serde_json::from_slice(&r.body).unwrap();
                b["messages"][0]["content"].as_str().unwrap().len()
            })
            .collect()
    }

    #[tokio::test]
    async fn a_server_that_reads_a_full_prompt_fits() {
        let (_s, p) = probing(Reads::refusing(5.0, 8192), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Fits);
        assert_eq!(p.attempts, 3);
        assert!(p.prompt_tokens.unwrap() as f64 >= 0.85 * p.target_tokens as f64);
        assert!(p.prompt_tokens.unwrap() <= 8192);
        assert!(p.seconds.is_some());
    }

    #[tokio::test]
    async fn a_sparser_tokenizer_is_calibrated_before_the_full_prompt() {
        // 7 bytes per token: the full prompt is sized from the calibration and fills the context at once (a guess of 5 would read short)
        let (s, p) = probing(Reads::refusing(7.0, 8192), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Fits);
        assert_eq!(p.attempts, 3);
        let sizes = prompt_sizes(&s).await;
        let want = p.target_tokens as f64 * 7.0;
        assert!((sizes[2] as f64 - want).abs() < 0.03 * want, "{sizes:?}");
    }

    #[tokio::test]
    async fn a_denser_tokenizer_is_calibrated_before_the_full_prompt_and_never_refused() {
        // 3 bytes per token: a guess of 5 would be over the context (HTTP 400); the calibrated prompt is not
        let (s, p) = probing(Reads::refusing(3.0, 8192), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Fits, "{p:?}");
        assert_eq!(p.attempts, 3);
        let sizes = prompt_sizes(&s).await;
        let want = p.target_tokens as f64 * 3.0;
        assert!((sizes[2] as f64 - want).abs() < 0.03 * want, "{sizes:?}");
    }

    #[tokio::test]
    async fn a_full_prompt_refused_as_too_long_is_retried_once_shorter_and_can_still_fit() {
        // the small samples read at 5 bytes per token but the long text is denser (3.8): the calibrated prompt is over the context
        let denser_when_long = |req: &wiremock::Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let bytes = body["messages"][0]["content"].as_str().unwrap().len();
            let tokens = if bytes <= 8000 {
                bytes as f64 / 5.0
            } else {
                bytes as f64 / 3.8
            } as u64;
            if tokens > 8192 {
                overflow_response()
            } else {
                ResponseTemplate::new(200).set_body_json(chat_reporting(tokens))
            }
        };
        let (s, p) = probing(denser_when_long, Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Fits, "{p:?}");
        assert_eq!(p.attempts, 4);
        let sizes = prompt_sizes(&s).await;
        assert!(sizes[3] < sizes[2], "{sizes:?}");
    }

    #[tokio::test]
    async fn a_server_that_cuts_long_prompts_is_reported_as_cutting() {
        // declared 8,192 but the server runs at 4,096 and cuts to half of that, the way Ollama does
        let (_s, p) = probing(Reads::cutting_at(5.0, 2050), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Cut);
        assert_eq!(p.prompt_tokens, Some(2050));
        assert_eq!(p.attempts, 3);
    }

    #[tokio::test]
    async fn a_server_that_reads_in_full_below_its_real_context_and_cuts_above_it_is_reported_as_cutting(
    ) {
        // declared 8,192, really 4,096: it reads the small prompts in full and cuts a prompt over 4,096 tokens to half the context.
        // The cut is caused by the probe's own full-size prompt, which no sizing from a smaller one can avoid.
        let (_s, p) = probing(Reads::cutting_above(5.0, 4096), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Cut, "{p:?}");
        assert_eq!(p.prompt_tokens, Some(2048));
        assert_eq!(p.attempts, 3);
    }

    #[tokio::test]
    async fn the_probes_own_oversized_prompt_does_not_make_a_server_that_holds_the_target_look_cut()
    {
        // 3 bytes per token, real context 7,600 (above the 7,300-token target), cutting only above it. A prompt sized from a guess of 5
        // bytes per token is about 12,000 tokens and is cut; the calibrated prompt is not over 7,600, so it is read in full.
        let (_s, p) = probing(Reads::cutting_above(3.0, 7600), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Fits, "{p:?}");
        assert_eq!(p.attempts, 3);
    }

    #[tokio::test]
    async fn a_server_whose_real_context_is_smaller_than_declared_fails_with_overflow() {
        let (_s, p) = probing(Reads::refusing(5.0, 1024), Some(8192)).await;
        assert_eq!(
            p.verdict,
            ProbeVerdict::Failed(ProviderError::ContextOverflow),
            "{p:?}"
        );
        // two calibration prompts, the full prompt, and its one shorter retry
        assert_eq!(p.attempts, PROBE_ATTEMPTS);
        assert_eq!(p.prompt_tokens, None);
    }

    #[tokio::test]
    async fn a_server_that_refuses_even_the_calibration_prompts_is_an_overflow_after_two_small_prompts(
    ) {
        // declared 8,192, really 512: the 4 KB sample (about 800 tokens) is refused; no full-size prompt is sent
        let (s, p) = probing(Reads::refusing(5.0, 512), Some(8192)).await;
        assert_eq!(
            p.verdict,
            ProbeVerdict::Failed(ProviderError::ContextOverflow),
            "{p:?}"
        );
        assert_eq!(p.attempts, 2);
        assert!(prompt_sizes(&s).await.iter().all(|n| *n < 6000));
    }

    #[tokio::test]
    async fn a_server_that_fails_on_the_long_prompt_is_a_failure_not_a_fit() {
        // down for everything: stops at the first small prompt
        let s = MockServer::start().await;
        serve(
            &s,
            500,
            json!({"error":{"message":"CUDA error: out of memory"}}),
        )
        .await;
        let p = adapter_with(&s, |c| c.context_tokens = Some(8192))
            .probe_context()
            .await;
        assert_eq!(p.verdict, ProbeVerdict::Failed(ProviderError::Unavailable));
        assert_eq!(p.attempts, 1);

        // answers small prompts and runs out of memory on the full one: the case the probe exists for
        let oom_when_long = |req: &wiremock::Request| {
            let body: Value = serde_json::from_slice(&req.body).unwrap();
            let bytes = body["messages"][0]["content"].as_str().unwrap().len();
            if bytes > 10_000 {
                ResponseTemplate::new(500)
                    .set_body_json(json!({"error":{"message":"CUDA error: out of memory"}}))
            } else {
                ResponseTemplate::new(200).set_body_json(chat_reporting(bytes as u64 / 5))
            }
        };
        let (_s, p) = probing(oom_when_long, Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Failed(ProviderError::Unavailable));
        assert_eq!(p.attempts, 3);
    }

    #[tokio::test]
    async fn a_server_that_reports_no_prompt_length_is_unmeasured() {
        let s = answering(json!({"id":"c1","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]})).await;
        let p = adapter_with(&s, |c| c.context_tokens = Some(8192))
            .probe_context()
            .await;
        assert_eq!(p.verdict, ProbeVerdict::Unmeasured);
        // calibration gave up at the first sample; the full prompt is still sent (a crash on it would be a Failed)
        assert_eq!(p.attempts, 2);
    }

    #[tokio::test]
    async fn a_normal_server_is_probed_with_at_most_three_prompts_and_only_one_is_full_size() {
        let (s, p) = probing(Reads::refusing(5.0, 8192), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Fits);
        let sizes = prompt_sizes(&s).await;
        assert_eq!(sizes.len() as u32, p.attempts);
        assert!(sizes.len() <= 3, "{sizes:?}");
        // the target is about 7,300 tokens, about 36,500 bytes: one prompt of that size, the others small samples
        assert_eq!(
            sizes.iter().filter(|n| **n > 30_000).count(),
            1,
            "{sizes:?}"
        );
        assert!(sizes[..2].iter().all(|n| *n < 6_000), "{sizes:?}");
        assert!(sizes[2] > 30_000, "{sizes:?}");
    }

    #[tokio::test]
    async fn the_calibration_cancels_a_fixed_template_overhead() {
        // 40 tokens of chat template on top of 5 bytes per token. Reading the 1 KB sample alone would give about 4.2 bytes per token
        // (a prompt of 30,700 bytes, reading 6,180 tokens, short of the 6,205 needed); the difference between the two samples gives 5.0.
        let (s, p) = probing(Reads::refusing(5.0, 8192).with_overhead(40), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Fits, "{p:?}");
        assert_eq!(p.attempts, 3);
        let sizes = prompt_sizes(&s).await;
        let want = p.target_tokens as f64 * 5.0;
        assert!((sizes[2] as f64 - want).abs() < 0.03 * want, "{sizes:?}");
    }

    #[tokio::test]
    async fn the_probe_sends_nothing_without_a_context_or_to_a_remote_proxied_model() {
        let s = MockServer::start().await;
        serve(&s, 200, chat_ok("OK", "stop")).await;
        let no_ctx = adapter_with(&s, |_| {}).probe_context().await;
        assert_eq!(
            no_ctx.verdict,
            ProbeVerdict::NotProbed(NotProbedReason::NoDeclaredContext)
        );
        let proxied = adapter_with(&s, |c| {
            c.context_tokens = Some(8192);
            c.model = "gpt-oss:120b-cloud".into();
        })
        .probe_context()
        .await;
        assert!(matches!(proxied.verdict, ProbeVerdict::NotProbed(_)));
        assert!(s.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn every_probe_prompt_is_unique_uncached_and_carries_the_reasoning_setting() {
        let (s, p) = probing(Reads::refusing(7.0, 8192), Some(8192)).await;
        assert_eq!(p.attempts, 3);
        let reqs = s.received_requests().await.unwrap();
        let bodies: Vec<Value> = reqs
            .iter()
            .map(|r| serde_json::from_slice(&r.body).unwrap())
            .collect();
        // no two prompts share a first line or any text, so none can be answered from a prefix cache
        for (i, a) in bodies.iter().enumerate() {
            for b in &bodies[i + 1..] {
                let (x, y) = (
                    a["messages"][0]["content"].as_str().unwrap(),
                    b["messages"][0]["content"].as_str().unwrap(),
                );
                assert_ne!(x.lines().next(), y.lines().next());
                assert_ne!(x, y);
            }
        }
        assert!(bodies.iter().all(|b| b["cache_prompt"] == json!(false)));
        assert!(bodies
            .iter()
            .all(|b| b.get("chat_template_kwargs").is_none()));
        let s2 = MockServer::start().await;
        serve(&s2, 200, chat_reporting(7000)).await;
        adapter_with(&s2, |c| {
            c.context_tokens = Some(8192);
            c.reasoning = Reasoning::Off;
        })
        .probe_context()
        .await;
        // every prompt of the probe, the calibration ones too, carries the switch
        let reqs = s2.received_requests().await.unwrap();
        assert_eq!(reqs.len(), 3);
        for r in reqs {
            let b: Value = serde_json::from_slice(&r.body).unwrap();
            assert_eq!(b["chat_template_kwargs"], json!({"enable_thinking": false}));
            assert_eq!(b["cache_prompt"], json!(false));
        }
    }

    #[test]
    fn the_filler_is_ascii_of_the_requested_length_and_varies_with_the_seed() {
        let a = probe_filler(10_000, 1);
        assert_eq!(a.len(), 10_000);
        assert!(a.is_ascii());
        assert_ne!(a, probe_filler(10_000, 2));
        assert_eq!(probe_filler(0, 3), "");
    }

    /// Against a real OpenAI-compatible server (for example the llama.cpp server or another engine), reached on a loopback address:
    /// `AI_KIT_LIVE_URL` (default `http://127.0.0.1:8080`), `AI_KIT_LIVE_MODEL` (the model id it serves), `AI_KIT_LIVE_CTX` (the context
    /// it was started with), `AI_KIT_LIVE_EXPECT` (`fits`, the default, or `failed` for a server set up to run out of memory on a full
    /// prompt). Prints whether the model reasons when nothing is asked (informational), then requires that reasoning switched off comes
    /// back without reasoning and that the probe's verdict is the expected one.
    #[tokio::test]
    #[ignore = "needs a running OpenAI-compatible server with a reasoning model"]
    async fn a_real_server_honours_reasoning_off_and_the_probe_reports_what_happened() {
        let url =
            std::env::var("AI_KIT_LIVE_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into());
        let model = std::env::var("AI_KIT_LIVE_MODEL").expect("AI_KIT_LIVE_MODEL");
        let ctx: u32 = std::env::var("AI_KIT_LIVE_CTX")
            .expect("AI_KIT_LIVE_CTX")
            .parse()
            .unwrap();
        let expect_fit = std::env::var("AI_KIT_LIVE_EXPECT").map_or(true, |v| v != "failed");
        let question = "What is 17 times 23? Answer with the number only.";

        // informational: what the server does when no reasoning setting is sent
        let raw: Value = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .post(format!("{url}/v1/chat/completions"))
            .json(&json!({"model": model, "messages": [{"role":"user","content": question}], "max_tokens": 400, "temperature": 0.0}))
            .send()
            .await
            .expect("server not answering")
            .json()
            .await
            .unwrap();
        let m = &raw["choices"][0]["message"];
        println!(
            "server default: reasoning_content {} chars, reasoning {} chars, content {:?}",
            m["reasoning_content"].as_str().map_or(0, str::len),
            m["reasoning"].as_str().map_or(0, str::len),
            m["content"]
                .as_str()
                .unwrap_or("")
                .chars()
                .take(80)
                .collect::<String>()
        );

        let mut c = OpenAiCompatConfig::llama_cpp(&model, ctx);
        c.base_url = url;
        let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy()).unwrap();
        let reply = a
            .call(&text(question))
            .await
            .expect("reasoning off must answer without reasoning");
        println!("reasoning off: {:?}", out(&reply));
        assert!(out(&reply).contains("391"), "{:?}", out(&reply));

        let probe = a.probe_context().await;
        println!("probe: {probe:?}");
        if expect_fit {
            assert_eq!(probe.verdict, ProbeVerdict::Fits);
        } else {
            assert!(
                matches!(probe.verdict, ProbeVerdict::Failed(_)),
                "{probe:?}"
            );
        }
    }

    // ---------------------------------------------------------------------------------------------------- review follow-ups

    #[tokio::test]
    async fn reasoning_whose_opening_tag_was_in_the_prompt_is_still_reasoning() {
        // a template that opens <think> itself leaves only the closing tag in the reply
        let s = answering(chat_with_message(
            json!({"role":"assistant","content":"First I add the numbers.\n</think>\n\n391"}),
        ))
        .await;
        assert_eq!(
            adapter_with(&s, reasoning_off)
                .call(&text("q"))
                .await
                .unwrap_err(),
            ProviderError::ReasoningNotOff
        );
    }

    #[tokio::test]
    async fn a_reasoning_flag_of_false_is_not_reasoning() {
        let s = answering(chat_with_message(
            json!({"role":"assistant","content":"391","reasoning":false}),
        ))
        .await;
        let r = adapter_with(&s, reasoning_off)
            .call(&text("q"))
            .await
            .unwrap();
        assert_eq!(out(&r), "391");
    }

    #[tokio::test]
    async fn a_proxied_model_is_never_probed_even_after_the_caller_opted_in_to_sending_to_it() {
        let s = MockServer::start().await;
        serve(&s, 200, chat_reporting(7000)).await;
        let mut c = cfg(&s);
        c.context_tokens = Some(8192);
        c.model = "gpt-oss:120b-cloud".into();
        let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy())
            .unwrap()
            .allow_remote_proxied_models(proxied_budget(10_000_000).1)
            .unwrap();
        assert!(matches!(
            a.probe_context().await.verdict,
            ProbeVerdict::NotProbed(_)
        ));
        assert!(s.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_provider_of_unspecified_locality_is_never_probed() {
        let s = MockServer::start().await;
        serve(&s, 200, chat_reporting(7000)).await;
        let mut c = cfg(&s);
        c.context_tokens = Some(8192);
        c.locality = Locality::Unspecified;
        c.credential_name = Some("key".into());
        let budget = Budget {
            ledger: Arc::new(Ledger::new(1_000_000)),
            pricing: Pricing {
                input_micro_per_mtok: 1_000_000,
                output_micro_per_mtok: 2_000_000,
                ..Pricing::default()
            },
        };
        let a = OpenAiCompatAdapter::build(
            c,
            Some(Arc::new(InMemoryCredentials::with("key", "sk-test"))),
            Some(budget),
            |b| b.no_proxy(),
        )
        .unwrap();
        assert!(matches!(
            a.probe_context().await.verdict,
            ProbeVerdict::NotProbed(_)
        ));
        assert!(s.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_server_that_refuses_rather_than_cuts_is_an_overflow_not_a_cut() {
        // declared 8,192, really 6,000: it answers HTTP 400 above that and reads everything below it in full
        let (_s, p) = probing(Reads::refusing(5.0, 6000), Some(8192)).await;
        assert_eq!(
            p.verdict,
            ProbeVerdict::Failed(ProviderError::ContextOverflow),
            "{p:?}"
        );
        assert_eq!(p.attempts, PROBE_ATTEMPTS);
    }

    #[tokio::test]
    async fn an_implausible_count_never_grows_the_next_prompt_past_8_bytes_per_context_token() {
        // a server reporting a prompt of 1 token whatever it is sent
        let (s, p) = probing(Reads::cutting_at(5.0, 1), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Cut);
        for r in s.received_requests().await.unwrap() {
            let b: Value = serde_json::from_slice(&r.body).unwrap();
            let len = b["messages"][0]["content"].as_str().unwrap().len();
            assert!(len <= 8 * 8192 + 100, "a probe prompt of {len} bytes");
        }
    }

    #[tokio::test]
    async fn cutting_to_a_small_fraction_of_a_large_context_sends_a_bounded_prompt() {
        // declared 131,072, the server cuts to 2,050: the corrected size would be ~290 bytes per token without the bound
        let (s, p) = probing(Reads::cutting_at(5.0, 2050), Some(131_072)).await;
        assert_eq!(p.verdict, ProbeVerdict::Cut);
        let largest = s
            .received_requests()
            .await
            .unwrap()
            .iter()
            .map(|r| r.body.len())
            .max()
            .unwrap();
        assert!(largest <= 8 * 131_072 + 1_000, "{largest} bytes");
    }

    // ---------------------------------------------------------------------------------------------------- cross-review follow-ups

    #[tokio::test]
    async fn an_answer_that_merely_mentions_the_closing_tag_is_an_answer() {
        for content in [
            "Wrap it as <think>x</think> in the prompt.",
            "The closing tag is </think>.",
            "Use these tags:\n<think>\n</think>\nas a pair.",
        ] {
            let s = answering(chat_with_message(
                json!({"role":"assistant","content":content}),
            ))
            .await;
            let r = adapter_with(&s, reasoning_off)
                .call(&text("q"))
                .await
                .unwrap();
            assert_eq!(out(&r), content);
        }
    }

    #[tokio::test]
    async fn a_refusal_or_a_filter_with_reasoning_attached_stays_a_result_and_ends_the_chain() {
        let refusal = json!({"id":"c1","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"refusal":"no","reasoning_content":"thinking"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3}});
        let s = answering(refusal).await;
        let r = adapter_with(&s, reasoning_off)
            .call(&text("q"))
            .await
            .unwrap();
        assert_eq!(r.finish, FinishReason::Refusal);
        let filtered = json!({"id":"c1","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"thinking"},"finish_reason":"content_filter"}],"usage":{"prompt_tokens":7,"completion_tokens":3}});
        let s = answering(filtered).await;
        let r = adapter_with(&s, reasoning_off)
            .call(&text("q"))
            .await
            .unwrap();
        assert_eq!(r.finish, FinishReason::ContentFilter);
    }

    #[tokio::test]
    async fn a_server_that_reads_everything_but_could_not_be_filled_is_unmeasured_not_cut() {
        // 10 bytes per token: every prompt is read in full, but the 8-bytes-per-token bound means the target is never reached
        let (_s, p) = probing(Reads::refusing(10.0, 8192), Some(8192)).await;
        assert_eq!(p.verdict, ProbeVerdict::Unmeasured, "{p:?}");
    }

    #[tokio::test]
    async fn an_absurd_declared_context_is_not_probed_and_nothing_is_built_or_sent() {
        let s = MockServer::start().await;
        serve(&s, 200, chat_reporting(7000)).await;
        let p = adapter_with(&s, |c| c.context_tokens = Some(u32::MAX))
            .probe_context()
            .await;
        assert_eq!(
            p.verdict,
            ProbeVerdict::NotProbed(NotProbedReason::ContextTooLarge)
        );
        assert!(s.received_requests().await.unwrap().is_empty());
    }

    #[test]
    fn only_a_closing_tag_alone_on_its_line_with_no_opening_before_it_is_unopened_reasoning() {
        assert!(closes_unopened_think_block("I add them.\n</think>\n\n391"));
        assert!(closes_unopened_think_block(
            "I add them.\n  </think>  \n391"
        ));
        assert!(!closes_unopened_think_block("The closing tag is </think>."));
        assert!(!closes_unopened_think_block("<think>\n</think>\nas a pair"));
        assert!(!closes_unopened_think_block("no tags at all"));
    }

    /// The sum of squares of `[1e20, 2e20, 3.0]` overflows an `f32` (1e40 > 3.4e38), which used to give an all-zero vector as a success.
    #[tokio::test]
    async fn normalising_large_or_small_components_is_correct_not_all_zeros() {
        async fn normalised(values: &str) -> Vec<f32> {
            let s = MockServer::start().await;
            serve_raw(
                &s,
                "/v1/embeddings",
                200,
                format!(r#"{{"data":[{{"embedding":{values}}}]}}"#),
            )
            .await;
            let mut c = cfg(&s);
            c.embedding_model = Some("e".into());
            let a = OpenAiCompatAdapter::build(c, None, None, |b| b.no_proxy()).unwrap();
            let Request::Embedding(mut p) = embed_req(&["q"]) else {
                unreachable!()
            };
            p.normalize = true;
            match a.call(&Request::Embedding(p)).await.unwrap().output {
                Output::Embeddings(e) => e.vectors.into_iter().next().unwrap(),
                o => panic!("{o:?}"),
            }
        }
        let v = normalised("[1e20,2e20,3.0]").await;
        let norm = (1e40f64 + 4e40 + 9.0).sqrt();
        let want = [1e20 / norm, 2e20 / norm, 3.0 / norm];
        for (got, want) in v.iter().zip(want) {
            assert!(
                (f64::from(*got) - want).abs() <= want * 1e-6,
                "{v:?} vs {want:?}"
            );
        }
        // small components used to underflow the f32 sum to zero and be returned unscaled
        let v = normalised("[1e-30,1e-30]").await;
        assert!(
            v.iter()
                .all(|x| (x - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6),
            "{v:?}"
        );
        // a genuinely zero vector stays zero
        assert_eq!(normalised("[0.0,0.0]").await, vec![0.0, 0.0]);
    }
}
