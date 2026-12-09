//! Real provider adapters. Each is behind its own Cargo feature and talks to its vendor's API over HTTPS, so none is compiled by default.
//!
//! - [`anthropic`] (`provider-anthropic`): the Claude Messages API.
//! - [`gemini`] (`provider-gemini`): Google Gemini (`generateContent`, `embedContent`).
//! - [`openai_compat`] (`provider-openai-compat`): any OpenAI-compatible server (Ollama, llama.cpp, a gateway).
//!
//! Every adapter follows the same rules: the credential is a *name* resolved through a [`crate::credentials::CredentialSource`] on each
//! call; errors are mapped to a [`crate::provider::ProviderError`] class and never carry an upstream body or header; a call that would not fit
//! the [`crate::budget::Ledger`] is refused before anything is sent.

use crate::budget::{Ledger, Pricing};
use std::fmt;
use std::sync::Arc;

/// Why an adapter could not be built.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// `Locality::Device` but the base URL is not a loopback address.
    DeviceMustBeLoopback,
    /// `Locality::Home` but the host is a public address.
    HomeMustBePrivate,
    /// `Locality::Saas` needs a credential name and a budget.
    SaasNeedsCredentialAndBudget,
    /// A credential name was configured but cannot be loaded now.
    CredentialUnavailable,
    /// The base URL cannot be parsed, has no host, has a scheme other than http(s), user-info, a query or a fragment, or belongs to a
    /// provider that leaves the home and is not `https` (plain http is accepted there only on a loopback IP literal such as
    /// `http://127.0.0.1:8080` or `http://[::1]:8080`; a loopback name such as `localhost` is not excepted).
    BadUrl,
    HttpClient,
    /// A provider that leaves the home was given prices that cannot cap every kind of request it offers (a zero input or output rate), so
    /// the spend ledger could never refuse such a call.
    UnpricedProvider,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ConfigError::DeviceMustBeLoopback => "a Device provider must be on a loopback address",
            ConfigError::HomeMustBePrivate => "a Home provider must be on a private address",
            ConfigError::SaasNeedsCredentialAndBudget => {
                "a SaaS provider needs a credential name and a budget"
            }
            ConfigError::CredentialUnavailable => "the configured credential cannot be loaded",
            ConfigError::BadUrl => "the base URL is not valid",
            ConfigError::HttpClient => "the HTTP client could not be built",
            ConfigError::UnpricedProvider => {
                "a remote provider needs a declared price for every kind of request it offers; a zero rate cannot be capped"
            }
        })
    }
}
impl std::error::Error for ConfigError {}

/// Parse the base URL **once**, with the parser that connects (WHATWG, via `reqwest::Url`). Everything after this reads the parsed `Url`:
/// the locality check, the shape check and every request URL. A hand-written splitter disagrees with the connecting parser on `#`, `?`
/// and `\\`, and a disagreement is a way to make a remote host pass as loopback; so is parsing the string a second time when a request
/// is built.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn parse_base(base_url: &str) -> Result<reqwest::Url, ConfigError> {
    reqwest::Url::parse(base_url).map_err(|_| ConfigError::BadUrl)
}

/// The host of a parsed base URL, lower-cased, with no brackets around an IPv6 literal. The parser has already normalised numeric hosts
/// (`127.1`, `2130706433`, `0x7f.1`) to dotted-quad form, decoded percent-escapes and mapped IDN names to their ASCII form.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn host_of(u: &reqwest::Url) -> Result<String, ConfigError> {
    let host = u.host_str().ok_or(ConfigError::BadUrl)?;
    let host = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    Ok(host.to_ascii_lowercase())
}

/// Only http(s), and no user-info, query or fragment: none has a use in a base URL, and each is a way to confuse a reader of the URL about
/// where the request goes.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn check_shape(u: &reqwest::Url) -> Result<(), ConfigError> {
    let plain = matches!(u.scheme(), "http" | "https")
        && u.username().is_empty()
        && u.password().is_none()
        && u.query().is_none()
        && u.fragment().is_none();
    if plain {
        Ok(())
    } else {
        Err(ConfigError::BadUrl)
    }
}

/// A provider that leaves the home ([`Locality::leaves_home`](crate::egress::Locality::leaves_home): `Saas` and `Unspecified`) must
/// use **https**: its credential and the content cross networks nobody in the house controls, and plain http hands both to anyone on
/// the path. Refused with [`ConfigError::BadUrl`] when the adapter is built.
///
/// **The one exception** is a host written as a **loopback IP literal** (`127.0.0.1`, any `127.0.0.0/8` address, `[::1]`): the bytes
/// never leave this machine, so http there exposes nothing on a network. It keeps the mock-server tests and a local gateway that
/// terminates TLS itself working. A loopback **name** (`localhost`) is not excepted: what it resolves to is not visible in the URL.
/// An IPv4-mapped IPv6 address (`[::ffff:127.0.0.1]`) is not excepted either (fail closed; write `127.0.0.1`). A `Device` or `Home`
/// provider may use either scheme.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn check_remote_scheme(
    u: &reqwest::Url,
    locality: crate::egress::Locality,
) -> Result<(), ConfigError> {
    if !locality.leaves_home() || u.scheme() == "https" {
        return Ok(());
    }
    let loopback_literal = host_of(u)?
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback());
    if u.scheme() == "http" && loopback_literal {
        Ok(())
    } else {
        Err(ConfigError::BadUrl)
    }
}

/// The checked base URL of a provider that always leaves the home (Anthropic, Gemini): parsed once ([`parse_base`]), shaped
/// ([`check_shape`]) and `https` unless the host is a loopback IP literal ([`check_remote_scheme`]).
#[cfg(any(feature = "provider-anthropic", feature = "provider-gemini"))]
pub(crate) fn remote_base(base_url: &str) -> Result<reqwest::Url, ConfigError> {
    let base = parse_base(base_url)?;
    check_shape(&base)?;
    check_remote_scheme(&base, crate::egress::Locality::Saas)?;
    Ok(base)
}

/// An endpoint URL for a remote adapter: the path appended to the base URL **as it was parsed and checked** (its serialisation, so the
/// scheme, host and port are the ones the check saw), never to the raw configured string.
#[cfg(any(feature = "provider-anthropic", feature = "provider-gemini"))]
pub(crate) fn endpoint(base: &reqwest::Url, path: &str) -> String {
    format!("{}{}", base.as_str().trim_end_matches('/'), path)
}

/// The spend guard a SaaS adapter must carry.
#[derive(Clone)]
pub struct Budget {
    pub ledger: Arc<Ledger>,
    pub pricing: Pricing,
}

/// Refuse prices the ledger could not enforce for the request `kinds` an adapter offers: a kind whose reservation would come to zero
/// (a missing input or output rate) is never capped, so the adapter must not be built. A rate of zero is a declaration of "free", and a
/// provider that leaves the home is never taken at its word on that.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn validate_pricing(
    pricing: &Pricing,
    kinds: &[crate::modality::RequestKind],
) -> Result<(), ConfigError> {
    if kinds.iter().all(|k| pricing.can_cap(*k)) {
        Ok(())
    } else {
        Err(ConfigError::UnpricedProvider)
    }
}

/// How long a connection may take to be made before the request is given up as never sent.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) const DEFAULT_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// The HTTP client every adapter starts from. The connect phase has its own, shorter limit so that a host that never answers is
/// reported as a connection that was never made (the request was not sent, so it is not billed), not as a timeout of a request that may
/// have been. That only works if the connect limit ends first: when `connect_timeout >= timeout` the overall timer would end a hung
/// connect, as a timeout that is not a connect error, and the call would be charged for a request that was never sent. So the connect
/// limit is **clamped to half the overall timeout** in that case ([`effective_connect_timeout`]).
///
/// **Redirects are never followed.** A redirect from the endpoint a provider was configured for would send the request, prompt included
/// (a 307 or 308 replays the body), to an origin nobody configured, checked against the egress policy or audited. An API endpoint that
/// redirects is a misconfiguration, and it surfaces as an error.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn http_builder(
    timeout: std::time::Duration,
    connect_timeout: std::time::Duration,
) -> reqwest::ClientBuilder {
    reqwest::Client::builder()
        .timeout(timeout)
        .connect_timeout(effective_connect_timeout(timeout, connect_timeout))
        .redirect(reqwest::redirect::Policy::none())
}

/// The connect limit a client is built with: the configured one, unless it is not shorter than the overall timeout, in which case half
/// the overall timeout (so the connect limit, not the overall timer, ends a connection that hangs).
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn effective_connect_timeout(
    timeout: std::time::Duration,
    connect_timeout: std::time::Duration,
) -> std::time::Duration {
    if connect_timeout < timeout {
        connect_timeout
    } else {
        timeout / 2
    }
}

/// Could the vendor have billed a request that came back with this HTTP status? A request refused for its content, its credentials or its
/// rate (4xx), or turned away because the service is overloaded or unavailable (500, 503, 529), was not processed to completion and is not
/// billed. **408, 502 and 504 are different**: they are what a proxy or gateway in front of the vendor says when it gave up waiting, and the
/// vendor may have finished and billed the call anyway, so they are charged at the reserved worst case like any other outcome that is
/// unknown. Any other status is released.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn status_may_have_been_billed(status: u16) -> bool {
    matches!(status, 408 | 502 | 504)
}

#[cfg(any(feature = "provider-openai-compat", feature = "provider-gemini"))]
impl Budget {
    /// Refuse prices the ledger could not enforce for these request kinds (see [`validate_pricing`]).
    pub(crate) fn validate(
        &self,
        kinds: &[crate::modality::RequestKind],
    ) -> Result<(), ConfigError> {
        validate_pricing(&self.pricing, kinds)
    }

    /// The most an embedding call over `inputs` could cost: every input at ~1 token per 3 bytes (rounded up), at the input rate. The same
    /// conservative estimate as text; the true charge comes from the reply's usage when it has one.
    pub(crate) fn embedding_worst_case(&self, inputs: &[String]) -> u64 {
        let tokens: u64 = inputs.iter().map(|t| t.len() as u64 / 3 + 1).sum();
        self.pricing.worst_case(tokens, 0)
    }
}

/// Could the vendor have billed a request that failed with this transport error? A connection that was never made (or a request that
/// could not be built) cannot have been. A timeout, a reset or a reply body that never arrived may have been, so the caller charges the
/// reservation's worst case instead of releasing it.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) fn may_have_been_billed(e: &reqwest::Error) -> bool {
    !(e.is_connect() || e.is_builder())
}

/// The most of a chat or embedding reply (or a model listing) that is read: 1 MiB. A longer reply, announced or not, is
/// [`crate::provider::ProviderError::InvalidResponse`]: it is never read into memory past this.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub const MAX_RESPONSE_BYTES: usize = 1 << 20;

/// Read a reply body, but no more than `cap` bytes: `Ok(None)` if it is (or announces that it is) longer. The announced length is checked
/// first; the running total is checked on every chunk, so a chunked or lying reply is cut off as soon as it passes the cap.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-openai-compat",
    feature = "provider-gemini"
))]
pub(crate) async fn read_capped(
    mut resp: reqwest::Response,
    cap: usize,
) -> Result<Option<Vec<u8>>, reqwest::Error> {
    if resp.content_length().is_some_and(|n| n > cap as u64) {
        return Ok(None);
    }
    let mut buf = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if buf.len().saturating_add(chunk.len()) > cap {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(Some(buf))
}

/// An embedding vector from a JSON array of numbers. **Fails closed** ([`crate::provider::ProviderError::InvalidResponse`]): not an array,
/// or any element that is not a number, or one that is not finite as an `f32` (a finite `f64` such as `1e308` becomes infinity on the
/// cast). A vector is never silently shortened or given an infinity.
#[cfg(any(feature = "provider-openai-compat", feature = "provider-gemini"))]
pub(crate) fn finite_f32_vector(
    values: &serde_json::Value,
) -> Result<Vec<f32>, crate::provider::ProviderError> {
    let bad = || crate::provider::ProviderError::InvalidResponse;
    values
        .as_array()
        .ok_or_else(bad)?
        .iter()
        .map(|x| {
            x.as_f64()
                .map(|f| f as f32)
                .filter(|f| f.is_finite())
                .ok_or_else(bad)
        })
        .collect()
}

/// Scale `v` to unit length. The norm is computed in `f64`: the sum of squares of finite `f32`s overflows `f32` for components of about
/// `1e19` and up (and underflows to zero for about `1e-23` and down), which used to turn a valid vector into all zeros (or leave it
/// unscaled). A genuinely zero vector stays zero. A norm that is still not finite (a NaN or infinite component) is
/// [`crate::provider::ProviderError::InvalidResponse`], never a vector of zeros.
#[cfg(any(feature = "provider-openai-compat", feature = "provider-gemini"))]
pub(crate) fn normalize_in_place(v: &mut [f32]) -> Result<(), crate::provider::ProviderError> {
    let norm = v
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() {
        return Err(crate::provider::ProviderError::InvalidResponse);
    }
    if norm > 0.0 {
        v.iter_mut()
            .for_each(|x| *x = (f64::from(*x) / norm) as f32);
    }
    Ok(())
}

/// Helpers for the adapters' tests.
#[cfg(all(
    test,
    any(
        feature = "provider-anthropic",
        feature = "provider-openai-compat",
        feature = "provider-gemini"
    )
))]
pub(crate) mod test_support {
    use std::net::{SocketAddr, TcpStream};
    use std::time::Duration;
    use wiremock::matchers::any;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// Two local servers: the first answers every request with `status` and a `Location` pointing at the second, which would answer 200.
    /// A client that follows the redirect delivers a request to the second; one that does not leaves it untouched.
    pub(crate) async fn redirector_and_trap(status: u16) -> (MockServer, MockServer) {
        let trap = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({})))
            .mount(&trap)
            .await;
        let redirector = MockServer::start().await;
        Mock::given(any())
            .respond_with(
                ResponseTemplate::new(status)
                    .insert_header("location", format!("{}/v1/redirected", trap.uri())),
            )
            .mount(&redirector)
            .await;
        (redirector, trap)
    }

    /// How many requests reached the server.
    pub(crate) async fn received(s: &MockServer) -> usize {
        s.received_requests().await.map_or(0, |r| r.len())
    }

    /// The `host:port` of an address on which a connection attempt hangs (packets are dropped, nothing refuses), or `None` where that is
    /// not so (no route, a refusal, or something answers). It is probed, not assumed: a test that needs a connect timeout must skip, not
    /// fail, on a machine whose network does not blackhole this address.
    pub(crate) fn blackholed_addr() -> Option<String> {
        let addr: SocketAddr = "10.255.255.1:81".parse().ok()?;
        match TcpStream::connect_timeout(&addr, Duration::from_millis(500)) {
            Err(e) if e.kind() == std::io::ErrorKind::TimedOut => Some(addr.to_string()),
            _ => {
                eprintln!("skipped: {addr} is not blackholed on this network");
                None
            }
        }
    }

    /// A server that sends the status line and headers of a 200 reply promising a long body, sends one byte of it and closes. The request
    /// was accepted and read, then the reply broke: reading the body fails. Returns `host:port`.
    pub(crate) fn truncated_reply_server() -> String {
        truncated_reply_server_with_status(200)
    }

    /// [`truncated_reply_server`] with another status: the status line and headers arrive whole, the body is cut off.
    pub(crate) fn truncated_reply_server_with_status(status: u16) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
        let addr = listener.local_addr().expect("local address").to_string();
        std::thread::spawn(move || {
            while let Ok((mut conn, _)) = listener.accept() {
                let mut buf = [0u8; 65536];
                // enough of the request to have been "received" (the small test bodies arrive with the headers)
                let _ = conn.read(&mut buf);
                let _ = conn.write_all(
                    format!(
                        "HTTP/1.1 {status} Status\r\ncontent-type: application/json\r\ncontent-length: 1000\r\n\r\n{{"
                    )
                    .as_bytes(),
                );
                let _ = conn.flush();
                // closing here ends the body early
            }
        });
        addr
    }

    /// A server that answers with a chunked body (no length announced) that never stops: only the running total can cut it off.
    pub(crate) fn endless_chunked_server() -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind a loopback port");
        let addr = listener.local_addr().expect("local address").to_string();
        std::thread::spawn(move || {
            while let Ok((mut conn, _)) = listener.accept() {
                let mut buf = [0u8; 65536];
                let _ = conn.read(&mut buf);
                let _ = conn.write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ntransfer-encoding: chunked\r\n\r\n",
                );
                let chunk = format!("{:x}\r\n{}\r\n", 16 * 1024, " ".repeat(16 * 1024));
                // stops when the client hangs up (or after 64 MiB, far past the cap)
                for _ in 0..4096 {
                    if conn.write_all(chunk.as_bytes()).is_err() {
                        break;
                    }
                }
            }
        });
        addr
    }

    /// A credential source that works until told to fail: the adapter is built with it, then the credential disappears before the call.
    pub(crate) struct Vanishing {
        pub(crate) value: String,
        pub(crate) gone: std::sync::atomic::AtomicBool,
    }
    impl Vanishing {
        pub(crate) fn new(value: &str) -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                value: value.into(),
                gone: std::sync::atomic::AtomicBool::new(false),
            })
        }
        pub(crate) fn vanish(&self) {
            self.gone.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl crate::credentials::CredentialSource for Vanishing {
        fn get(
            &self,
            name: &str,
        ) -> Result<crate::credentials::Secret, crate::credentials::CredentialError> {
            if self.gone.load(std::sync::atomic::Ordering::SeqCst) {
                Err(crate::credentials::CredentialError::Unconfigured(
                    name.into(),
                ))
            } else {
                Ok(crate::credentials::Secret::new(self.value.clone()))
            }
        }
    }
}

/// The key header value, marked sensitive (see `crate::sensitive_header`). A key that is not a valid header value is an
/// authentication failure, and the key is not in the error.
#[cfg(any(feature = "provider-anthropic", feature = "provider-gemini"))]
pub(crate) fn sensitive_header_value(
    secret: &str,
) -> Result<reqwest::header::HeaderValue, crate::provider::ProviderError> {
    crate::sensitive_header::sensitive_header_value(secret)
        .ok_or(crate::provider::ProviderError::Auth)
}

#[cfg(feature = "provider-anthropic")]
pub mod anthropic;
#[cfg(feature = "provider-gemini")]
pub mod gemini;
#[cfg(feature = "provider-openai-compat")]
pub mod openai_compat;

#[cfg(test)]
mod conformance_tests;

#[cfg(all(
    test,
    any(
        feature = "provider-anthropic",
        feature = "provider-openai-compat",
        feature = "provider-gemini"
    )
))]
mod tests {
    use super::test_support::{blackholed_addr, truncated_reply_server};
    use super::*;
    use std::time::Duration;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn client(timeout: Duration, connect: Duration) -> reqwest::Client {
        http_builder(timeout, connect).no_proxy().build().unwrap()
    }

    #[tokio::test]
    async fn a_request_that_could_not_be_built_was_never_sent() {
        let e = client(Duration::from_secs(5), Duration::from_secs(1))
            .get("http://exa mple/")
            .send()
            .await
            .unwrap_err();
        assert!(e.is_builder() && !e.is_connect(), "premise: {e:?}");
        assert!(
            !may_have_been_billed(&e),
            "a request that was not built was not sent"
        );
    }

    #[tokio::test]
    async fn a_refused_connection_was_never_made() {
        let e = client(Duration::from_secs(5), Duration::from_secs(1))
            .get("http://127.0.0.1:1/")
            .send()
            .await
            .unwrap_err();
        assert!(e.is_connect() && !e.is_builder(), "premise: {e:?}");
        assert!(!may_have_been_billed(&e));
    }

    #[tokio::test]
    async fn a_timeout_after_the_request_was_sent_and_a_broken_reply_may_have_been_billed() {
        let s = MockServer::start().await;
        Mock::given(wiremock::matchers::any())
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(5)))
            .mount(&s)
            .await;
        let e = client(Duration::from_millis(300), Duration::from_millis(100))
            .get(s.uri())
            .send()
            .await
            .unwrap_err();
        assert!(e.is_timeout() && !e.is_connect(), "premise: {e:?}");
        assert!(may_have_been_billed(&e));

        let resp = client(Duration::from_secs(5), Duration::from_secs(1))
            .get(format!("http://{}/", truncated_reply_server()))
            .send()
            .await
            .unwrap();
        let e = resp.text().await.unwrap_err();
        assert!(!e.is_connect() && !e.is_builder(), "premise: {e:?}");
        assert!(may_have_been_billed(&e));
    }

    #[test]
    fn the_connect_limit_is_always_shorter_than_the_overall_one() {
        let ms = Duration::from_millis;
        assert_eq!(effective_connect_timeout(ms(1000), ms(300)), ms(300));
        // not shorter: clamped to half, so the connect limit still ends a hung connection first
        assert_eq!(effective_connect_timeout(ms(300), ms(5000)), ms(150));
        assert_eq!(effective_connect_timeout(ms(300), ms(300)), ms(150));
    }

    #[tokio::test]
    async fn a_hung_connection_is_a_connect_error_even_when_the_connect_limit_was_set_too_long() {
        let Some(addr) = blackholed_addr() else {
            return;
        };
        // connect limit (5 s) longer than the overall timeout (400 ms): without the clamp the overall timer ends it
        let e = client(Duration::from_millis(400), Duration::from_secs(5))
            .get(format!("http://{addr}/"))
            .send()
            .await
            .unwrap_err();
        assert!(e.is_timeout() && e.is_connect(), "{e:?}");
        assert!(!may_have_been_billed(&e));
    }

    #[test]
    fn the_default_connect_timeout_is_ten_seconds() {
        assert_eq!(DEFAULT_CONNECT_TIMEOUT, Duration::from_secs(10));
    }

    #[test]
    fn only_the_statuses_a_gateway_uses_for_giving_up_may_have_been_billed() {
        for s in [408u16, 502, 504] {
            assert!(status_may_have_been_billed(s), "{s}");
        }
        for s in [
            200u16, 301, 400, 401, 403, 404, 413, 422, 429, 500, 501, 503, 529,
        ] {
            assert!(!status_may_have_been_billed(s), "{s}");
        }
    }

    #[test]
    fn validate_pricing_checks_every_kind_offered() {
        use crate::modality::RequestKind::{Embedding, TextGeneration};
        let p = Pricing {
            input_micro_per_mtok: 1,
            output_micro_per_mtok: 0,
            ..Pricing::default()
        };
        assert_eq!(
            validate_pricing(&p, &[TextGeneration]),
            Err(ConfigError::UnpricedProvider)
        );
        assert_eq!(validate_pricing(&p, &[Embedding]), Ok(()));
    }

    #[cfg(any(feature = "provider-openai-compat", feature = "provider-gemini"))]
    #[test]
    fn normalising_scales_in_f64_and_refuses_a_norm_that_is_not_finite() {
        use crate::provider::ProviderError;
        let norm = (1e40f64 + 4e40 + 9.0).sqrt();
        let mut v = [1e20f32, 2e20, 3.0];
        normalize_in_place(&mut v).unwrap();
        assert!((f64::from(v[1]) - 2e20 / norm).abs() < 1e-6, "{v:?}");
        let mut zero = [0.0f32; 3];
        normalize_in_place(&mut zero).unwrap();
        assert_eq!(zero, [0.0; 3], "a zero vector stays zero");
        // not reachable from a reply (the parser refuses non-finite elements) but the function does not rely on that
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = [1.0, bad, 2.0];
            assert_eq!(
                normalize_in_place(&mut v),
                Err(ProviderError::InvalidResponse),
                "{bad}"
            );
        }
    }

    #[cfg(any(feature = "provider-openai-compat", feature = "provider-gemini"))]
    #[test]
    fn a_vector_with_any_element_that_is_not_a_finite_number_is_refused() {
        use crate::provider::ProviderError;
        use serde_json::json;
        assert_eq!(
            finite_f32_vector(&json!([1.0, -2, 0.5])),
            Ok(vec![1.0, -2.0, 0.5])
        );
        for bad in [
            json!([1.0, "2"]),
            json!([1.0, null]),
            json!([1.0, true]),
            json!([1.0, [2.0]]),
            json!([1.0, 1e308]),
            json!([-1e308]),
            json!("1,2"),
            json!(null),
            json!({}),
        ] {
            assert_eq!(
                finite_f32_vector(&bad),
                Err(ProviderError::InvalidResponse),
                "{bad}"
            );
        }
    }
}
