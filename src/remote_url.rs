//! The base URL of a remote adapter, parsed and checked once: shared by the provider adapters (`providers`) and the Claude proxy backend
//! (`backends::claude_proxy`), so they apply one rule and cannot drift apart. Crate-private; nothing here is public API.

/// The base URL is not acceptable (see the checks below). Carries nothing: a URL may hold a credential, so it is never echoed. The provider
/// adapters turn it into `BadUrl`; the Claude proxy backend into `InferenceKitError::InvalidParams`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BadUrl;

/// Parse the base URL **once**, with the parser that connects (WHATWG, via `reqwest::Url`). Everything after this reads the parsed `Url`:
/// the locality check, the shape check and every request URL. A hand-written splitter disagrees with the connecting parser on `#`, `?`
/// and `\\`, and a disagreement is a way to make a remote host pass as loopback; so is parsing the string a second time when a request
/// is built.
pub(crate) fn parse_base(base_url: &str) -> Result<reqwest::Url, BadUrl> {
    reqwest::Url::parse(base_url).map_err(|_| BadUrl)
}

/// The host of a parsed base URL, lower-cased, with no brackets around an IPv6 literal. The parser has already normalised numeric hosts
/// (`127.1`, `2130706433`, `0x7f.1`) to dotted-quad form, decoded percent-escapes and mapped IDN names to their ASCII form.
pub(crate) fn host_of(u: &reqwest::Url) -> Result<String, BadUrl> {
    let host = u.host_str().ok_or(BadUrl)?;
    let host = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    Ok(host.to_ascii_lowercase())
}

/// Only http(s), and no user-info, query or fragment: none has a use in a base URL, and each is a way to confuse a reader of the URL about
/// where the request goes.
pub(crate) fn check_shape(u: &reqwest::Url) -> Result<(), BadUrl> {
    let plain = matches!(u.scheme(), "http" | "https")
        && u.username().is_empty()
        && u.password().is_none()
        && u.query().is_none()
        && u.fragment().is_none();
    if plain {
        Ok(())
    } else {
        Err(BadUrl)
    }
}

/// A provider that leaves the home ([`Locality::leaves_home`](crate::egress::Locality::leaves_home): `Saas` and `Unspecified`) must
/// use **https**: its credential and the content cross networks nobody in the house controls, and plain http hands both to anyone on
/// the path. Refused with [`BadUrl`] when the adapter is built.
///
/// **The one exception** is a host written as a **loopback IP literal** (`127.0.0.1`, any `127.0.0.0/8` address, `[::1]`): the bytes
/// never leave this machine, so http there exposes nothing on a network. It keeps the mock-server tests and a local gateway that
/// terminates TLS itself working. A loopback **name** (`localhost`) is not excepted: what it resolves to is not visible in the URL.
/// An IPv4-mapped IPv6 address (`[::ffff:127.0.0.1]`) is not excepted either (fail closed; write `127.0.0.1`). A `Device` or `Home`
/// provider may use either scheme.
pub(crate) fn check_remote_scheme(
    u: &reqwest::Url,
    locality: crate::egress::Locality,
) -> Result<(), BadUrl> {
    if !locality.leaves_home() || u.scheme() == "https" {
        return Ok(());
    }
    let loopback_literal = host_of(u)?
        .parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback());
    if u.scheme() == "http" && loopback_literal {
        Ok(())
    } else {
        Err(BadUrl)
    }
}

/// The checked base URL of a provider that always leaves the home (Anthropic, Gemini): parsed once ([`parse_base`]), shaped
/// ([`check_shape`]) and `https` unless the host is a loopback IP literal ([`check_remote_scheme`]).
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-gemini",
    feature = "claude-proxy"
))]
pub(crate) fn remote_base(base_url: &str) -> Result<reqwest::Url, BadUrl> {
    let base = parse_base(base_url)?;
    check_shape(&base)?;
    check_remote_scheme(&base, crate::egress::Locality::Saas)?;
    Ok(base)
}

/// An endpoint URL for a remote adapter: the path appended to the base URL **as it was parsed and checked** (its serialisation, so the
/// scheme, host and port are the ones the check saw), never to the raw configured string.
#[cfg(any(
    feature = "provider-anthropic",
    feature = "provider-gemini",
    feature = "claude-proxy"
))]
pub(crate) fn endpoint(base: &reqwest::Url, path: &str) -> String {
    format!("{}{}", base.as_str().trim_end_matches('/'), path)
}
