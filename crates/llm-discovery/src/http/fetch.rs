//! One fetch: manual redirects, bounded streaming bodies, and the EMFILE retry helper (TRD 3.6.7).

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::net::IpAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use reqwest::header::{ACCEPT_ENCODING, CONTENT_TYPE, HeaderMap, LOCATION};
use url::Url;

use super::classify::classify;
use super::client::ScanTransport;
use super::transport::{
    BodyClass, FetchError, Fetched, Method, Origin, ParsedBody, RequestSpec, Scheme, Transport,
};
use crate::credentials::Credential;
use crate::model::TlsStatus;
use crate::pipeline::limits::parse_charge;
use crate::sanitize::sanitize_display;

/// Maximum redirect hops for anonymous GET requests.
pub(crate) const MAX_HOPS: usize = 3;
/// Most response headers kept.
const MAX_HEADERS: usize = 64;
/// Jittered backoff after EMFILE, in milliseconds.
const EMFILE_BACKOFF_MS: (u64, u64) = (50, 200);

/// Builds the request URL. The path must start with `/`, so it can never be read as part of the
/// authority (userinfo).
fn url_for(origin: &Origin, path: &str) -> Result<Url, FetchError> {
    if !path.starts_with('/') {
        return Err(FetchError::Other("request path must start with '/'".into()));
    }
    let scheme = match origin.scheme {
        Scheme::Http => "http",
        Scheme::Https => "https",
    };
    let host = if origin.host.contains(':') {
        format!("[{}]", origin.host)
    } else {
        origin.host.clone()
    };
    Url::parse(&format!("{scheme}://{host}:{}{path}", origin.port))
        .map_err(|e| FetchError::Other(e.to_string().into()))
}

/// True same-origin: scheme, host and port equal, and no userinfo.
fn same_origin(a: &Url, b: &Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str() == b.host_str()
        && a.port_or_known_default() == b.port_or_known_default()
        && b.username().is_empty()
        && b.password().is_none()
}

/// Keeps the response headers, lower-cased and sanitized (their values are server controlled).
fn collect_headers(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .take(MAX_HEADERS)
        .filter_map(|(name, value)| {
            let text = value.to_str().ok()?;
            Some((
                name.as_str().to_ascii_lowercase(),
                sanitize_display(text).into_owned(),
            ))
        })
        .collect()
}

/// Whether the first non-space byte opens a JSON object or array.
fn looks_like_json(body: &[u8]) -> bool {
    body.iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|b| matches!(b, b'{' | b'['))
}

impl ScanTransport {
    /// Parses a body once. JSON that does not parse (including nesting beyond 128 levels) is kept as
    /// text, so a hostile body costs a failed match and nothing else.
    fn parse_body(&self, bytes: Vec<u8>) -> Result<ParsedBody, FetchError> {
        if bytes.is_empty() {
            return Ok(ParsedBody::Empty);
        }
        if looks_like_json(&bytes) {
            if let Some(budget) = &self.memory {
                if !budget.fits(parse_charge(&bytes)) {
                    return Err(FetchError::BodyTooLarge);
                }
            }
            if let Ok(v) = serde_json::from_slice(&bytes) {
                return Ok(ParsedBody::Json(v));
            }
        }
        Ok(ParsedBody::Text(match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        }))
    }

    fn tls_status(&self, origin: &Origin) -> TlsStatus {
        match (origin.scheme, self.unverified) {
            (Scheme::Http, _) => TlsStatus::None,
            (Scheme::Https, true) => TlsStatus::Unverified,
            (Scheme::Https, false) => TlsStatus::Verified,
        }
    }

    /// Pins a hostname origin to its scanned addresses. IP literals need no resolution. An origin
    /// with a name and no addresses stays unpinned, so its connect fails closed.
    ///
    /// One name has one pin set per scan. A request that pins a name already pinned to a different
    /// set fails closed with no connection, because the pool would otherwise reuse a connection to
    /// the old address (it is keyed by name, not IP).
    fn pin(&self, origin: &Origin) -> Result<(), FetchError> {
        if origin.host.parse::<IpAddr>().is_err()
            && !origin.pin.is_empty()
            && !self.pins.insert(&origin.host, &origin.pin)
        {
            return Err(FetchError::Other(
                "conflicting address pin for one host name".into(),
            ));
        }
        Ok(())
    }

    /// GETs or POSTs one path. `timeout` bounds connect, TLS handshake, response and body together.
    /// Anonymous GETs follow at most [`MAX_HOPS`] same-origin redirects; authenticated requests and
    /// POSTs never follow.
    pub(super) async fn run(
        &self,
        origin: &Origin,
        req: &RequestSpec,
        class: BodyClass,
        auth: Option<&Credential>,
        timeout: Duration,
    ) -> Result<Fetched, FetchError> {
        let client = self
            .client
            .as_ref()
            .map_err(|e| FetchError::Other(e.clone().into()))?;
        let header = match auth {
            Some(c) => Some(
                c.to_header()
                    .map_err(|e| FetchError::Other(e.to_string().into()))?,
            ),
            None => None,
        };
        self.pin(origin)?;
        let cap = self.cap(class);
        let deadline = Instant::now() + timeout;
        let mut url = url_for(origin, &req.path)?;
        let follows = req.method == Method::Get && header.is_none();
        let mut hops = 0usize;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(FetchError::Timeout);
            }
            let mut builder = match req.method {
                Method::Get => client.get(url.clone()),
                Method::PostJson => {
                    let b = client
                        .post(url.clone())
                        .header(CONTENT_TYPE, "application/json");
                    match &req.body {
                        Some(body) => b.body(body.clone()),
                        None => b,
                    }
                }
            }
            .header(ACCEPT_ENCODING, "identity")
            .timeout(remaining);
            if let Some((name, value)) = &header {
                builder = builder.header(name.clone(), value.clone());
            }
            let mut resp = builder.send().await.map_err(|e| classify(&e))?;
            let status = resp.status();
            // Only these statuses carry a followable redirect. Any other 3xx (304, 300, 305, ...) and
            // a followable status without `Location` are returned as ordinary responses.
            let followable = matches!(status.as_u16(), 301 | 302 | 303 | 307 | 308);
            if follows && followable && resp.headers().contains_key(LOCATION) {
                let location = resp
                    .headers()
                    .get(LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or(FetchError::Redirect)?;
                let next = url.join(location).map_err(|_| FetchError::Redirect)?;
                hops += 1;
                if hops > MAX_HOPS || !same_origin(&url, &next) {
                    return Err(FetchError::Redirect);
                }
                url = next;
                continue;
            }
            if resp
                .content_length()
                .is_some_and(|n| usize::try_from(n).map_or(true, |n| n > cap))
            {
                return Err(FetchError::BodyTooLarge);
            }
            let mut body = Vec::new();
            while let Some(chunk) = resp.chunk().await.map_err(|e| classify(&e))? {
                if body.len().saturating_add(chunk.len()) > cap {
                    return Err(FetchError::BodyTooLarge);
                }
                body.extend_from_slice(&chunk);
            }
            return Ok(Fetched {
                status: status.as_u16(),
                headers: collect_headers(resp.headers()),
                body: Arc::new(self.parse_body(body)?),
                tls: self.tls_status(origin),
            });
        }
    }
}

/// A jittered pause of 50 to 200 ms.
pub(crate) fn emfile_backoff() -> Duration {
    let (lo, hi) = EMFILE_BACKOFF_MS;
    let r = RandomState::new().hash_one(Instant::now());
    Duration::from_millis(lo + r % (hi - lo + 1))
}

/// Fetches, and on `EMFILE` backs off and tries again until `deadline`. Those retries are not charged
/// to any request budget, but they never outlive the endpoint deadline (Sec L6). Returns the result
/// and how many `EMFILE` errors were seen, so the caller can shrink the pool and emit
/// `FdLimitClamped`.
pub(crate) async fn fetch_retrying_emfile(
    transport: &dyn Transport,
    origin: &Origin,
    req: &RequestSpec,
    class: BodyClass,
    auth: Option<&Credential>,
    timeout: Duration,
    deadline: Instant,
) -> (Result<Fetched, FetchError>, u32) {
    let mut emfiles = 0u32;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return (Err(FetchError::Timeout), emfiles);
        }
        match transport
            .fetch(origin, req, class, auth, timeout.min(left))
            .await
        {
            Err(FetchError::Emfile) => {
                emfiles = emfiles.saturating_add(1);
                let pause = emfile_backoff();
                if Instant::now() + pause >= deadline {
                    return (Err(FetchError::Emfile), emfiles);
                }
                tokio::time::sleep(pause).await;
            }
            other => return (other, emfiles),
        }
    }
}
