//! One fetch: manual redirects, bounded streaming bodies, and the EMFILE retry helper (TRD 3.6.7).

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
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
use crate::pipeline::limits::{MemPermit, parse_charge};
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

/// Whether the first non-space byte opens a JSON object, array or string.
///
/// Strings count because LiteLLM answers `GET /health/liveliness` with `"I'm alive!"` and SGLang
/// answers `GET /` with `"SGLang is running"` (TRD 3.4); their rules compare the whole document.
/// Numbers and the literals are not parsed: nothing in the registry reads them, and a plain-text
/// body such as `true` or `123` is better left as text.
fn looks_like_json(body: &[u8]) -> bool {
    body.iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_some_and(|b| matches!(b, b'{' | b'[' | b'"'))
}

impl ScanTransport {
    /// Parses a body once. JSON that does not parse (including nesting beyond 128 levels) is kept as
    /// text, so a hostile body costs a failed match and nothing else.
    fn parse_body(&self, bytes: Vec<u8>) -> Result<ParsedBody, FetchError> {
        if bytes.is_empty() {
            return Ok(ParsedBody::Empty);
        }
        if looks_like_json(&bytes) {
            if let Ok(v) = serde_json::from_slice(&bytes) {
                return Ok(ParsedBody::Json(v));
            }
        }
        Ok(ParsedBody::Text(match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        }))
    }

    /// Adds `extra` bytes to the charge `held` for the body being read.
    ///
    /// A body that cannot fit even an empty budget is refused as too large. When the budget is
    /// merely full this never waits and returns [`FetchError::BudgetExhausted`]: the caller may
    /// already hold other bodies' charges (Identify keeps a model list while Enrich fetches), so
    /// a wait could deadlock tasks on each other (rule P5, no hold-and-wait). No fetch path
    /// blocks on the budget.
    fn grow_charge(&self, held: &mut Option<MemPermit>, extra: usize) -> Result<(), FetchError> {
        let Some(budget) = &self.memory else {
            return Ok(());
        };
        if extra == 0 {
            return Ok(());
        }
        let so_far = held.as_ref().map_or(0, MemPermit::bytes);
        let total = so_far.saturating_add(extra);
        if !budget.fits(total) {
            return Err(FetchError::BodyTooLarge);
        }
        match held {
            Some(permit) => {
                if !budget.try_grow(permit, total) {
                    return Err(FetchError::BudgetExhausted);
                }
            }
            None => {
                *held = Some(
                    budget
                        .try_charge(total)
                        .ok_or(FetchError::BudgetExhausted)?,
                );
            }
        }
        Ok(())
    }

    /// Parses a body that has been read and settles the charge it keeps alive. `held` is what the
    /// read already charged (at least the body's length).
    ///
    /// While a body is parsed the raw bytes and the parsed form exist together, so both are
    /// charged for that moment: the raw charge `held`, plus a second charge for the parsed form.
    /// Afterwards the raw bytes are gone and only the charge for what is kept remains:
    ///
    /// * JSON that parses: the parse charge (length plus 48 bytes per structural token);
    /// * bytes that are not UTF-8: three times the length, the most a lossy copy can take;
    /// * text: the raw charge itself, because UTF-8 text is converted in place.
    ///
    /// Nothing is charged without a budget or for an empty body. If the budget has no room for the
    /// second charge this never waits (see [`Self::grow_charge`]).
    fn settle_body(
        &self,
        body: Vec<u8>,
        held: Option<MemPermit>,
    ) -> Result<(ParsedBody, Option<Arc<MemPermit>>), FetchError> {
        let Some(budget) = &self.memory else {
            return Ok((self.parse_body(body)?, None));
        };
        if body.is_empty() {
            return Ok((self.parse_body(body)?, None));
        }
        let valid = std::str::from_utf8(&body).is_ok();
        let parsed_cost = if !valid {
            body.len().saturating_mul(3)
        } else if looks_like_json(&body) {
            parse_charge(&body)
        } else {
            0
        };
        let raw = held.as_ref().map_or(0, MemPermit::bytes);
        let second = if parsed_cost == 0 {
            None
        } else {
            if !budget.fits(raw.saturating_add(parsed_cost)) {
                return Err(FetchError::BodyTooLarge);
            }
            Some(
                budget
                    .try_charge(parsed_cost)
                    .ok_or(FetchError::BudgetExhausted)?,
            )
        };
        let parsed = self.parse_body(body)?;
        // A JSON body that did not parse stays text, in place, and keeps the raw charge.
        let keep = match (&parsed, valid) {
            (ParsedBody::Json(_), _) | (ParsedBody::Text(_), false) => second.or(held),
            _ => held,
        };
        Ok((parsed, keep.map(Arc::new)))
    }

    /// Reads a body whose length the server declared. The whole length is charged before the first
    /// byte arrives (a slow or hostile server cannot hold memory the budget never saw), and the
    /// buffer is allocated once at that size.
    async fn read_declared(
        &self,
        resp: &mut reqwest::Response,
        declared: usize,
        cap: usize,
    ) -> Result<(Vec<u8>, Option<MemPermit>), FetchError> {
        let mut held = None;
        let mut body = Vec::new();
        if declared > 0 {
            self.grow_charge(&mut held, declared)?;
            body.reserve_exact(declared);
        }
        while let Some(chunk) = resp.chunk().await.map_err(|e| classify(&e))? {
            if body.len().saturating_add(chunk.len()) > cap {
                return Err(FetchError::BodyTooLarge);
            }
            body.extend_from_slice(&chunk);
        }
        Ok((body, held))
    }

    /// Reads a body with no declared length. Chunks are kept as they arrive and charged as they
    /// arrive, so nothing is reserved for the cap and nothing is copied while the body grows. At the
    /// end they are joined into one buffer, which is charged on top of the chunks while both exist.
    async fn read_undeclared(
        &self,
        resp: &mut reqwest::Response,
        cap: usize,
    ) -> Result<(Vec<u8>, Option<MemPermit>), FetchError> {
        let mut chunks = Vec::new();
        let mut total = 0usize;
        let mut pieces = None;
        while let Some(chunk) = resp.chunk().await.map_err(|e| classify(&e))? {
            total = total.saturating_add(chunk.len());
            if total > cap {
                return Err(FetchError::BodyTooLarge);
            }
            self.grow_charge(&mut pieces, chunk.len())?;
            // A copy, not the chunk itself: a chunk can pin the much larger read buffer it came from.
            chunks.push(chunk.to_vec());
        }
        let mut joined = None;
        self.grow_charge(&mut joined, total)?;
        let mut body = Vec::with_capacity(total);
        for chunk in &chunks {
            body.extend_from_slice(chunk);
        }
        // The chunks and their charge go; the joined buffer and its charge stay.
        drop(chunks);
        drop(pieces);
        Ok((body, joined))
    }

    fn tls_status(&self, origin: &Origin) -> TlsStatus {
        match (origin.scheme, self.unverified) {
            (Scheme::Http, _) => TlsStatus::None,
            (Scheme::Https, true) => TlsStatus::Unverified,
            (Scheme::Https, false) => TlsStatus::Verified,
        }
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
        // One client, and so one pool, per (name, pin set): endpoints that share a name never share
        // a connection.
        let client = self.client_for(origin)?;
        let header = match auth {
            Some(c) => Some(
                c.to_header()
                    .map_err(|e| FetchError::Other(e.to_string().into()))?,
            ),
            None => None,
        };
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
            let (body, held) = match resp.content_length().and_then(|n| usize::try_from(n).ok()) {
                Some(declared) => {
                    self.read_declared(&mut resp, declared.min(cap), cap)
                        .await?
                }
                None => self.read_undeclared(&mut resp, cap).await?,
            };
            let (parsed, charge) = self.settle_body(body, held)?;
            return Ok(Fetched {
                status: status.as_u16(),
                headers: collect_headers(resp.headers()),
                body: Arc::new(parsed),
                charge,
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
            // A sleep can overshoot the deadline (Windows timers tick every 15 ms). When the last
            // thing that happened was an EMFILE, that is the reason to report, not a timeout.
            let error = if emfiles > 0 {
                FetchError::Emfile
            } else {
                FetchError::Timeout
            };
            return (Err(error), emfiles);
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
