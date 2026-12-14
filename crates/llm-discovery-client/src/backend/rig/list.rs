//! The lightweight model list: one GET on the crate's own transport, plus the pages a server links on the
//! same origin (D6, D24).
//!
//! - **OpenAI-compatible:** `GET {base}/models`, ids from `data[].id`. A top-level `next` link is followed
//!   only when it names the bound origin *and the same path* (only the query may change), is not longer
//!   than 2 KiB and has not been requested already; anything else is refused before a request.
//! - **Ollama native:** `GET {base}/api/tags`, names from `models[].name` (or `model`).
//!
//! The listing as a whole is bounded: 4 MiB of body across all pages, 16 pages and 10 000 ids. The ids come
//! back as the server wrote them, except that one over 512 bytes is dropped while collecting; the endpoint
//! client applies the core's id rule to the rest.

use std::collections::HashSet;

use bytes::Bytes;
use http::header::ACCEPT;
use http::{HeaderValue, Method, Request};
use serde::Deserialize;
use url::Url;

use super::convert::ErrorContext;
use super::embed::{status_error, transport_error};
use crate::dispatch::Target;
use crate::error::{ClientError, Scrubber, parse_retry_after};
use crate::options::Protocol;
use crate::transport::{Body, Transport};

/// The most pages one listing follows.
const MAX_PAGES: usize = 16;
/// The most ids one listing returns.
const MAX_IDS: usize = 10_000;
/// The most bytes of body one listing reads, over all its pages.
const MAX_LISTING_BYTES: usize = 4 * 1024 * 1024;
/// The longest id kept, as the core's id rule has it.
const MAX_ID_BYTES: usize = 512;
/// The longest `next` URL followed.
const MAX_NEXT_URL_BYTES: usize = 2048;

#[derive(Deserialize)]
struct OpenAiPage {
    #[serde(default)]
    data: Vec<OpenAiModel>,
    #[serde(default)]
    next: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiModel {
    id: String,
}

#[derive(Deserialize)]
struct OllamaTags {
    #[serde(default)]
    models: Vec<OllamaModel>,
}

#[derive(Deserialize)]
struct OllamaModel {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

/// The model ids `target`'s server lists, in the order it gave them.
pub(super) async fn list(
    transport: &Transport,
    target: &Target,
    ctx: ErrorContext<'_>,
) -> Result<Vec<String>, ClientError> {
    let native = target.protocol == Protocol::OllamaNative;
    let base = target.base.trim_end_matches('/');
    let first = if native {
        format!("{base}/api/tags")
    } else {
        format!("{base}/models")
    };
    // D31: the operation, origin and protocol; never a query or the key.
    tracing::debug!(
        operation = "list_models",
        origin = %ctx.origin,
        protocol = ?target.protocol,
        "sending"
    );
    let too_large =
        |limit: usize, what: &'static str| ClientError::too_large(ctx.origin, "", limit, what);
    let fail = |reason: &str| ClientError::decode(ctx.origin, None, reason, Scrubber::new(ctx.key));
    let mut ids: Vec<String> = Vec::new();
    let mut seen = HashSet::from([first.clone()]);
    let mut url = first.clone();
    let mut budget = MAX_LISTING_BYTES;
    for _ in 0..MAX_PAGES {
        let body = get(transport, &url, budget, &ctx).await?;
        budget = budget.saturating_sub(body.len());
        let mut next = None;
        if native {
            let tags: OllamaTags =
                serde_json::from_slice(&body).map_err(|e| fail(&e.to_string()))?;
            for m in tags.models {
                let name = m.name.filter(|n| !n.is_empty()).or(m.model);
                if let Some(id) = name {
                    push(&mut ids, id, &too_large)?;
                }
            }
        } else {
            let page: OpenAiPage =
                serde_json::from_slice(&body).map_err(|e| fail(&e.to_string()))?;
            for m in page.data {
                push(&mut ids, m.id, &too_large)?;
            }
            next = page.next.filter(|n| !n.is_empty());
        }
        let Some(next) = next else {
            return Ok(ids);
        };
        url = next_page(&first, &url, &next, target).map_err(&fail)?;
        if !seen.insert(url.clone()) {
            return Err(fail(
                "the server's next page repeats a page; it is not followed",
            ));
        }
    }
    Err(too_large(MAX_PAGES, "pages of models"))
}

/// Keeps `id` unless it is over the id length cap, and stops the listing at the id cap.
fn push(
    ids: &mut Vec<String>,
    id: String,
    too_large: &impl Fn(usize, &'static str) -> ClientError,
) -> Result<(), ClientError> {
    if id.len() <= MAX_ID_BYTES {
        ids.push(id);
    }
    if ids.len() > MAX_IDS {
        return Err(too_large(MAX_IDS, "model ids"));
    }
    Ok(())
}

/// The URL of the next page: `next` resolved against the current page. It must stay on the bound origin,
/// have the first page's path (only the query may change), carry no userinfo and fit the length cap.
/// Nothing has been sent when this refuses.
fn next_page(
    first: &str,
    current: &str,
    next: &str,
    target: &Target,
) -> Result<String, &'static str> {
    let refused = "the server's next page is not on the same origin and path; it is not followed";
    if next.len() > MAX_NEXT_URL_BYTES {
        return Err("the server's next page link is too long; it is not followed");
    }
    let resolved = Url::parse(current)
        .and_then(|base| base.join(next))
        .map_err(|_| refused)?;
    let first = Url::parse(first).map_err(|_| refused)?;
    if resolved.origin() != target.origin
        || !resolved.username().is_empty()
        || resolved.password().is_some()
        || resolved.path() != first.path()
        || resolved.fragment().is_some()
    {
        return Err(refused);
    }
    Ok(resolved.into())
}

/// One GET, with the status checked and the body read within `budget` bytes.
async fn get(
    transport: &Transport,
    url: &str,
    budget: usize,
    ctx: &ErrorContext<'_>,
) -> Result<Bytes, ClientError> {
    let request = Request::builder()
        .method(Method::GET)
        .uri(url)
        .header(ACCEPT, HeaderValue::from_static("application/json"))
        .body(Bytes::new())
        .map_err(|e| ClientError::invalid_request(&e.to_string()))?;
    let reply = transport
        .send(request)
        .await
        .map_err(|e| transport_error(e, ctx))?;
    let status = reply.status;
    let retry_after = parse_retry_after(&reply.headers);
    let body = Body::bytes_capped(reply.body, budget)
        .await
        .map_err(|e| transport_error(e, ctx))?;
    if status.is_success() {
        Ok(body)
    } else {
        Err(status_error(status.as_u16(), &body, retry_after, ctx))
    }
}
