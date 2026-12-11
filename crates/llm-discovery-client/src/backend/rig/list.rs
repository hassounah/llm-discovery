//! The lightweight model list: one GET on the crate's own transport, plus the pages a server links on the
//! same origin (D6, D24).
//!
//! - **OpenAI-compatible:** `GET {base}/models`, ids from `data[].id`. A top-level `next` link is followed
//!   only when it names the bound origin; another origin is refused before any request.
//! - **Ollama native:** `GET {base}/api/tags`, names from `models[].name` (or `model`).
//!
//! The ids come back as the server wrote them; the endpoint client applies the core's id rule.

use bytes::Bytes;
use http::header::ACCEPT;
use http::{HeaderValue, Method, Request};
use serde::Deserialize;
use url::Url;

use super::convert::ErrorContext;
use super::embed::{status_error, transport_error};
use crate::dispatch::Target;
use crate::error::{ClientError, Scrubber};
use crate::options::Protocol;
use crate::transport::{Body, Transport};

/// The most pages one listing follows.
const MAX_PAGES: usize = 16;
/// The most ids one listing returns.
const MAX_IDS: usize = 10_000;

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
    let mut url = if native {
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
    let mut ids = Vec::new();
    for _ in 0..MAX_PAGES {
        let body = get(transport, &url, &ctx).await?;
        let fail =
            |reason: &str| ClientError::decode(ctx.origin, None, reason, Scrubber::new(ctx.key));
        if native {
            let tags: OllamaTags =
                serde_json::from_slice(&body).map_err(|e| fail(&e.to_string()))?;
            ids.extend(tags.models.into_iter().filter_map(|m| m.name.or(m.model)));
        } else {
            let page: OpenAiPage =
                serde_json::from_slice(&body).map_err(|e| fail(&e.to_string()))?;
            ids.extend(page.data.into_iter().map(|m| m.id));
            if let Some(next) = page.next.filter(|n| !n.is_empty()) {
                url = next_page(&url, &next, target, &ctx)?;
                if ids.len() > MAX_IDS {
                    return Err(ClientError::too_large(ctx.origin, "", MAX_IDS, "model ids"));
                }
                continue;
            }
        }
        if ids.len() > MAX_IDS {
            return Err(ClientError::too_large(ctx.origin, "", MAX_IDS, "model ids"));
        }
        return Ok(ids);
    }
    Err(ClientError::too_large(
        ctx.origin,
        "",
        MAX_PAGES,
        "pages of models",
    ))
}

/// The URL of the next page: `next` resolved against the current page, and only when it stays on the
/// bound origin. Nothing has been sent when this refuses.
fn next_page(
    current: &str,
    next: &str,
    target: &Target,
    ctx: &ErrorContext<'_>,
) -> Result<String, ClientError> {
    let resolved = Url::parse(current)
        .and_then(|base| base.join(next))
        .ok()
        .filter(|u| {
            u.origin() == target.origin && u.username().is_empty() && u.password().is_none()
        });
    resolved.map(String::from).ok_or_else(|| {
        ClientError::decode(
            ctx.origin,
            None,
            "the server's next page is on another origin; it is not followed",
            Scrubber::new(ctx.key),
        )
    })
}

/// One GET, with the status checked.
async fn get(
    transport: &Transport,
    url: &str,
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
    let body = Body::bytes(reply.body)
        .await
        .map_err(|e| transport_error(e, ctx))?;
    if status.is_success() {
        Ok(body)
    } else {
        Err(status_error(status.as_u16(), &body, ctx))
    }
}
