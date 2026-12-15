//! The token count (A-5): one POST to the server's `/tokenize` route, on the crate's own transport.
//!
//! The route lives at the root of the bound origin, not under the OpenAI base path, and each server names its
//! body differently:
//!
//! - **llama.cpp:** `POST {origin}/tokenize` with `{content}`; the reply holds `tokens`, a list of ids.
//! - **vLLM and SGLang:** `POST {origin}/tokenize` with `{model, prompt}`; the reply holds `count`, and
//!   `tokens` as well. `count` wins, and the length of `tokens` stands in when it is missing.
//! - **Ollama native:** left out. Ollama has no tokenize route that this crate could verify (K12), so the
//!   answer is `Ok(None)` without a request.
//!
//! Every other provider, and a server that answers 404, 405 or 501, gives `Ok(None)`. The count covers the
//! flattened text of the request, not the server's chat template, so it is never `templated`.
//!
//! The call goes through the same [`Transport`] as chat: the origin gate (nothing reaches another origin), the
//! key header, the timers and the body limits all apply, and an error carries scrubbed text only.

use bytes::Bytes;
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderValue, Method, Request};
use llm_discovery::ProviderId;
use serde::Deserialize;
use serde_json::json;

use super::convert::ErrorContext;
use super::embed::{status_error, transport_error};
use crate::chat::TokenCount;
use crate::dispatch::Target;
use crate::error::{ClientError, Scrubber, parse_retry_after};
use crate::options::Protocol;
use crate::transport::{Body, Transport};

/// The most bytes of a success reply read: a list of ids for a long prompt is large, but not unbounded. A non-2xx
/// body is cut by the transport at its own 64 KiB error cap (`ERROR_BODY_BYTES`) without an error, so this cap
/// does not apply to it.
const MAX_REPLY_BYTES: usize = 16 * 1024 * 1024;

/// How a server wants the text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Wire {
    /// `{content}`.
    Content,
    /// `{model, prompt}`.
    Prompt,
}

/// The wire for `target`, or `None` when this crate knows no tokenize route for it.
fn wire(target: &Target) -> Option<Wire> {
    if target.protocol == Protocol::OllamaNative {
        return None;
    }
    match target.provider.as_ref()? {
        p if *p == ProviderId::LLAMA_CPP => Some(Wire::Content),
        p if *p == ProviderId::VLLM || *p == ProviderId::SGLANG => Some(Wire::Prompt),
        _ => None,
    }
}

#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    count: Option<u64>,
    #[serde(default)]
    tokens: Option<Vec<serde_json::Value>>,
}

/// Counts the tokens of `text` on `target`'s server.
pub(super) async fn count(
    transport: &Transport,
    target: &Target,
    ctx: ErrorContext<'_>,
    text: &str,
) -> Result<Option<TokenCount>, ClientError> {
    let Some(wire) = wire(target) else {
        return Ok(None);
    };
    if wire == Wire::Prompt && target.model.trim().is_empty() {
        return Err(ClientError::invalid_request(
            "the model id is empty; give the id the server lists",
        ));
    }
    let body = match wire {
        Wire::Content => json!({ "content": text }),
        Wire::Prompt => json!({ "model": target.model, "prompt": text }),
    };
    let body =
        serde_json::to_vec(&body).map_err(|e| ClientError::invalid_request(&e.to_string()))?;
    let url = target
        .origin_url
        .join("tokenize")
        .map_err(|e| ClientError::invalid_request(&e.to_string()))?;
    // D31: the operation, origin and protocol; never a body, a query or the key.
    tracing::debug!(
        operation = "count_tokens",
        origin = %ctx.origin,
        protocol = ?target.protocol,
        "sending"
    );
    let request = Request::builder()
        .method(Method::POST)
        .uri(url.as_str())
        .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
        .header(ACCEPT, HeaderValue::from_static("application/json"))
        .body(Bytes::from(body))
        .map_err(|e| ClientError::invalid_request(&e.to_string()))?;
    let reply = transport
        .send(request)
        .await
        .map_err(|e| transport_error(e, &ctx))?;
    let status = reply.status;
    let retry_after = parse_retry_after(&reply.headers);
    let text = Body::bytes_capped(reply.body, MAX_REPLY_BYTES)
        .await
        .map_err(|e| transport_error(e, &ctx))?;
    if matches!(status.as_u16(), 404 | 405 | 501) {
        return Ok(None);
    }
    if !status.is_success() {
        return Err(status_error(status.as_u16(), &text, retry_after, &ctx));
    }
    let parsed: Reply = serde_json::from_slice(&text).map_err(|e| {
        ClientError::decode(
            ctx.origin,
            Some(ctx.model),
            &e.to_string(),
            Scrubber::new(ctx.key),
        )
    })?;
    let tokens = match (parsed.count, parsed.tokens) {
        (Some(count), _) => count,
        (None, Some(ids)) => ids.len() as u64,
        (None, None) => {
            return Err(ClientError::decode(
                ctx.origin,
                Some(ctx.model),
                "the tokenize reply has neither `count` nor `tokens`",
                Scrubber::new(ctx.key),
            ));
        }
    };
    Ok(Some(TokenCount::new(tokens, false)))
}
