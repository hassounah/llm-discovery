//! The embedding call: one request per call, on the crate's own transport (D53).
//!
//! rig's embedding wires take only a list of texts, so they cannot carry `dimensions`, `truncate` or
//! `extra_body`. The two wires are small, so they are written here and sent through the same
//! [`Transport`] as chat: the origin gate, the key header, the timers and the body limits all apply.
//!
//! - **OpenAI-compatible:** `POST {base}/embeddings` with `{model, input, dimensions?, truncate?}`; the
//!   caller's `extra_body` is merged at the top level, and may not name `model` or `input`.
//! - **Ollama native:** `POST {base}/api/embed` with `{model, input, dimensions?, truncate?}`; in
//!   `extra_body` the known top-level keys stay at the top and every other key goes inside `options` (D12).
//!
//! The reply is checked: one vector per input, in input order, all of one length, and the length asked
//! for when `dimensions` was set. Anything else is [`ClientError::Decode`] with both numbers (D53).

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::header::{ACCEPT, CONTENT_TYPE};
use http::{HeaderValue, Method, Request};
use rig_core::error::ProviderError;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::convert::{self, ErrorContext};
use super::http::to_http_error;
use crate::backend::is_one_of;
use crate::chat::Usage;
use crate::dispatch::Target;
use crate::embed::{EmbeddingRequest, Embeddings};
use crate::error::{ClientError, Scrubber, parse_retry_after};
use crate::options::Protocol;
use crate::transport::{Body, Transport, TransportError};

/// The `extra_body` keys Ollama's `/api/embed` takes at the top level; every other key goes in `options`.
const OLLAMA_TOP_LEVEL: [&str; 4] = ["keep_alive", "truncate", "dimensions", "options"];

/// The keys an OpenAI-compatible `extra_body` may not set: they are the request.
const RESERVED: [&str; 2] = ["model", "input"];

/// Embeds `request` on `target` through `transport`.
pub(super) async fn embed(
    transport: &Transport,
    target: &Target,
    ctx: ErrorContext<'_>,
    request: EmbeddingRequest,
) -> Result<Embeddings, ClientError> {
    let native = target.protocol == Protocol::OllamaNative;
    let body = body(&request, &target.model, native)?;
    let url = format!(
        "{}{}",
        target.base.trim_end_matches('/'),
        if native { "/api/embed" } else { "/embeddings" }
    );
    // D31: the operation, origin, model and protocol; never a body, a query or the key.
    tracing::debug!(
        operation = "embed",
        origin = %ctx.origin,
        model = %ctx.model,
        protocol = ?target.protocol,
        "sending"
    );
    let http_request = Request::builder()
        .method(Method::POST)
        .uri(url)
        .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
        .header(ACCEPT, HeaderValue::from_static("application/json"))
        .body(Bytes::from(body))
        .map_err(|e| ClientError::invalid_request(&e.to_string()))?;
    let reply = transport
        .send(http_request)
        .await
        .map_err(|e| transport_error(e, &ctx))?;
    let status = reply.status;
    let retry_after = parse_retry_after(&reply.headers);
    let text = Body::bytes(reply.body)
        .await
        .map_err(|e| transport_error(e, &ctx))?;
    if !status.is_success() {
        return Err(status_error(status.as_u16(), &text, retry_after, &ctx));
    }
    decode(&text, &request, native, &ctx)
}

pub(super) fn transport_error(error: TransportError, ctx: &ErrorContext<'_>) -> ClientError {
    convert::map_error(&ProviderError::Http(Arc::new(to_http_error(error))), ctx)
}

/// A non-success reply: the body is at most 64 KiB (the transport truncates it), and goes through the
/// scrub pipeline.
pub(super) fn status_error(
    status: u16,
    body: &Bytes,
    retry_after: Option<Duration>,
    ctx: &ErrorContext<'_>,
) -> ClientError {
    match status {
        401 | 403 => ClientError::unauthorized(ctx.origin, ctx.model, status, ctx.key.is_some()),
        _ => ClientError::status_error(
            ctx.origin,
            ctx.model,
            status,
            &String::from_utf8_lossy(body),
            retry_after,
            Scrubber::new(ctx.key),
        ),
    }
}

/// The JSON body for `request`.
fn body(request: &EmbeddingRequest, model: &str, native: bool) -> Result<Vec<u8>, ClientError> {
    if request.inputs.is_empty() {
        return Err(ClientError::invalid_request(
            "an embedding request has no inputs",
        ));
    }
    let mut out = Map::new();
    out.insert("model".to_owned(), json!(model));
    out.insert("input".to_owned(), json!(request.inputs));
    if let Some(d) = request.dimensions {
        out.insert("dimensions".to_owned(), json!(d));
    }
    if let Some(t) = request.truncate {
        out.insert("truncate".to_owned(), json!(t));
    }
    let extra = request.extra_body.clone().unwrap_or_default();
    if native {
        let mut options = Map::new();
        for (key, value) in extra {
            if key == "options" {
                let Value::Object(explicit) = value else {
                    return Err(ClientError::invalid_request(
                        "`options` in extra_body must be an object",
                    ));
                };
                // An explicit `options` object is the base; loose keys the caller gave win over it.
                for (k, v) in explicit {
                    options.entry(k).or_insert(v);
                }
            } else if OLLAMA_TOP_LEVEL.contains(&key.as_str()) {
                out.insert(key, value);
            } else {
                options.insert(key, value);
            }
        }
        if !options.is_empty() {
            out.insert("options".to_owned(), Value::Object(options));
        }
    } else {
        for (key, value) in extra {
            if is_one_of(&key, &RESERVED) {
                return Err(ClientError::invalid_request(&format!(
                    "`{key}` cannot be set through extra_body on an embedding request"
                )));
            }
            out.insert(key, value);
        }
    }
    serde_json::to_vec(&Value::Object(out))
        .map_err(|e| ClientError::invalid_request(&e.to_string()))
}

#[derive(Deserialize)]
struct OpenAiReply {
    data: Vec<OpenAiItem>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Deserialize)]
struct OpenAiItem {
    embedding: Vec<f32>,
    #[serde(default)]
    index: Option<usize>,
}

#[derive(Deserialize)]
struct OpenAiUsage {
    #[serde(default)]
    prompt_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct OllamaReply {
    embeddings: Vec<Vec<f32>>,
    #[serde(default)]
    prompt_eval_count: Option<u64>,
}

fn decode(
    body: &Bytes,
    request: &EmbeddingRequest,
    native: bool,
    ctx: &ErrorContext<'_>,
) -> Result<Embeddings, ClientError> {
    let fail = |reason: &str| {
        ClientError::decode(ctx.origin, Some(ctx.model), reason, Scrubber::new(ctx.key))
    };
    let (vectors, input_tokens) = if native {
        let reply: OllamaReply = serde_json::from_slice(body).map_err(|e| fail(&e.to_string()))?;
        (reply.embeddings, reply.prompt_eval_count)
    } else {
        let reply: OpenAiReply = serde_json::from_slice(body).map_err(|e| fail(&e.to_string()))?;
        let usage = reply.usage.and_then(|u| u.prompt_tokens);
        (in_input_order(reply.data, &fail)?, usage)
    };
    if vectors.len() != request.inputs.len() {
        return Err(fail(&format!(
            "the server returned {} vectors for {} inputs",
            vectors.len(),
            request.inputs.len()
        )));
    }
    let width = vectors.first().map_or(0, Vec::len);
    if let Some(other) = vectors.iter().map(Vec::len).find(|n| *n != width) {
        return Err(fail(&format!(
            "the vectors differ in length: {width} and {other}"
        )));
    }
    if let Some(asked) = request.dimensions
        && usize::try_from(asked).is_ok_and(|a| a != width)
    {
        return Err(fail(&format!(
            "asked for {asked} dimensions, the server returned {width}"
        )));
    }
    let mut out = Embeddings::new(vectors);
    if let Some(tokens) = input_tokens {
        out = out.with_usage(Usage::new(Some(tokens), None));
    }
    Ok(out)
}

/// The vectors of an OpenAI-compatible reply in input order. When every item names its `index`, they are
/// sorted by it and must be exactly `0..n`; when none does, the order they came in is the order.
fn in_input_order(
    mut data: Vec<OpenAiItem>,
    fail: &dyn Fn(&str) -> ClientError,
) -> Result<Vec<Vec<f32>>, ClientError> {
    if data.iter().all(|item| item.index.is_some()) {
        data.sort_by_key(|item| item.index);
        if data
            .iter()
            .enumerate()
            .any(|(i, item)| item.index != Some(i))
        {
            return Err(fail("the reply's indices are not 0 to n-1"));
        }
    }
    Ok(data.into_iter().map(|item| item.embedding).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> ErrorContext<'static> {
        ErrorContext {
            origin: "http://127.0.0.1:11434",
            model: "tiny",
            key: None,
        }
    }

    #[test]
    fn a_non_success_embed_reply_keeps_its_retry_after() {
        let body = Bytes::from_static(b"{\"error\":\"slow down\"}");
        let error = status_error(429, &body, Some(Duration::from_secs(3)), &ctx());
        assert_eq!(error.status(), Some(429));
        assert_eq!(error.retry_after(), Some(Duration::from_secs(3)));
        let none = status_error(503, &body, None, &ctx());
        assert_eq!(none.retry_after(), None);
        // An auth failure is its own variant and carries no hint.
        let auth = status_error(401, &body, Some(Duration::from_secs(3)), &ctx());
        assert_eq!(auth.retry_after(), None);
    }
}
