//! T4 Enrich: richer model details (TRD 3.6.5).
//!
//! [`enrich_endpoint`] runs a provider's enrichment specs against one identified endpoint, with its
//! own cache, deadline and request budget. Specs merge in declaration order onto the basic cards
//! (a later value overrides only the fields its spec declares, and features are unioned). Per-model
//! specs run in model order; when the budget or the deadline runs out, the remaining models keep
//! their basic cards and one `EnrichTruncated` warning says how many.

use std::collections::HashMap;
use std::sync::Arc;

use futures_util::future::join_all;
use serde_json::Value;
use url::Url;

use super::fetcher::{Bounds, Counters, Failure, Fetcher, Resp};
use super::identify::{Env, request_spec};
use super::stage::EndpointCtx;
use crate::capability::Capability;
use crate::event::{ScanEvent, ScanWarning};
use crate::http::transport::{BodyClass, Fetched, ParsedBody, RequestSpec};
use crate::model::{DiscoveredModel, LoadState, ModelCard};
use crate::provider::apply::apply_fields;
use crate::provider::dsl::{EnrichSpec, ModelFields, Request};

/// What Enrich did for one endpoint.
#[derive(Debug)]
pub(crate) struct EnrichReport {
    /// The cards, enriched where the provider has something to say.
    pub(crate) models: Vec<ModelCard>,
    /// The events, in the order they are emitted.
    pub(crate) events: Vec<ScanEvent>,
    /// The request counters.
    pub(crate) counters: Counters,
}

/// The placeholder for the model id in a request path or body.
const MODEL_PLACEHOLDER: &str = "{model}";

/// Renders a path template for one model: `{model}` becomes **one** percent-encoded path segment
/// (`a/b:c` is requested as `a%2Fb:c`). `None` for an id that cannot be one segment (`.` or `..`).
///
/// The segment is pushed with [`Url::path_segments_mut`], which encodes `/`, `?`, `#` and `%`, and
/// the path is read back from the URL. `Url::join` is never used (Sec M4).
pub(crate) fn render_path(template: &str, id: &str) -> Option<String> {
    if !template.contains(MODEL_PLACEHOLDER) {
        return Some(template.to_owned());
    }
    if matches!(id, "." | "..") {
        return None;
    }
    let mut url = Url::parse("http://placeholder.invalid/").ok()?;
    {
        let mut segments = url.path_segments_mut().ok()?;
        segments.clear();
        for part in template.trim_start_matches('/').split('/') {
            segments.push(&part.replace(MODEL_PLACEHOLDER, id));
        }
    }
    Some(url.path().to_owned())
}

/// Renders a body template for one model by walking the `Value` tree: `{model}` inside a string
/// value is replaced, and the result is serialized afterwards, so an id with a quote or a brace
/// can never change the structure of the JSON.
pub(crate) fn render_body(template: &Value, id: &str) -> Value {
    match template {
        Value::String(s) => Value::String(s.replace(MODEL_PLACEHOLDER, id)),
        Value::Array(items) => Value::Array(items.iter().map(|v| render_body(v, id)).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), render_body(v, id)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The request for one model, or `None` when the id cannot be put in the path.
pub(crate) fn per_model_request(request: &Request, id: &str) -> Option<RequestSpec> {
    let mut spec = request_spec(request);
    spec.path = render_path(&request.path, id)?;
    if let Some(body) = &request.body {
        spec.body = serde_json::to_vec(&render_body(body, id)).ok();
    }
    Some(spec)
}

fn json_of(fetched: &Fetched) -> Option<&Value> {
    match fetched.body.as_ref() {
        ParsedBody::Json(v) => Some(v),
        _ => None,
    }
}

/// Enriches the models of one endpoint.
pub(crate) async fn enrich_endpoint<'a>(env: &Env<'a>, ctx: &'a EndpointCtx) -> EnrichReport {
    let unchanged = |counters| EnrichReport {
        models: ctx.models.clone(),
        events: Vec::new(),
        counters,
    };
    let Some(def) = ctx
        .endpoint
        .provider
        .as_ref()
        .and_then(|id| env.providers.get(id))
    else {
        return unchanged(Counters::default());
    };
    if def.enrich().is_empty() || ctx.models.is_empty() {
        return unchanged(Counters::default());
    }

    let options = env.options;
    let bounds = Bounds {
        deadline: options.enrich_deadline,
        budget: options.limits.enrich_request_budget,
        timeout: options.enrich_timeout,
        retries: options.limits.retries,
        cache_bytes: options.limits.endpoint_cache_bytes,
    };
    let base = Fetcher::new(
        env.transport,
        ctx.origin.clone(),
        Arc::clone(&ctx.host),
        env.global_http.clone(),
        env.cancel,
        bounds,
    );
    let view = match &ctx.credential {
        Some(credential) => base.with_auth(credential),
        None => base.with_origin(base.origin().clone()),
    };
    let width = options
        .per_host_concurrency
        .min(options.enrich_concurrency)
        .max(1);

    let mut cards = ctx.models.clone();
    let mut truncation: Option<usize> = None;
    for spec in def.enrich() {
        match spec {
            EnrichSpec::Endpoint {
                request,
                fields,
                marks_loaded,
            } => {
                let resp = view
                    .fetch(&request_spec(request), BodyClass::Enrich, true)
                    .await;
                if let Some(doc) = resp.success().and_then(|f| json_of(f)) {
                    apply_endpoint(&mut cards, fields, *marks_loaded, doc);
                }
            }
            EnrichSpec::JoinList {
                request,
                items,
                key,
                fields,
                absent,
            } => {
                let resp = view
                    .fetch(&request_spec(request), BodyClass::Enrich, true)
                    .await;
                if let Some(doc) = resp.success().and_then(|f| json_of(f)) {
                    apply_join(&mut cards, fields, items, key, *absent, doc);
                }
            }
            EnrichSpec::PerModel { request, fields } => {
                let left = per_model(&view, &mut cards, request, fields, width).await;
                if left > 0 {
                    truncation = Some(truncation.unwrap_or(0) + left);
                }
            }
        }
        // Once the deadline has passed or the scan was cancelled, the remaining specs answer
        // immediately without a request, so a per-model spec still reports what it left undone.
    }

    let counters = view.counters();
    let mut events = Vec::new();
    for card in cards.iter().filter(|c| c.enriched) {
        events.push(ScanEvent::ModelEnriched {
            model: DiscoveredModel {
                schema_version: 1,
                endpoint: ctx.endpoint.clone(),
                card: card.clone(),
            },
        });
    }
    if let Some(remaining) = truncation {
        events.push(ScanEvent::Warning(
            ScanWarning::EnrichTruncated {
                url: ctx.endpoint.base_url.clone(),
                enriched: cards.iter().filter(|c| c.enriched).count(),
                remaining,
            }
            .sanitized(),
        ));
    }
    events.extend(
        view.pressure_warnings(&ctx.endpoint.base_url, Capability::Enrich)
            .into_iter()
            .map(ScanEvent::Warning),
    );
    EnrichReport {
        models: cards,
        events,
        counters,
    }
}

#[cfg(test)]
mod tests;

/// An `Endpoint` spec: one response that describes the endpoint's model (or models).
fn apply_endpoint(cards: &mut [ModelCard], fields: &ModelFields, marks_loaded: bool, doc: &Value) {
    if marks_loaded {
        // The response names the one loaded model.
        let Some(id) = doc.pointer("/id").and_then(Value::as_str) else {
            return;
        };
        if let Some(card) = cards.iter_mut().find(|c| c.id == id) {
            apply_fields(card, fields, doc);
            card.load_state = LoadState::Loaded;
            card.enriched = true;
        }
        return;
    }
    for card in cards {
        apply_fields(card, fields, doc);
        card.enriched = true;
    }
}

/// A `JoinList` spec: a list keyed by model id. Listed models get the item's fields, and unlisted
/// models get the `absent` state.
fn apply_join(
    cards: &mut [ModelCard],
    fields: &ModelFields,
    items: &str,
    key: &str,
    absent: LoadState,
    doc: &Value,
) {
    let Some(list) = doc.pointer(items).and_then(Value::as_array) else {
        return;
    };
    let by_key: HashMap<&str, &Value> = list
        .iter()
        .filter_map(|item| Some((item.pointer(key)?.as_str()?, item)))
        .collect();
    for card in cards {
        match by_key.get(card.id.as_str()) {
            Some(item) => {
                apply_fields(card, fields, item);
                // Being listed means loaded, unless the spec reads a state of its own.
                if fields.state.is_none() && absent != LoadState::Unknown {
                    card.load_state = LoadState::Loaded;
                }
            }
            None if absent != LoadState::Unknown => card.load_state = absent,
            None => {}
        }
        card.enriched = true;
    }
}

/// A `PerModel` spec: one request per model, in model order, `width` at a time. Returns how many
/// models were left without a request because the budget or the deadline ran out.
async fn per_model(
    view: &Fetcher<'_>,
    cards: &mut [ModelCard],
    request: &Request,
    fields: &ModelFields,
    width: usize,
) -> usize {
    let total = cards.len();
    let mut asked = 0;
    let mut offset = 0;
    while offset < total {
        if view.halted() {
            break;
        }
        let batch = join_all(cards.iter().skip(offset).take(width).map(|card| async {
            match per_model_request(request, &card.id) {
                Some(spec) => view.fetch(&spec, BodyClass::Enrich, true).await,
                // An id that cannot be one path segment is skipped, not requested.
                None => Resp::Failed(Failure::Other),
            }
        }))
        .await;
        let mut stopped = false;
        for (card, resp) in cards.iter_mut().skip(offset).zip(batch) {
            if resp.is_terminal() {
                stopped = true;
                continue;
            }
            asked += 1;
            if let Some(doc) = resp.success().and_then(|f| json_of(f)) {
                apply_fields(card, fields, doc);
                card.enriched = true;
            }
        }
        if stopped {
            break;
        }
        offset += width;
    }
    total - asked
}
