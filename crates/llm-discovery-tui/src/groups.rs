//! The results as groups of endpoints with their models, after the filter. Pure, so the key
//! handling and the drawing agree on what is visible and in which order.

use llm_discovery::DiscoveredModel;

use crate::app::{App, EndpointView, SelectionKey};

/// One endpoint with the models that are shown under it.
#[derive(Debug, Clone)]
pub struct Group {
    /// The endpoint and its display state.
    pub view: EndpointView,
    /// The models shown, sorted by id, after the filter.
    pub models: Vec<DiscoveredModel>,
    /// How many models the endpoint has before the filter.
    pub total_models: usize,
}

/// The origin as selection keys spell it: no trailing slash.
#[must_use]
pub fn origin(url: &llm_discovery::DiscoveredEndpoint) -> String {
    url.base_url.as_str().trim_end_matches('/').to_owned()
}

impl Group {
    /// The selection key of the header row.
    #[must_use]
    pub fn header_key(&self) -> SelectionKey {
        SelectionKey::Endpoint(origin(&self.view.endpoint))
    }

    /// The selection key of one of this group's models.
    #[must_use]
    pub fn model_key(&self, model: &DiscoveredModel) -> SelectionKey {
        SelectionKey::Model(origin(&self.view.endpoint), model.id().to_owned())
    }
}

fn contains(haystack: &str, needle: &str) -> bool {
    haystack.to_lowercase().contains(needle)
}

fn header_matches(view: &EndpointView, needle: &str) -> bool {
    let e = &view.endpoint;
    contains(e.base_url.as_str(), needle)
        || e.provider_name
            .as_deref()
            .is_some_and(|n| contains(n, needle))
        || e.provider
            .as_ref()
            .is_some_and(|p| contains(p.as_str(), needle))
}

fn model_matches(model: &DiscoveredModel, needle: &str) -> bool {
    contains(model.id(), needle)
        || model
            .card
            .display_name
            .as_deref()
            .is_some_and(|n| contains(n, needle))
}

/// The groups in (address, port) order. With a filter, a group is kept when its header matches
/// (then all its models are shown) or when some model matches (then only those are).
#[must_use]
pub fn groups(app: &App) -> Vec<Group> {
    let needle = app.filter.as_deref().map(str::to_lowercase);
    let all = app.models.models();
    app.endpoints
        .iter()
        .filter_map(|(key, view)| {
            let mine: Vec<DiscoveredModel> = all
                .iter()
                .filter(|m| (m.endpoint.host.ip, m.endpoint.port) == *key)
                .cloned()
                .collect();
            let total_models = mine.len();
            let models = match &needle {
                None => mine,
                Some(n) if header_matches(view, n) => mine,
                Some(n) => mine.into_iter().filter(|m| model_matches(m, n)).collect(),
            };
            let keep = match &needle {
                None => true,
                Some(n) => !models.is_empty() || header_matches(view, n),
            };
            keep.then(|| Group {
                view: view.clone(),
                models,
                total_models,
            })
        })
        .collect()
}

/// Every selectable item in display order: each header, then its models unless collapsed.
#[must_use]
pub fn selectable(groups: &[Group]) -> Vec<SelectionKey> {
    let mut keys = Vec::new();
    for g in groups {
        keys.push(g.header_key());
        if !g.view.collapsed {
            keys.extend(g.models.iter().map(|m| g.model_key(m)));
        }
    }
    keys
}
