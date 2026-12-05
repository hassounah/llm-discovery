//! Applying declared model fields to cards (TRD 3.4, 3.6.5).
//!
//! A [`ModelFields`] says which JSON pointers fill which card fields. Applying it reads a document
//! (one model-list item, or one enrichment response) and overwrites only the fields it declares,
//! and only when the document has a usable value for them. Features are unioned.

use serde_json::Value;

use super::dsl::{FeatureRule, FeatureWhen, ModelFields, StateMap};
use super::eval::{classify_remote, coerce_state_key};
use crate::model::{LoadState, ModelCard};

/// Applies `fields` to `card`, reading from `doc`.
///
/// The upstream URL of `remote_from` is classified and dropped on the spot: only the boolean
/// reaches the card, and the text is never stored, logged or put in an event.
pub(crate) fn apply_fields(card: &mut ModelCard, fields: &ModelFields, doc: &Value) {
    if let Some(v) = fields
        .display_name
        .as_ref()
        .and_then(|m| m.extract_string(doc))
    {
        card.display_name = Some(v);
    }
    if let Some(v) = fields
        .quantization
        .as_ref()
        .and_then(|m| m.extract_string(doc))
    {
        card.quantization = Some(v);
    }
    if let Some(v) = fields.params.as_ref().and_then(|m| m.extract_string(doc)) {
        card.parameter_size = Some(v);
    }
    if let Some(v) = fields.family.as_ref().and_then(|m| m.extract_string(doc)) {
        card.family = Some(v);
    }
    if let Some(v) = fields.format.as_ref().and_then(|m| m.extract_string(doc)) {
        card.format = Some(v);
    }
    if let Some(v) = fields
        .size_bytes
        .as_ref()
        .and_then(|m| m.extract_size_bytes(doc))
    {
        card.size_bytes = Some(v);
    }
    if let Some(v) = fields
        .trained_context
        .as_ref()
        .and_then(|m| m.extract_context_length(doc))
    {
        card.trained_context_length = Some(v);
    }
    if let Some(v) = fields
        .served_context
        .as_ref()
        .and_then(|m| m.extract_context_length(doc))
    {
        card.served_context_length = Some(v);
    }
    if let Some(state) = fields.state.as_ref().and_then(|s| read_state(s, doc)) {
        card.load_state = state;
    }
    for rule in &fields.features {
        if rule_holds(rule, doc) {
            card.features.insert(rule.feature.clone());
        }
    }
    if let Some(remote) = fields
        .remote_from
        .as_ref()
        .and_then(|m| m.extract(doc))
        .as_ref()
        .and_then(classify_remote)
    {
        card.remote = Some(remote);
    }
}

/// The load state a list item or response declares: the mapped state, `Unknown` for a value the
/// map does not list, and `None` when the field is absent.
pub(crate) fn read_state(map: &StateMap, doc: &Value) -> Option<LoadState> {
    let key = coerce_state_key(&map.field.extract(doc)?)?;
    Some(
        map.pairs
            .iter()
            .find(|(k, _)| *k == key)
            .map_or(LoadState::Unknown, |(_, state)| *state),
    )
}

fn rule_holds(rule: &FeatureRule, doc: &Value) -> bool {
    let Some(value) = rule.field.extract(doc) else {
        return false;
    };
    match &rule.when {
        FeatureWhen::Truthy => value == Value::Bool(true),
        FeatureWhen::Equals(expected) => &value == expected,
        FeatureWhen::Contains(expected) => value
            .as_array()
            .is_some_and(|items| items.iter().any(|item| item == expected)),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::model::ModelFeature;
    use crate::provider::dsl::{FieldMap, Transform};

    fn card() -> ModelCard {
        ModelCard::basic("m".into(), LoadState::Unknown)
    }

    fn ptr(p: &str) -> FieldMap {
        FieldMap::ptr(p)
    }

    #[test]
    fn declared_fields_fill_the_card_and_absent_ones_leave_it_alone() {
        let fields = ModelFields::new()
            .with_display_name(ptr("/name"))
            .with_quantization(ptr("/q"))
            .with_params(FieldMap::ptr("/b").transform(Transform::Billions))
            .with_family(ptr("/fam"))
            .with_format(ptr("/fmt"))
            .with_size_bytes(ptr("/size"))
            .with_trained_context(ptr("/train"))
            .with_served_context(ptr("/serve"));
        let doc = json!({
            "name": "Llama", "q": "Q4_K_M", "b": 3.2, "fam": "llama", "fmt": "gguf",
            "size": 2_000, "train": 131_072, "serve": "4096",
        });
        let mut c = card();
        c.family = Some("kept".into());
        apply_fields(&mut c, &fields, &json!({"name": "Llama"}));
        assert_eq!(c.display_name.as_deref(), Some("Llama"));
        assert_eq!(c.family.as_deref(), Some("kept"));
        assert_eq!(c.size_bytes, None);

        apply_fields(&mut c, &fields, &doc);
        assert_eq!(c.quantization.as_deref(), Some("Q4_K_M"));
        assert_eq!(c.parameter_size.as_deref(), Some("3.2B"));
        assert_eq!(c.family.as_deref(), Some("llama"));
        assert_eq!(c.format.as_deref(), Some("gguf"));
        assert_eq!(c.size_bytes, Some(2_000));
        assert_eq!(c.trained_context_length, Some(131_072));
        assert_eq!(c.served_context_length, Some(4096));
    }

    #[test]
    fn out_of_range_numbers_are_dropped_not_clamped() {
        let fields = ModelFields::new()
            .with_trained_context(ptr("/ctx"))
            .with_size_bytes(ptr("/size"));
        let mut c = card();
        apply_fields(&mut c, &fields, &json!({"ctx": 0, "size": u64::MAX}));
        assert_eq!(c.trained_context_length, None);
        assert_eq!(c.size_bytes, None);
    }

    #[test]
    fn state_maps_read_strings_and_booleans() {
        let by_text = StateMap::new(
            ptr("/status"),
            vec![
                ("loaded".into(), LoadState::Loaded),
                ("unloaded".into(), LoadState::NotLoaded),
            ],
        );
        let doc = |s: &str| json!({"status": s});
        assert_eq!(
            read_state(&by_text, &doc("loaded")),
            Some(LoadState::Loaded)
        );
        assert_eq!(
            read_state(&by_text, &doc("unloaded")),
            Some(LoadState::NotLoaded)
        );
        assert_eq!(
            read_state(&by_text, &doc("mystery")),
            Some(LoadState::Unknown)
        );
        assert_eq!(read_state(&by_text, &json!({})), None);

        // A boolean reads as "true" or "false" (llama.cpp's `is_sleeping`).
        let by_bool = StateMap::new(
            ptr("/is_sleeping"),
            vec![("true".into(), LoadState::Sleeping)],
        );
        assert_eq!(
            read_state(&by_bool, &json!({"is_sleeping": true})),
            Some(LoadState::Sleeping)
        );
        assert_eq!(
            read_state(&by_bool, &json!({"is_sleeping": false})),
            Some(LoadState::Unknown)
        );

        // A NonEmpty transform yields a boolean too (LM Studio's `loaded_instances`).
        let non_empty = StateMap::new(
            FieldMap::ptr("/loaded_instances").transform(Transform::NonEmpty),
            vec![
                ("true".into(), LoadState::Loaded),
                ("false".into(), LoadState::NotLoaded),
            ],
        );
        assert_eq!(
            read_state(&non_empty, &json!({"loaded_instances": [{}]})),
            Some(LoadState::Loaded)
        );
        assert_eq!(
            read_state(&non_empty, &json!({"loaded_instances": []})),
            Some(LoadState::NotLoaded)
        );
    }

    #[test]
    fn feature_rules_union_and_honour_their_condition() {
        let fields = ModelFields::new()
            .with_feature(FeatureRule::new(ptr("/vision"), ModelFeature::Vision))
            .with_feature(
                FeatureRule::new(ptr("/mode"), ModelFeature::Embedding)
                    .when(FeatureWhen::Equals(json!("embedding"))),
            )
            .with_feature(
                FeatureRule::new(ptr("/caps"), ModelFeature::Tools)
                    .when(FeatureWhen::Contains(json!("tools"))),
            );
        let mut c = card();
        c.features.insert(ModelFeature::Chat);
        apply_fields(
            &mut c,
            &fields,
            &json!({"vision": true, "mode": "chat", "caps": ["tools"]}),
        );
        assert_eq!(
            c.features.iter().cloned().collect::<Vec<_>>(),
            vec![
                ModelFeature::Chat,
                ModelFeature::Vision,
                ModelFeature::Tools
            ]
        );
        apply_fields(
            &mut c,
            &fields,
            &json!({"vision": "yes", "mode": "embedding"}),
        );
        assert!(c.features.contains(&ModelFeature::Embedding));
        // A truthy rule needs a real `true`: the string "yes" added nothing new.
        assert_eq!(c.features.len(), 4);
    }

    #[test]
    fn remote_is_computed_from_the_upstream_url_and_the_url_is_not_kept() {
        const SECRET_HOST: &str = "api.vendor-secret.example";
        let fields = ModelFields::new().with_remote_from(ptr("/litellm_params/api_base"));
        let remote = |base: &str| {
            let mut c = card();
            apply_fields(
                &mut c,
                &fields,
                &json!({"litellm_params": {"api_base": base}}),
            );
            c
        };
        assert_eq!(
            remote(&format!("https://{SECRET_HOST}/v1")).remote,
            Some(true)
        );
        assert_eq!(remote("http://127.0.0.1:11434").remote, Some(false));
        assert_eq!(remote("http://192.168.1.20:8000/v1").remote, Some(false));
        assert_eq!(remote("http://localhost:1234").remote, Some(false));
        assert_eq!(remote("https://203.0.113.9/v1").remote, Some(true));
        assert_eq!(remote("not a url").remote, None);
        assert_eq!(remote("ftp://10.0.0.1/").remote, None);

        // No `api_base` at all leaves the flag unset.
        let mut c = card();
        apply_fields(&mut c, &fields, &json!({"litellm_params": {}}));
        assert_eq!(c.remote, None);

        // The card carries only the boolean: the URL text is nowhere in its JSON.
        let c = remote(&format!("https://user:pw@{SECRET_HOST}/v1"));
        let json = serde_json::to_string(&c).unwrap();
        assert!(json.contains("\"remote\":true"), "{json}");
        assert!(
            !json.contains(SECRET_HOST) && !json.contains("api_base"),
            "{json}"
        );
        assert!(!format!("{c:?}").contains(SECRET_HOST));
    }
}
