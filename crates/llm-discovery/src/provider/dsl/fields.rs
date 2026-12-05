//! Model-list and enrichment specifications: which JSON fields fill which card fields.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::Request;
use crate::model::{LoadState, ModelFeature};

/// A change applied to an extracted value.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transform {
    /// A number becomes its decimal string; a string stays as is.
    ToString,
    /// A model size in billions: `7` gives `"7B"`, `"1_8"` gives `"1.8B"`.
    Billions,
    /// The value becomes `true` when it is a non-empty array, object or string (or a true, non-zero
    /// scalar), `false` otherwise.
    NonEmpty,
    /// The value of the first key (in sorted order) of the object that ends with this suffix, for
    /// example `.context_length` in Ollama's `model_info`.
    KeySuffix(String),
}

/// A field read from a JSON document by pointer, with an optional transform.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldMap {
    /// The JSON pointer.
    pub pointer: String,
    /// The transform, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<Transform>,
}

impl FieldMap {
    /// A field at `pointer`, with no transform.
    #[must_use]
    pub fn ptr(pointer: impl Into<String>) -> Self {
        Self {
            pointer: pointer.into(),
            transform: None,
        }
    }

    /// Adds a transform.
    #[must_use]
    pub fn transform(mut self, transform: Transform) -> Self {
        self.transform = Some(transform);
        self
    }
}

/// Maps a server state string to a [`LoadState`].
///
/// A boolean value (or the boolean a `NonEmpty` transform yields) is read as the string `"true"` or
/// `"false"`, so `is_sleeping` and "has loaded instances" fit the same shape.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateMap {
    /// The field holding the state string.
    pub field: FieldMap,
    /// The state strings and what they mean. Unlisted strings give `Unknown`.
    pub pairs: Vec<(String, LoadState)>,
}

impl StateMap {
    /// A state map.
    #[must_use]
    pub fn new(field: FieldMap, pairs: Vec<(String, LoadState)>) -> Self {
        Self { field, pairs }
    }
}

/// When a [`FeatureRule`] adds its feature.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureWhen {
    /// The field is `true`, or a non-empty value after a `NonEmpty` transform.
    Truthy,
    /// The field strictly equals this value.
    Equals(Value),
    /// The field is an array that contains this value, or a string array element.
    Contains(Value),
}

/// Adds a [`ModelFeature`] to a card when a field says so.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureRule {
    /// The field to read.
    pub field: FieldMap,
    /// The feature to add.
    pub feature: ModelFeature,
    /// The condition. [`FeatureRule::new`] uses [`FeatureWhen::Truthy`].
    pub when: FeatureWhen,
}

impl FeatureRule {
    /// Adds `feature` when `field` is truthy.
    #[must_use]
    pub fn new(field: FieldMap, feature: ModelFeature) -> Self {
        Self {
            field,
            feature,
            when: FeatureWhen::Truthy,
        }
    }

    /// Sets the condition.
    #[must_use]
    pub fn when(mut self, when: FeatureWhen) -> Self {
        self.when = when;
        self
    }
}

/// The card fields a model list or an enrichment can fill.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFields {
    /// The display name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<FieldMap>,
    /// The quantization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<FieldMap>,
    /// The parameter count text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<FieldMap>,
    /// The model family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<FieldMap>,
    /// The file format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<FieldMap>,
    /// The size on disk, in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<FieldMap>,
    /// The context length the model was trained with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trained_context: Option<FieldMap>,
    /// The context length the server serves.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub served_context: Option<FieldMap>,
    /// The load state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<StateMap>,
    /// The state when the server does not say. Defaults to `Unknown`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_state: Option<LoadState>,
    /// The feature rules.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub features: Vec<FeatureRule>,
    /// A field that holds the model's upstream base URL (LiteLLM's `litellm_params.api_base`).
    ///
    /// Only whether the upstream is a remote service is kept, as `remote`. The URL itself is read,
    /// classified and dropped: it is never stored, logged or put in an event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remote_from: Option<FieldMap>,
}

impl ModelFields {
    /// No fields.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the field holding the upstream base URL, from which `remote` is computed.
    #[must_use]
    pub fn with_remote_from(mut self, f: FieldMap) -> Self {
        self.remote_from = Some(f);
        self
    }

    /// Sets the display name field.
    #[must_use]
    pub fn with_display_name(mut self, f: FieldMap) -> Self {
        self.display_name = Some(f);
        self
    }

    /// Sets the quantization field.
    #[must_use]
    pub fn with_quantization(mut self, f: FieldMap) -> Self {
        self.quantization = Some(f);
        self
    }

    /// Sets the parameter count field.
    #[must_use]
    pub fn with_params(mut self, f: FieldMap) -> Self {
        self.params = Some(f);
        self
    }

    /// Sets the family field.
    #[must_use]
    pub fn with_family(mut self, f: FieldMap) -> Self {
        self.family = Some(f);
        self
    }

    /// Sets the format field.
    #[must_use]
    pub fn with_format(mut self, f: FieldMap) -> Self {
        self.format = Some(f);
        self
    }

    /// Sets the size field.
    #[must_use]
    pub fn with_size_bytes(mut self, f: FieldMap) -> Self {
        self.size_bytes = Some(f);
        self
    }

    /// Sets the trained context field.
    #[must_use]
    pub fn with_trained_context(mut self, f: FieldMap) -> Self {
        self.trained_context = Some(f);
        self
    }

    /// Sets the served context field.
    #[must_use]
    pub fn with_served_context(mut self, f: FieldMap) -> Self {
        self.served_context = Some(f);
        self
    }

    /// Sets the state map.
    #[must_use]
    pub fn with_state(mut self, s: StateMap) -> Self {
        self.state = Some(s);
        self
    }

    /// Sets the state used when the server does not say.
    #[must_use]
    pub fn with_default_state(mut self, s: LoadState) -> Self {
        self.default_state = Some(s);
        self
    }

    /// Adds a feature rule.
    #[must_use]
    pub fn with_feature(mut self, rule: FeatureRule) -> Self {
        self.features.push(rule);
        self
    }
}

/// How to list a provider's models.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelListSpec {
    /// The GET request.
    pub request: Request,
    /// The pointer to the array of models.
    pub items: String,
    /// The pointer, inside one item, to the model id.
    pub id: String,
    /// The fields read from each item.
    #[serde(default)]
    pub fields: ModelFields,
}

impl ModelListSpec {
    /// A model list at `request`, with the models at `items` and each id at `id`.
    #[must_use]
    pub fn new(request: Request, items: impl Into<String>, id: impl Into<String>) -> Self {
        Self {
            request,
            items: items.into(),
            id: id.into(),
            fields: ModelFields::default(),
        }
    }

    /// The OpenAI-style list: `{"data": [{"id": ...}]}` at `path`.
    #[must_use]
    pub fn openai(path: impl Into<String>) -> Self {
        Self::new(Request::get(path), "/data", "/id")
    }

    /// Sets the fields read from each item.
    #[must_use]
    pub fn with_fields(mut self, fields: ModelFields) -> Self {
        self.fields = fields;
        self
    }
}

/// An extra request that fills in model details.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnrichSpec {
    /// One request per model (at most three per endpoint by default). `{model}` in the path or
    /// body stands for the id. A POST is allowed here and nowhere else.
    PerModel {
        /// The request.
        request: Request,
        /// The fields read from the response.
        fields: ModelFields,
    },
    /// One request for the endpoint; its fields apply to the served model.
    Endpoint {
        /// The GET request.
        request: Request,
        /// The fields read from the response.
        fields: ModelFields,
        /// Whether the model named by the response is marked `Loaded`.
        #[serde(default)]
        marks_loaded: bool,
    },
    /// One request whose items are joined to the listed models by key.
    JoinList {
        /// The GET request.
        request: Request,
        /// The pointer to the array of items.
        items: String,
        /// The pointer, inside one item, to the model id it describes.
        key: String,
        /// The fields read from a matching item.
        fields: ModelFields,
        /// The state of a model with no matching item.
        absent: LoadState,
    },
}

impl EnrichSpec {
    /// A per-model request.
    #[must_use]
    pub fn per_model(request: Request, fields: ModelFields) -> Self {
        Self::PerModel { request, fields }
    }

    /// An endpoint-level request.
    #[must_use]
    pub fn endpoint(request: Request, fields: ModelFields) -> Self {
        Self::Endpoint {
            request,
            fields,
            marks_loaded: false,
        }
    }

    /// A joined list request.
    #[must_use]
    pub fn join_list(
        request: Request,
        items: impl Into<String>,
        key: impl Into<String>,
        fields: ModelFields,
        absent: LoadState,
    ) -> Self {
        Self::JoinList {
            request,
            items: items.into(),
            key: key.into(),
            fields,
            absent,
        }
    }

    /// For an endpoint request: mark the model the response names as `Loaded`.
    #[must_use]
    pub fn with_marks_loaded(mut self, loaded: bool) -> Self {
        if let Self::Endpoint { marks_loaded, .. } = &mut self {
            *marks_loaded = loaded;
        }
        self
    }
}
