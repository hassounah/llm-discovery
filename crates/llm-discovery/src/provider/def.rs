//! Opaque provider definitions and the validating builder.
//!
//! `ProviderDefBuilder::build()` is the only way to obtain a [`ProviderDef`], and `Deserialize`
//! goes through it. The builder and the DSL types are public only with the `unstable-provider-dsl`
//! feature; [`ProviderDef::openai_compatible`] is the stable path.

use std::collections::BTreeSet;

#[cfg(feature = "unstable-provider-dsl")]
use serde::de::Error as _;
#[cfg(feature = "unstable-provider-dsl")]
use serde::{Deserialize, Serialize};

use super::ProviderId;
use super::dsl::{
    AuthHint, Check, EnrichSpec, Expect, Method, ModelFields, ModelListSpec, Request, Rule,
    ValueSource,
};

/// The default priority of a custom definition. Built-ins use 10 to 110.
pub(crate) const DEFAULT_PRIORITY: u16 = 500;
/// The default OpenAI base path.
const DEFAULT_BASE_PATH: &str = "/v1";
/// The longest accepted request path.
const MAX_PATH_BYTES: usize = 1024;
/// The deepest accepted nesting of expectations.
const MAX_EXPECT_DEPTH: usize = 16;
/// How many rounds of percent-decoding a path is checked through.
const DECODE_ROUNDS: usize = 4;
/// The longest path text quoted in an error message.
const QUOTE_CHARS: usize = 128;

/// An opaque provider definition.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderDef {
    id: ProviderId,
    display_name: String,
    default_ports: Vec<u16>,
    priority: u16,
    affine_only: bool,
    rules: Vec<Rule>,
    emulates: Vec<ProviderId>,
    version: Vec<ValueSource>,
    auth_hints: Vec<AuthHint>,
    model_lists: Vec<ModelListSpec>,
    enrich: Vec<EnrichSpec>,
    openai_base_path: String,
}

impl ProviderDef {
    /// The stable short path for custom providers: "my gateway on port 9000 speaks `/v1/models`".
    ///
    /// The definition matches only on its own ports (affine-only), with `Probable` confidence,
    /// priority 500 and the `/v1` OpenAI base path.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderDefError`] for no ports, or port 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use llm_discovery::{ProviderDef, ProviderId};
    ///
    /// let def = ProviderDef::openai_compatible(
    ///     ProviderId::custom("my-gateway")?,
    ///     "My gateway",
    ///     [9000],
    /// )?;
    /// assert_eq!(def.default_ports(), [9000]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn openai_compatible(
        id: ProviderId,
        name: impl Into<String>,
        ports: impl IntoIterator<Item = u16>,
    ) -> Result<Self, ProviderDefError> {
        ProviderDefBuilder::new(id, name)
            .ports(ports)
            .affine_only(true)
            .rule(
                Rule::weak(
                    "openai-models",
                    vec![Check::get(
                        "/v1/models",
                        Expect::array_all("/data", Expect::JsonIsString("/id".into())),
                    )],
                )
                .with_public(false),
            )
            .model_list(ModelListSpec::openai("/v1/models"))
            .build()
    }

    /// Starts a definition. Requires the `unstable-provider-dsl` feature.
    #[cfg(feature = "unstable-provider-dsl")]
    pub fn builder(id: ProviderId, name: impl Into<String>) -> ProviderDefBuilder {
        ProviderDefBuilder::new(id, name)
    }

    /// The provider id.
    #[must_use]
    pub fn id(&self) -> &ProviderId {
        &self.id
    }

    /// The human-readable name.
    #[must_use]
    pub fn display_name(&self) -> &str {
        &self.display_name
    }

    /// The ports this provider is expected on.
    #[must_use]
    pub fn default_ports(&self) -> &[u16] {
        &self.default_ports
    }

    /// Lower numbers are tried first among equals.
    pub(crate) fn priority(&self) -> u16 {
        self.priority
    }

    /// Whether the provider is a candidate only on its own ports.
    pub(crate) fn affine_only(&self) -> bool {
        self.affine_only
    }

    /// The fingerprint rules.
    pub(crate) fn rules(&self) -> &[Rule] {
        &self.rules
    }

    /// The providers this one imitates.
    pub(crate) fn emulates(&self) -> &[ProviderId] {
        &self.emulates
    }

    /// Where the server version is read, in order.
    pub(crate) fn version_sources(&self) -> &[ValueSource] {
        &self.version
    }

    /// The signals that an endpoint wants credentials although its requests succeed.
    pub(crate) fn auth_hints(&self) -> &[AuthHint] {
        &self.auth_hints
    }

    /// The model list requests, in order of preference.
    pub(crate) fn model_lists(&self) -> &[ModelListSpec] {
        &self.model_lists
    }

    /// The enrichment requests.
    pub(crate) fn enrich(&self) -> &[EnrichSpec] {
        &self.enrich
    }

    /// The OpenAI base path, `/v1` for every built-in.
    pub(crate) fn openai_base_path(&self) -> &str {
        &self.openai_base_path
    }

    /// Replaces the default ports with a sorted, deduplicated set without port 0.
    pub(crate) fn set_ports(&mut self, ports: impl IntoIterator<Item = u16>) {
        self.default_ports = normalize_ports(ports);
    }

    /// Adds ports to the defaults.
    pub(crate) fn add_ports(&mut self, ports: impl IntoIterator<Item = u16>) {
        let all = self.default_ports.iter().copied().chain(ports);
        self.default_ports = normalize_ports(all);
    }
}

fn normalize_ports(ports: impl IntoIterator<Item = u16>) -> Vec<u16> {
    let set: BTreeSet<u16> = ports.into_iter().filter(|p| *p != 0).collect();
    set.into_iter().collect()
}

/// Builds and validates a [`ProviderDef`].
///
/// Public with the `unstable-provider-dsl` feature. Every error names the offending field.
#[derive(Debug, Clone)]
#[must_use]
pub struct ProviderDefBuilder {
    id: ProviderId,
    display_name: String,
    ports: Vec<u16>,
    priority: u16,
    affine_only: bool,
    rules: Vec<Rule>,
    emulates: Vec<ProviderId>,
    version: Vec<ValueSource>,
    auth_hints: Vec<AuthHint>,
    model_lists: Vec<ModelListSpec>,
    enrich: Vec<EnrichSpec>,
    openai_base_path: String,
}

impl ProviderDefBuilder {
    /// Starts a definition with priority 500, no ports, not affine-only and the `/v1` base path.
    pub fn new(id: ProviderId, name: impl Into<String>) -> Self {
        Self {
            id,
            display_name: name.into(),
            ports: Vec::new(),
            priority: DEFAULT_PRIORITY,
            affine_only: false,
            rules: Vec::new(),
            emulates: Vec::new(),
            version: Vec::new(),
            auth_hints: Vec::new(),
            model_lists: Vec::new(),
            enrich: Vec::new(),
            openai_base_path: DEFAULT_BASE_PATH.to_owned(),
        }
    }

    /// Adds default ports.
    pub fn ports(mut self, ports: impl IntoIterator<Item = u16>) -> Self {
        self.ports.extend(ports);
        self
    }

    /// Sets the priority; lower is tried first among equals.
    pub fn priority(mut self, priority: u16) -> Self {
        self.priority = priority;
        self
    }

    /// Makes the provider a candidate only on its own ports.
    pub fn affine_only(mut self, affine_only: bool) -> Self {
        self.affine_only = affine_only;
        self
    }

    /// Adds a fingerprint rule. A provider matches when any of its rules matches.
    pub fn rule(mut self, rule: Rule) -> Self {
        self.rules.push(rule);
        self
    }

    /// Declares that this provider imitates `id`. The imitated provider is guarded against it.
    pub fn emulates(mut self, id: ProviderId) -> Self {
        self.emulates.push(id);
        self
    }

    /// Adds a version source, tried in the order added.
    pub fn version_source(mut self, source: ValueSource) -> Self {
        self.version.push(source);
        self
    }

    /// Adds an auth hint: a response field that says the endpoint wants credentials even though
    /// its requests succeed.
    pub fn auth_hint(mut self, hint: AuthHint) -> Self {
        self.auth_hints.push(hint);
        self
    }

    /// Adds a model list request, tried in the order added.
    pub fn model_list(mut self, spec: ModelListSpec) -> Self {
        self.model_lists.push(spec);
        self
    }

    /// Adds an enrichment request.
    pub fn enrich(mut self, spec: EnrichSpec) -> Self {
        self.enrich.push(spec);
        self
    }

    /// Sets the OpenAI base path. The built-ins all use the default, so only the serialized form
    /// (feature `unstable-provider-dsl`) and the tests set it.
    #[cfg(any(feature = "unstable-provider-dsl", test))]
    pub fn openai_base_path(mut self, path: impl Into<String>) -> Self {
        self.openai_base_path = path.into();
        self
    }

    /// Validates and builds the definition.
    ///
    /// # Errors
    ///
    /// Returns the first [`ProviderDefError`] found: ports, rules, then paths and pointers in
    /// declaration order, then `emulates`.
    pub fn build(self) -> Result<ProviderDef, ProviderDefError> {
        if self.ports.contains(&0) {
            return Err(ProviderDefError::InvalidPorts {
                reason: "port 0 is not a valid port".into(),
            });
        }
        let default_ports = normalize_ports(self.ports.iter().copied());
        if self.affine_only && default_ports.is_empty() {
            return Err(ProviderDefError::InvalidPorts {
                reason: "an affine-only provider needs at least one port".into(),
            });
        }
        if self.rules.is_empty() {
            return Err(ProviderDefError::NoRules);
        }
        for (i, rule) in self.rules.iter().enumerate() {
            validate_rule(rule, &format!("rules[{i}]"))?;
        }
        for (i, source) in self.version.iter().enumerate() {
            let field = format!("version[{i}]");
            validate_request(
                &source.request,
                &format!("{field}.request"),
                Context::Fingerprint,
            )?;
            validate_pointer(&source.pointer, &format!("{field}.pointer"))?;
        }
        for (i, hint) in self.auth_hints.iter().enumerate() {
            let field = format!("auth_hints[{i}]");
            validate_request(
                &hint.request,
                &format!("{field}.request"),
                Context::Fingerprint,
            )?;
            validate_pointer(&hint.pointer, &format!("{field}.pointer"))?;
        }
        for (i, list) in self.model_lists.iter().enumerate() {
            validate_list(list, &format!("model_lists[{i}]"))?;
        }
        for (i, spec) in self.enrich.iter().enumerate() {
            validate_enrich(spec, &format!("enrich[{i}]"))?;
        }
        validate_path(&self.openai_base_path, "openai_base_path")?;
        if self.emulates.contains(&self.id) {
            return Err(ProviderDefError::SelfEmulation {
                id: self.id.to_string(),
            });
        }
        let mut emulates = self.emulates;
        emulates.sort();
        emulates.dedup();
        Ok(ProviderDef {
            id: self.id,
            display_name: self.display_name,
            default_ports,
            priority: self.priority,
            affine_only: self.affine_only,
            rules: self.rules,
            emulates,
            version: self.version,
            auth_hints: self.auth_hints,
            model_lists: self.model_lists,
            enrich: self.enrich,
            openai_base_path: self.openai_base_path,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Context {
    /// Fingerprint rules, version sources and model lists: GET only.
    Fingerprint,
    /// Enrichment: GET, or POST with a JSON body.
    Enrich,
}

fn validate_rule(rule: &Rule, field: &str) -> Result<(), ProviderDefError> {
    if rule.checks.is_empty() {
        return Err(ProviderDefError::EmptyChecks {
            field: format!("{field}.checks"),
        });
    }
    for (j, check) in rule.checks.iter().enumerate() {
        let at = format!("{field}.checks[{j}]");
        validate_request(
            &check.request,
            &format!("{at}.request"),
            Context::Fingerprint,
        )?;
        validate_expect(&check.expect, &format!("{at}.expect"), 0)?;
    }
    Ok(())
}

fn validate_list(list: &ModelListSpec, field: &str) -> Result<(), ProviderDefError> {
    validate_request(
        &list.request,
        &format!("{field}.request"),
        Context::Fingerprint,
    )?;
    validate_pointer(&list.items, &format!("{field}.items"))?;
    validate_pointer(&list.id, &format!("{field}.id"))?;
    validate_fields(&list.fields, &format!("{field}.fields"))
}

fn validate_enrich(spec: &EnrichSpec, field: &str) -> Result<(), ProviderDefError> {
    match spec {
        EnrichSpec::PerModel { request, fields } => {
            validate_request(request, &format!("{field}.request"), Context::Enrich)?;
            validate_fields(fields, &format!("{field}.fields"))
        }
        EnrichSpec::Endpoint {
            request, fields, ..
        } => {
            validate_request(request, &format!("{field}.request"), Context::Fingerprint)?;
            validate_fields(fields, &format!("{field}.fields"))
        }
        EnrichSpec::JoinList {
            request,
            items,
            key,
            fields,
            ..
        } => {
            validate_request(request, &format!("{field}.request"), Context::Fingerprint)?;
            validate_pointer(items, &format!("{field}.items"))?;
            validate_pointer(key, &format!("{field}.key"))?;
            validate_fields(fields, &format!("{field}.fields"))
        }
    }
}

fn validate_fields(fields: &ModelFields, field: &str) -> Result<(), ProviderDefError> {
    let singles = [
        ("display_name", &fields.display_name),
        ("quantization", &fields.quantization),
        ("params", &fields.params),
        ("family", &fields.family),
        ("format", &fields.format),
        ("size_bytes", &fields.size_bytes),
        ("trained_context", &fields.trained_context),
        ("served_context", &fields.served_context),
    ];
    for (name, map) in singles {
        if let Some(map) = map {
            validate_pointer(&map.pointer, &format!("{field}.{name}.pointer"))?;
        }
    }
    if let Some(map) = &fields.remote_from {
        validate_pointer(&map.pointer, &format!("{field}.remote_from.pointer"))?;
    }
    if let Some(state) = &fields.state {
        validate_pointer(
            &state.field.pointer,
            &format!("{field}.state.field.pointer"),
        )?;
    }
    for (i, rule) in fields.features.iter().enumerate() {
        validate_pointer(
            &rule.field.pointer,
            &format!("{field}.features[{i}].field.pointer"),
        )?;
    }
    Ok(())
}

fn validate_request(request: &Request, field: &str, ctx: Context) -> Result<(), ProviderDefError> {
    match request.method {
        Method::Post if ctx == Context::Fingerprint => {
            return Err(ProviderDefError::PostInFingerprint {
                field: field.to_owned(),
            });
        }
        Method::Get if request.body.is_some() => {
            return Err(ProviderDefError::BodyOnGet {
                field: field.to_owned(),
            });
        }
        _ => {}
    }
    validate_path(&request.path, &format!("{field}.path"))
}

fn validate_expect(expect: &Expect, field: &str, depth: usize) -> Result<(), ProviderDefError> {
    if depth > MAX_EXPECT_DEPTH {
        return Err(ProviderDefError::ExpectTooDeep {
            field: field.to_owned(),
        });
    }
    match expect {
        Expect::JsonExists(p) | Expect::JsonIsString(p) | Expect::JsonIsBool(p) => {
            validate_pointer(p, field)
        }
        Expect::JsonEquals { pointer, .. } => {
            validate_pointer(pointer, &format!("{field}.pointer"))
        }
        Expect::JsonArrayAny { pointer, each } | Expect::JsonArrayAll { pointer, each } => {
            validate_pointer(pointer, &format!("{field}.pointer"))?;
            validate_expect(each, &format!("{field}.each"), depth + 1)
        }
        Expect::AllOf(items) | Expect::AnyOf(items) => {
            if items.is_empty() {
                return Err(ProviderDefError::EmptyExpect {
                    field: field.to_owned(),
                });
            }
            for (k, item) in items.iter().enumerate() {
                validate_expect(item, &format!("{field}[{k}]"), depth + 1)?;
            }
            Ok(())
        }
        Expect::Not(inner) => validate_expect(inner, &format!("{field}.not"), depth + 1),
        Expect::Status(_)
        | Expect::Success
        | Expect::BodyEquals(_)
        | Expect::HeaderEquals { .. }
        | Expect::JsonKeysExactly(_) => Ok(()),
    }
}

/// A JSON pointer is empty, or starts with `/`, and every `~` is followed by `0` or `1`.
fn validate_pointer(pointer: &str, field: &str) -> Result<(), ProviderDefError> {
    let mut chars = pointer.chars().peekable();
    let valid_start = pointer.is_empty() || pointer.starts_with('/');
    let mut valid_escapes = true;
    while let Some(c) = chars.next() {
        if c == '~' && !matches!(chars.peek(), Some('0' | '1')) {
            valid_escapes = false;
        }
    }
    if valid_start && valid_escapes {
        Ok(())
    } else {
        Err(ProviderDefError::InvalidPointer {
            field: field.to_owned(),
            pointer: quote(pointer),
        })
    }
}

/// The path text as it appears in an error message: escaped, so control characters cannot reach a
/// terminal, and capped.
fn quote(text: &str) -> String {
    let escaped: String = text.chars().flat_map(char::escape_debug).collect();
    if escaped.chars().count() > QUOTE_CHARS {
        let cut: String = escaped.chars().take(QUOTE_CHARS).collect();
        format!("{cut}...")
    } else {
        escaped
    }
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while let Some(&b) = bytes.get(i) {
        let hex = |off: usize| {
            bytes
                .get(i + off)
                .and_then(|c| char::from(*c).to_digit(16))
                .and_then(|d| u8::try_from(d).ok())
        };
        match (b, hex(1), hex(2)) {
            (b'%', Some(hi), Some(lo)) => {
                out.push(hi * 16 + lo);
                i += 3;
            }
            _ => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Why a path is rejected, or `None`. Checked on the text as given and after each round of
/// percent-decoding, so `%2e%2e`, `%2F%2F` and double encodings are caught.
fn path_problem(path: &str) -> Option<&'static str> {
    if !path.starts_with('/') {
        return Some("must start with '/'");
    }
    if path.starts_with("//") {
        return Some("must not start with '//'");
    }
    if path.len() > MAX_PATH_BYTES {
        return Some("must be at most 1024 bytes");
    }
    let mut current = path.to_owned();
    for _ in 0..=DECODE_ROUNDS {
        if current.contains('\\') {
            return Some("must not contain '\\'");
        }
        if current.contains('#') {
            return Some("must not contain '#'");
        }
        if current.chars().any(char::is_control) {
            return Some("must not contain control characters");
        }
        if current.contains("//") {
            return Some("must not contain '//'");
        }
        if current.split('/').any(|seg| seg == "." || seg == "..") {
            return Some("must not contain '.' or '..' segments");
        }
        let next = percent_decode(&current);
        if next == current {
            return None;
        }
        current = next;
    }
    None
}

fn validate_path(path: &str, field: &str) -> Result<(), ProviderDefError> {
    match path_problem(path) {
        None => Ok(()),
        Some(reason) => Err(ProviderDefError::InvalidPath {
            field: field.to_owned(),
            path: quote(path),
            reason: reason.to_owned(),
        }),
    }
}

/// The serialized form of a [`ProviderDef`]; deserializing it runs the builder.
#[cfg(feature = "unstable-provider-dsl")]
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    id: String,
    display_name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    default_ports: Vec<u16>,
    priority: u16,
    affine_only: bool,
    rules: Vec<Rule>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    emulates: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    version: Vec<ValueSource>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    auth_hints: Vec<AuthHint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    model_lists: Vec<ModelListSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    enrich: Vec<EnrichSpec>,
    openai_base_path: String,
}

#[cfg(feature = "unstable-provider-dsl")]
impl Serialize for ProviderDef {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Raw {
            id: self.id.to_string(),
            display_name: self.display_name.clone(),
            default_ports: self.default_ports.clone(),
            priority: self.priority,
            affine_only: self.affine_only,
            rules: self.rules.clone(),
            emulates: self.emulates.iter().map(ToString::to_string).collect(),
            version: self.version.clone(),
            auth_hints: self.auth_hints.clone(),
            model_lists: self.model_lists.clone(),
            enrich: self.enrich.clone(),
            openai_base_path: self.openai_base_path.clone(),
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "unstable-provider-dsl")]
impl<'de> Deserialize<'de> for ProviderDef {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Raw::deserialize(deserializer)?;
        let id =
            ProviderId::custom(raw.id).map_err(|e| D::Error::custom(ProviderDefError::from(e)))?;
        let mut emulates = Vec::with_capacity(raw.emulates.len());
        for other in raw.emulates {
            let other = ProviderId::custom(other)
                .map_err(|e| D::Error::custom(format!("emulates: {e}")))?;
            emulates.push(other);
        }
        let mut builder = ProviderDefBuilder::new(id, raw.display_name)
            .ports(raw.default_ports)
            .priority(raw.priority)
            .affine_only(raw.affine_only)
            .openai_base_path(raw.openai_base_path);
        builder.rules = raw.rules;
        builder.emulates = emulates;
        builder.version = raw.version;
        builder.auth_hints = raw.auth_hints;
        builder.model_lists = raw.model_lists;
        builder.enrich = raw.enrich;
        builder.build().map_err(D::Error::custom)
    }
}

/// Why a provider definition was rejected. Every message names the offending field.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ProviderDefError {
    /// The id is empty or invalid.
    #[error("id: {reason}")]
    InvalidId {
        /// What is wrong with the id.
        reason: String,
    },
    /// The definition has no ports, or a port is 0.
    #[error("ports: {reason}")]
    InvalidPorts {
        /// What is wrong with the ports.
        reason: String,
    },
    /// The definition has no fingerprint rules.
    #[error("rules: at least one rule is required")]
    NoRules,
    /// A rule has no checks, which would make it match everything.
    #[error("{field}: at least one check is required")]
    EmptyChecks {
        /// The field path, for example `rules[1].checks`.
        field: String,
    },
    /// An `AllOf` or `AnyOf` has no members.
    #[error("{field}: a combinator needs at least one expectation")]
    EmptyExpect {
        /// The field path of the combinator.
        field: String,
    },
    /// Expectations are nested too deeply.
    #[error("{field}: expectations may be nested at most 16 levels")]
    ExpectTooDeep {
        /// The field path where the limit was passed.
        field: String,
    },
    /// A JSON pointer is invalid.
    #[error("{field}: '{pointer}' is not a valid JSON pointer")]
    InvalidPointer {
        /// The field path, for example `rules[2].checks[0].extract`.
        field: String,
        /// The offending pointer.
        pointer: String,
    },
    /// A request path is invalid.
    #[error("{field}: '{path}' {reason}")]
    InvalidPath {
        /// The field path, for example `rules[2].checks[0].request.path`.
        field: String,
        /// The offending path.
        path: String,
        /// Why it was rejected, for example "must not start with '//'".
        reason: String,
    },
    /// A fingerprint rule uses POST, which is allowed only in enrichment.
    #[error("{field}: POST is allowed only in an enrich request")]
    PostInFingerprint {
        /// The field path of the request.
        field: String,
    },
    /// A GET request carries a body.
    #[error("{field}: a GET request must not have a body")]
    BodyOnGet {
        /// The field path of the request.
        field: String,
    },
    /// The definition lists itself in `emulates`.
    #[error("emulates: '{id}' cannot emulate itself")]
    SelfEmulation {
        /// The provider id.
        id: String,
    },
}

impl From<super::ProviderIdError> for ProviderDefError {
    fn from(e: super::ProviderIdError) -> Self {
        Self::InvalidId {
            reason: e.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::provider::dsl::{FieldMap, ModelFields, Transform};

    fn id() -> ProviderId {
        ProviderId::custom("mine").unwrap()
    }

    fn ok_rule() -> Rule {
        Rule::strong("r", vec![Check::get("/v1/models", Expect::Success)])
    }

    fn builder() -> ProviderDefBuilder {
        ProviderDefBuilder::new(id(), "Mine").rule(ok_rule())
    }

    fn err(b: ProviderDefBuilder) -> String {
        b.build().unwrap_err().to_string()
    }

    #[test]
    fn auth_hints_are_validated_and_round_trip() {
        use crate::provider::dsl::AuthHint;

        let hint = AuthHint::get("/api/extra/version", "/protected", json!(true));
        let def = builder().auth_hint(hint.clone()).build().unwrap();
        assert_eq!(def.auth_hints(), [hint]);
        #[cfg(feature = "unstable-provider-dsl")]
        {
            let back: ProviderDef =
                serde_json::from_str(&serde_json::to_string(&def).unwrap()).unwrap();
            assert_eq!(back.auth_hints(), def.auth_hints());
        }

        let bad_pointer = err(builder().auth_hint(AuthHint::get("/x", "protected", json!(true))));
        assert!(
            bad_pointer.contains("auth_hints[0].pointer"),
            "{bad_pointer}"
        );
        let bad_path = err(builder().auth_hint(AuthHint::get("x", "/protected", json!(true))));
        assert!(bad_path.contains("auth_hints[0].request"), "{bad_path}");
    }

    #[test]
    fn remote_from_pointer_is_validated() {
        let fields = ModelFields::new().with_remote_from(FieldMap::ptr("no-slash"));
        let message =
            err(builder().enrich(EnrichSpec::per_model(Request::get("/m/{model}"), fields)));
        assert!(message.contains("remote_from"), "{message}");
    }

    #[test]
    fn minimal_definition_builds_with_documented_defaults() {
        let def = builder().build().unwrap();
        assert_eq!(def.priority(), 500);
        assert!(!def.affine_only());
        assert_eq!(def.openai_base_path(), "/v1");
        assert!(def.default_ports().is_empty());
        assert_eq!(def.display_name(), "Mine");
        assert_eq!(def.rules().len(), 1);
    }

    #[test]
    fn openai_compatible_is_affine_only_weak_priority_500() {
        let def = ProviderDef::openai_compatible(id(), "Gw", [9000, 9000, 8999]).unwrap();
        assert_eq!(def.default_ports(), [8999, 9000]);
        assert!(def.affine_only());
        assert_eq!(def.priority(), 500);
        assert_eq!(def.openai_base_path(), "/v1");
        let rule = def.rules().first().unwrap();
        assert_eq!(rule.strength, crate::provider::dsl::Strength::Weak);
        assert_eq!(def.model_lists().len(), 1);
        for bad in [vec![], vec![0], vec![9000, 0]] {
            let e = ProviderDef::openai_compatible(id(), "Gw", bad).unwrap_err();
            assert!(matches!(e, ProviderDefError::InvalidPorts { .. }), "{e}");
        }
    }

    #[test]
    fn error_messages_name_the_field() {
        let e = ProviderDefError::InvalidPath {
            field: "rules[2].checks[0].request.path".into(),
            path: "//x".into(),
            reason: "must not start with '//'".into(),
        };
        assert_eq!(
            e.to_string(),
            "rules[2].checks[0].request.path: '//x' must not start with '//'"
        );
        assert!(ProviderDefError::NoRules.to_string().starts_with("rules:"));
    }

    #[test]
    fn every_error_variant_has_a_pinned_message() {
        let cases: Vec<(ProviderDefError, &str)> = vec![
            (ProviderDefError::InvalidId { reason: "x".into() }, "id: x"),
            (
                ProviderDefError::InvalidPorts {
                    reason: "port 0 is not a valid port".into(),
                },
                "ports: port 0 is not a valid port",
            ),
            (
                ProviderDefError::NoRules,
                "rules: at least one rule is required",
            ),
            (
                ProviderDefError::EmptyChecks {
                    field: "rules[1].checks".into(),
                },
                "rules[1].checks: at least one check is required",
            ),
            (
                ProviderDefError::EmptyExpect {
                    field: "rules[0].checks[0].expect".into(),
                },
                "rules[0].checks[0].expect: a combinator needs at least one expectation",
            ),
            (
                ProviderDefError::ExpectTooDeep { field: "a".into() },
                "a: expectations may be nested at most 16 levels",
            ),
            (
                ProviderDefError::InvalidPointer {
                    field: "f".into(),
                    pointer: "x".into(),
                },
                "f: 'x' is not a valid JSON pointer",
            ),
            (
                ProviderDefError::InvalidPath {
                    field: "f".into(),
                    path: "/a/../b".into(),
                    reason: "must not contain '.' or '..' segments".into(),
                },
                "f: '/a/../b' must not contain '.' or '..' segments",
            ),
            (
                ProviderDefError::PostInFingerprint { field: "r".into() },
                "r: POST is allowed only in an enrich request",
            ),
            (
                ProviderDefError::BodyOnGet { field: "r".into() },
                "r: a GET request must not have a body",
            ),
            (
                ProviderDefError::SelfEmulation { id: "x".into() },
                "emulates: 'x' cannot emulate itself",
            ),
        ];
        for (error, expected) in cases {
            assert_eq!(error.to_string(), expected);
        }
    }

    #[test]
    fn ports_are_validated() {
        assert_eq!(
            err(builder().ports([0])),
            "ports: port 0 is not a valid port"
        );
        assert_eq!(
            err(builder().affine_only(true)),
            "ports: an affine-only provider needs at least one port"
        );
        assert!(builder().ports([80, 80]).build().is_ok());
    }

    #[test]
    fn no_rules_and_empty_rules_are_rejected() {
        let no_rules = ProviderDefBuilder::new(id(), "x");
        assert_eq!(err(no_rules), "rules: at least one rule is required");
        let empty = ProviderDefBuilder::new(id(), "x")
            .rule(ok_rule())
            .rule(Rule::weak("empty", vec![]));
        assert_eq!(
            err(empty),
            "rules[1].checks: at least one check is required"
        );
        let combinator = Rule::weak("c", vec![Check::get("/x", Expect::AllOf(vec![]))]);
        assert_eq!(
            err(ProviderDefBuilder::new(id(), "x").rule(combinator)),
            "rules[0].checks[0].expect: a combinator needs at least one expectation"
        );
    }

    #[test]
    fn invalid_pointers_name_the_field() {
        let rule = |e: Expect| Rule::weak("r", vec![Check::get("/x", e)]);
        let cases = [
            (
                Expect::JsonExists("no-slash".into()),
                "rules[0].checks[0].expect",
            ),
            (
                Expect::JsonIsString("/a~2b".into()),
                "rules[0].checks[0].expect",
            ),
            (
                Expect::JsonIsBool("/a~".into()),
                "rules[0].checks[0].expect",
            ),
            (
                Expect::json_equals("x", json!(1)),
                "rules[0].checks[0].expect.pointer",
            ),
            (
                Expect::array_any("/ok", Expect::JsonExists("bad".into())),
                "rules[0].checks[0].expect.each",
            ),
            (
                Expect::AllOf(vec![Expect::Success, Expect::JsonExists("bad".into())]),
                "rules[0].checks[0].expect[1]",
            ),
        ];
        for (expect, field) in cases {
            let e = err(ProviderDefBuilder::new(id(), "x").rule(rule(expect)));
            assert!(e.starts_with(&format!("{field}: '")), "{e}");
            assert!(e.ends_with("is not a valid JSON pointer"), "{e}");
        }
        let fine = rule(Expect::json_equals("", json!(1)));
        assert!(
            ProviderDefBuilder::new(id(), "x")
                .rule(fine)
                .build()
                .is_ok()
        );
        let tilde = rule(Expect::JsonExists("/a~0b/c~1d".into()));
        assert!(
            ProviderDefBuilder::new(id(), "x")
                .rule(tilde)
                .build()
                .is_ok()
        );
    }

    #[test]
    fn every_path_rejection_through_the_builder() {
        let cases = [
            ("//evil", "must not start with '//'"),
            ("/a//b", "must not contain '//'"),
            ("/a/../b", "must not contain '.' or '..' segments"),
            ("/a/./b", "must not contain '.' or '..' segments"),
            ("/..", "must not contain '.' or '..' segments"),
            ("/a\\b", "must not contain '\\'"),
            ("/a#frag", "must not contain '#'"),
            ("/a\u{0}b", "must not contain control characters"),
            ("/a\nb", "must not contain control characters"),
            ("/a/%2e%2e/b", "must not contain '.' or '..' segments"),
            ("/a/%2E%2E", "must not contain '.' or '..' segments"),
            ("/a/.%2e/b", "must not contain '.' or '..' segments"),
            ("/a%2F..%2Fb", "must not contain '.' or '..' segments"),
            ("/a%5Cb", "must not contain '\\'"),
            ("/a%23b", "must not contain '#'"),
            ("/a%00b", "must not contain control characters"),
            ("/a%0Ab", "must not contain control characters"),
            ("/%2F%2Fevil", "must not contain '//'"),
            ("/%252e%252e/x", "must not contain '.' or '..' segments"),
            ("no-leading-slash", "must start with '/'"),
            ("", "must start with '/'"),
            ("http://evil/x", "must start with '/'"),
        ];
        for (path, reason) in cases {
            let rule = Rule::weak("r", vec![Check::get(path, Expect::Success)]);
            let e = ProviderDefBuilder::new(id(), "x")
                .rule(rule)
                .build()
                .unwrap_err();
            match &e {
                ProviderDefError::InvalidPath {
                    field, reason: r, ..
                } => {
                    assert_eq!(field, "rules[0].checks[0].request.path", "{path:?}");
                    assert_eq!(r, reason, "{path:?}");
                }
                other => panic!("{path:?}: {other}"),
            }
        }
        let long = format!("/{}", "a".repeat(1100));
        let rule = Rule::weak("r", vec![Check::get(long, Expect::Success)]);
        assert!(
            ProviderDefBuilder::new(id(), "x")
                .rule(rule)
                .build()
                .is_err()
        );
    }

    #[test]
    fn good_paths_are_accepted() {
        for path in [
            "/",
            "/v1/models",
            "/.well-known/serviceinfo",
            "/api/v0/models/{model}",
            "/a%20b",
            "/a.b/c..d/e.",
            "/%7Euser",
        ] {
            let rule = Rule::weak("r", vec![Check::get(path, Expect::Success)]);
            assert!(
                ProviderDefBuilder::new(id(), "x")
                    .rule(rule)
                    .build()
                    .is_ok(),
                "{path}"
            );
        }
    }

    #[test]
    fn error_message_escapes_control_characters_in_the_path() {
        let rule = Rule::weak("r", vec![Check::get("/a\u{1b}[31mb", Expect::Success)]);
        let message = err(ProviderDefBuilder::new(id(), "x").rule(rule));
        assert!(!message.contains('\u{1b}'), "{message:?}");
        assert!(message.contains("\\u{1b}"), "{message}");
        let long = format!("//{}", "a".repeat(500));
        let rule = Rule::weak("r", vec![Check::get(long, Expect::Success)]);
        assert!(err(ProviderDefBuilder::new(id(), "x").rule(rule)).len() < 300);
    }

    #[test]
    fn post_is_rejected_everywhere_but_enrich() {
        let post = Request::post_json("/x", json!({}));
        let rule = Rule::weak("r", vec![Check::new(post.clone(), Expect::Success)]);
        assert_eq!(
            err(ProviderDefBuilder::new(id(), "x").rule(rule)),
            "rules[0].checks[0].request: POST is allowed only in an enrich request"
        );
        let list = ModelListSpec::new(post.clone(), "/data", "/id");
        assert_eq!(
            err(builder().model_list(list)),
            "model_lists[0].request: POST is allowed only in an enrich request"
        );
        let version = ValueSource {
            request: post.clone(),
            pointer: "/v".into(),
        };
        assert_eq!(
            err(builder().version_source(version)),
            "version[0].request: POST is allowed only in an enrich request"
        );
        let endpoint = EnrichSpec::endpoint(post.clone(), ModelFields::new());
        assert_eq!(
            err(builder().enrich(endpoint)),
            "enrich[0].request: POST is allowed only in an enrich request"
        );
        let per_model = EnrichSpec::per_model(
            Request::post_json("/api/show", json!({"model": "{model}"})),
            ModelFields::new(),
        );
        assert!(builder().enrich(per_model).build().is_ok());
    }

    #[test]
    fn a_body_on_a_get_is_rejected() {
        let mut get = Request::get("/x");
        get.body = Some(json!({"a": 1}));
        let rule = Rule::weak("r", vec![Check::new(get.clone(), Expect::Success)]);
        assert_eq!(
            err(ProviderDefBuilder::new(id(), "x").rule(rule)),
            "rules[0].checks[0].request: a GET request must not have a body"
        );
        let per_model = EnrichSpec::per_model(get, ModelFields::new());
        assert_eq!(
            err(builder().enrich(per_model)),
            "enrich[0].request: a GET request must not have a body"
        );
    }

    #[test]
    fn self_emulation_is_rejected_and_duplicates_collapse() {
        assert_eq!(
            err(builder().emulates(id())),
            "emulates: 'mine' cannot emulate itself"
        );
        let def = builder()
            .emulates(ProviderId::OLLAMA)
            .emulates(ProviderId::OLLAMA)
            .emulates(ProviderId::KOBOLDCPP)
            .build()
            .unwrap();
        assert_eq!(def.emulates(), [ProviderId::KOBOLDCPP, ProviderId::OLLAMA]);
    }

    #[test]
    fn fields_and_enrich_pointers_and_paths_are_validated() {
        let bad_fields = ModelFields::new().with_family(FieldMap::ptr("family"));
        let list = ModelListSpec::openai("/v1/models").with_fields(bad_fields);
        assert_eq!(
            err(builder().model_list(list)),
            "model_lists[0].fields.family.pointer: 'family' is not a valid JSON pointer"
        );
        let join = EnrichSpec::join_list(
            Request::get("/api/ps"),
            "/models",
            "name",
            ModelFields::new(),
            crate::model::LoadState::NotLoaded,
        );
        assert_eq!(
            err(builder().enrich(join)),
            "enrich[0].key: 'name' is not a valid JSON pointer"
        );
        let per = EnrichSpec::per_model(
            Request::get("/api/v0/models/../x"),
            ModelFields::new().with_trained_context(
                FieldMap::ptr("/m").transform(Transform::KeySuffix(".c".into())),
            ),
        );
        assert_eq!(
            err(builder().enrich(per)),
            "enrich[0].request.path: '/api/v0/models/../x' must not contain '.' or '..' segments"
        );
        assert_eq!(
            err(builder().openai_base_path("//v1")),
            "openai_base_path: '//v1' must not start with '//'"
        );
        let version = ValueSource::get("/version", "version");
        assert_eq!(
            err(builder().version_source(version)),
            "version[0].pointer: 'version' is not a valid JSON pointer"
        );
    }

    #[test]
    fn deeply_nested_expectations_are_rejected() {
        let mut expect = Expect::Success;
        for _ in 0..20 {
            expect = Expect::negate(expect);
        }
        let rule = Rule::weak("r", vec![Check::get("/x", expect)]);
        let message = err(ProviderDefBuilder::new(id(), "x").rule(rule));
        assert!(message.ends_with("nested at most 16 levels"), "{message}");
    }

    #[test]
    fn id_errors_convert_to_invalid_id() {
        let e = ProviderDefError::from(ProviderId::custom("BAD").unwrap_err());
        assert_eq!(
            e.to_string(),
            "id: invalid provider id 'BAD': ids must match [a-z0-9_-]{1,48}"
        );
    }

    #[test]
    fn port_helpers_normalize() {
        let mut def = builder().ports([3, 1]).build().unwrap();
        assert_eq!(def.default_ports(), [1, 3]);
        def.add_ports([3, 2, 0]);
        assert_eq!(def.default_ports(), [1, 2, 3]);
        def.set_ports([9, 9, 0]);
        assert_eq!(def.default_ports(), [9]);
    }

    #[cfg(feature = "unstable-provider-dsl")]
    #[allow(clippy::indexing_slicing)] // serde_json::Value test documents
    mod serde_round_trip {
        use super::*;

        fn full() -> ProviderDef {
            ProviderDef::builder(id(), "Full")
                .ports([8000, 8001])
                .priority(42)
                .affine_only(true)
                .rule(
                    Rule::strong(
                        "s",
                        vec![Check::get(
                            "/info",
                            Expect::AllOf(vec![
                                Expect::json_equals("/router", json!("x")),
                                Expect::array_any("/data", Expect::JsonIsString("/id".into())),
                                Expect::negate(Expect::Status(404)),
                            ]),
                        )],
                    )
                    .with_public(true),
                )
                .emulates(ProviderId::OLLAMA)
                .version_source(ValueSource::get("/version", "/version"))
                .model_list(
                    ModelListSpec::openai("/v1/models").with_fields(
                        ModelFields::new()
                            .with_served_context(FieldMap::ptr("/max_model_len"))
                            .with_default_state(crate::model::LoadState::Loaded),
                    ),
                )
                .enrich(
                    EnrichSpec::endpoint(Request::get("/v1/model"), ModelFields::new())
                        .with_marks_loaded(true),
                )
                .build()
                .unwrap()
        }

        #[test]
        fn round_trips_through_build() {
            let def = full();
            let text = serde_json::to_string(&def).unwrap();
            let back: ProviderDef = serde_json::from_str(&text).unwrap();
            assert_eq!(back, def);
        }

        #[test]
        fn deserialize_runs_the_validation() {
            let mut value = serde_json::to_value(full()).unwrap();
            value["rules"][0]["checks"][0]["request"]["path"] = json!("//evil");
            let e = serde_json::from_value::<ProviderDef>(value.clone()).unwrap_err();
            assert!(
                e.to_string()
                    .contains("rules[0].checks[0].request.path: '//evil' must not start with '//'"),
                "{e}"
            );
            value["rules"][0]["checks"][0]["request"]["path"] = json!("/a/%2e%2e/b");
            assert!(serde_json::from_value::<ProviderDef>(value.clone()).is_err());
            value["rules"][0]["checks"][0]["request"]["path"] = json!("/ok");
            value["rules"][0]["checks"][0]["request"]["method"] = json!("post");
            value["rules"][0]["checks"][0]["request"]["body"] = json!({});
            let e = serde_json::from_value::<ProviderDef>(value).unwrap_err();
            assert!(
                e.to_string()
                    .contains("POST is allowed only in an enrich request"),
                "{e}"
            );
        }

        #[test]
        fn deserialize_rejects_bad_ids_unknown_fields_and_self_emulation() {
            let base = serde_json::to_value(full()).unwrap();
            let mut bad_id = base.clone();
            bad_id["id"] = json!("Bad Id");
            let e = serde_json::from_value::<ProviderDef>(bad_id).unwrap_err();
            assert!(e.to_string().contains("id: invalid provider id"), "{e}");
            let mut empty_id = base.clone();
            empty_id["id"] = json!("");
            assert!(serde_json::from_value::<ProviderDef>(empty_id).is_err());
            let mut extra = base.clone();
            extra["headers"] = json!({"x": "y"});
            assert!(serde_json::from_value::<ProviderDef>(extra).is_err());
            let mut selfy = base.clone();
            selfy["emulates"] = json!(["mine"]);
            let e = serde_json::from_value::<ProviderDef>(selfy).unwrap_err();
            assert!(e.to_string().contains("cannot emulate itself"), "{e}");
            let mut no_rules = base.clone();
            no_rules["rules"] = json!([]);
            let e = serde_json::from_value::<ProviderDef>(no_rules).unwrap_err();
            assert!(
                e.to_string()
                    .contains("rules: at least one rule is required"),
                "{e}"
            );
            let mut bad_emulates = base;
            bad_emulates["emulates"] = json!(["BAD"]);
            assert!(serde_json::from_value::<ProviderDef>(bad_emulates).is_err());
        }

        #[test]
        fn the_dsl_cannot_carry_headers_absolute_urls_or_other_methods() {
            let base = serde_json::to_value(full()).unwrap();
            let pointer = "/rules/0/checks/0/request";
            let mut headers = base.clone();
            headers.pointer_mut(pointer).unwrap()["headers"] = json!({"Cookie": "x"});
            assert!(serde_json::from_value::<ProviderDef>(headers).is_err());
            for method in ["put", "delete", "patch", "head", "GET", "connect"] {
                let mut v = base.clone();
                v.pointer_mut(pointer).unwrap()["method"] = json!(method);
                assert!(
                    serde_json::from_value::<ProviderDef>(v).is_err(),
                    "{method}"
                );
            }
            for url in [
                "http://evil.example/x",
                "https://evil.example",
                "//evil.example/x",
                "ftp://x/y",
            ] {
                let mut v = base.clone();
                v.pointer_mut(pointer).unwrap()["path"] = json!(url);
                assert!(serde_json::from_value::<ProviderDef>(v).is_err(), "{url}");
            }
        }
    }
}
