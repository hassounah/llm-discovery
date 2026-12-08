//! The provider definition language (DSL): fingerprint rules, checks and expectations.
//!
//! Public only with the `unstable-provider-dsl` feature. The variant set is frozen by plan step 1.4
//! (OI-6): requests are GET, or POST with a JSON body in enrichment only, with origin-relative
//! validated paths; no variant can carry a header, an absolute URL or another method. Every struct
//! has a constructor and `with_*` methods, because `#[non_exhaustive]` blocks struct literals
//! outside the crate.

mod fields;

use serde::{Deserialize, Serialize};
use serde_json::Value;

// Without the feature the module is crate-private and some re-exports have no user yet.
#[cfg_attr(not(feature = "unstable-provider-dsl"), allow(unused_imports))]
pub use fields::{
    EnrichSpec, FeatureRule, FeatureWhen, FieldMap, ModelFields, ModelListSpec, StateMap, Transform,
};

/// How sure a matching rule makes the identification: `Strong` gives `Confirmed`, `Weak` gives
/// `Probable`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strength {
    /// A signature no other provider is known to produce.
    Strong,
    /// A signature other software may produce.
    Weak,
}

/// The HTTP method of a request.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// `GET`, allowed everywhere.
    Get,
    /// `POST` with a JSON body, allowed in enrichment only.
    Post,
}

/// A request to one path of the endpoint being identified.
///
/// The path is origin-relative and validated by `ProviderDefBuilder::build()`. In an enrichment
/// request the literal `{model}` in the path or in a string of the body stands for the model id.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// The method.
    pub method: Method,
    /// The origin-relative path, for example `/v1/models`.
    pub path: String,
    /// The JSON body of a POST.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<Value>,
}

impl Request {
    /// A `GET` of `path`.
    #[must_use]
    pub fn get(path: impl Into<String>) -> Self {
        Self {
            method: Method::Get,
            path: path.into(),
            body: None,
        }
    }

    /// A `POST` of a JSON `body` to `path`. Valid in enrichment only.
    #[must_use]
    pub fn post_json(path: impl Into<String>, body: Value) -> Self {
        Self {
            method: Method::Post,
            path: path.into(),
            body: Some(body),
        }
    }
}

/// What a response must look like. Every variant is evaluated against one response; a response
/// with status 401 or 403 is `Blocked` before any expectation runs, so no expectation can match it.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Expect {
    /// The status is exactly this code (never 401 or 403).
    Status(u16),
    /// The status is 2xx.
    Success,
    /// The body is exactly this text. An empty body equals `""`.
    BodyEquals(String),
    /// The named header (case-insensitive name) has exactly this value.
    HeaderEquals {
        /// The header name.
        name: String,
        /// The exact value.
        value: String,
    },
    /// The JSON pointer resolves to a non-null value.
    JsonExists(String),
    /// The JSON pointer resolves to a string.
    JsonIsString(String),
    /// The JSON pointer resolves to a boolean.
    JsonIsBool(String),
    /// The JSON pointer resolves to exactly this value. Strict: no coercion, so `1` does not equal
    /// `"1"` or `1.0`.
    JsonEquals {
        /// The pointer; `""` is the whole document.
        pointer: String,
        /// The value it must equal.
        value: Value,
    },
    /// The document is an object with exactly these keys.
    JsonKeysExactly(Vec<String>),
    /// The pointer resolves to an array in which at least one element satisfies `each`. An empty
    /// array is a miss.
    JsonArrayAny {
        /// The pointer to the array.
        pointer: String,
        /// The expectation, with the element as the document.
        each: Box<Expect>,
    },
    /// The pointer resolves to an array in which every element satisfies `each`. An empty array is
    /// a miss.
    JsonArrayAll {
        /// The pointer to the array.
        pointer: String,
        /// The expectation, with the element as the document.
        each: Box<Expect>,
    },
    /// Every expectation holds.
    AllOf(Vec<Expect>),
    /// At least one expectation holds.
    AnyOf(Vec<Expect>),
    /// The expectation does not hold. A 401, 403 or transport error stays `Blocked` or `Unknown`.
    Not(Box<Expect>),
}

impl Expect {
    /// `JsonEquals` on the whole document or a pointer.
    #[must_use]
    pub fn json_equals(pointer: impl Into<String>, value: Value) -> Self {
        Self::JsonEquals {
            pointer: pointer.into(),
            value,
        }
    }

    /// `HeaderEquals`.
    #[must_use]
    pub fn header_equals(name: impl Into<String>, value: impl Into<String>) -> Self {
        Self::HeaderEquals {
            name: name.into(),
            value: value.into(),
        }
    }

    /// `JsonArrayAny` over the array at `pointer`.
    #[must_use]
    pub fn array_any(pointer: impl Into<String>, each: Expect) -> Self {
        Self::JsonArrayAny {
            pointer: pointer.into(),
            each: Box::new(each),
        }
    }

    /// `JsonArrayAll` over the array at `pointer`.
    #[must_use]
    pub fn array_all(pointer: impl Into<String>, each: Expect) -> Self {
        Self::JsonArrayAll {
            pointer: pointer.into(),
            each: Box::new(each),
        }
    }

    /// `Not`: the negation of `inner`.
    #[must_use]
    pub fn negate(inner: Expect) -> Self {
        Self::Not(Box::new(inner))
    }
}

/// One request and the expectation on its response.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Check {
    /// The request. Must be a GET in a fingerprint rule.
    pub request: Request,
    /// The expectation on the response.
    pub expect: Expect,
}

impl Check {
    /// A check from a request and an expectation.
    #[must_use]
    pub fn new(request: Request, expect: Expect) -> Self {
        Self { request, expect }
    }

    /// A `GET` of `path` and an expectation.
    #[must_use]
    pub fn get(path: impl Into<String>, expect: Expect) -> Self {
        Self::new(Request::get(path), expect)
    }
}

/// A fingerprint rule: all of its checks must match.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rule {
    /// A short stable name, used in debug output and snapshots.
    pub name: String,
    /// Strong or weak.
    pub strength: Strength,
    /// Whether the rule works without credentials on a default install. The Provider credential
    /// tier depends on a public rule matching.
    #[serde(default)]
    pub public: bool,
    /// The checks; at least one.
    pub checks: Vec<Check>,
}

impl Rule {
    /// A strong rule.
    #[must_use]
    pub fn strong(name: impl Into<String>, checks: Vec<Check>) -> Self {
        Self::new(name, Strength::Strong, checks)
    }

    /// A weak rule.
    #[must_use]
    pub fn weak(name: impl Into<String>, checks: Vec<Check>) -> Self {
        Self::new(name, Strength::Weak, checks)
    }

    fn new(name: impl Into<String>, strength: Strength, checks: Vec<Check>) -> Self {
        Self {
            name: name.into(),
            strength,
            public: false,
            checks,
        }
    }

    /// Marks the rule public (works without credentials on a default install).
    #[must_use]
    pub fn with_public(mut self, public: bool) -> Self {
        self.public = public;
        self
    }
}

/// A signal that an identified endpoint wants credentials even though its requests succeed: a
/// field of a GET response that strictly equals a value (KoboldCpp's `protected: true`).
///
/// When the field matches, the endpoint's `auth` is `Required` unless credentials were accepted.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthHint {
    /// The GET request.
    pub request: Request,
    /// The pointer to the field in the JSON response.
    pub pointer: String,
    /// The value that means "credentials required". Compared strictly, as in `JsonEquals`.
    pub equals: Value,
}

impl AuthHint {
    /// A hint read from `pointer` in the response to a `GET` of `path`.
    #[must_use]
    pub fn get(path: impl Into<String>, pointer: impl Into<String>, equals: Value) -> Self {
        Self {
            request: Request::get(path),
            pointer: pointer.into(),
            equals,
        }
    }
}

/// Where a single value (the server version) is read from.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueSource {
    /// The GET request.
    pub request: Request,
    /// The pointer to the value in the JSON response.
    pub pointer: String,
}

impl ValueSource {
    /// A value read from `pointer` in the response to a `GET` of `path`.
    #[must_use]
    pub fn get(path: impl Into<String>, pointer: impl Into<String>) -> Self {
        Self {
            request: Request::get(path),
            pointer: pointer.into(),
        }
    }
}
