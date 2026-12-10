//! API keys: one sensitive `Authorization: Bearer ...` header value, built once.

use std::env::VarError;
use std::fmt;

use http::HeaderValue;

/// Why an API key could not be created.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ApiKeyError {
    /// The key is empty.
    #[error("the API key is empty")]
    Empty,
    /// The key contains a byte an HTTP header cannot carry.
    #[error("the API key contains a character an HTTP header cannot carry")]
    InvalidCharacter,
    /// The environment variable holds bytes that are not valid Unicode.
    #[error("environment variable {var} is not valid Unicode")]
    NotUnicode {
        /// The variable name.
        var: String,
    },
    /// The environment variable is unset or empty.
    #[error("environment variable {var} is not set")]
    Missing {
        /// The variable name.
        var: String,
    },
}

/// A bearer API key.
///
/// The key lives only as a sensitive `Authorization: Bearer ...` header value, built once in
/// [`ApiKey::new`] and cloned (a reference count) per request. `Debug` prints `ApiKey(<redacted>)`.
/// There is no `Display`, `Serialize`, `PartialEq` or `Deref`, so the key cannot be printed, written or
/// compared by accident. Only the bearer scheme is supported.
#[derive(Clone)]
pub struct ApiKey {
    // Read by the transport (step 2.2-i); until then only the accessor below touches it.
    #[allow(dead_code)]
    header: HeaderValue,
}

impl ApiKey {
    /// Wraps `key`, which must be non-empty and made of visible ASCII (no spaces, control characters,
    /// CR, LF, NUL or DEL).
    ///
    /// # Errors
    ///
    /// [`ApiKeyError::Empty`] for an empty key, [`ApiKeyError::InvalidCharacter`] for any byte an HTTP
    /// header cannot carry. A trailing newline from a file or shell is such a byte: trim it first.
    pub fn new(key: impl Into<String>) -> Result<Self, ApiKeyError> {
        let key = key.into();
        if key.is_empty() {
            return Err(ApiKeyError::Empty);
        }
        if !key.bytes().all(|b| (0x21..=0x7e).contains(&b)) {
            return Err(ApiKeyError::InvalidCharacter);
        }
        let mut header = HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|_| ApiKeyError::InvalidCharacter)?;
        header.set_sensitive(true);
        Ok(Self { header })
    }

    /// Reads a key from the environment variable `var`.
    ///
    /// An unset or empty variable gives `Ok(None)`, so an optional key needs no special case.
    ///
    /// # Errors
    ///
    /// [`ApiKeyError::NotUnicode`] or the errors of [`ApiKey::new`].
    pub fn from_env(var: &str) -> Result<Option<Self>, ApiKeyError> {
        Self::from_lookup(var, |v| std::env::var(v))
    }

    /// Like [`ApiKey::from_env`], but an unset or empty variable is an error.
    ///
    /// # Errors
    ///
    /// [`ApiKeyError::Missing`] when the variable is unset or empty, plus the errors of
    /// [`ApiKey::from_env`].
    pub fn require_env(var: &str) -> Result<Self, ApiKeyError> {
        Self::require_lookup(var, |v| std::env::var(v))
    }

    fn from_lookup(
        var: &str,
        lookup: impl Fn(&str) -> Result<String, VarError>,
    ) -> Result<Option<Self>, ApiKeyError> {
        match lookup(var) {
            Ok(value) if value.is_empty() => Ok(None),
            Ok(value) => Self::new(value).map(Some),
            Err(VarError::NotPresent) => Ok(None),
            Err(VarError::NotUnicode(_)) => Err(ApiKeyError::NotUnicode {
                var: var.to_owned(),
            }),
        }
    }

    fn require_lookup(
        var: &str,
        lookup: impl Fn(&str) -> Result<String, VarError>,
    ) -> Result<Self, ApiKeyError> {
        Self::from_lookup(var, lookup)?.ok_or_else(|| ApiKeyError::Missing {
            var: var.to_owned(),
        })
    }

    /// The key text, borrowed from the header value, for the scrub pipeline only.
    #[must_use]
    pub(crate) fn secret(&self) -> &str {
        self.header
            .to_str()
            .ok()
            .and_then(|v| v.strip_prefix("Bearer "))
            .unwrap_or_default()
    }

    /// The sensitive header value, cloned for one request.
    #[must_use]
    #[allow(dead_code)] // first used by the transport in step 2.2-i
    pub(crate) fn header_value(&self) -> HeaderValue {
        self.header.clone()
    }
}

impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey(<redacted>)")
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use static_assertions::{assert_impl_all, assert_not_impl_any};

    use super::*;

    const CANARY: &str = "s3cr3t-canary";

    assert_impl_all!(ApiKey: Clone, Send, Sync, fmt::Debug);
    assert_not_impl_any!(ApiKey: fmt::Display, serde::Serialize, PartialEq, std::ops::Deref);

    #[test]
    fn new_accepts_a_plain_key_and_marks_it_sensitive() {
        let key = ApiKey::new(CANARY).unwrap();
        let header = key.header_value();
        assert!(header.is_sensitive());
        assert_eq!(header.as_bytes(), b"Bearer s3cr3t-canary");
    }

    #[test]
    fn new_rejects_empty_and_unsendable_bytes() {
        assert!(matches!(ApiKey::new(""), Err(ApiKeyError::Empty)));
        for bad in [
            "a\nb", "a\rb", "a\0b", "a\x7fb", "a b", "a\tb", "k\u{e9}y", "key\n",
        ] {
            assert!(
                matches!(ApiKey::new(bad), Err(ApiKeyError::InvalidCharacter)),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn debug_never_shows_the_key() {
        let key = ApiKey::new(CANARY).unwrap();
        assert_eq!(format!("{key:?}"), "ApiKey(<redacted>)");
        assert_eq!(format!("{key:#?}"), "ApiKey(<redacted>)");
        assert!(!format!("{:?}", key.header_value()).contains("canary"));
    }

    #[test]
    fn from_env_gives_none_for_unset_or_empty() {
        let unset = |_: &str| Err(VarError::NotPresent);
        let empty = |_: &str| Ok(String::new());
        assert!(ApiKey::from_lookup("X", unset).unwrap().is_none());
        assert!(ApiKey::from_lookup("X", empty).unwrap().is_none());
    }

    #[test]
    fn from_env_reads_validates_and_reports_non_unicode() {
        let set = |_: &str| Ok(CANARY.to_owned());
        assert!(ApiKey::from_lookup("X", set).unwrap().is_some());
        let bad = |_: &str| Ok("a\nb".to_owned());
        assert!(matches!(
            ApiKey::from_lookup("X", bad),
            Err(ApiKeyError::InvalidCharacter)
        ));
        let non_unicode = |_: &str| Err(VarError::NotUnicode(OsString::from("x")));
        let err = ApiKey::from_lookup("MY_KEY", non_unicode).unwrap_err();
        assert!(matches!(&err, ApiKeyError::NotUnicode { var } if var == "MY_KEY"));
        assert_eq!(
            err.to_string(),
            "environment variable MY_KEY is not valid Unicode"
        );
    }

    #[test]
    fn require_env_reports_missing_for_unset_and_empty() {
        for lookup in [
            (|_: &str| Err(VarError::NotPresent)) as fn(&str) -> Result<String, VarError>,
            |_: &str| Ok(String::new()),
        ] {
            let err = ApiKey::require_lookup("MY_KEY", lookup).unwrap_err();
            assert!(matches!(&err, ApiKeyError::Missing { var } if var == "MY_KEY"));
            assert_eq!(err.to_string(), "environment variable MY_KEY is not set");
        }
        assert!(ApiKey::require_lookup("X", |_| Ok(CANARY.to_owned())).is_ok());
    }

    #[test]
    fn the_public_env_entry_points_treat_an_unset_variable_as_documented() {
        let var = "LLM_DISCOVERY_CLIENT_TEST_KEY_NEVER_SET";
        assert!(ApiKey::from_env(var).unwrap().is_none());
        assert!(matches!(
            ApiKey::require_env(var),
            Err(ApiKeyError::Missing { .. })
        ));
    }
}
