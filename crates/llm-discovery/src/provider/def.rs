//! Opaque provider definitions.
//!
//! The provider definition language (DSL) is declared in plan step 1.4, behind the
//! `unstable-provider-dsl` feature.

use super::ProviderId;

/// An opaque provider definition.
#[derive(Debug, Clone)]
pub struct ProviderDef {
    id: ProviderId,
    display_name: String,
    default_ports: Vec<u16>,
}

impl ProviderDef {
    /// The stable short path for custom providers: "my gateway on port 9000 speaks `/v1/models`".
    ///
    /// The definition matches only on its own ports (affine-only), with `Probable` confidence,
    /// priority 500 and the `/v1` OpenAI base path.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderDefError`] for an invalid id, no ports, or port 0.
    pub fn openai_compatible(
        id: ProviderId,
        name: impl Into<String>,
        ports: impl IntoIterator<Item = u16>,
    ) -> Result<Self, ProviderDefError> {
        let _ = (id, name.into(), ports.into_iter().next());
        unimplemented!("ProviderDef::openai_compatible lands in plan step 1.4")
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
