//! The advice the results pane gives for endpoints and empty scans (UX M-9).
//!
//! Each template is a constant. `<ID>` and `<NAME>` are filled in at render time. A test asserts
//! that every template appears verbatim in the library's troubleshooting guide, so the screen and
//! the guide cannot drift apart.

use llm_discovery::{AuthStatus, Confidence, DiscoveredEndpoint, TlsStatus};

use crate::view::render_safe;

/// An endpoint that wants a key and has none.
pub const AUTH_REQUIRED: &str = "requires API key · set LLM_DISCOVERY_TOKEN_<ID> and press s";
/// An endpoint whose certificate did not verify.
pub const TLS_REJECTED: &str = "TLS certificate rejected · use --ca-file PATH (or --insecure)";
/// An endpoint that rejected the key it was offered.
pub const CREDENTIALS_REJECTED: &str = "credentials rejected";
/// A port that only looks like a provider and wants a key.
pub const PORT_GUESS: &str = "probably <NAME> (auth required)";
/// An endpoint that answered but listed no models.
pub const NO_MODELS: &str = "no models reported";
/// An open port that was not identified because Identify did not run.
pub const PORT_OPEN_UNIDENTIFIED: &str = "port open, not identified (Identify is off)";
/// What to try when a scan finds nothing.
pub const EMPTY_TRY: &str = "Try: add a target, press 3 for All, check the server binds 0.0.0.0 (LM Studio binds 127.0.0.1 unless 'Serve on Local Network' is on; Ollama needs OLLAMA_HOST=0.0.0.0)";

/// Every template, for the guide check.
#[cfg(test)]
pub const ALL: [&str; 7] = [
    AUTH_REQUIRED,
    TLS_REJECTED,
    CREDENTIALS_REJECTED,
    PORT_GUESS,
    NO_MODELS,
    PORT_OPEN_UNIDENTIFIED,
    EMPTY_TRY,
];

/// The hint line for an endpoint with no models, most specific cause first.
#[must_use]
pub fn zero_model_hint(endpoint: &DiscoveredEndpoint) -> String {
    let name = render_safe(
        endpoint
            .provider_name
            .as_deref()
            .or_else(|| {
                endpoint
                    .provider
                    .as_ref()
                    .map(llm_discovery::ProviderId::as_str)
            })
            .unwrap_or("this server"),
    )
    .into_owned();
    if matches!(endpoint.tls, TlsStatus::Failed { .. }) {
        return TLS_REJECTED.to_owned();
    }
    if endpoint.auth == AuthStatus::Rejected {
        return CREDENTIALS_REJECTED.to_owned();
    }
    if endpoint.auth == AuthStatus::Required {
        if endpoint.identification.confidence == Confidence::PortGuess {
            return PORT_GUESS.replace("<NAME>", &name);
        }
        let suffix = endpoint
            .provider
            .as_ref()
            .map_or_else(|| "<ID>".to_owned(), llm_discovery::ProviderId::env_suffix);
        return format!(
            "{name} at {} · {}",
            endpoint.base_url.as_str().trim_end_matches('/'),
            AUTH_REQUIRED.replace("<ID>", &suffix)
        );
    }
    NO_MODELS.to_owned()
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::*;

    fn endpoint(json: serde_json::Value) -> DiscoveredEndpoint {
        let mut base = serde_json::json!({
            "base_url": "http://192.168.1.20:30000", "host": {"ip": "192.168.1.20"},
            "port": 30000, "provider": "sglang", "provider_name": "SGLang",
            "identification": {"confidence": "confirmed"},
            "auth": "not_required", "tls": {"kind": "none"}, "source": "target"
        });
        for (k, v) in json.as_object().expect("object") {
            base[k] = v.clone();
        }
        serde_json::from_value(base).expect("endpoint")
    }

    #[test]
    fn the_four_trd_texts() {
        let required = endpoint(serde_json::json!({"auth": "required"}));
        assert_eq!(
            zero_model_hint(&required),
            "SGLang at http://192.168.1.20:30000 · requires API key · set LLM_DISCOVERY_TOKEN_SGLANG and press s"
        );
        let tls = endpoint(serde_json::json!({"tls": {"kind": "failed", "reason": "x"}}));
        assert_eq!(
            zero_model_hint(&tls),
            "TLS certificate rejected · use --ca-file PATH (or --insecure)"
        );
        let rejected = endpoint(serde_json::json!({"auth": "rejected"}));
        assert_eq!(zero_model_hint(&rejected), "credentials rejected");
        let guess = endpoint(serde_json::json!({
            "auth": "required", "provider": "lm_studio", "provider_name": "LM Studio",
            "identification": {"confidence": "port_guess"}
        }));
        assert_eq!(
            zero_model_hint(&guess),
            "probably LM Studio (auth required)"
        );
    }

    #[test]
    fn precedence_and_fallback() {
        // A TLS failure explains more than an auth state.
        let both = endpoint(serde_json::json!({
            "auth": "required", "tls": {"kind": "failed", "reason": "x"}
        }));
        assert_eq!(zero_model_hint(&both), TLS_REJECTED);
        assert_eq!(zero_model_hint(&endpoint(serde_json::json!({}))), NO_MODELS);
    }

    #[test]
    fn server_supplied_names_are_sanitized() {
        let e = endpoint(serde_json::json!({
            "auth": "required", "provider_name": "Evil\u{1b}[31m\u{2028}Name"
        }));
        let hint = zero_model_hint(&e);
        assert!(
            !hint.contains('\u{1b}') && !hint.contains('\u{2028}'),
            "{hint:?}"
        );
    }

    /// UX M-9: the strings on screen are the strings in the guide.
    #[test]
    fn every_template_appears_verbatim_in_the_troubleshooting_guide() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../llm-discovery/docs/troubleshooting.md");
        let guide = fs::read_to_string(&path).expect("troubleshooting.md");
        for template in ALL {
            assert!(
                guide.contains(template),
                "missing from the guide: {template}"
            );
        }
    }
}
