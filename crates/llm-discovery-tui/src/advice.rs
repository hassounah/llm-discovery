//! The advice the results pane gives for endpoints and empty scans (UX M-9).
//!
//! Each template is a constant. `<ID>` and `<NAME>` are filled in at render time. A test asserts
//! that every template appears verbatim in the library's troubleshooting guide, so the screen and
//! the guide cannot drift apart.

use llm_discovery::{
    AuthStatus, Confidence, CredentialTier, DiscoveredEndpoint, TlsStatus, credential_env_var,
};

use crate::view::render_safe;

/// The variable named in the templates below, which `credential_env_var` fills in.
const ID_TEMPLATE: &str = "LLM_DISCOVERY_TOKEN_<ID>";

/// An endpoint that wants a key and has none.
pub const AUTH_REQUIRED: &str = "requires API key · set LLM_DISCOVERY_TOKEN_<ID> and press s";
/// An endpoint whose certificate did not verify.
pub const TLS_REJECTED: &str = "TLS certificate rejected · use --ca-file PATH (or --insecure)";
/// An endpoint that rejected the key it was offered.
pub const CREDENTIALS_REJECTED: &str = "credentials rejected";
/// A port that only looks like a provider and wants a key.
pub const PORT_GUESS: &str =
    "probably <NAME> (auth required) · set LLM_DISCOVERY_TOKEN_<ID> and press s";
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

/// The troubleshooting guide; every error code in [`GUIDE_CODES`] has a `## <code>` section in it.
pub const GUIDE_URL: &str = "https://github.com/hassounah/llm-discovery/blob/main/crates/llm-discovery/docs/troubleshooting.md";

/// The error codes the guide has a section for: the library's, and the terminal UI's `usage` and `io`.
const GUIDE_CODES: [&str; 18] = [
    "options",
    "target",
    "no_hosts",
    "out_of_scope",
    "too_many_hosts",
    "identify_required",
    "http_client",
    "cancelled",
    "deadline_exceeded",
    "no_runtime",
    "invalid_url",
    "unreachable",
    "tls",
    "auth_required",
    "credentials_rejected",
    "not_identified",
    "usage",
    "io",
];

/// What to do about an error code with the command line's own words (flags, not library methods).
#[must_use]
pub fn cli_hint(code: &str) -> Option<&'static str> {
    match code {
        "out_of_scope" => Some(
            "pass --allow-public to scan public addresses (only networks you are allowed to scan)",
        ),
        "tls" => Some("pass --ca-file PATH, or --insecure on a network you trust"),
        "http_client" => Some("check the --ca-file path and its contents"),
        "no_hosts" => Some("pass targets, for example 192.168.1.0/24"),
        "too_many_hosts" => Some("pass a smaller range"),
        "identify_required" => Some("choose a preset that includes Identify (1, 2 or 3)"),
        _ => None,
    }
}

/// The troubleshooting URL for an error code, when the guide has a section for it.
#[must_use]
pub fn guide_url(code: &str) -> Option<String> {
    GUIDE_CODES
        .contains(&code)
        .then(|| format!("{GUIDE_URL}#{code}"))
}

/// `error[<code>]: <message>`, then the command-line advice for the code and the guide URL. The
/// library's message is kept, because it names the cause; the advice says which flag fixes it.
#[must_use]
pub fn failure_text(code: &str, message: &str) -> String {
    let mut text = format!("error[{}]: {}", render_safe(code), render_safe(message));
    if let Some(hint) = cli_hint(code) {
        text.push_str(" · ");
        text.push_str(hint);
    }
    if let Some(url) = guide_url(code) {
        text.push_str(" · see ");
        text.push_str(&url);
    }
    text
}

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
        // The variable the core reads for this provider; `<ID>` stays when there is no provider.
        let var = credential_env_var(CredentialTier::Provider, endpoint.provider.as_ref())
            .unwrap_or_else(|| ID_TEMPLATE.to_owned());
        if endpoint.identification.confidence == Confidence::PortGuess {
            return PORT_GUESS
                .replace("<NAME>", &name)
                .replace(ID_TEMPLATE, &var);
        }
        return format!(
            "{name} at {} · {}",
            endpoint.base_url.as_str().trim_end_matches('/'),
            AUTH_REQUIRED.replace(ID_TEMPLATE, &var)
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
            "probably LM Studio (auth required) · set LLM_DISCOVERY_TOKEN_LM_STUDIO and press s"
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

    #[test]
    fn errors_get_command_line_advice_and_the_guide_url() {
        let text = failure_text("out_of_scope", "every target is public");
        assert!(text.starts_with("error[out_of_scope]: every target is public"));
        assert!(text.contains("--allow-public"), "{text}");
        assert!(text.ends_with("troubleshooting.md#out_of_scope"), "{text}");
        assert!(failure_text("tls", "x").contains("--ca-file"));
        // No advice invented for a code without a flag, and no URL for a code without a section.
        assert_eq!(failure_text("start", "nope"), "error[start]: nope");
        assert!(failure_text("target", "bad").contains("#target"));
        assert!(!failure_text("target", "bad").contains("--"));
    }

    #[test]
    fn the_guide_has_a_section_for_every_code_it_is_linked_with() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../llm-discovery/docs/troubleshooting.md");
        let guide = fs::read_to_string(&path).expect("troubleshooting.md");
        for code in GUIDE_CODES {
            assert!(
                guide.lines().any(|l| l.strip_prefix("## ") == Some(code)),
                "no `## {code}` section"
            );
        }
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
