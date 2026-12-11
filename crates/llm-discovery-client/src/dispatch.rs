//! Choosing the backend for a record: the resolved target of a client (D15, D16, D25).
//!
//! `resolve` reads only `provider`, `identification`, `base_url`, `openai_base_url` and the card id. It
//! never reads `card.features` (R8), never guesses a `/v1` path, and returns the origin every request goes
//! to, which the key is bound to (D24).

use llm_discovery::{Confidence, DiscoveredEndpoint, DiscoveredModel, ProviderId};
use url::{Origin, Url};

use crate::error::{ClientError, NoEndpointReason};
use crate::options::Protocol;

/// Where a client sends, and what it asks for.
#[derive(Debug, Clone)]
pub(crate) struct Target {
    /// The wire protocol, never `Protocol::Auto` once resolved.
    pub(crate) protocol: Protocol,
    /// The provider of the record, which picks the OpenAI-compatible dialect (D21).
    pub(crate) provider: Option<ProviderId>,
    /// The origin every request goes to (D24).
    pub(crate) origin: Origin,
    /// The same origin as a URL (`scheme://host:port/`), for the endpoint client.
    pub(crate) origin_url: Url,
    /// The base URL the wire resolves its paths against, without a trailing slash.
    pub(crate) base: String,
    /// The model id.
    pub(crate) model: String,
}

/// Resolves a record and a protocol choice to a target.
///
/// # Errors
///
/// [`ClientError::NoUsableEndpoint`] for an empty model id (D25), a URL that is not plain http or https
/// without userinfo, query or fragment (D25), or an OpenAI-compatible choice with no `openai_base_url`
/// (D15, D16).
pub(crate) fn resolve(record: &DiscoveredModel, protocol: Protocol) -> Result<Target, ClientError> {
    let model = record.id();
    if model.is_empty() {
        return Err(ClientError::no_usable_endpoint(
            model,
            NoEndpointReason::EmptyModelId,
        ));
    }
    resolve_endpoint(&record.endpoint, model, protocol)
}

/// Resolves an endpoint and a protocol choice to a target for `model` (empty for an endpoint client,
/// which has no model yet). The same rules as [`resolve`], without the model-id check.
///
/// # Errors
///
/// As [`resolve`], except that an empty model id is not an error here.
pub(crate) fn resolve_endpoint(
    endpoint: &DiscoveredEndpoint,
    model: &str,
    protocol: Protocol,
) -> Result<Target, ClientError> {
    let reject = |reason| ClientError::no_usable_endpoint(model, reason);
    check_url(&endpoint.base_url).map_err(reject)?;
    if let Some(url) = &endpoint.openai_base_url {
        check_url(url).map_err(reject)?;
    }

    let protocol = match protocol {
        Protocol::Auto => {
            if endpoint.provider.as_ref() == Some(&ProviderId::OLLAMA) && trusted(endpoint) {
                Protocol::OllamaNative
            } else {
                Protocol::OpenAiCompatible
            }
        }
        explicit => explicit,
    };
    let url = match protocol {
        Protocol::OllamaNative => &endpoint.base_url,
        _ => endpoint
            .openai_base_url
            .as_ref()
            .ok_or_else(|| reject(NoEndpointReason::MissingOpenAiBaseUrl))?,
    };
    let mut origin_url = url.clone();
    origin_url.set_path("/");
    origin_url.set_query(None);
    origin_url.set_fragment(None);
    Ok(Target {
        protocol,
        provider: endpoint.provider.clone(),
        origin: url.origin(),
        origin_url,
        base: url.as_str().trim_end_matches('/').to_owned(),
        model: model.to_owned(),
    })
}

/// Whether the identification of an Ollama record can be believed (D15).
fn trusted(endpoint: &DiscoveredEndpoint) -> bool {
    let id = &endpoint.identification;
    !id.ambiguous
        && matches!(
            id.confidence,
            Confidence::Confirmed | Confidence::Probable | Confidence::Declared
        )
}

/// The D25 rules for one URL.
fn check_url(url: &Url) -> Result<(), NoEndpointReason> {
    if !matches!(url.scheme(), "http" | "https") || url.host().is_none() {
        return Err(NoEndpointReason::UnsupportedScheme);
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(NoEndpointReason::UserinfoInUrl);
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(NoEndpointReason::QueryInUrl);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use llm_discovery::{DiscoveredEndpoint, ModelCard};

    use super::*;

    fn url(s: &str) -> Url {
        Url::parse(s).expect("url")
    }

    fn endpoint() -> DiscoveredEndpoint {
        DiscoveredEndpoint::new(&url("http://127.0.0.1:11434")).expect("endpoint")
    }

    fn record(endpoint: DiscoveredEndpoint) -> DiscoveredModel {
        DiscoveredModel::new(endpoint, ModelCard::new("llama3"))
    }

    fn with_identification(
        mut e: DiscoveredEndpoint,
        confidence: Confidence,
        ambiguous: bool,
    ) -> DiscoveredEndpoint {
        e.provider = Some(ProviderId::OLLAMA);
        e.identification.confidence = confidence;
        e.identification.ambiguous = ambiguous;
        e
    }

    fn resolve_ok(r: &DiscoveredModel, p: Protocol) -> Target {
        resolve(r, p).expect("resolves")
    }

    fn reason(r: &DiscoveredModel, p: Protocol) -> NoEndpointReason {
        match resolve(r, p) {
            Err(ClientError::NoUsableEndpoint { reason, .. }) => reason,
            other => panic!("expected NoUsableEndpoint, got {other:?}"),
        }
    }

    #[test]
    fn a_declared_ollama_record_goes_native_at_base_url() {
        let r = record(endpoint().with_provider(ProviderId::OLLAMA));
        let t = resolve_ok(&r, Protocol::Auto);
        assert_eq!(t.protocol, Protocol::OllamaNative);
        assert_eq!(t.base, "http://127.0.0.1:11434");
        assert_eq!(t.model, "llama3");
        assert_eq!(t.provider, Some(ProviderId::OLLAMA));
    }

    #[test]
    fn every_trusted_confidence_goes_native() {
        for c in [
            Confidence::Confirmed,
            Confidence::Probable,
            Confidence::Declared,
        ] {
            let r = record(with_identification(endpoint(), c, false));
            assert_eq!(
                resolve_ok(&r, Protocol::Auto).protocol,
                Protocol::OllamaNative,
                "{c:?}"
            );
        }
    }

    #[test]
    fn an_untrusted_ollama_record_goes_openai_compatible_at_openai_base_url() {
        for (c, ambiguous) in [
            (Confidence::Confirmed, true),
            (Confidence::Probable, true),
            (Confidence::PortGuess, false),
            (Confidence::Unidentified, false),
        ] {
            let e = with_identification(endpoint(), c, ambiguous)
                .with_openai_base_url(url("http://127.0.0.1:11434/v1"));
            let t = resolve_ok(&record(e), Protocol::Auto);
            assert_eq!(t.protocol, Protocol::OpenAiCompatible, "{c:?} {ambiguous}");
            assert_eq!(t.base, "http://127.0.0.1:11434/v1");
        }
    }

    #[test]
    fn an_untrusted_ollama_record_without_an_openai_base_url_is_refused() {
        let r = record(with_identification(
            endpoint(),
            Confidence::PortGuess,
            false,
        ));
        assert_eq!(
            reason(&r, Protocol::Auto),
            NoEndpointReason::MissingOpenAiBaseUrl
        );
    }

    #[test]
    fn other_builtin_and_custom_providers_use_the_openai_wire() {
        for provider in [
            ProviderId::VLLM,
            ProviderId::LM_STUDIO,
            ProviderId::custom("acme").expect("id"),
        ] {
            let e = endpoint()
                .with_provider(provider.clone())
                .with_openai_base_url(url("http://127.0.0.1:8000/v1/"));
            let t = resolve_ok(&record(e), Protocol::Auto);
            assert_eq!(t.protocol, Protocol::OpenAiCompatible);
            assert_eq!(t.base, "http://127.0.0.1:8000/v1", "no trailing slash");
            assert_eq!(t.provider, Some(provider));
        }
    }

    #[test]
    fn no_provider_uses_the_generic_openai_wire() {
        let e = endpoint().with_openai_base_url(url("http://127.0.0.1:9000/v1"));
        let t = resolve_ok(&record(e), Protocol::Auto);
        assert_eq!(t.protocol, Protocol::OpenAiCompatible);
        assert_eq!(t.provider, None);
    }

    #[test]
    fn a_record_with_no_openai_base_url_is_refused_and_never_guessed() {
        assert_eq!(
            reason(&record(endpoint()), Protocol::Auto),
            NoEndpointReason::MissingOpenAiBaseUrl
        );
        let custom = endpoint().with_provider(ProviderId::custom("x").expect("id"));
        assert_eq!(
            reason(&record(custom), Protocol::OpenAiCompatible),
            NoEndpointReason::MissingOpenAiBaseUrl
        );
    }

    #[test]
    fn the_protocol_override_wins_and_is_still_subject_to_the_url_rules() {
        let e = endpoint()
            .with_provider(ProviderId::OLLAMA)
            .with_openai_base_url(url("http://127.0.0.1:11434/v1"));
        let r = record(e);
        assert_eq!(
            resolve_ok(&r, Protocol::OpenAiCompatible).base,
            "http://127.0.0.1:11434/v1"
        );
        let v = record(endpoint().with_openai_base_url(url("http://127.0.0.1:8000/v1")));
        let t = resolve_ok(&v, Protocol::OllamaNative);
        assert_eq!(t.protocol, Protocol::OllamaNative);
        assert_eq!(t.base, "http://127.0.0.1:11434");
        let mut bad = endpoint();
        bad.base_url = url("http://127.0.0.1:11434/?x=1");
        assert_eq!(
            reason(&record(bad), Protocol::OllamaNative),
            NoEndpointReason::QueryInUrl
        );
    }

    #[test]
    fn d25_rejects_each_bad_url_on_either_field() {
        let cases: [(&str, NoEndpointReason); 6] = [
            ("ftp://127.0.0.1/v1", NoEndpointReason::UnsupportedScheme),
            ("file:///etc/passwd", NoEndpointReason::UnsupportedScheme),
            (
                "http://user:pw@127.0.0.1/v1",
                NoEndpointReason::UserinfoInUrl,
            ),
            ("http://user@127.0.0.1/v1", NoEndpointReason::UserinfoInUrl),
            ("http://127.0.0.1/v1?key=1", NoEndpointReason::QueryInUrl),
            ("http://127.0.0.1/v1#frag", NoEndpointReason::QueryInUrl),
        ];
        for (text, expected) in cases {
            let bad = url(text);
            let mut on_openai = endpoint().with_provider(ProviderId::VLLM);
            on_openai.openai_base_url = Some(bad.clone());
            assert_eq!(
                reason(&record(on_openai), Protocol::Auto),
                expected,
                "openai_base_url {text}"
            );
            let mut on_base = endpoint().with_provider(ProviderId::VLLM);
            on_base.base_url = bad;
            assert_eq!(
                reason(&record(on_base), Protocol::Auto),
                expected,
                "base_url {text}"
            );
        }
    }

    #[test]
    fn an_empty_model_id_is_refused_first() {
        let e = endpoint().with_provider(ProviderId::OLLAMA);
        let r = DiscoveredModel::new(e, ModelCard::new(""));
        assert_eq!(reason(&r, Protocol::Auto), NoEndpointReason::EmptyModelId);
    }

    #[test]
    fn the_key_origin_is_the_request_origin_not_the_discovery_origin() {
        // A cross-origin openai_base_url is allowed (no same-origin rule): the target's origin is the
        // one requests, and so the key, go to.
        let e = endpoint()
            .with_provider(ProviderId::VLLM)
            .with_openai_base_url(url("https://gateway.example:8443/v1"));
        let t = resolve_ok(&record(e), Protocol::Auto);
        assert_eq!(
            t.origin.ascii_serialization(),
            "https://gateway.example:8443"
        );
        let native = record(endpoint().with_provider(ProviderId::OLLAMA));
        assert_eq!(
            resolve_ok(&native, Protocol::Auto)
                .origin
                .ascii_serialization(),
            "http://127.0.0.1:11434"
        );
    }

    #[test]
    fn an_ollama_base_path_is_kept_without_its_trailing_slash() {
        let mut e = endpoint().with_provider(ProviderId::OLLAMA);
        e.base_url = url("http://127.0.0.1:11434/ollama/");
        let t = resolve_ok(&record(e), Protocol::Auto);
        assert_eq!(t.base, "http://127.0.0.1:11434/ollama");
    }
}
