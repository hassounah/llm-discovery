//! The endpoint client: one server, one transport, one request origin (D6).
//!
//! An [`EndpointClient`] is bound to the request origin of an endpoint (`base_url` for Ollama native,
//! `openai_base_url` for the OpenAI-compatible wire, D24). It lists the server's models, probes it with
//! the core's full identification, and makes chat and embedding clients that share its transport.

use std::fmt;
use std::sync::Arc;

use base64::Engine as _;
use llm_discovery::{
    Credential, Credentials, DiscoveredEndpoint, DiscoveredModel, HostMatcher, ModelCard,
    ProbeError, ProbeReport, Providers, ScanOptions, probe_with,
};
use rustls_pki_types::CertificateDer;
use url::{Host, Url};

use crate::backend::{Backend, RigBackend};
use crate::chat::{ChatClient, ModelInfo};
use crate::dispatch::{self, Target};
use crate::embed::EmbeddingClient;
use crate::error::{ClientError, NoEndpointReason, Scrubber};
use crate::key::ApiKey;
use crate::options::ClientOptions;
use crate::transport::Transport;

/// A client for one server: it lists models, probes the server, and makes chat and embedding clients on
/// its transport.
///
/// It is bound to the endpoint's **request origin** (`base_url` for Ollama native, `openai_base_url`
/// otherwise): every request, and the API key, go only there. Clones share the transport.
///
/// ```
/// use llm_discovery_client::{endpoint_client, DiscoveredEndpoint, ProviderId, Url};
///
/// let url = Url::parse("http://127.0.0.1:11434")?;
/// let endpoint = DiscoveredEndpoint::new(&url)?.with_provider(ProviderId::OLLAMA);
/// let client = endpoint_client(&endpoint, None)?;
/// assert_eq!(client.origin().as_str(), "http://127.0.0.1:11434/");
/// let chat = client.chat_model("llama3");
/// assert_eq!(chat.model_id(), "llama3");
/// # use llm_discovery_client::ChatModel;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct EndpointClient {
    backend: Arc<dyn Backend>,
    transport: Transport,
    target: Target,
    endpoint: DiscoveredEndpoint,
    key: Option<ApiKey>,
    options: ClientOptions,
    info: ModelInfo,
    origin: Url,
}

impl fmt::Debug for EndpointClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EndpointClient")
            .field("origin", &self.origin.as_str())
            .field("protocol", &self.target.protocol)
            .field("provider", &self.target.provider)
            .finish_non_exhaustive()
    }
}

impl EndpointClient {
    /// A client for `target` on `transport`, which is already bound to the target's origin.
    pub(crate) fn new(
        endpoint: &DiscoveredEndpoint,
        target: Target,
        transport: Transport,
        key: Option<ApiKey>,
        options: &ClientOptions,
    ) -> Self {
        // A tuple origin always parses; the fallback keeps this total without a panic.
        let origin = Url::parse(&target.origin.ascii_serialization())
            .unwrap_or_else(|_| endpoint.base_url.clone());
        let mut info = ModelInfo::new(String::new());
        info.provider.clone_from(&target.provider);
        info.origin = Some(origin.clone());
        info.protocol = Some(target.protocol);
        let backend: Arc<dyn Backend> = Arc::new(RigBackend::new(
            target.clone(),
            transport.clone(),
            key.clone(),
        ));
        Self {
            backend,
            transport,
            target,
            endpoint: endpoint.clone(),
            key,
            options: options.clone(),
            info,
            origin,
        }
    }

    /// The request origin this client is bound to, as `scheme://host:port/`.
    #[must_use]
    pub fn origin(&self) -> &Url {
        &self.origin
    }

    /// The server's models, from one `GET` (`/models`, or `/api/tags` for Ollama native) on this client's
    /// transport. This is the lightweight listing: the cards are basic (`enriched` is false, so
    /// `supports` is `Unknown`). Use [`probe_models`](Self::probe_models) for full identification.
    ///
    /// Pagination is followed only on the same origin. An id that fails the core's id rule (empty, over
    /// 512 bytes, hidden or invisible characters) is dropped. The records carry this client's endpoint.
    ///
    /// # Errors
    ///
    /// The transport and server errors of any call: [`ClientError::Connect`], [`ClientError::Tls`],
    /// [`ClientError::Unauthorized`], [`ClientError::Status`], [`ClientError::Decode`] and the like.
    pub async fn list_models(&self) -> Result<Vec<DiscoveredModel>, ClientError> {
        let ids = self.backend.list_models().await?;
        Ok(ids
            .iter()
            .filter_map(|id| ModelCard::new_checked(id))
            .map(|card| DiscoveredModel::new(self.endpoint.clone(), card))
            .collect())
    }

    /// The core's full probe of the endpoint's `base_url`: identification and enrichment, with a fresh
    /// core scanner per call (nothing is reused between calls). No discovery rule applies: it sets
    /// `allow_public_targets(true)`, and the API key is scoped to this host and port only.
    ///
    /// **Limitation.** The core never probes unspecified or cloud-metadata addresses, so for those
    /// this returns [`ClientError::InvalidRequest`]; use [`list_models`](Self::list_models) instead.
    ///
    /// # Errors
    ///
    /// [`ClientError::NoUsableEndpoint`] with [`NoEndpointReason::OtherEndpoint`], before any I/O, when
    /// the endpoint's `base_url` is on a different origin than this client's request origin (an
    /// OpenAI-compatible record with a cross-origin `openai_base_url`). Probe failures map to
    /// [`ClientError::Connect`], [`ClientError::Tls`] and [`ClientError::Unauthorized`], and any other
    /// to [`ClientError::Backend`].
    pub async fn probe_models(&self) -> Result<ProbeReport, ClientError> {
        let base = &self.endpoint.base_url;
        if base.origin() != self.target.origin {
            return Err(ClientError::no_usable_endpoint(
                "",
                NoEndpointReason::OtherEndpoint,
            ));
        }
        let options = self.scan_options(base)?;
        probe_with(base.as_str(), &Providers::builtin(), &options)
            .await
            .map_err(|e| probe_error(&e, self.key.as_ref()))
    }

    /// A chat client for `model_id` on this client's transport. It has no card, so `supports` is
    /// `Unknown`.
    #[must_use]
    pub fn chat_model(&self, model_id: &str) -> ChatClient {
        let mut info = self.info.clone();
        model_id.clone_into(&mut info.model_id);
        ChatClient::from_parts(
            self.backend.with_model(model_id),
            info,
            None,
            self.key.clone(),
        )
    }

    /// A chat client for the model a record names, on this client's transport. The record is resolved as
    /// `chat_model` would (D15, D16), so its protocol and dialect are its own.
    ///
    /// # Errors
    ///
    /// [`ClientError::NoUsableEndpoint`] with [`NoEndpointReason::OtherEndpoint`] when the record's
    /// request origin is not this client's, and the errors of [`chat_model`](crate::chat_model) for a
    /// record that cannot be resolved.
    pub fn chat_model_for(&self, model: &DiscoveredModel) -> Result<ChatClient, ClientError> {
        let target = dispatch::resolve(model, self.options.protocol)?;
        if target.origin != *self.transport.origin() {
            return Err(ClientError::no_usable_endpoint(
                model.id(),
                NoEndpointReason::OtherEndpoint,
            ));
        }
        let mut info = self.info.clone();
        info.model_id.clone_from(&target.model);
        info.provider.clone_from(&target.provider);
        info.protocol = Some(target.protocol);
        let backend = Arc::new(RigBackend::new(
            target,
            self.transport.clone(),
            self.key.clone(),
        ));
        Ok(ChatClient::from_parts(
            backend,
            info,
            Some(model.card.clone()),
            self.key.clone(),
        ))
    }

    /// An embedding client for `model_id` on this client's transport.
    #[must_use]
    pub fn embedding_model(&self, model_id: &str) -> EmbeddingClient {
        let mut info = self.info.clone();
        model_id.clone_into(&mut info.model_id);
        EmbeddingClient::from_parts(self.backend.with_model(model_id), info, None)
    }

    /// The core's options for a probe of `base`: no scope rule, this client's trust settings, and the key
    /// for this host and port only.
    fn scan_options(&self, base: &Url) -> Result<ScanOptions, ClientError> {
        let mut builder = ScanOptions::builder().allow_public_targets(true);
        if self.options.accept_invalid_certs {
            builder = builder.accept_invalid_certs(true);
        }
        if !self.options.ca.is_empty() {
            builder = builder.ca_pem(pem_of(&self.options.ca));
        }
        if let Some(key) = &self.key {
            let host = match base.host() {
                Some(Host::Domain(name)) => name.to_owned(),
                Some(Host::Ipv4(ip)) => ip.to_string(),
                Some(Host::Ipv6(ip)) => ip.to_string(),
                None => {
                    return Err(ClientError::no_usable_endpoint(
                        "",
                        NoEndpointReason::UnsupportedScheme,
                    ));
                }
            };
            let port = base.port_or_known_default().unwrap_or(80);
            builder = builder.credentials(Credentials::new().for_host(
                HostMatcher::Endpoint { host, port },
                Credential::bearer(key.secret()),
            ));
        }
        builder
            .build()
            .map_err(|e| ClientError::invalid_request(&e.to_string()))
    }
}

/// The CA certificates as one PEM text, for the core's options.
fn pem_of(certificates: &[CertificateDer<'static>]) -> Vec<u8> {
    let mut out = String::new();
    for der in certificates {
        let encoded = base64::engine::general_purpose::STANDARD.encode(der.as_ref());
        out.push_str("-----BEGIN CERTIFICATE-----\n");
        for line in encoded.as_bytes().chunks(64) {
            out.push_str(&String::from_utf8_lossy(line));
            out.push('\n');
        }
        out.push_str("-----END CERTIFICATE-----\n");
    }
    out.into_bytes()
}

/// `scheme://host:port` of a probed URL, for messages.
fn origin_text(url: &Url) -> String {
    url.origin().ascii_serialization()
}

/// A core probe failure as a client error. Server-derived text goes through the scrub pipeline.
fn probe_error(error: &ProbeError, key: Option<&ApiKey>) -> ClientError {
    let scrub = || Scrubber::new(key);
    match error {
        ProbeError::OutOfScope { url } => ClientError::invalid_request(&format!(
            "probe_models cannot probe {}: the discovery core never probes unspecified or \
             cloud-metadata addresses; use list_models()",
            origin_text(url)
        )),
        ProbeError::Unreachable { url, kind, .. } => {
            ClientError::connect(&origin_text(url), "", &kind.to_string(), scrub())
        }
        ProbeError::Tls { url, reason } => ClientError::tls(&origin_text(url), "", reason, scrub()),
        ProbeError::AuthRequired { url, .. } => {
            ClientError::unauthorized(&origin_text(url), "", 401, false)
        }
        ProbeError::CredentialsRejected { url } => {
            ClientError::unauthorized(&origin_text(url), "", 401, key.is_some())
        }
        ProbeError::InvalidUrl { .. } | ProbeError::Options(_) => {
            ClientError::invalid_request(&error.to_string())
        }
        ProbeError::NotIdentified { url } | ProbeError::DeadlineExceeded { url } => {
            ClientError::backend(&origin_text(url), &error.to_string(), scrub())
        }
        other => ClientError::backend("", &other.to_string(), scrub()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ca_pem_wraps_each_certificate_at_64_columns() {
        let der = CertificateDer::from(vec![7u8; 100]);
        let pem = String::from_utf8(pem_of(&[der.clone(), der])).expect("utf-8");
        assert_eq!(pem.matches("-----BEGIN CERTIFICATE-----\n").count(), 2);
        assert_eq!(pem.matches("-----END CERTIFICATE-----\n").count(), 2);
        assert!(
            pem.lines()
                .all(|line| line.len() <= 64 || line.starts_with("-----"))
        );
        assert!(pem_of(&[]).is_empty());
    }

    #[test]
    fn a_probe_url_is_shown_as_its_origin_only() {
        let url = Url::parse("http://user@host.test:8080/secret/path?q=1").expect("url");
        assert_eq!(origin_text(&url), "http://host.test:8080");
    }
}
