//! The endpoint client: one server, one transport, one request origin.
//!
//! An [`EndpointClient`] is bound to the request origin of an endpoint (`base_url` for Ollama native,
//! `openai_base_url` for the OpenAI-compatible wire). It lists the server's models, probes it with
//! the core's full identification, and makes chat and embedding clients that share its transport.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use llm_discovery::{
    ConnectTimeout, Credential, Credentials, DiscoveredEndpoint, DiscoveredModel, HostMatcher,
    Limits, ModelCard, ProbeError, ProbeReport, Providers, ScanOptions, probe_with,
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
        let origin = target.origin_url.clone();
        let mut info = ModelInfo::new(String::new());
        info.provider.clone_from(&target.provider);
        info.origin = Some(origin.clone());
        info.protocol = Some(target.protocol);
        let backend: Arc<dyn Backend> = Arc::new(RigBackend::new(
            target.clone(),
            transport.clone(),
            key.clone(),
            options.backend_logs,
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
    /// Pagination is followed only on the same origin and the same path (only the query may change). An
    /// id that fails the core's id rule (empty, over 512 bytes, hidden or invisible characters) is
    /// dropped, and so is a repeated id. The records carry this client's endpoint. The whole listing is
    /// bounded: 4 MiB of body, 16 pages and 10 000 ids.
    ///
    /// # Errors
    ///
    /// The transport and server errors of any call: [`ClientError::Connect`], [`ClientError::Tls`],
    /// [`ClientError::Unauthorized`], [`ClientError::Status`], [`ClientError::Decode`] and the like, and
    /// [`ClientError::TooLarge`] past the bounds above.
    pub async fn list_models(&self) -> Result<Vec<DiscoveredModel>, ClientError> {
        let ids = self.backend.list_models().await?;
        let listed = ids.len();
        let mut seen = HashSet::new();
        let models: Vec<DiscoveredModel> = ids
            .iter()
            .filter(|id| seen.insert(id.as_str()))
            .filter_map(|id| ModelCard::new_checked(id))
            .map(|card| DiscoveredModel::new(self.endpoint.clone(), card))
            .collect();
        // D31: counts only, never an id.
        tracing::debug!(
            operation = "list_models",
            origin = %self.origin,
            listed,
            kept = models.len(),
            "dropped {} ids that were repeated or failed the id rule",
            listed - models.len()
        );
        Ok(models)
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
    /// `chat_model` would, so its protocol and dialect are its own.
    ///
    /// Only the **request origin** is compared with this client's. A record on the same origin but with
    /// another path or protocol (an Ollama record on `/api` and one on `/v1`, say) is accepted and talks
    /// its own wire; the API key still goes only to the bound origin.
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
            self.options.backend_logs,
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
        builder = builder
            .send_credentials_over_unverified_tls(self.options.send_key_over_unverified_tls)
            .connect_timeout(ConnectTimeout::Fixed(
                self.options
                    .connect_timeout
                    .clamp(CORE_CONNECT.0, CORE_CONNECT.1),
            ));
        if let Some(each) = self.options.request_timeout {
            // The core times each request and the whole stage; the deadline never undercuts the timeout.
            let each = each.clamp(CORE_REQUEST.0, CORE_REQUEST.1);
            builder = builder
                .identify_timeout(each)
                .enrich_timeout(each)
                .identify_deadline(each.max(CORE_IDENTIFY_DEADLINE))
                .enrich_deadline(each.max(CORE_ENRICH_DEADLINE));
        }
        // The probe reads no more than the client's cap and no more than the core's 4 MiB, except that the
        // core needs at least 64 KiB per body to fingerprint a server (its identify cap may not exceed the
        // body cap), so a smaller client cap is raised to that floor for `probe_models` only.
        let body_cap = self
            .options
            .max_response_bytes
            .clamp(CORE_MIN_BODY_BYTES, CORE_BODY_BYTES);
        builder = builder.limits(
            Limits::default()
                .user_agent(self.options.user_agent.as_str())
                .max_response_bytes(body_cap),
        );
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
        builder.build().map_err(|e| {
            ClientError::invalid_request(
                &Scrubber::new(self.key.as_ref()).clean(&e.to_string(), OPTIONS_ERROR_BYTES),
            )
        })
    }
}

/// The core's valid range for a connect timeout (50 ms to 30 s).
const CORE_CONNECT: (Duration, Duration) = (Duration::from_millis(50), Duration::from_secs(30));
/// The core's valid range for a per-request timeout (100 ms to 120 s).
const CORE_REQUEST: (Duration, Duration) = (Duration::from_millis(100), Duration::from_secs(120));
/// The core's default whole-Identify deadline.
const CORE_IDENTIFY_DEADLINE: Duration = Duration::from_secs(10);
/// The core's default whole-Enrich deadline.
const CORE_ENRICH_DEADLINE: Duration = Duration::from_secs(60);
/// The core's default cap for model-list and enrich bodies (4 MiB).
const CORE_BODY_BYTES: usize = 4 * 1024 * 1024;
/// The core's identify-body cap (64 KiB), which the body cap may not undercut.
const CORE_MIN_BODY_BYTES: usize = 64 * 1024;
/// The longest options error text shown.
const OPTIONS_ERROR_BYTES: usize = 512;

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
        ProbeError::InvalidUrl { .. } | ProbeError::Options(_) => ClientError::invalid_request(
            &Scrubber::new(key).clean(&error.to_string(), OPTIONS_ERROR_BYTES),
        ),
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

    fn scan_with(options: &ClientOptions) -> ScanOptions {
        let endpoint = DiscoveredEndpoint::new(&Url::parse("http://127.0.0.1:8080").expect("url"))
            .expect("endpoint")
            .with_provider(llm_discovery::ProviderId::OLLAMA);
        let client = crate::endpoint_client_with(&endpoint, None, options).expect("a client");
        client
            .scan_options(&Url::parse("http://127.0.0.1:8080").expect("url"))
            .expect("scan options")
    }

    #[test]
    fn the_probe_gets_the_clients_settings() {
        let options = ClientOptions::builder()
            .user_agent("forwarded-agent/2")
            .connect_timeout(Duration::from_secs(3))
            .request_timeout(Some(Duration::from_secs(7)))
            .max_response_bytes(256 * 1024)
            .build()
            .expect("options");
        let scan = scan_with(&options);
        assert_eq!(scan.user_agent(), "forwarded-agent/2");
        assert_eq!(
            scan.connect_timeout(),
            ConnectTimeout::Fixed(Duration::from_secs(3))
        );
        assert_eq!(scan.identify_timeout(), Duration::from_secs(7));
        assert_eq!(scan.enrich_timeout(), Duration::from_secs(7));
        assert!(
            format!("{:?}", scan.limits()).contains("max_response_bytes: 262144"),
            "{:?}",
            scan.limits()
        );
        assert!(!scan.send_credentials_over_unverified_tls());
        assert!(!scan.accept_invalid_certs());
    }

    #[test]
    fn the_unverified_tls_settings_are_forwarded() {
        let options = ClientOptions::builder()
            .accept_invalid_certs(true)
            .send_key_over_unverified_tls(true)
            .build()
            .expect("options");
        let scan = scan_with(&options);
        assert!(scan.accept_invalid_certs());
        assert!(scan.send_credentials_over_unverified_tls());
    }

    #[test]
    fn settings_outside_the_cores_ranges_are_clamped_for_the_probe() {
        let options = ClientOptions::builder()
            .connect_timeout(Duration::from_millis(1))
            .request_timeout(Some(Duration::from_millis(1)))
            .max_response_bytes(1024)
            .build()
            .expect("options");
        let scan = scan_with(&options);
        assert_eq!(
            scan.connect_timeout(),
            ConnectTimeout::Fixed(CORE_CONNECT.0)
        );
        assert_eq!(scan.identify_timeout(), CORE_REQUEST.0);
        assert!(
            format!("{:?}", scan.limits()).contains("max_response_bytes: 65536"),
            "{:?}",
            scan.limits()
        );
    }
}
