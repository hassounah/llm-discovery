//! TLS for the transport (D30): an explicit ring `ClientConfig` with three trust modes.
//!
//! This duplicates `llm-discovery`'s `http/tls.rs` on purpose, because the two crates version
//! independently (K11). **Keep the two in step**; a parity test feeds the same rcgen chains to both.
//! The core's copy carries the matching comment.

use std::error::Error as StdError;
use std::io;
use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, ring};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, Error, RootCertStore, SignatureScheme};
use rustls_platform_verifier::Verifier;

use crate::options::ClientOptions;

/// How the client verifies server certificates.
#[derive(Clone, Debug)]
pub(crate) enum TrustMode {
    /// System roots through the platform verifier. Used when no custom CA is given.
    Platform,
    /// `webpki-roots` plus custom CAs; identical on every OS.
    WebpkiPlusCustom(Vec<CertificateDer<'static>>),
    /// Accept any certificate but still verify handshake signatures.
    AcceptInvalid,
}

impl TrustMode {
    /// The mode the options ask for: `accept_invalid_certs` wins, then a custom CA, then the platform.
    pub(crate) fn of(options: &ClientOptions) -> Self {
        if options.accept_invalid_certs {
            Self::AcceptInvalid
        } else if options.ca.is_empty() {
            Self::Platform
        } else {
            Self::WebpkiPlusCustom(options.ca.clone())
        }
    }
}

/// The ring provider, passed explicitly.
///
/// `ring::default_provider` is deprecated since rustls 0.23.48 (no post-quantum key exchange). The
/// decision (Gate 0) is ring only, no aws-lc, so the deprecation is allowed at this one call.
#[allow(deprecated)]
pub(crate) fn provider() -> Arc<CryptoProvider> {
    Arc::new(ring::default_provider())
}

/// Builds the client config for `mode`. HTTP/1.1 only.
///
/// # Errors
///
/// A rustls error from building the verifier or adding a root.
pub(crate) fn build(mode: &TrustMode) -> Result<ClientConfig, Error> {
    let provider = provider();
    let builder = ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()?;
    let mut config = match mode {
        TrustMode::Platform => builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(Verifier::new(provider)?))
            .with_no_client_auth(),
        TrustMode::WebpkiPlusCustom(custom) => {
            let mut store = RootCertStore::empty();
            store.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            for c in custom {
                store.add(c.clone())?;
            }
            builder.with_root_certificates(store).with_no_client_auth()
        }
        TrustMode::AcceptInvalid => builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(AcceptAny(provider)))
            .with_no_client_auth(),
    };
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(config)
}

/// Accepts any certificate chain, but still validates handshake signatures with the provider's
/// algorithms.
#[derive(Debug)]
struct AcceptAny(Arc<CryptoProvider>);

impl ServerCertVerifier for AcceptAny {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

/// The rustls error in an error's source chain, if any, as text. Descends into `io::Error`
/// payloads, which `source()` skips.
pub(crate) fn tls_failure(e: &(dyn StdError + 'static)) -> Option<String> {
    let mut cur = Some(e);
    while let Some(x) = cur {
        if let Some(tls) = x.downcast_ref::<Error>() {
            return Some(tls.to_string());
        }
        if let Some(inner) = x
            .downcast_ref::<io::Error>()
            .and_then(io::Error::get_ref)
            .and_then(|inner| tls_failure(inner as &(dyn StdError + 'static)))
        {
            return Some(inner);
        }
        cur = x.source();
    }
    None
}
