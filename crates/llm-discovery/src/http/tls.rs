//! Explicit ring `ClientConfig` builders (TRD 3.6.7, "TLS configuration").
//!
//! The library builds the `rustls::ClientConfig` itself with the ring provider passed explicitly, and
//! never installs a process-global default provider.

// The client crate keeps a duplicate of this module in `llm-discovery-client`'s `transport/tls.rs` (K11).
// Keep the two in step.
use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{CryptoProvider, ring};
#[cfg(test)]
use rustls::pki_types::pem::{self, PemObject};
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, Error, RootCertStore, SignatureScheme};
use rustls_platform_verifier::Verifier;

/// How the client verifies server certificates.
#[derive(Clone, Debug)]
pub(crate) enum TrustMode {
    /// System roots through the platform verifier. Used when no custom CA is given.
    Platform,
    /// Platform verifier plus injected extra roots. Test only: it records what each OS supports.
    #[cfg(test)]
    PlatformWithExtraRoots(Vec<CertificateDer<'static>>),
    /// `webpki-roots` plus custom CAs; identical on every OS.
    WebpkiPlusCustom(Vec<CertificateDer<'static>>),
    /// Accept any certificate but still verify handshake signatures. Results are `Unverified`.
    AcceptInvalid,
}

impl TrustMode {
    /// Whether results obtained with this mode are marked unverified.
    pub(crate) fn is_unverified(&self) -> bool {
        matches!(self, Self::AcceptInvalid)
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

/// Parses every certificate in a PEM blob.
///
/// # Errors
///
/// A PEM syntax error, or a blob with no certificates in it.
#[cfg(test)]
pub(crate) fn parse_pem(blob: &[u8]) -> Result<Vec<CertificateDer<'static>>, pem::Error> {
    let certs = CertificateDer::pem_slice_iter(blob).collect::<Result<Vec<_>, _>>()?;
    if certs.is_empty() {
        return Err(pem::Error::NoItemsFound);
    }
    Ok(certs)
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
        #[cfg(test)]
        TrustMode::PlatformWithExtraRoots(roots) => builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(Verifier::new_with_extra_roots(
                roots.clone(),
                provider,
            )?))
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
