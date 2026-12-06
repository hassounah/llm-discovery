//! `probe(url)`: Identify and Enrich on one origin (TRD 3.3, "probe forms").
//!
//! [`probe_url`] parses the URL, applies the address-class guard (a hostname is resolved and only
//! its in-scope addresses are ever connected to), runs Identify and Enrich with the scan's own
//! deadlines and budgets, and maps what happened to a [`ProbeReport`] or a [`ProbeError`]. It takes
//! its transport and resolver from the caller, so the same logic runs on `FakeTransport` and on the
//! real transport.

use std::net::IpAddr;
use std::sync::Arc;

use url::{Host, Url};

use super::enrich::enrich_endpoint;
use super::fetcher::Failure;
use super::identify::{Ended, Env, Target, identify_endpoint, origin_url};
use super::stage::{EndpointCtx, HostCtx};
use crate::capability::Capability;
use crate::credentials::HintKind;
use crate::error::{ProbeError, UnreachableKind};
use crate::event::{ScanEvent, ScanWarning};
use crate::http::transport::{ConnectKind, Scheme};
use crate::model::{AuthStatus, Confidence, DiscoveredModel, Source, TlsStatus};
use crate::outcome::ProbeReport;
use crate::sanitize::sanitize_capped;
use crate::target::resolve::{Resolve, resolve_all};
use crate::target::scope::is_in_scope;
use crate::target::{HostRef, redact_userinfo};

#[cfg(test)]
mod tests;

/// A probe URL after parsing.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ParsedProbe {
    /// The host: an IP literal or a name to resolve.
    pub(crate) host: Host<String>,
    /// The port.
    pub(crate) port: u16,
    /// The scheme, when the caller gave one. It disables the https fallback.
    pub(crate) scheme: Option<Scheme>,
    /// The path that was ignored, when there was one.
    pub(crate) stripped_path: Option<String>,
}

fn invalid(input: &str, reason: &'static str) -> ProbeError {
    ProbeError::InvalidUrl {
        input: redact_userinfo(input),
        reason,
    }
}

/// Parses `http(s)://host[:port][/path]` or `host:port`.
pub(crate) fn parse_probe_url(input: &str) -> Result<ParsedProbe, ProbeError> {
    let text = input.trim();
    if text.is_empty() {
        return Err(invalid(input, "the URL is empty"));
    }
    let has_scheme = text.contains("://");
    let url = if has_scheme {
        Url::parse(text)
    } else {
        Url::parse(&format!("http://{text}"))
    }
    .map_err(|_| invalid(input, "not a valid URL"))?;

    if !matches!(url.scheme(), "http" | "https") {
        return Err(invalid(input, "only http and https URLs can be probed"));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(invalid(
            input,
            "a URL with a user name or password is not accepted; pass credentials with ScanOptions::builder().credentials(..) and call probe_with",
        ));
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(invalid(
            input,
            "a probe URL cannot have a query or a fragment",
        ));
    }
    let Some(host) = url.host() else {
        return Err(invalid(input, "the URL has no host"));
    };
    if !has_scheme && !has_explicit_port(text) {
        return Err(invalid(
            input,
            "missing port: use host:port or http(s)://host",
        ));
    }
    let Some(port) = url.port_or_known_default() else {
        return Err(invalid(input, "the URL has no port"));
    };
    let stripped_path = match url.path() {
        "" | "/" => None,
        path if has_scheme => Some(path.to_owned()),
        _ => {
            return Err(invalid(
                input,
                "host:port cannot have a path; use http(s)://",
            ));
        }
    };
    Ok(ParsedProbe {
        host: host.to_owned(),
        port,
        scheme: has_scheme.then(|| match url.scheme() {
            "https" => Scheme::Https,
            _ => Scheme::Http,
        }),
        stripped_path,
    })
}

/// Whether a scheme-less `host:port` names a port, including the default ones the URL parser
/// elides (`host:80`).
fn has_explicit_port(text: &str) -> bool {
    let authority = text.split(['/', '?', '#']).next().unwrap_or(text);
    let authority = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    match authority.strip_prefix('[') {
        Some(rest) => rest.split_once("]:").is_some(),
        None => authority
            .rsplit_once(':')
            .is_some_and(|(_, p)| !p.is_empty()),
    }
}

/// Resolves the host, drops every address the guard refuses, and builds the target.
async fn scope<R: Resolve>(
    env: &Env<'_>,
    resolver: &R,
    parsed: &ParsedProbe,
    url: &Url,
) -> Result<Target, ProbeError> {
    let allow_public = env.options.allow_public_targets;
    let (hostname, candidates): (Option<String>, Vec<IpAddr>) = match &parsed.host {
        Host::Ipv4(ip) => (None, vec![IpAddr::V4(*ip)]),
        Host::Ipv6(ip) => (None, vec![IpAddr::V6(*ip)]),
        Host::Domain(name) => {
            let mut resolved = resolve_all(resolver, std::slice::from_ref(name)).await;
            let addresses = match resolved.pop().map(|r| r.result) {
                Some(Ok(ips)) => ips,
                Some(Err(reason)) => {
                    return Err(ProbeError::Unreachable {
                        url: url.clone(),
                        kind: UnreachableKind::DnsFailed,
                        source: Some(reason.into()),
                    });
                }
                None => Vec::new(),
            };
            (Some(name.clone()), addresses)
        }
    };
    let pin: Vec<IpAddr> = candidates
        .into_iter()
        .filter(|ip| is_in_scope(*ip, allow_public))
        .collect();
    let Some(first) = pin.first().copied() else {
        return Err(ProbeError::OutOfScope { url: url.clone() });
    };
    Ok(Target {
        host: HostRef {
            ip: first,
            hostname,
        },
        port: parsed.port,
        pin,
        scheme: parsed.scheme,
        provider_hint: None,
        hint_kind: HintKind::None,
        source: Source::Probe,
        // A probe URL is in scope for credentials by definition; the address guard above still ran.
        in_scope: true,
        out_of_target: false,
    })
}

fn unreachable_kind(env: &Env<'_>, failure: &Failure) -> UnreachableKind {
    let waited = u32::try_from(env.options.identify_timeout.as_millis()).unwrap_or(u32::MAX);
    match failure {
        Failure::Connect(ConnectKind::Unreachable) => UnreachableKind::NoRoute,
        Failure::Connect(ConnectKind::TimedOut) | Failure::Timeout => {
            UnreachableKind::TimedOut { after_ms: waited }
        }
        _ => UnreachableKind::Refused,
    }
}

/// The error for a client that could not be built, as a probe sees it. A bad URL is reported in
/// preference, so the caller fixes the input first. TLS setup is the only part of the client that
/// can fail, so it is reported as a TLS error for the probed origin.
pub(crate) fn client_error(input: &str, cause: &crate::error::ScanError) -> ProbeError {
    // `ScanError::HttpClient` already says "failed to initialise the HTTP/TLS client"; the probe
    // error says its own version of that, so only the underlying reason is carried over.
    let detail = match cause {
        crate::error::ScanError::HttpClient(inner) => inner.to_string(),
        other => other.to_string(),
    };
    let parsed = match parse_probe_url(input) {
        Ok(parsed) => parsed,
        Err(e) => return e,
    };
    let scheme = if parsed.scheme == Some(Scheme::Https) {
        "https"
    } else {
        "http"
    };
    let host = match &parsed.host {
        Host::Ipv6(ip) => format!("[{ip}]"),
        other => other.to_string(),
    };
    match Url::parse(&format!("{scheme}://{host}:{}/", parsed.port)) {
        Ok(url) => ProbeError::Tls {
            url,
            reason: sanitize_capped(
                &format!("the TLS client could not be set up: {detail}"),
                200,
            )
            .into_owned(),
        },
        Err(_) => invalid(input, "not a valid URL"),
    }
}

/// Probes one endpoint.
///
/// # Errors
///
/// Returns the [`ProbeError`] that says why the endpoint could not be probed.
pub(crate) async fn probe_url<R: Resolve>(
    env: &Env<'_>,
    resolver: &R,
    input: &str,
) -> Result<ProbeReport, ProbeError> {
    if env.cancel.is_cancelled() {
        return Err(ProbeError::Cancelled);
    }
    let parsed = parse_probe_url(input)?;
    let probed = {
        let scheme = if parsed.scheme == Some(Scheme::Https) {
            "https"
        } else {
            "http"
        };
        let host = match &parsed.host {
            Host::Ipv6(ip) => format!("[{ip}]"),
            other => other.to_string(),
        };
        Url::parse(&format!("{scheme}://{host}:{}/", parsed.port))
            .map_err(|_| invalid(input, "not a valid URL"))?
    };
    let target = scope(env, resolver, &parsed, &probed).await?;

    let host = Arc::new(HostCtx::new(env.options.per_host_concurrency));
    let identified = identify_endpoint(env, &target, Arc::clone(&host)).await;
    let mut events = identified.events;
    let found = match identified.result {
        Ok(found) => found,
        Err(Ended::NoResponse(failure)) => {
            return Err(ProbeError::Unreachable {
                url: probed,
                kind: unreachable_kind(env, &failure),
                source: None,
            });
        }
        Err(Ended::NotIdentified | Ended::Suppressed(_)) => {
            return Err(ProbeError::NotIdentified { url: probed });
        }
        Err(Ended::Deadline) => return Err(ProbeError::DeadlineExceeded { url: probed }),
        Err(Ended::Cancelled) => return Err(ProbeError::Cancelled),
    };

    let url = origin_url(&found.origin).unwrap_or(probed);
    match (&found.endpoint.tls, found.endpoint.auth) {
        (TlsStatus::Failed { reason }, _) => {
            return Err(ProbeError::Tls {
                url,
                reason: reason.clone(),
            });
        }
        (_, AuthStatus::Required) if found.models.is_empty() => {
            return Err(ProbeError::AuthRequired {
                url,
                provider_guess: found.endpoint.provider.clone(),
            });
        }
        (_, AuthStatus::Rejected) => return Err(ProbeError::CredentialsRejected { url }),
        _ => {}
    }
    if found.endpoint.identification.confidence == Confidence::Unidentified {
        return Err(ProbeError::NotIdentified { url });
    }

    let mut ctx = EndpointCtx {
        origin: found.origin,
        endpoint: found.endpoint,
        models: found.models,
        host,
        credential: found.credential,
    };
    if env.options.capabilities.contains(Capability::Enrich) {
        let report = enrich_endpoint(env, &ctx).await;
        ctx.models = report.models;
        events.extend(report.events);
    }
    if env.cancel.is_cancelled() {
        return Err(ProbeError::Cancelled);
    }

    let mut warnings: Vec<ScanWarning> = Vec::new();
    if let Some(path) = parsed.stripped_path {
        warnings.push(
            ScanWarning::EndpointError {
                url: ctx.endpoint.base_url.clone(),
                stage: Capability::Identify,
                message: format!("the path {path} was ignored: probes work on origins"),
            }
            .sanitized(),
        );
    }
    warnings.extend(events.into_iter().filter_map(|e| match e {
        ScanEvent::Warning(w) => Some(w),
        _ => None,
    }));
    let models = ctx
        .models
        .into_iter()
        .map(|card| DiscoveredModel {
            schema_version: 1,
            endpoint: ctx.endpoint.clone(),
            card,
        })
        .collect();
    Ok(ProbeReport {
        endpoint: ctx.endpoint,
        models,
        warnings,
    })
}
