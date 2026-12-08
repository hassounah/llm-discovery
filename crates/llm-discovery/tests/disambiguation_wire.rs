//! The wire subset of the disambiguation matrix (plan step 2.4).
//!
//! Every fixture set is served by a raw loopback server, one server per set, and identified
//! through the public `probe_with` over the real HTTP client. A set whose manifest names a
//! built-in provider is probed at its native affinity (that provider's default port is moved to
//! the server's port); every set is also probed on an unclaimed port. The full placement matrix
//! runs in-crate on `FakeTransport`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing)]

mod support;

use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use llm_discovery::{
    Confidence, ProbeError, ProbeReport, ProviderId, Providers, ScanOptions, probe_with,
};
use support::{Behaviour, RawServer, http_response};

#[derive(Debug, Deserialize)]
struct Headers {
    #[serde(default)]
    server: Option<String>,
    #[serde(default, rename = "content-type")]
    content_type: Option<String>,
    #[serde(default, rename = "www-authenticate")]
    www_authenticate: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Entry {
    method: String,
    path: String,
    status: u16,
    headers: Headers,
    body: String,
}

#[derive(Debug, Deserialize)]
struct Manifest {
    expected_provider: String,
    expected_confidence: String,
    synthetic: bool,
    entries: Vec<Entry>,
}

struct Fixture {
    name: String,
    label: String,
    manifest: Manifest,
}

impl Fixture {
    fn provider(&self) -> Option<ProviderId> {
        match self.manifest.expected_provider.as_str() {
            "none" => None,
            other => Some(other.parse().unwrap()),
        }
    }

    fn confidence(&self) -> Confidence {
        match self.manifest.expected_confidence.as_str() {
            "Confirmed" => Confidence::Confirmed,
            "Probable" => Confidence::Probable,
            "PortGuess" => Confidence::PortGuess,
            _ => Confidence::Unidentified,
        }
    }

    fn challenge_only(&self) -> bool {
        (self.label == "auth-required"
            && matches!(
                self.confidence(),
                Confidence::PortGuess | Confidence::Unidentified
            ))
            || self.name == "_negative/impostor-401"
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn load() -> Vec<Fixture> {
    let mut out = Vec::new();
    let mut groups: Vec<_> = fs::read_dir(root()).unwrap().map(Result::unwrap).collect();
    groups.sort_by_key(fs::DirEntry::file_name);
    for group in groups.iter().filter(|g| g.path().is_dir()) {
        let mut labels: Vec<_> = fs::read_dir(group.path())
            .unwrap()
            .map(Result::unwrap)
            .collect();
        labels.sort_by_key(fs::DirEntry::file_name);
        for label in labels.iter().filter(|l| l.path().is_dir()) {
            let text = fs::read_to_string(label.path().join("manifest.json")).unwrap();
            let group = group.file_name().to_string_lossy().into_owned();
            let label = label.file_name().to_string_lossy().into_owned();
            out.push(Fixture {
                name: format!("{group}/{label}"),
                label,
                manifest: serde_json::from_str(&text).unwrap(),
            });
        }
    }
    out
}

/// A server that answers the set's GET entries and 404s everything else.
async fn serve(fixture: &Fixture) -> RawServer {
    let mut routes: Vec<(String, Vec<u8>)> = Vec::new();
    for entry in fixture
        .manifest
        .entries
        .iter()
        .filter(|e| e.method == "GET")
    {
        if routes.iter().any(|(p, _)| p == &entry.path) {
            continue;
        }
        let mut headers: Vec<(&str, &str)> = Vec::new();
        if let Some(v) = &entry.headers.server {
            headers.push(("server", v));
        }
        if let Some(v) = &entry.headers.content_type {
            headers.push(("content-type", v));
        }
        if let Some(v) = &entry.headers.www_authenticate {
            headers.push(("www-authenticate", v));
        }
        let status = format!("{} Fixture", entry.status);
        routes.push((
            entry.path.clone(),
            http_response(&status, &headers, entry.body.as_bytes()),
        ));
    }
    RawServer::start(Behaviour::Routes(routes)).await
}

/// What a probe made of a fixture, reduced to what the manifests state.
#[derive(Debug)]
enum Seen {
    Endpoint {
        provider: Option<ProviderId>,
        confidence: Confidence,
        ambiguous: bool,
    },
    AuthRequired(Option<ProviderId>),
    Nothing,
}

fn reduce(result: Result<ProbeReport, ProbeError>) -> Seen {
    match result {
        Ok(report) => Seen::Endpoint {
            provider: report.endpoint.provider,
            confidence: report.endpoint.identification.confidence,
            ambiguous: report.endpoint.identification.ambiguous,
        },
        Err(ProbeError::AuthRequired { provider_guess, .. }) => Seen::AuthRequired(provider_guess),
        Err(ProbeError::NotIdentified { .. }) => Seen::Nothing,
        Err(other) => panic!("unexpected probe error: {other}"),
    }
}

/// The sets whose emulation guard is Blocked by the challenge.
const BLOCKED_GUARD: [&str; 2] = ["koboldcpp/auth-required", "llama_cpp/auth-required"];

/// Why `seen` is wrong for `fixture`, or `None`.
fn verdict(fixture: &Fixture, native: bool, seen: &Seen) -> Option<String> {
    let expected = fixture.provider();
    match (fixture.challenge_only(), seen) {
        // A set that only challenges is never identified; at its own port it is a port guess.
        (true, Seen::AuthRequired(guess)) => {
            if native && guess != &expected {
                return Some(format!("port guess should be {expected:?}, got {guess:?}"));
            }
            if !native && guess.is_some() {
                return Some(format!("no port guess expected, got {guess:?}"));
            }
            None
        }
        (true, Seen::Nothing) if !native => None,
        (true, other) => Some(format!("a challenge-only set gave {other:?}")),
        // A negative set identifies as nothing.
        (false, Seen::Nothing | Seen::AuthRequired(None)) if expected.is_none() => None,
        (false, other) if expected.is_none() => Some(format!("a negative set gave {other:?}")),
        // Data behind a challenge: the endpoint is known but no model could be listed.
        (false, Seen::AuthRequired(guess)) if fixture.label == "auth-required" => {
            (guess != &expected).then(|| format!("guess should be {expected:?}, got {guess:?}"))
        }
        (
            false,
            Seen::Endpoint {
                provider,
                confidence,
                ambiguous,
            },
        ) => {
            let want_ambiguous = BLOCKED_GUARD.contains(&fixture.name.as_str());
            let mut why = Vec::new();
            if provider != &expected {
                why.push(format!("provider should be {expected:?}"));
            }
            if *confidence != fixture.confidence() {
                why.push(format!("confidence should be {:?}", fixture.confidence()));
            }
            if *ambiguous != want_ambiguous {
                why.push(format!("ambiguous should be {want_ambiguous}"));
            }
            (!why.is_empty()).then(|| why.join("; "))
        }
        (false, other) => Some(format!("gave {other:?}")),
    }
}

#[tokio::test]
async fn every_fixture_identifies_over_the_wire_as_its_manifest_says() {
    let fixtures = load();
    let mut failures = Vec::new();
    let mut probes = 0;
    for fixture in &fixtures {
        let server = serve(fixture).await;
        let url = format!("127.0.0.1:{}", server.addr.port());

        // Unclaimed: no provider claims the server's port.
        let unclaimed =
            reduce(probe_with(&url, &Providers::builtin(), &ScanOptions::default()).await);
        probes += 1;
        if let Some(why) = verdict(fixture, false, &unclaimed) {
            failures.push(format!("{} @ unclaimed: {why}", fixture.name));
        }

        // Native: the set's own provider claims the port (only for a built-in provider).
        if let Some(id) = fixture
            .provider()
            .filter(|id| *id != ProviderId::OPENAI_COMPATIBLE)
        {
            let providers = Providers::builtin()
                .set_ports(id, [server.addr.port()])
                .unwrap();
            let native = reduce(probe_with(&url, &providers, &ScanOptions::default()).await);
            probes += 1;
            if let Some(why) = verdict(fixture, true, &native) {
                failures.push(format!("{} @ native: {why}", fixture.name));
            }
        }
    }
    assert!(probes >= fixtures.len() * 2 - 6, "{probes}");
    assert!(
        failures.is_empty(),
        "{} of {probes} probes:\n{}",
        failures.len(),
        failures.join("\n")
    );
    let synthetic = fixtures.iter().filter(|f| f.manifest.synthetic).count();
    println!("synthetic fixtures: {synthetic}/{}", fixtures.len());
}

#[tokio::test]
async fn every_negative_set_is_nothing_or_openai_compatible_over_the_wire() {
    for fixture in load().iter().filter(|f| f.name.starts_with("_negative/")) {
        let server = serve(fixture).await;
        let url = format!("127.0.0.1:{}", server.addr.port());
        let result = probe_with(&url, &Providers::builtin(), &ScanOptions::default()).await;
        match result {
            Err(ProbeError::NotIdentified { .. } | ProbeError::AuthRequired { .. }) => {}
            Ok(report) => {
                // Only a set that really serves `/v1/models` may be identified, and then only as
                // the generic fallback or (hostile-strings) the Ollama it imitates.
                let id = report.endpoint.provider.unwrap();
                assert!(
                    fixture.name == "_negative/hostile-strings" && id == ProviderId::OLLAMA
                        || id == ProviderId::OPENAI_COMPATIBLE,
                    "{}: {id}",
                    fixture.name
                );
            }
            Err(other) => panic!("{}: {other}", fixture.name),
        }
    }
}
