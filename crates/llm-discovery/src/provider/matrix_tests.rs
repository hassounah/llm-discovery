//! The disambiguation matrix (plan 2.4): every fixture set against every affinity placement, on
//! `FakeTransport`. The wire subset on wiremock lives in `tests/disambiguation_wire.rs`.
//!
//! A fixture set serves only the paths its manifest lists; the fake answers 404 for the rest, as
//! a real server does.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::event::ScanEvent;
use crate::model::{AuthStatus, Confidence};
use crate::pipeline::identify::{IdentifyReport, identify_endpoint};
use crate::pipeline::test_rig::{Rig, target};
use crate::provider::{ProviderId, Providers};
use crate::test_support::fake_transport::Canned;

/// The port that only the placed provider claims.
const PLACED: u16 = 7777;
/// A port no provider claims.
const UNCLAIMED: u16 = 9999;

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

/// One fixture set.
pub(crate) struct Fixture {
    /// `provider/label`, for messages and snapshot names.
    pub(crate) name: String,
    /// The directory the set lives in (`ollama`, `_negative`, ...).
    pub(crate) group: String,
    /// The label within the group.
    pub(crate) label: String,
    manifest: Manifest,
}

impl Fixture {
    fn expected_provider(&self) -> Option<ProviderId> {
        match self.manifest.expected_provider.as_str() {
            "none" => None,
            other => other.parse().ok(),
        }
    }

    fn expected_confidence(&self) -> Confidence {
        match self.manifest.expected_confidence.as_str() {
            "Confirmed" => Confidence::Confirmed,
            "Probable" => Confidence::Probable,
            "PortGuess" => Confidence::PortGuess,
            _ => Confidence::Unidentified,
        }
    }

    /// The set answers with a challenge instead of data.
    fn needs_auth(&self) -> bool {
        self.label == "auth-required"
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// Every fixture set, in a stable order.
pub(crate) fn load() -> Vec<Fixture> {
    let mut groups: Vec<_> = fs::read_dir(root())
        .expect("fixtures directory")
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .collect();
    groups.sort_by_key(fs::DirEntry::file_name);
    let mut out = Vec::new();
    for group in groups {
        let mut labels: Vec<_> = fs::read_dir(group.path())
            .expect("group directory")
            .filter_map(Result::ok)
            .filter(|e| e.path().is_dir())
            .collect();
        labels.sort_by_key(fs::DirEntry::file_name);
        for label in labels {
            let path = label.path().join("manifest.json");
            let text = fs::read_to_string(&path).expect("manifest");
            let manifest: Manifest = serde_json::from_str(&text).expect("manifest parses");
            let group = group.file_name().to_string_lossy().into_owned();
            let label = label.file_name().to_string_lossy().into_owned();
            out.push(Fixture {
                name: format!("{group}/{label}"),
                group,
                label,
                manifest,
            });
        }
    }
    out
}

/// Serves the fixture's GET entries on `port`.
pub(crate) fn install(rig: &Rig, port: u16, fixture: &Fixture) {
    for entry in fixture
        .manifest
        .entries
        .iter()
        .filter(|e| e.method == "GET")
    {
        let json = entry
            .headers
            .content_type
            .as_deref()
            .is_some_and(|c| c.contains("json"));
        let mut canned = match serde_json::from_str(&entry.body) {
            Ok(value) if json => Canned::json(entry.status, value),
            _ => Canned::text(entry.status, entry.body.clone()),
        };
        for (name, value) in [
            ("server", &entry.headers.server),
            ("content-type", &entry.headers.content_type),
            ("www-authenticate", &entry.headers.www_authenticate),
        ] {
            if let Some(value) = value {
                canned = canned.header(name, value);
            }
        }
        rig.get(port, &entry.path, canned);
    }
}

/// Where a fixture is served.
#[derive(Debug, Clone)]
pub(crate) enum Placement {
    /// Only this provider claims the port.
    Affine(ProviderId),
    /// No provider claims the port.
    Unclaimed,
}

impl Placement {
    pub(crate) fn port(&self) -> u16 {
        match self {
            Self::Affine(_) => PLACED,
            Self::Unclaimed => UNCLAIMED,
        }
    }

    fn label(&self) -> String {
        match self {
            Self::Affine(id) => format!("affine:{id}"),
            Self::Unclaimed => "unclaimed".to_owned(),
        }
    }
}

/// Every placement: each built-in provider in turn, then an unclaimed port.
pub(crate) fn placements() -> Vec<Placement> {
    let mut out: Vec<Placement> = ProviderId::builtin_ids()
        .iter()
        .filter(|id| **id != ProviderId::OPENAI_COMPATIBLE)
        .map(|id| Placement::Affine(id.clone()))
        .collect();
    out.push(Placement::Unclaimed);
    out
}

/// What identification said about one fixture at one placement.
#[derive(Debug)]
pub(crate) struct Observed {
    pub(crate) provider: Option<ProviderId>,
    pub(crate) confidence: Confidence,
    pub(crate) ambiguous: bool,
    pub(crate) auth: AuthStatus,
    pub(crate) rule: Option<String>,
    pub(crate) ended: Option<String>,
    pub(crate) report: IdentifyReport,
}

/// Identifies `fixture` at `placement` with the built-in providers.
pub(crate) async fn run(fixture: &Fixture, placement: &Placement) -> Observed {
    let mut rig = Rig::new();
    rig.providers = match placement {
        Placement::Affine(id) => Providers::builtin()
            .set_ports(id.clone(), [PLACED])
            .expect("a built-in id"),
        Placement::Unclaimed => Providers::builtin(),
    };
    install(&rig, placement.port(), fixture);
    let report = identify_endpoint(&rig.env(), &target(placement.port()), rig.host_ctx()).await;
    match &report.result {
        Ok(found) => {
            let ident = &found.endpoint.identification;
            Observed {
                provider: found.endpoint.provider.clone(),
                confidence: ident.confidence,
                ambiguous: ident.ambiguous,
                auth: found.endpoint.auth,
                rule: ident.rule.clone(),
                ended: None,
                report,
            }
        }
        Err(ended) => Observed {
            provider: None,
            confidence: Confidence::Unidentified,
            ambiguous: false,
            auth: AuthStatus::Unknown,
            rule: None,
            ended: Some(format!("{ended:?}")),
            report,
        },
    }
}

fn describe(o: &Observed) -> String {
    format!(
        "{}/{:?}{}/{:?}{}{}",
        o.provider.as_ref().map_or("none", ProviderId::as_str),
        o.confidence,
        if o.ambiguous { "+ambiguous" } else { "" },
        o.auth,
        o.rule
            .as_deref()
            .map(|r| format!("/{r}"))
            .unwrap_or_default(),
        o.ended
            .as_deref()
            .map(|e| format!(" ended={e}"))
            .unwrap_or_default(),
    )
}

/// The sets whose emulation guard is Blocked by the challenge, so the match is ambiguous.
const BLOCKED_GUARD: [&str; 2] = ["koboldcpp/auth-required", "llama_cpp/auth-required"];

/// A set that only ever answers with a challenge.
fn challenge_only(f: &Fixture) -> bool {
    (f.needs_auth()
        && matches!(
            f.expected_confidence(),
            Confidence::PortGuess | Confidence::Unidentified
        ))
        || f.name == "_negative/impostor-401"
}

/// Why `o` is wrong for `fixture` at `placement`, or `None` when it is right.
///
/// * A set with data is identified as its provider whatever port it is on, with the manifest's
///   confidence, and nothing is ambiguous: a trap must not be fooled by affinity.
/// * A set that only challenges can never be identified, because every request is blocked. On an
///   affine port it is a `PortGuess` for that port's provider (and for the set's own provider
///   when that is the one placed); elsewhere there is nothing to guess.
/// * A `_negative` set is never Confirmed or Probable as a real provider.
fn verdict(fixture: &Fixture, placement: &Placement, o: &Observed) -> Option<String> {
    let placed = match placement {
        Placement::Affine(id) => Some(id),
        Placement::Unclaimed => None,
    };
    let expected = fixture.expected_provider();
    let mut why = Vec::new();
    let real = matches!(o.confidence, Confidence::Confirmed | Confidence::Probable);

    if challenge_only(fixture) {
        if real {
            why.push("a challenge-only set must not be identified".to_owned());
        }
        if o.provider.is_some() && o.provider.as_ref() != placed {
            why.push("a port guess may only name the placed provider".to_owned());
        }
        if o.ended.is_none() && o.auth != AuthStatus::Required {
            why.push("auth must be Required".to_owned());
        }
        if expected.is_some()
            && expected.as_ref() == placed
            && (o.provider != expected || o.confidence != Confidence::PortGuess)
        {
            why.push("at its own port the set is a PortGuess".to_owned());
        }
    } else if let Some(expected) = &expected {
        if o.provider.as_ref() != Some(expected) {
            why.push(format!("provider should be {expected}"));
        }
        if o.confidence != fixture.expected_confidence() {
            why.push(format!(
                "confidence should be {:?}",
                fixture.expected_confidence()
            ));
        }
        // TabbyAPI guards both: its `/v1/models` rule is Blocked by the 401, so the match
        // stands as Probable and ambiguous (TRD 3.6.4).
        let guard_blocked = BLOCKED_GUARD.contains(&fixture.name.as_str());
        if o.ambiguous != guard_blocked {
            why.push(format!("ambiguous should be {guard_blocked}"));
        }
        if fixture.needs_auth() && o.auth != AuthStatus::Required {
            why.push("auth must be Required".to_owned());
        }
    } else if real || o.provider.as_ref().is_some_and(|p| Some(p) != placed) {
        why.push("a negative set must identify as nothing".to_owned());
    }
    (!why.is_empty()).then(|| why.join("; "))
}

#[tokio::test]
async fn disambiguation_matrix_matches_the_manifests_at_every_placement() {
    let fixtures = load();
    let mut cells = 0;
    let mut failures = Vec::new();
    for fixture in &fixtures {
        for placement in placements() {
            let o = run(fixture, &placement).await;
            cells += 1;
            if let Some(why) = verdict(fixture, &placement, &o) {
                failures.push(format!(
                    "{} @ {}: {why} (got {})",
                    fixture.name,
                    placement.label(),
                    describe(&o)
                ));
            }
        }
    }
    assert!(cells >= 46 * 12, "{cells}");
    assert!(
        failures.is_empty(),
        "{} of {cells} cells:\n{}",
        failures.len(),
        failures.join("\n")
    );
    let synthetic = fixtures.iter().filter(|f| f.manifest.synthetic).count();
    println!("synthetic fixtures: {synthetic}/{}", fixtures.len());
}

#[test]
fn disambiguation_every_provider_has_a_default_and_auth_set() {
    let fixtures = load();
    for id in ProviderId::builtin_ids() {
        if *id == ProviderId::OPENAI_COMPATIBLE {
            continue;
        }
        let has = |label: &str| {
            fixtures
                .iter()
                .any(|f| f.group == id.as_str() && f.label == label)
        };
        assert!(has("auth-required") && has("auth-ok"), "{id}");
    }
}

/// The native placement of a fixture: its own provider's port, else an unclaimed port.
pub(crate) fn native(fixture: &Fixture) -> Placement {
    match fixture.expected_provider() {
        Some(id) if id != ProviderId::OPENAI_COMPATIBLE => Placement::Affine(id),
        _ => Placement::Unclaimed,
    }
}

#[tokio::test]
async fn disambiguation_snapshot_per_fixture() {
    for fixture in load() {
        let placement = native(&fixture);
        let o = run(&fixture, &placement).await;
        let mut text = format!(
            "{} @ {}\n{}\n",
            fixture.name,
            placement.label(),
            describe(&o)
        );
        if let Ok(found) = &o.report.result {
            writeln!(text, "base_url: {}", found.endpoint.base_url).unwrap();
            writeln!(text, "version: {:?}", found.endpoint.version).unwrap();
            for card in &found.models {
                writeln!(text, "model: {} [{:?}]", card.id, card.load_state).unwrap();
            }
        }
        for event in &o.report.events {
            if let ScanEvent::Warning(w) = event {
                writeln!(text, "warning: {w:?}").unwrap();
            }
        }
        insta::assert_snapshot!(fixture.name.replace('/', "__"), text);
    }
}

/// Every string in `value` that holds a control or format character.
fn dirty_strings(value: &serde_json::Value, out: &mut Vec<String>) {
    use serde_json::Value;
    match value {
        Value::String(s) => {
            if s.chars()
                .any(|c| c.is_control() || crate::sanitize::is_cf(c))
            {
                out.push(s.clone());
            }
        }
        Value::Array(items) => items.iter().for_each(|v| dirty_strings(v, out)),
        Value::Object(map) => map.values().for_each(|v| dirty_strings(v, out)),
        _ => {}
    }
}

#[tokio::test]
async fn disambiguation_hostile_strings_never_reach_the_output() {
    let fixture = load()
        .into_iter()
        .find(|f| f.name == "_negative/hostile-strings")
        .expect("the hostile set");
    let o = run(&fixture, &Placement::Unclaimed).await;
    let found = o.report.result.as_ref().expect("an endpoint");
    assert!(!found.models.is_empty());

    let mut dirty = Vec::new();
    dirty_strings(&serde_json::to_value(&found.endpoint).unwrap(), &mut dirty);
    dirty_strings(&serde_json::to_value(&found.models).unwrap(), &mut dirty);
    dirty_strings(&serde_json::to_value(&o.report.events).unwrap(), &mut dirty);
    for event in &o.report.events {
        dirty.extend(
            // `Debug` escapes control characters, so check the serialized text's raw strings
            // above and the escaped form here: neither may hold a raw character.
            format!("{event:?}")
                .chars()
                .filter(|c| c.is_control() || crate::sanitize::is_cf(*c))
                .map(String::from),
        );
    }
    assert!(dirty.is_empty(), "{dirty:?}");
    // The hostile ids were dropped, not shown cleaned: only `good:latest` survives.
    assert_eq!(
        found
            .models
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>(),
        ["good:latest"]
    );
}

#[tokio::test]
async fn disambiguation_blocked_or_unknown_guards_are_ambiguous() {
    // Ollama's own port, every guard blocked by a challenge.
    let rig = Rig::new();
    rig.ollama(11434);
    rig.get(11434, "/.well-known/serviceinfo", Canned::status(401));
    rig.get(11434, "/api/extra/version", Canned::status(403));
    let report = identify_endpoint(&rig.env(), &target(11434), rig.host_ctx()).await;
    let found = report.result.expect("an endpoint");
    assert!(found.endpoint.identification.ambiguous);
    assert!(!found.endpoint.identification.alternatives.is_empty());
    assert_eq!(found.endpoint.provider, Some(ProviderId::OLLAMA));

    // The same set with the guards answering 404 is not ambiguous.
    let rig = Rig::new();
    rig.ollama(11434);
    let report = identify_endpoint(&rig.env(), &target(11434), rig.host_ctx()).await;
    let found = report.result.expect("an endpoint");
    assert!(!found.endpoint.identification.ambiguous);
    assert!(found.endpoint.identification.alternatives.is_empty());
}
