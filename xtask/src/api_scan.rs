//! `cargo xtask api-scan`: fails when a public item exposes a foreign type outside the allow-list.
//!
//! It builds rustdoc JSON for a published crate on a pinned nightly, then walks every publicly
//! reachable item and checks the crate of each type it mentions. The allow-list keeps third-party
//! 0.x types out of the public API (TRD 3.3.2). Each [`Scope`] (`llm-discovery`, the client
//! `llm-discovery-client` and the agent crate `llm-discovery-agent-core`) has its own passes, canaries
//! and allow-list (D36). The facade `llm-discovery-agent` is not scanned: it only re-exports `-core`, and
//! its `tests/paths.rs` covers its paths.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

/// The nightly used for rustdoc JSON. Pinned so the JSON format does not drift under us.
pub const PINNED_NIGHTLY: &str = "nightly-2026-11-20";

/// The rustdoc JSON `format_version` of [`PINNED_NIGHTLY`]. Bump it with the nightly, after checking
/// that the walk below still reads the new shape.
const EXPECTED_FORMAT_VERSION: u64 = 61;

/// Whether `run` scans the client crate. It was off until step 2.1c gave the client a public surface (B-M9).
const SCAN_CLIENT: bool = true;

/// Whether `run` scans `llm-discovery-agent-core`. It was off until the vocabulary of step 2.1 gave it the
/// canary items; the MP3 review commit turned it on.
const SCAN_AGENT: bool = true;

/// Public items of `llm-discovery` that must appear in the rustdoc JSON. If none of the usual ones
/// is seen the document was not read correctly, and an empty result would mean nothing.
const CORE_CANARIES: &[&str] = &[
    "Scanner",
    "ScanOptions",
    "Targets",
    "Credentials",
    "ScanEvent",
];

/// The same, for `llm-discovery-client`.
const CLIENT_CANARIES: &[&str] = &[
    "ChatClient",
    "ChatRequest",
    "ClientError",
    "ApiKey",
    "Message",
];

/// The same, for `llm-discovery-agent-core`.
const AGENT_CANARIES: &[&str] = &[
    "Agent",
    "AgentRun",
    "AgentEvent",
    "RunOutcome",
    "HistoryStore",
    "Skill",
    "OriginLimits",
];

/// Crates whose types are always allowed.
const ALLOWED_CRATES: &[&str] = &["std", "core", "alloc"];

/// Individual foreign types that are allowed: (crate, type name).
const ALLOWED_TYPES: &[(&str, &str)] = &[
    ("url", "Url"),
    ("ipnet", "IpNet"),
    ("futures_core", "Stream"),
    // serde's own traits are how every serializable public type is expressed; serde is 1.x.
    ("serde", "Serialize"),
    ("serde", "Deserialize"),
    ("serde", "Serializer"),
    ("serde", "Deserializer"),
    ("serde_core", "Serialize"),
    ("serde_core", "Deserialize"),
    ("serde_core", "Serializer"),
    ("serde_core", "Deserializer"),
];

/// Allowed only when the `unstable-provider-dsl` feature is enabled (the DSL is outside the semver
/// promise).
const ALLOWED_WITH_DSL: &[(&str, &str)] = &[("serde_json", "Value")];

/// Allowed in every client pass, on top of [`ALLOWED_TYPES`]. `DeserializeOwned` is the bound of the
/// `structured` call.
const CLIENT_ALLOWED_TYPES: &[(&str, &str)] = &[
    ("serde_json", "Value"),
    ("serde_json", "Map"),
    ("serde", "DeserializeOwned"),
    ("serde_core", "DeserializeOwned"),
];

/// Allowed only in the client's `schemars` pass: the bound, the crate re-export (path `["schemars"]`) and
/// the `JsonSchema` derive macro that the re-exported crate carries.
const CLIENT_ALLOWED_WITH_SCHEMARS: &[(&str, &str)] = &[
    ("schemars", "JsonSchema"),
    ("schemars", "schemars"),
    ("schemars_derive", "JsonSchema"),
];

/// Whole crates the client may expose: its own core crate.
const CLIENT_ALLOWED_CRATES: &[&str] = &["llm_discovery"];

/// Whole crates the agent crate may expose: the core and the client, whose types it re-exports. Tokio,
/// `rustix`, `crc32fast` and rig are in no list, so a public item that mentions one fails the scan.
const AGENT_ALLOWED_CRATES: &[&str] = &["llm_discovery", "llm_discovery_client"];

/// Which published crate a scan covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// `llm-discovery`.
    Core,
    /// `llm-discovery-client`.
    Client,
    /// `llm-discovery-agent-core`, the crate that holds the agent code (D113).
    Agent,
}

impl Scope {
    fn package(self) -> &'static str {
        match self {
            Self::Core => "llm-discovery",
            Self::Client => "llm-discovery-client",
            Self::Agent => "llm-discovery-agent-core",
        }
    }

    fn json_file(self) -> &'static str {
        match self {
            Self::Core => "target/doc/llm_discovery.json",
            Self::Client => "target/doc/llm_discovery_client.json",
            Self::Agent => "target/doc/llm_discovery_agent_core.json",
        }
    }

    fn canaries(self) -> &'static [&'static str] {
        match self {
            Self::Core => CORE_CANARIES,
            Self::Client => CLIENT_CANARIES,
            Self::Agent => AGENT_CANARIES,
        }
    }

    fn passes(self) -> &'static [Pass] {
        match self {
            Self::Core => &[Pass::Default, Pass::AllFeatures],
            Self::Client => &[Pass::Default, Pass::Blocking, Pass::Schemars],
            Self::Agent => &[
                Pass::Default,
                Pass::NoDefault,
                Pass::Blocking,
                Pass::Schemars,
                Pass::AllFeatures,
            ],
        }
    }

    /// Whether a type `(crate, name)` is allowed in `pass`.
    fn allows(self, key: (&str, &str), pass: Pass) -> bool {
        if ALLOWED_CRATES.contains(&key.0) || ALLOWED_TYPES.contains(&key) {
            return true;
        }
        match self {
            Self::Core => pass == Pass::AllFeatures && ALLOWED_WITH_DSL.contains(&key),
            Self::Client => {
                CLIENT_ALLOWED_CRATES.contains(&key.0)
                    || CLIENT_ALLOWED_TYPES.contains(&key)
                    || (pass == Pass::Schemars && CLIENT_ALLOWED_WITH_SCHEMARS.contains(&key))
            }
            Self::Agent => {
                AGENT_ALLOWED_CRATES.contains(&key.0)
                    || CLIENT_ALLOWED_TYPES.contains(&key)
                    || (matches!(pass, Pass::Schemars | Pass::AllFeatures)
                        && CLIENT_ALLOWED_WITH_SCHEMARS.contains(&key))
            }
        }
    }
}

/// Which feature set a pass of the scan covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pass {
    /// Default features: no foreign type beyond the allow-list.
    Default,
    /// All features (core): `serde_json::Value` is additionally allowed.
    AllFeatures,
    /// The agent crate with `--no-default-features`.
    NoDefault,
    /// The client or the agent crate with `--features blocking`.
    Blocking,
    /// The client or the agent crate with `--features schemars`: the `JsonSchema` bound is additionally
    /// allowed.
    Schemars,
}

impl Pass {
    fn cargo_args(self) -> &'static [&'static str] {
        match self {
            Self::Default => &[],
            Self::NoDefault => &["--no-default-features"],
            Self::AllFeatures => &["--all-features"],
            Self::Blocking => &["--features", "blocking"],
            Self::Schemars => &["--features", "schemars"],
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::NoDefault => "no-default",
            Self::AllFeatures => "all-features",
            Self::Blocking => "blocking",
            Self::Schemars => "schemars",
        }
    }
}

/// A public item that exposes a foreign type outside the allow-list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Violation {
    /// The exposing item's name.
    pub item: String,
    /// The foreign type's full path.
    pub foreign: String,
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "`{}` exposes foreign type `{}`", self.item, self.foreign)
    }
}

/// Builds the rustdoc JSON and checks it. Returns the violations found.
///
/// # Errors
///
/// Returns a message when rustdoc fails or its output cannot be read.
pub fn run(workspace_root: &Path) -> Result<Vec<Violation>, String> {
    let mut scopes = vec![Scope::Core];
    if SCAN_CLIENT {
        scopes.push(Scope::Client);
    }
    if SCAN_AGENT {
        scopes.push(Scope::Agent);
    }
    let mut all = Vec::new();
    for scope in scopes {
        for &pass in scope.passes() {
            println!("api-scan: {} [{}]", scope.package(), pass.name());
            all.extend(run_pass(workspace_root, scope, pass)?);
        }
    }
    all.sort();
    all.dedup();
    Ok(all)
}

fn run_pass(workspace_root: &Path, scope: Scope, pass: Pass) -> Result<Vec<Violation>, String> {
    let status = Command::new("cargo")
        .current_dir(workspace_root)
        .arg(format!("+{PINNED_NIGHTLY}"))
        .args(["rustdoc", "-p", scope.package(), "--locked"])
        .args(pass.cargo_args())
        .arg("--")
        .args(["-Z", "unstable-options", "--output-format", "json"])
        .status()
        .map_err(|e| format!("failed to run cargo rustdoc: {e}"))?;
    if !status.success() {
        return Err(format!(
            "cargo rustdoc failed on {PINNED_NIGHTLY}; install it with `rustup toolchain install {PINNED_NIGHTLY} --profile minimal`"
        ));
    }
    let json_path = workspace_root.join(scope.json_file());
    let text = fs::read_to_string(&json_path)
        .map_err(|e| format!("failed to read {}: {e}", json_path.display()))?;
    let doc: Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid rustdoc JSON: {e}"))?;
    check_doc(&doc, scope, pass)
}

/// Checks that a parsed rustdoc JSON document looks like the one this scan understands, then scans
/// it. Fails closed: a document that has the wrong format version, lacks `index`, `paths` or
/// `external_crates`, shows none of the crate's well-known public types, or has no type reference
/// that resolves is an error, never "clean". Otherwise a bumped nightly that changes the JSON
/// shape would make every item be skipped and the scan pass while a foreign type is exposed.
///
/// # Errors
///
/// Returns a message saying what was missing.
pub fn check_doc(doc: &Value, scope: Scope, pass: Pass) -> Result<Vec<Violation>, String> {
    let version = doc.get("format_version").and_then(Value::as_u64);
    if version != Some(EXPECTED_FORMAT_VERSION) {
        return Err(format!(
            "rustdoc JSON format_version is {}, expected {EXPECTED_FORMAT_VERSION} (the format of \
             {PINNED_NIGHTLY}); update the scan with the nightly",
            version.map_or_else(|| "missing".to_owned(), |v| v.to_string())
        ));
    }
    let Some(index) = doc.get("index").and_then(Value::as_object) else {
        return Err("rustdoc JSON has no `index` object".to_owned());
    };
    for key in ["paths", "external_crates"] {
        if !doc.get(key).is_some_and(Value::is_object) {
            return Err(format!("rustdoc JSON has no `{key}` object"));
        }
    }
    let public: BTreeSet<&str> = index
        .values()
        .filter(|item| {
            item.get("crate_id").and_then(Value::as_u64) == Some(0)
                && item.get("visibility").and_then(Value::as_str) == Some("public")
        })
        .filter_map(|item| item.get("name").and_then(Value::as_str))
        .collect();
    if public.is_empty() {
        return Err("rustdoc JSON lists no public item of the crate".to_owned());
    }
    let missing: Vec<&str> = scope
        .canaries()
        .iter()
        .copied()
        .filter(|name| !public.contains(name))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "rustdoc JSON does not list the public items {}; if they were renamed, update CANARIES, \
             otherwise the JSON shape changed",
            missing.join(", ")
        ));
    }
    let refs = surface_refs(index);
    let paths = doc.get("paths").and_then(Value::as_object);
    let resolved = refs
        .iter()
        .filter(|(_, id)| paths.is_some_and(|p| p.contains_key(id)))
        .count();
    if resolved == 0 {
        return Err(format!(
            "none of the {} type references on the public surface resolves in `paths`",
            refs.len()
        ));
    }
    Ok(scan_doc(doc, scope, pass))
}

/// Scans a document that `check_doc` accepted.
fn scan_doc(doc: &Value, scope: Scope, pass: Pass) -> Vec<Violation> {
    let Some(index) = doc.get("index").and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut violations = BTreeSet::new();
    for (item_name, ref_id) in surface_refs(index) {
        if let Some(foreign) = foreign_path(doc, &ref_id, scope, pass) {
            violations.insert(Violation {
                item: item_name,
                foreign,
            });
        }
    }
    violations.into_iter().collect()
}

/// Every (exposing item name, referenced type id) pair on the public surface.
///
/// The surface is: public items (their whole `inner`), enum variants of public enums and their
/// fields, public re-exports (`pub use`), and trait impls for public local types (the trait's
/// generic arguments and the impl's items).
fn surface_refs(index: &serde_json::Map<String, Value>) -> Vec<(String, String)> {
    let mut refs = Vec::new();
    let mut whole: BTreeSet<String> = BTreeSet::new();
    for (id, item) in index {
        if item.get("crate_id").and_then(Value::as_u64) != Some(0) {
            continue;
        }
        let Some(inner) = item.get("inner").and_then(Value::as_object) else {
            continue;
        };
        let is_public = item.get("visibility").and_then(Value::as_str) == Some("public");
        let name = item_name(item);
        if let Some(use_item) = inner.get("use") {
            if is_public && let Some(target) = use_item.get("id").and_then(id_string) {
                refs.push((name, target));
            }
            continue;
        }
        if let Some(impl_item) = inner.get("impl") {
            impl_surface(index, impl_item, &mut refs, &mut whole);
            continue;
        }
        if inner.contains_key("module") || !is_public {
            continue;
        }
        whole.insert(id.clone());
        let variants = inner
            .get("enum")
            .and_then(|e| e.get("variants"))
            .and_then(Value::as_array);
        for variant_id in variants.into_iter().flatten().filter_map(id_string) {
            whole.extend(variant_field_ids(index, &variant_id));
            whole.insert(variant_id);
        }
    }
    for id in whole {
        let Some(item) = index.get(&id) else { continue };
        let name = item_name(item);
        let mut found = Vec::new();
        if let Some(inner) = item.get("inner") {
            collect_refs(inner, &mut found);
        }
        refs.extend(found.into_iter().map(|r| (name.clone(), r)));
    }
    refs
}

fn item_name(item: &Value) -> String {
    item.get("name")
        .and_then(Value::as_str)
        .unwrap_or("<unnamed>")
        .to_owned()
}

/// Adds the surface of one impl block: only trait impls (inherent methods are public items on
/// their own) of non-blanket, non-synthetic impls for public local types.
fn impl_surface(
    index: &serde_json::Map<String, Value>,
    impl_item: &Value,
    refs: &mut Vec<(String, String)>,
    whole: &mut BTreeSet<String>,
) {
    let synthetic = impl_item
        .get("is_synthetic")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let blanket = impl_item.get("blanket_impl").is_some_and(|b| !b.is_null());
    let Some(trait_ref) = impl_item.get("trait").filter(|t| !t.is_null()) else {
        return;
    };
    if synthetic || blanket {
        return;
    }
    let Some(target_id) = impl_item
        .get("for")
        .and_then(|f| f.get("resolved_path"))
        .and_then(|p| p.get("id"))
        .and_then(id_string)
    else {
        return;
    };
    let Some(target) = index.get(&target_id) else {
        return;
    };
    if target.get("visibility").and_then(Value::as_str) != Some("public") {
        return;
    }
    let name = format!("{} (trait impl)", item_name(target));
    let mut found = Vec::new();
    if let Some(args) = trait_ref.get("args") {
        collect_refs(args, &mut found);
    }
    refs.extend(found.into_iter().map(|r| (name.clone(), r)));
    whole.extend(
        impl_item
            .get("items")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(id_string),
    );
}

impl Ord for Violation {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (&self.item, &self.foreign).cmp(&(&other.item, &other.foreign))
    }
}

impl PartialOrd for Violation {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn variant_field_ids(index: &serde_json::Map<String, Value>, variant_id: &str) -> Vec<String> {
    let Some(kind) = index
        .get(variant_id)
        .and_then(|v| v.get("inner"))
        .and_then(|i| i.get("variant"))
        .and_then(|v| v.get("kind"))
    else {
        return Vec::new();
    };
    // Plain variants are the string "plain"; tuple variants have `tuple: [id | null]`; struct
    // variants have `struct: { fields: [id] }`.
    let list = kind.get("tuple").and_then(Value::as_array).or_else(|| {
        kind.get("struct")
            .and_then(|s| s.get("fields"))
            .and_then(Value::as_array)
    });
    list.map(|ids| ids.iter().filter_map(id_string).collect())
        .unwrap_or_default()
}

/// Ids appear as JSON numbers in rustdoc JSON, and as string keys in `index`.
fn id_string(v: &Value) -> Option<String> {
    v.as_u64()
        .map(|n| n.to_string())
        .or_else(|| v.as_str().map(str::to_owned))
}

/// Collects the ids of every path reference (`{"path": "...", "id": N}`) under `value`.
fn collect_refs(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            let is_path_ref = map.get("path").is_some_and(Value::is_string);
            if let Some(id) = map.get("id").and_then(id_string).filter(|_| is_path_ref) {
                out.push(id);
            }
            for (key, child) in map {
                // `impls` lists impl block ids, not types.
                if key == "impls" {
                    continue;
                }
                collect_refs(child, out);
            }
        }
        Value::Array(items) => {
            for child in items {
                collect_refs(child, out);
            }
        }
        _ => {}
    }
}

/// Returns the full path of the type behind `id` when it is foreign and not allowed.
fn foreign_path(doc: &Value, id: &str, scope: Scope, pass: Pass) -> Option<String> {
    let entry = doc.get("paths")?.get(id)?;
    let crate_id = entry.get("crate_id")?.as_u64()?;
    if crate_id == 0 {
        return None;
    }
    let crate_name = doc
        .get("external_crates")?
        .get(crate_id.to_string())?
        .get("name")?
        .as_str()?;
    let segments: Vec<&str> = entry
        .get("path")?
        .as_array()?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let type_name = segments.last().copied().unwrap_or_default();
    let key = (crate_name, type_name);
    if scope.allows(key, pass) {
        return None;
    }
    Some(segments.join("::"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// Scans with default features, the strictest pass.
    fn scan_doc(doc: &Value) -> Vec<Violation> {
        super::scan_doc(doc, Scope::Core, Pass::Default)
    }

    fn doc(items: Value, paths: Value) -> Value {
        json!({
            "index": items,
            "paths": paths,
            "external_crates": {
                "1": {"name": "core"},
                "2": {"name": "url"},
                "3": {"name": "reqwest"},
                "4": {"name": "ipnet"},
                "5": {"name": "serde_json"},
                "6": {"name": "hyper"}
            }
        })
    }

    #[test]
    fn serde_json_value_is_allowed_only_with_the_dsl_feature() {
        let d = doc(
            json!({"10": public_fn("raw", 100)}),
            json!({"100": {"crate_id": 5, "path": ["serde_json", "value", "Value"]}}),
        );
        assert_eq!(scan_doc(&d).len(), 1);
        assert_eq!(super::scan_doc(&d, Scope::Core, Pass::AllFeatures), vec![]);
    }

    #[test]
    fn public_reexport_of_a_foreign_type_is_flagged() {
        let reexport = json!({
            "crate_id": 0,
            "name": "Client",
            "visibility": "public",
            "inner": {"use": {"source": "reqwest::Client", "name": "Client", "id": 100, "is_glob": false}}
        });
        let private_reexport = json!({
            "crate_id": 0,
            "name": "Client",
            "visibility": "default",
            "inner": {"use": {"source": "reqwest::Client", "name": "Client", "id": 100, "is_glob": false}}
        });
        let paths = json!({"100": {"crate_id": 3, "path": ["reqwest", "Client"]}});
        let found = scan_doc(&doc(json!({"10": reexport}), paths.clone()));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].foreign, "reqwest::Client");
        assert_eq!(
            scan_doc(&doc(json!({"10": private_reexport}), paths)),
            vec![]
        );
    }

    #[test]
    fn allow_listed_reexports_pass() {
        let reexport = json!({
            "crate_id": 0,
            "name": "Url",
            "visibility": "public",
            "inner": {"use": {"source": "url::Url", "name": "Url", "id": 100, "is_glob": false}}
        });
        let d = doc(
            json!({"10": reexport}),
            json!({"100": {"crate_id": 2, "path": ["url", "Url"]}}),
        );
        assert_eq!(scan_doc(&d), vec![]);
    }

    fn trait_impl(for_id: u64, trait_arg_id: u64, items: Vec<u64>) -> Value {
        json!({
            "crate_id": 0,
            "name": null,
            "visibility": "default",
            "inner": {"impl": {
                "is_synthetic": false,
                "blanket_impl": null,
                "for": {"resolved_path": {"path": "MyError", "id": for_id}},
                "trait": {"path": "From", "id": 900, "args": {"angle_bracketed": {"args": [
                    {"type": {"resolved_path": {"path": "Error", "id": trait_arg_id}}}
                ]}}},
                "items": items
            }}
        })
    }

    fn public_struct(name: &str) -> Value {
        json!({"crate_id": 0, "name": name, "visibility": "public", "inner": {"struct": {}}})
    }

    #[test]
    fn foreign_type_in_a_trait_impl_argument_is_flagged() {
        // impl From<hyper::Error> for MyError
        let d = doc(
            json!({"10": public_struct("MyError"), "11": trait_impl(10, 100, vec![])}),
            json!({"100": {"crate_id": 6, "path": ["hyper", "error", "Error"]}}),
        );
        let found = scan_doc(&d);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].item, "MyError (trait impl)");
        assert_eq!(found[0].foreign, "hyper::error::Error");
    }

    #[test]
    fn trait_impl_methods_are_scanned_too() {
        let method = json!({
            "crate_id": 0,
            "name": "from",
            "visibility": "default",
            "inner": {"function": {"sig": {"inputs": [["e", {"resolved_path": {"path": "Error", "id": 100}}]]}}}
        });
        let d = doc(
            json!({"10": public_struct("MyError"), "11": trait_impl(10, 1, vec![12]), "12": method}),
            json!({
                "1": {"crate_id": 1, "path": ["core", "fmt", "Error"]},
                "100": {"crate_id": 6, "path": ["hyper", "error", "Error"]}
            }),
        );
        let found = scan_doc(&d);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].item, "from");
    }

    #[test]
    fn impls_for_private_types_and_blanket_impls_are_ignored() {
        let mut private = public_struct("Hidden");
        private["visibility"] = json!("default");
        let mut blanket = trait_impl(10, 100, vec![]);
        blanket["inner"]["impl"]["blanket_impl"] = json!({"generic": "T"});
        let paths = json!({"100": {"crate_id": 6, "path": ["hyper", "error", "Error"]}});
        let d = doc(
            json!({"10": private, "11": trait_impl(10, 100, vec![])}),
            paths.clone(),
        );
        assert_eq!(scan_doc(&d), vec![]);
        let d = doc(
            json!({"10": public_struct("MyError"), "11": blanket}),
            paths,
        );
        assert_eq!(scan_doc(&d), vec![]);
    }

    fn public_fn(name: &str, ref_id: u64) -> Value {
        json!({
            "crate_id": 0,
            "name": name,
            "visibility": "public",
            "inner": {"function": {"sig": {"inputs": [["x", {"resolved_path": {"path": "T", "id": ref_id}}]]}}}
        })
    }

    #[test]
    fn std_and_allow_listed_types_pass() {
        let d = doc(
            json!({"10": public_fn("a", 100), "11": public_fn("b", 101), "12": public_fn("c", 102)}),
            json!({
                "100": {"crate_id": 1, "path": ["core", "option", "Option"]},
                "101": {"crate_id": 2, "path": ["url", "Url"]},
                "102": {"crate_id": 4, "path": ["ipnet", "ipnet", "IpNet"]}
            }),
        );
        assert_eq!(scan_doc(&d), vec![]);
    }

    #[test]
    fn foreign_type_in_public_signature_is_flagged() {
        let d = doc(
            json!({"10": public_fn("get", 100)}),
            json!({"100": {"crate_id": 3, "path": ["reqwest", "Client"]}}),
        );
        let found = scan_doc(&d);
        assert_eq!(
            found,
            vec![Violation {
                item: "get".into(),
                foreign: "reqwest::Client".into()
            }]
        );
        assert_eq!(
            found[0].to_string(),
            "`get` exposes foreign type `reqwest::Client`"
        );
    }

    #[test]
    fn private_items_and_impl_blocks_are_ignored() {
        let mut private = public_fn("hidden", 100);
        private["visibility"] = json!("default");
        let impl_block = json!({
            "crate_id": 0,
            "name": null,
            "visibility": "default",
            "inner": {"impl": {"trait": {"path": "Serialize", "id": 100}}}
        });
        let d = doc(
            json!({"10": private, "11": impl_block}),
            json!({"100": {"crate_id": 3, "path": ["reqwest", "Client"]}}),
        );
        assert_eq!(scan_doc(&d), vec![]);
    }

    #[test]
    fn local_types_are_never_foreign() {
        let d = doc(
            json!({"10": public_fn("local", 100)}),
            json!({"100": {"crate_id": 0, "path": ["llm_discovery", "Hint"]}}),
        );
        assert_eq!(scan_doc(&d), vec![]);
    }

    #[test]
    fn enum_variant_fields_are_exposed_even_with_default_visibility() {
        let field = json!({
            "crate_id": 0,
            "name": "0",
            "visibility": "default",
            "inner": {"struct_field": {"resolved_path": {"path": "Client", "id": 100}}}
        });
        let variant = json!({
            "crate_id": 0,
            "name": "Http",
            "visibility": "default",
            "inner": {"variant": {"kind": {"tuple": [21]}}}
        });
        let public_enum = json!({
            "crate_id": 0,
            "name": "E",
            "visibility": "public",
            "inner": {"enum": {"variants": [20], "impls": [1]}}
        });
        let d = doc(
            json!({"10": public_enum, "20": variant, "21": field}),
            json!({"100": {"crate_id": 3, "path": ["reqwest", "Client"]}}),
        );
        let found = scan_doc(&d);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].item, "0");
    }

    /// A document `check_doc` accepts: the format version, every canary as a public item, and one
    /// public function whose parameter resolves to `reqwest::Client` (so it has one violation).
    fn checkable_doc() -> Value {
        let mut index = serde_json::Map::new();
        for (i, name) in Scope::Core.canaries().iter().enumerate() {
            index.insert((i + 1).to_string(), public_struct(name));
        }
        index.insert("10".into(), public_fn("get", 100));
        let mut d = doc(
            Value::Object(index),
            json!({"100": {"crate_id": 3, "path": ["reqwest", "Client"]}}),
        );
        d["format_version"] = json!(EXPECTED_FORMAT_VERSION);
        d
    }

    #[test]
    fn a_complete_document_is_checked_and_scanned() {
        let found = check_doc(&checkable_doc(), Scope::Core, Pass::Default).expect("accepted");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].foreign, "reqwest::Client");
    }

    /// PR #18 review M12: a document the scan cannot read is an error, never "clean".
    #[test]
    fn a_document_without_an_index_is_an_error() {
        let mut d = checkable_doc();
        d.as_object_mut().expect("object").remove("index");
        let err = check_doc(&d, Scope::Core, Pass::Default).expect_err("no index");
        assert!(err.contains("index"), "{err}");
        let err = check_doc(&json!({}), Scope::Core, Pass::Default).expect_err("empty document");
        assert!(err.contains("format_version"), "{err}");
    }

    #[test]
    fn a_document_without_paths_or_external_crates_is_an_error() {
        for key in ["paths", "external_crates"] {
            let mut d = checkable_doc();
            d.as_object_mut().expect("object").remove(key);
            let err = check_doc(&d, Scope::Core, Pass::Default).expect_err(key);
            assert!(err.contains(key), "{err}");
        }
    }

    #[test]
    fn another_format_version_is_an_error() {
        for version in [json!(EXPECTED_FORMAT_VERSION + 1), json!("61"), Value::Null] {
            let mut d = checkable_doc();
            d["format_version"] = version;
            let err = check_doc(&d, Scope::Core, Pass::Default).expect_err("version");
            assert!(err.contains("format_version"), "{err}");
        }
    }

    #[test]
    fn a_document_with_no_public_items_is_an_error() {
        let mut d = checkable_doc();
        d["index"] = json!({});
        let err = check_doc(&d, Scope::Core, Pass::Default).expect_err("nothing public");
        assert!(err.contains("no public item"), "{err}");
    }

    #[test]
    fn a_missing_canary_is_an_error() {
        let mut d = checkable_doc();
        d["index"].as_object_mut().expect("index").remove("1");
        let err = check_doc(&d, Scope::Core, Pass::Default).expect_err("canary");
        assert!(err.contains("Scanner"), "{err}");
    }

    #[test]
    fn references_that_do_not_resolve_are_an_error() {
        let mut d = checkable_doc();
        d["paths"] = json!({});
        let err = check_doc(&d, Scope::Core, Pass::Default).expect_err("unresolved");
        assert!(err.contains("resolves"), "{err}");
    }

    fn client_scan(items: Value, paths: Value, pass: Pass) -> Vec<Violation> {
        let mut d = doc(items, paths);
        d["external_crates"]["7"] = json!({"name": "rig_core"});
        d["external_crates"]["8"] = json!({"name": "schemars"});
        d["external_crates"]["9"] = json!({"name": "llm_discovery"});
        d["external_crates"]["10"] = json!({"name": "serde"});
        d["external_crates"]["11"] = json!({"name": "serde_core"});
        super::scan_doc(&d, Scope::Client, pass)
    }

    fn public_reexport(id: u64) -> Value {
        json!({
            "crate_id": 0,
            "name": "Reexported",
            "visibility": "public",
            "inner": {"use": {"source": "x", "name": "Reexported", "id": id, "is_glob": false}}
        })
    }

    #[test]
    fn client_flags_a_rig_path_in_a_signature_and_in_a_reexport() {
        let paths = json!({"100": {"crate_id": 7, "path": ["rig_core", "agent", "Agent"]}});
        for pass in Scope::Client.passes() {
            let sig = client_scan(json!({"10": public_fn("go", 100)}), paths.clone(), *pass);
            assert_eq!(sig.len(), 1, "{pass:?}");
            assert_eq!(sig[0].foreign, "rig_core::agent::Agent");
            let re = client_scan(json!({"10": public_reexport(100)}), paths.clone(), *pass);
            assert_eq!(re.len(), 1, "{pass:?}");
        }
    }

    #[test]
    fn client_schemars_is_allowed_only_in_the_schemars_pass() {
        let paths = json!({
            "100": {"crate_id": 8, "path": ["schemars", "JsonSchema"]},
            "101": {"crate_id": 8, "path": ["schemars"]}
        });
        for (item, id) in [(public_fn("a", 100), 100), (public_reexport(101), 101)] {
            let items = json!({"10": item});
            for pass in [Pass::Default, Pass::Blocking] {
                assert_eq!(
                    client_scan(items.clone(), paths.clone(), pass).len(),
                    1,
                    "{id} {pass:?}"
                );
            }
            assert_eq!(
                client_scan(items, paths.clone(), Pass::Schemars),
                vec![],
                "{id}"
            );
        }
    }

    #[test]
    fn client_allows_its_documented_foreign_types() {
        let paths = json!({
            "100": {"crate_id": 10, "path": ["serde", "de", "DeserializeOwned"]},
            "101": {"crate_id": 11, "path": ["serde_core", "de", "DeserializeOwned"]},
            "102": {"crate_id": 5, "path": ["serde_json", "value", "Value"]},
            "103": {"crate_id": 5, "path": ["serde_json", "map", "Map"]},
            "104": {"crate_id": 2, "path": ["url", "Url"]},
            "105": {"crate_id": 9, "path": ["llm_discovery", "DiscoveredModel"]}
        });
        for id in 100..=105 {
            let found = client_scan(
                json!({"10": public_fn("f", id)}),
                paths.clone(),
                Pass::Default,
            );
            assert_eq!(found, vec![], "{id}");
        }
    }

    #[test]
    fn the_core_scope_does_not_get_the_client_allowances() {
        let d = doc(
            json!({"10": public_fn("f", 100)}),
            json!({"100": {"crate_id": 5, "path": ["serde_json", "map", "Map"]}}),
        );
        assert_eq!(scan_doc(&d).len(), 1);
    }

    #[test]
    fn each_scope_has_its_own_package_file_canaries_and_passes() {
        assert_eq!(Scope::Client.package(), "llm-discovery-client");
        assert!(
            Scope::Client
                .json_file()
                .ends_with("llm_discovery_client.json")
        );
        assert!(Scope::Client.canaries().contains(&"ChatClient"));
        assert_eq!(Scope::Core.passes(), &[Pass::Default, Pass::AllFeatures]);
        assert_eq!(Scope::Client.passes().len(), 3);
        assert_eq!(Pass::Blocking.cargo_args(), &["--features", "blocking"]);
        assert_eq!(Pass::Schemars.cargo_args(), &["--features", "schemars"]);
    }

    #[test]
    fn client_check_doc_requires_the_client_canaries() {
        let mut d = checkable_doc();
        let err = check_doc(&d, Scope::Client, Pass::Default).expect_err("core canaries only");
        assert!(err.contains("ChatClient"), "{err}");
        let index = d["index"].as_object_mut().unwrap();
        for (i, name) in Scope::Client.canaries().iter().enumerate() {
            index.insert((50 + i).to_string(), public_struct(name));
        }
        assert!(check_doc(&d, Scope::Client, Pass::Default).is_ok());
    }

    fn agent_scan(items: Value, paths: Value, pass: Pass) -> Vec<Violation> {
        let mut d = doc(items, paths);
        d["external_crates"]["7"] = json!({"name": "tokio"});
        d["external_crates"]["8"] = json!({"name": "schemars"});
        d["external_crates"]["9"] = json!({"name": "llm_discovery"});
        d["external_crates"]["10"] = json!({"name": "llm_discovery_client"});
        d["external_crates"]["11"] = json!({"name": "rustix"});
        d["external_crates"]["12"] = json!({"name": "crc32fast"});
        d["external_crates"]["13"] = json!({"name": "rig_core"});
        d["external_crates"]["14"] = json!({"name": "futures_core"});
        super::scan_doc(&d, Scope::Agent, pass)
    }

    #[test]
    fn the_agent_scope_has_five_named_passes_and_the_no_default_flag() {
        assert_eq!(Scope::Agent.package(), "llm-discovery-agent-core");
        assert!(
            Scope::Agent
                .json_file()
                .ends_with("llm_discovery_agent_core.json")
        );
        assert_eq!(
            Scope::Agent.passes(),
            &[
                Pass::Default,
                Pass::NoDefault,
                Pass::Blocking,
                Pass::Schemars,
                Pass::AllFeatures
            ]
        );
        let names: Vec<&str> = Scope::Agent.passes().iter().map(|p| p.name()).collect();
        assert_eq!(
            names,
            [
                "default",
                "no-default",
                "blocking",
                "schemars",
                "all-features"
            ]
        );
        assert_eq!(Pass::NoDefault.cargo_args(), &["--no-default-features"]);
        for name in [
            "Agent",
            "AgentRun",
            "AgentEvent",
            "RunOutcome",
            "HistoryStore",
            "Skill",
            "OriginLimits",
        ] {
            assert!(Scope::Agent.canaries().contains(&name), "{name}");
        }
    }

    #[test]
    fn a_planted_tokio_type_in_an_agent_signature_fails_every_pass() {
        let paths = json!({
            "100": {"crate_id": 7, "path": ["tokio", "sync", "Semaphore"]},
            "101": {"crate_id": 7, "path": ["tokio", "task", "JoinHandle"]}
        });
        for pass in Scope::Agent.passes() {
            for id in [100, 101] {
                let sig = agent_scan(json!({"10": public_fn("go", id)}), paths.clone(), *pass);
                assert_eq!(sig.len(), 1, "{pass:?} {id}");
                assert!(sig[0].foreign.starts_with("tokio::"), "{sig:?}");
                let re = agent_scan(json!({"10": public_reexport(id)}), paths.clone(), *pass);
                assert_eq!(re.len(), 1, "{pass:?} {id}");
            }
        }
    }

    #[test]
    fn rustix_crc32fast_and_rig_never_appear_in_an_agent_signature() {
        let paths = json!({
            "100": {"crate_id": 11, "path": ["rustix", "fd", "OwnedFd"]},
            "101": {"crate_id": 12, "path": ["crc32fast", "Hasher"]},
            "102": {"crate_id": 13, "path": ["rig_core", "agent", "Agent"]}
        });
        for pass in Scope::Agent.passes() {
            for id in [100, 101, 102] {
                let sig = agent_scan(json!({"10": public_fn("go", id)}), paths.clone(), *pass);
                assert_eq!(sig.len(), 1, "{pass:?} {id}");
            }
        }
    }

    #[test]
    fn the_agent_scope_allows_its_documented_foreign_types() {
        let paths = json!({
            "100": {"crate_id": 9, "path": ["llm_discovery", "CancelToken"]},
            "101": {"crate_id": 10, "path": ["llm_discovery_client", "ChatModel"]},
            "102": {"crate_id": 5, "path": ["serde_json", "value", "Value"]},
            "103": {"crate_id": 5, "path": ["serde_json", "map", "Map"]},
            "104": {"crate_id": 14, "path": ["futures_core", "stream", "Stream"]},
            "105": {"crate_id": 2, "path": ["url", "Url"]}
        });
        for pass in Scope::Agent.passes() {
            for id in 100..=105 {
                let found = agent_scan(json!({"10": public_fn("f", id)}), paths.clone(), *pass);
                assert_eq!(found, vec![], "{pass:?} {id}");
            }
        }
    }

    #[test]
    fn agent_schemars_is_allowed_only_in_the_schemars_and_all_features_passes() {
        let paths = json!({
            "100": {"crate_id": 8, "path": ["schemars", "JsonSchema"]},
            "101": {"crate_id": 8, "path": ["schemars"]}
        });
        for (item, id) in [(public_fn("a", 100), 100), (public_reexport(101), 101)] {
            let items = json!({"10": item});
            for pass in [Pass::Default, Pass::NoDefault, Pass::Blocking] {
                assert_eq!(
                    agent_scan(items.clone(), paths.clone(), pass).len(),
                    1,
                    "{id} {pass:?}"
                );
            }
            for pass in [Pass::Schemars, Pass::AllFeatures] {
                assert_eq!(
                    agent_scan(items.clone(), paths.clone(), pass),
                    vec![],
                    "{id} {pass:?}"
                );
            }
        }
    }

    #[test]
    fn the_core_and_client_scopes_do_not_allow_the_client_crate_the_agent_scope_does() {
        let mut d = doc(
            json!({"10": public_fn("f", 100)}),
            json!({"100": {"crate_id": 10, "path": ["llm_discovery_client", "ChatModel"]}}),
        );
        d["external_crates"]["10"] = json!({"name": "llm_discovery_client"});
        assert_eq!(super::scan_doc(&d, Scope::Core, Pass::Default).len(), 1);
        assert_eq!(super::scan_doc(&d, Scope::Client, Pass::Default).len(), 1);
        assert_eq!(super::scan_doc(&d, Scope::Agent, Pass::Default), vec![]);
    }

    #[test]
    fn agent_check_doc_requires_the_agent_canaries() {
        let mut d = checkable_doc();
        let err = check_doc(&d, Scope::Agent, Pass::Default).expect_err("core canaries only");
        assert!(err.contains("AgentRun"), "{err}");
        let index = d["index"].as_object_mut().unwrap();
        for (i, name) in Scope::Agent.canaries().iter().enumerate() {
            index.insert((50 + i).to_string(), public_struct(name));
        }
        assert!(check_doc(&d, Scope::Agent, Pass::NoDefault).is_ok());
    }
}
