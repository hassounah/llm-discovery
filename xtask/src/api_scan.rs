//! `cargo xtask api-scan`: fails when a public item exposes a foreign type outside the allow-list.
//!
//! It builds rustdoc JSON for `llm-discovery` on a pinned nightly, then walks every publicly
//! reachable item and checks the crate of each type it mentions. The allow-list keeps third-party
//! 0.x types out of the public API (TRD 3.3.2).

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde_json::Value;

/// The nightly used for rustdoc JSON. Pinned so the JSON format does not drift under us.
pub const PINNED_NIGHTLY: &str = "nightly-2026-11-20";

/// Crates whose types are always allowed.
const ALLOWED_CRATES: &[&str] = &["std", "core", "alloc"];

/// Individual foreign types that are allowed: (crate, type name).
const ALLOWED_TYPES: &[(&str, &str)] = &[
    ("url", "Url"),
    ("ipnet", "IpNet"),
    ("futures_core", "Stream"),
    ("futures_util", "StreamExt"),
    // Exposed only with the `unstable-provider-dsl` feature.
    ("serde_json", "Value"),
];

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
    let status = Command::new("cargo")
        .current_dir(workspace_root)
        .arg(format!("+{PINNED_NIGHTLY}"))
        .args([
            "rustdoc",
            "-p",
            "llm-discovery",
            "--all-features",
            "--locked",
            "--",
        ])
        .args(["-Z", "unstable-options", "--output-format", "json"])
        .status()
        .map_err(|e| format!("failed to run cargo rustdoc: {e}"))?;
    if !status.success() {
        return Err(format!(
            "cargo rustdoc failed on {PINNED_NIGHTLY}; install it with `rustup toolchain install {PINNED_NIGHTLY} --profile minimal`"
        ));
    }
    let json_path = workspace_root.join("target/doc/llm_discovery.json");
    let text = fs::read_to_string(&json_path)
        .map_err(|e| format!("failed to read {}: {e}", json_path.display()))?;
    let doc: Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid rustdoc JSON: {e}"))?;
    Ok(scan_doc(&doc))
}

/// Checks a parsed rustdoc JSON document.
pub fn scan_doc(doc: &Value) -> Vec<Violation> {
    let Some(index) = doc.get("index").and_then(Value::as_object) else {
        return Vec::new();
    };
    let exposed = exposed_ids(index);
    let mut violations = BTreeSet::new();
    for id in &exposed {
        let Some(item) = index.get(id) else { continue };
        let name = item
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("<unnamed>");
        let mut refs = Vec::new();
        if let Some(inner) = item.get("inner") {
            collect_refs(inner, &mut refs);
        }
        for ref_id in refs {
            if let Some(foreign) = foreign_path(doc, &ref_id) {
                violations.insert(Violation {
                    item: name.to_owned(),
                    foreign,
                });
            }
        }
    }
    violations.into_iter().collect()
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

/// Ids of local items that are part of the public API surface.
///
/// That is every item with `public` visibility, plus the variants of public enums and their fields,
/// which rustdoc marks with default visibility. Impl blocks and re-exports are skipped.
fn exposed_ids(index: &serde_json::Map<String, Value>) -> BTreeSet<String> {
    let mut exposed = BTreeSet::new();
    for (id, item) in index {
        if item.get("crate_id").and_then(Value::as_u64) != Some(0) {
            continue;
        }
        let Some(inner) = item.get("inner").and_then(Value::as_object) else {
            continue;
        };
        if inner.contains_key("impl") || inner.contains_key("use") || inner.contains_key("module") {
            continue;
        }
        let is_public = item.get("visibility").and_then(Value::as_str) == Some("public");
        if !is_public {
            continue;
        }
        exposed.insert(id.clone());
        let variants = inner
            .get("enum")
            .and_then(|e| e.get("variants"))
            .and_then(Value::as_array);
        for variant_id in variants.into_iter().flatten().filter_map(id_string) {
            exposed.extend(variant_field_ids(index, &variant_id));
            exposed.insert(variant_id);
        }
    }
    exposed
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
fn foreign_path(doc: &Value, id: &str) -> Option<String> {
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
    if ALLOWED_CRATES.contains(&crate_name) || ALLOWED_TYPES.contains(&(crate_name, type_name)) {
        return None;
    }
    Some(segments.join("::"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn doc(items: Value, paths: Value) -> Value {
        json!({
            "index": items,
            "paths": paths,
            "external_crates": {
                "1": {"name": "core"},
                "2": {"name": "url"},
                "3": {"name": "reqwest"},
                "4": {"name": "ipnet"}
            }
        })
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

    #[test]
    fn document_without_an_index_is_clean() {
        assert_eq!(scan_doc(&json!({})), vec![]);
    }
}
