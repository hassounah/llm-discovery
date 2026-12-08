//! `cargo xtask docs`: renders the provider table from `Providers::builtin()` (plan step 0.3b).
//!
//! The table (id, name, default ports, public fingerprint) goes to `crates/llm-discovery/docs/providers.md`
//! and to the marked regions of the two READMEs. `--check` fails when any of them has drifted.
//! The recorder takes its probe-path union from [`probe_paths`], so it cannot fall out of step with
//! the definitions.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use llm_discovery::{ProviderId, Providers};
use serde_json::Value;

/// The opening marker of a generated region.
pub const BEGIN: &str = "<!-- xtask:providers:begin -->";
/// The closing marker of a generated region.
pub const END: &str = "<!-- xtask:providers:end -->";

/// The generated documentation file, relative to the workspace root.
pub const PROVIDERS_MD: &str = "crates/llm-discovery/docs/providers.md";
/// The files with a generated region, relative to the workspace root.
pub const README_FILES: &[&str] = &["README.md", "crates/llm-discovery/README.md"];

/// One provider's line in the table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    /// The provider id.
    pub id: String,
    /// The display name.
    pub name: String,
    /// The default ports.
    pub ports: Vec<u64>,
    /// The `GET` paths of the public rules: they identify the provider without credentials.
    pub public: Vec<String>,
}

/// The serialized built-in definitions, in the documented provider order.
fn definitions() -> Result<Vec<Value>, String> {
    let providers = Providers::builtin();
    ProviderId::builtin_ids()
        .iter()
        .map(|id| {
            let def = providers
                .get(id)
                .ok_or_else(|| format!("built-in provider {id} is not registered"))?;
            serde_json::to_value(def).map_err(|e| format!("serializing {id}: {e}"))
        })
        .collect()
}

/// Every `GET` request path in a serialized definition, templated ones excluded.
fn collect_get_paths(value: &Value, out: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            let is_get = map
                .get("method")
                .and_then(Value::as_str)
                .is_some_and(|m| m.eq_ignore_ascii_case("get"));
            if let (true, Some(path)) = (is_get, map.get("path").and_then(Value::as_str))
                && !path.contains('{')
            {
                out.insert(path.to_owned());
            }
            for v in map.values() {
                collect_get_paths(v, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|v| collect_get_paths(v, out)),
        _ => {}
    }
}

/// Every `GET` path the built-in providers request, plus `/`, sorted and unique. This is what the
/// recorder fetches from a server it records.
///
/// # Errors
///
/// Returns a message when a built-in definition cannot be read.
pub fn probe_paths() -> Result<Vec<String>, String> {
    let mut paths = BTreeSet::from(["/".to_owned()]);
    for def in definitions()? {
        collect_get_paths(&def, &mut paths);
    }
    Ok(paths.into_iter().collect())
}

/// The table rows, one per built-in provider.
///
/// # Errors
///
/// Returns a message when a built-in definition cannot be read.
pub fn rows() -> Result<Vec<Row>, String> {
    definitions()?
        .iter()
        .map(|def| {
            let text = |key: &str| -> Result<String, String> {
                def.get(key)
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .ok_or_else(|| format!("a definition has no `{key}`"))
            };
            let ports = def
                .get("default_ports")
                .and_then(Value::as_array)
                .map(|ports| ports.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default();
            let mut public = BTreeSet::new();
            for rule in def
                .get("rules")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|r| r.get("public").and_then(Value::as_bool) == Some(true))
            {
                collect_get_paths(rule, &mut public);
            }
            Ok(Row {
                id: text("id")?,
                name: text("display_name")?,
                ports,
                public: public.into_iter().collect(),
            })
        })
        .collect()
}

/// The markdown table for `rows`.
#[must_use]
pub fn table(rows: &[Row]) -> String {
    let mut out = String::from(
        "| Id | Name | Default ports | Public fingerprint |\n| --- | --- | --- | --- |\n",
    );
    for row in rows {
        let ports = if row.ports.is_empty() {
            "none (fallback)".to_owned()
        } else {
            row.ports
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let public = if row.public.is_empty() {
            "none: needs credentials".to_owned()
        } else {
            row.public
                .iter()
                .map(|p| format!("`GET {p}`"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        // Writing to a String cannot fail.
        let _ = writeln!(
            out,
            "| `{}` | {} | {} | {} |",
            row.id, row.name, ports, public
        );
    }
    out
}

/// The whole of `docs/providers.md`.
#[must_use]
pub fn providers_md(rows: &[Row]) -> String {
    format!(
        "# Built-in providers\n\n\
         This file is generated by `cargo xtask docs` from the built-in provider table. Do not edit it\n\
         by hand: `cargo xtask docs --check` fails in CI when it is out of date.\n\n\
         The public fingerprint is the set of `GET` paths whose rules identify the provider on a default\n\
         install, with no credentials. A provider with none is identified only after credentials are\n\
         presented, or by its port.\n\n\
         {table}",
        table = table(rows)
    )
}

/// Replaces the text between the markers of `text` with `body`.
///
/// # Errors
///
/// Returns a message when the markers are missing, repeated or out of order.
pub fn splice(text: &str, body: &str) -> Result<String, String> {
    let begin = text
        .find(BEGIN)
        .ok_or_else(|| format!("the marker `{BEGIN}` is missing"))?;
    let end = text
        .find(END)
        .ok_or_else(|| format!("the marker `{END}` is missing"))?;
    if end < begin || text.matches(BEGIN).count() != 1 || text.matches(END).count() != 1 {
        return Err("the generated region markers must appear once each, in order".to_owned());
    }
    let (head, _) = text.split_at(begin + BEGIN.len());
    let (_, tail) = text.split_at(end);
    Ok(format!("{head}\n{body}{tail}"))
}

/// One file's expected content.
fn expected(root: &Path, relative: &str, rows: &[Row]) -> Result<String, String> {
    if relative == PROVIDERS_MD {
        return Ok(providers_md(rows));
    }
    let path = root.join(relative);
    let text = fs::read_to_string(&path).map_err(|e| format!("{relative}: {e}"))?;
    splice(&text, &table(rows)).map_err(|e| format!("{relative}: {e}"))
}

/// Writes the generated files, or with `check` only reports the ones that differ.
///
/// # Errors
///
/// Returns a message when a definition or a file cannot be read or written.
pub fn run(root: &Path, check: bool) -> Result<Vec<String>, String> {
    let rows = rows()?;
    let mut problems = Vec::new();
    for relative in std::iter::once(PROVIDERS_MD).chain(README_FILES.iter().copied()) {
        let want = expected(root, relative, &rows)?;
        let path = root.join(relative);
        let have = fs::read_to_string(&path).unwrap_or_default();
        if have == want {
            continue;
        }
        if check {
            problems.push(format!(
                "`{relative}` is out of date; run `cargo xtask docs` and commit the result"
            ));
        } else {
            if let Some(dir) = path.parent() {
                fs::create_dir_all(dir).map_err(|e| format!("{relative}: {e}"))?;
            }
            fs::write(&path, want).map_err(|e| format!("{relative}: {e}"))?;
            println!("docs: wrote {relative}");
        }
    }
    Ok(problems)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_cover_every_builtin_in_order() {
        let rows = rows().unwrap();
        let ids: Vec<&str> = rows.iter().map(|r| r.id.as_str()).collect();
        let want: Vec<&str> = ProviderId::builtin_ids()
            .iter()
            .map(ProviderId::as_str)
            .collect();
        assert_eq!(ids, want);
        let ollama = rows.iter().find(|r| r.id == "ollama").unwrap();
        assert_eq!(ollama.ports, [11434]);
        assert!(ollama.public.contains(&"/".to_owned()), "{ollama:?}");
    }

    #[test]
    fn probe_paths_are_sorted_unique_and_absolute() {
        let paths = probe_paths().unwrap();
        assert!(paths.windows(2).all(|w| w[0] < w[1]), "{paths:?}");
        assert!(paths.iter().all(|p| p.starts_with('/')));
        assert!(paths.iter().all(|p| !p.contains('{')));
        for must in [
            "/",
            "/api/tags",
            "/health/liveliness",
            "/.well-known/serviceinfo",
        ] {
            assert!(paths.iter().any(|p| p == must), "{must}");
        }
    }

    #[test]
    fn the_table_has_one_line_per_provider_and_marks_missing_public_rules() {
        let rows = rows().unwrap();
        let text = table(&rows);
        assert_eq!(text.lines().count(), rows.len() + 2);
        assert!(text.contains("| `ollama` | Ollama | 11434 |"), "{text}");
        assert!(text.contains("none: needs credentials"), "{text}");
        assert!(text.contains("none (fallback)"), "{text}");
    }

    #[test]
    fn splice_replaces_only_the_region() {
        let text = format!("intro\n{BEGIN}\nold\n{END}\noutro\n");
        let got = splice(&text, "new\n").unwrap();
        assert_eq!(got, format!("intro\n{BEGIN}\nnew\n{END}\noutro\n"));
        // Idempotent.
        assert_eq!(splice(&got, "new\n").unwrap(), got);
    }

    #[test]
    fn splice_rejects_bad_markers() {
        assert!(splice("none", "x").is_err());
        assert!(splice(&format!("{END}\n{BEGIN}"), "x").is_err());
        assert!(splice(&format!("{BEGIN}{BEGIN}{END}"), "x").is_err());
        assert!(splice(&format!("{BEGIN} only"), "x").is_err());
    }

    #[test]
    fn check_reports_drift_and_write_repairs_it() {
        let root = std::env::temp_dir().join(format!("xtask-docs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        for readme in README_FILES {
            let path = root.join(readme);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, format!("# t\n{BEGIN}\nstale\n{END}\n")).unwrap();
        }
        let drift = run(&root, true).unwrap();
        assert_eq!(drift.len(), 3, "{drift:?}");
        assert!(run(&root, false).unwrap().is_empty());
        assert!(run(&root, true).unwrap().is_empty());
        let md = fs::read_to_string(root.join(PROVIDERS_MD)).unwrap();
        assert!(md.contains("| `vllm` | vLLM | 8000 |"), "{md}");
        // A hand edit is drift again.
        fs::write(root.join(PROVIDERS_MD), "edited").unwrap();
        assert_eq!(run(&root, true).unwrap().len(), 1);
        fs::remove_dir_all(&root).unwrap();
    }
}
