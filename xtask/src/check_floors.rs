//! `cargo xtask check-floors` (D62): every workspace dependency requirement's lower bound must build.
//!
//! For each workspace edge C -> D (a normal dependency with both `path` and `version`, from a
//! publishable C), let L be the requirement's lower bound:
//!
//! - if D's local version is not on crates.io and L equals it, the edge passes (D ships from this tree);
//! - otherwise L must be on crates.io, and C must build against it, with every package built once. In a
//!   temporary copy of the workspace:
//!   1. C's D entries become `version = "=L"` with no `path`;
//!   2. every other member that C reaches through path dependencies and that has a path entry for D loses
//!      that `path` and keeps its own requirement, so cargo unifies on L;
//!   3. the root manifest gets a `[patch.crates-io]` section that maps every other publishable member to its
//!      path, so registry D uses this tree's siblings;
//!   4. an unlocked `cargo metadata` resolves the graph, the lock may only gain packages, and no `registry+`
//!      package may carry the name of a workspace member other than D (cargo skips a patch silently when its
//!      version or features do not fit);
//!   5. `cargo check -p C --locked` runs.
//!
//! A failure in steps 1-4 is a [`Failure::Setup`] and says nothing about releasing D; only step 5 is a
//! [`Failure::Build`].
//!
//! The registry is queried through the sparse index and fails closed: anything but a 200 or a 404 is
//! an error. Never run this in a job that holds a registry token.

use std::collections::BTreeSet;
use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use serde_json::Value;

/// Sent on every crates.io request (D38).
pub const USER_AGENT: &str = "llm-discovery-release (github.com/hassounah/llm-discovery)";

/// A `major.minor.patch` version. A missing minor or patch counts as 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version {
    major: u64,
    minor: u64,
    patch: u64,
}

impl Version {
    /// Parses `1`, `1.2` or `1.2.3`, ignoring a leading operator, `v`, `*` fields and any
    /// pre-release or build suffix.
    pub(crate) fn parse(text: &str) -> Option<Self> {
        let text = text
            .trim()
            .trim_start_matches(['^', '~', '=', '>', '<', 'v', ' ']);
        let core = text.split(['-', '+']).next().unwrap_or_default();
        let mut parts = core.split('.');
        let mut next = || match parts.next() {
            None | Some("*" | "x" | "X") => Some(0),
            Some(p) => p.parse::<u64>().ok(),
        };
        let major = next()?;
        let minor = next()?;
        let patch = next()?;
        Some(Self {
            major,
            minor,
            patch,
        })
    }
}

impl Version {
    /// The compatibility series: `(major, minor)` for a `0.x` version and `(major, 0)` from 1.0 on.
    pub fn series(self) -> (u64, u64) {
        if self.major == 0 {
            (0, self.minor)
        } else {
            (self.major, 0)
        }
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// The lower bound of a version requirement: `"0.1"`, `"0.1.1"`, `"^0.1.2"` and `"=0.1.2"` give their
/// stated version, and `">=0.1, <0.3"` gives `0.1.0`. Upper-bound comparators are ignored; with several
/// lower bounds the highest one is the bound of the intersection.
///
/// # Errors
///
/// Returns a message when the requirement has no lower bound or cannot be read.
pub fn lower_bound(req: &str) -> Result<Version, String> {
    let mut best: Option<Version> = None;
    for part in req.split(',') {
        let part = part.trim();
        if part.is_empty() || part.starts_with('<') {
            continue;
        }
        let v = Version::parse(part)
            .ok_or_else(|| format!("cannot read the version requirement `{req}`"))?;
        best = Some(best.map_or(v, |b| b.max(v)));
    }
    best.ok_or_else(|| format!("the version requirement `{req}` has no lower bound"))
}

/// A workspace dependency edge to check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Edge {
    /// The depending (publishable) package, C.
    pub from: String,
    /// The dependency, D.
    pub to: String,
    /// The requirement as written.
    pub req: String,
    /// Its lower bound, L.
    pub lower: Version,
    /// D's version in this tree.
    pub local: Version,
}

/// The workspace member packages of a `cargo metadata --format-version 1` document.
fn workspace_packages(metadata: &Value) -> Result<Vec<&Value>, String> {
    let members: BTreeSet<&str> = metadata
        .get("workspace_members")
        .and_then(Value::as_array)
        .ok_or("cargo metadata has no `workspace_members`")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let packages = metadata
        .get("packages")
        .and_then(Value::as_array)
        .ok_or("cargo metadata has no `packages`")?;
    let workspace: Vec<&Value> = packages
        .iter()
        .filter(|p| {
            p.get("id")
                .and_then(Value::as_str)
                .is_some_and(|id| members.contains(id))
        })
        .collect();
    if workspace.is_empty() {
        return Err("cargo metadata lists no workspace package".to_owned());
    }
    Ok(workspace)
}

/// How a member depends on another package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepKind {
    /// A `[dependencies]` entry (optional ones included).
    Normal,
    /// A `[dev-dependencies]` entry.
    Dev,
    /// A `[build-dependencies]` entry.
    Build,
}

/// One dependency entry of a workspace member.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dep {
    /// The package name.
    pub name: String,
    /// The requirement as written.
    pub req: String,
    /// Normal, dev or build.
    pub kind: DepKind,
    /// Whether the entry has a `path`.
    pub path: bool,
}

/// A workspace member, as read from `cargo metadata`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Member {
    /// The package name.
    pub name: String,
    /// Its version in this tree.
    pub version: Version,
    /// False for `publish = false`.
    pub publishable: bool,
    /// The path of its `Cargo.toml`, relative to the workspace root.
    pub manifest: PathBuf,
    /// Its dependency entries.
    pub deps: Vec<Dep>,
}

impl Member {
    /// The member's directory relative to the workspace root, with forward slashes (`.` for the root).
    fn rel_dir(&self) -> String {
        let parent = self.manifest.parent().unwrap_or_else(|| Path::new(""));
        let parts: Vec<String> = parent
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        if parts.is_empty() {
            ".".to_owned()
        } else {
            parts.join("/")
        }
    }
}

/// Reads the workspace members from `cargo metadata --format-version 1` output.
///
/// # Errors
///
/// Returns a message when the document lacks a field or a manifest is outside the workspace root.
pub fn members(metadata: &Value) -> Result<Vec<Member>, String> {
    let root = metadata
        .get("workspace_root")
        .and_then(Value::as_str)
        .ok_or("cargo metadata has no `workspace_root`")?;
    let mut out = Vec::new();
    for pkg in workspace_packages(metadata)? {
        let text = |key: &str| pkg.get(key).and_then(Value::as_str);
        let name = text("name").ok_or("a workspace package has no name")?;
        let version = text("version")
            .and_then(Version::parse)
            .ok_or_else(|| format!("{name}: cannot read the package version"))?;
        let manifest_path = text("manifest_path")
            .ok_or_else(|| format!("{name}: cargo metadata has no `manifest_path`"))?;
        let manifest = Path::new(manifest_path)
            .strip_prefix(root)
            .map_err(|_| format!("{name}: `{manifest_path}` is outside the workspace `{root}`"))?
            .to_owned();
        let publishable = !pkg
            .get("publish")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty);
        let mut deps = Vec::new();
        for dep in pkg
            .get("dependencies")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let dep_name = dep
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("{name}: a dependency has no name"))?;
            let kind = match dep.get("kind").and_then(Value::as_str) {
                None => DepKind::Normal,
                Some("dev") => DepKind::Dev,
                Some("build") => DepKind::Build,
                Some(other) => return Err(format!("{name} -> {dep_name}: unknown kind `{other}`")),
            };
            deps.push(Dep {
                name: dep_name.to_owned(),
                req: dep
                    .get("req")
                    .and_then(Value::as_str)
                    .unwrap_or("*")
                    .to_owned(),
                kind,
                path: dep.get("path").is_some_and(Value::is_string),
            });
        }
        out.push(Member {
            name: name.to_owned(),
            version,
            publishable,
            manifest,
            deps,
        });
    }
    Ok(out)
}

/// What the temporary workspace for an edge needs besides C's own rewrite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    /// `(name, directory relative to the root)` of every publishable member except D, for `[patch.crates-io]`.
    pub patches: Vec<(String, String)>,
    /// Manifests (relative to the root) of the members that C reaches and that have a path entry for D.
    pub unpath: Vec<PathBuf>,
}

/// Plans the temporary workspace for `edge`: see the module documentation.
///
/// # Errors
///
/// Returns a message when C or D is not a member, or for the upward conflict: a member C reaches requires D
/// above C's floor, so the floor cannot be reached.
///
/// The closure follows every non-dev path dependency, optional and target-specific ones included, whether or
/// not they are enabled. That can only unpath more members than needed, which is harmless.
pub fn plan(members: &[Member], edge: &Edge) -> Result<Plan, String> {
    let find = |name: &str| {
        members
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("`{name}` is not a workspace member"))
    };
    find(&edge.to)?;
    let c = find(&edge.from)?;
    let mut patches: Vec<(String, String)> = members
        .iter()
        .filter(|m| m.publishable && m.name != edge.to)
        .map(|m| (m.name.clone(), m.rel_dir()))
        .collect();
    patches.sort();
    // C's closure over path dependencies that are built (not dev); D is not traversed.
    let mut seen = BTreeSet::from([c.name.as_str()]);
    let mut stack = vec![c];
    let mut reached: Vec<&Member> = Vec::new();
    while let Some(m) = stack.pop() {
        for dep in &m.deps {
            if !dep.path || dep.kind == DepKind::Dev || dep.name == edge.to {
                continue;
            }
            if let Some(next) = members.iter().find(|x| x.name == dep.name)
                && seen.insert(next.name.as_str())
            {
                reached.push(next);
                stack.push(next);
            }
        }
    }
    reached.sort_by(|a, b| a.name.cmp(&b.name));
    let mut unpath = Vec::new();
    for s in reached {
        // A dev-only path entry is not part of the graph that is built and is left alone.
        if !s
            .deps
            .iter()
            .any(|d| d.name == edge.to && d.path && d.kind != DepKind::Dev)
        {
            continue;
        }
        for dep in s
            .deps
            .iter()
            .filter(|d| d.name == edge.to && d.kind != DepKind::Dev)
        {
            let lower =
                lower_bound(&dep.req).map_err(|e| format!("{} -> {}: {e}", s.name, edge.to))?;
            if lower > edge.lower {
                return Err(format!(
                    "{} requires {} \"{}\", above {}'s floor {}; raise {}'s requirement on {} to {lower}",
                    s.name, edge.to, dep.req, edge.from, edge.lower, edge.from, edge.to
                ));
            }
        }
        unpath.push(s.manifest.clone());
    }
    Ok(Plan { patches, unpath })
}

/// Appends a `[patch.crates-io]` section that maps each `(name, relative directory)` to its path.
///
/// # Errors
///
/// Fails closed when the manifest has any `patch` table other than one for a registry given by URL (which is not
/// crates.io): a `[patch.crates-io]` section, a bare `[patch]` table, the crates.io index URL form, or a
/// top-level `patch` key.
pub fn add_patch_section(
    root_manifest: &str,
    patches: &[(String, String)],
) -> Result<String, String> {
    let blocked = root_manifest.lines().any(|l| {
        let compact: String = l.chars().filter(|c| !c.is_whitespace()).collect();
        if let Some(rest) = compact.strip_prefix("[patch") {
            let other_registry = (rest.starts_with(".\"") || rest.starts_with(".'"))
                && rest.contains("://")
                && !rest.contains("crates.io");
            !other_registry
        } else {
            compact.starts_with("patch.") || compact.starts_with("patch=")
        }
    });
    if blocked {
        return Err(
            "the root manifest already has a `[patch.crates-io]` (or other `patch`) table that may cover crates.io"
                .to_owned(),
        );
    }
    let mut out = root_manifest.to_owned();
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("\n[patch.crates-io]\n");
    for (name, dir) in patches {
        writeln!(
            out,
            "{} = {{ path = {} }}",
            toml_key(name),
            toml_string(dir)
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(out)
}

/// A TOML key for `name`: bare when it is a plain crate name, quoted otherwise.
fn toml_key(name: &str) -> String {
    if !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        name.to_owned()
    } else {
        toml_string(name)
    }
}

/// A TOML basic string for `text`.
fn toml_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Checks the single-copy invariant on a resolved lock file: no `registry+` package may carry the name of a
/// workspace member other than `dep`.
///
/// # Errors
///
/// Returns a message naming each such package. Only publishable members count (a `publish = false` member is
/// never requested from crates.io), and `dep` itself may appear from the registry in one version only.
pub fn registry_copies(lock: &str, members: &[Member], dep: &str) -> Result<(), String> {
    let registry: Vec<(String, String)> = lock_entries(lock)
        .into_iter()
        .filter(|(_, _, source)| source.starts_with("registry+"))
        .map(|(name, version, _)| (name, version))
        .collect();
    let mut copies: Vec<String> = sibling_copies(&registry, members, dep)
        .map(|(name, version, member)| {
            format!("{name} {version} (this tree has {})", member.version)
        })
        .collect();
    let dep_versions: Vec<&str> = registry
        .iter()
        .filter(|(name, _)| name == dep)
        .map(|(_, version)| version.as_str())
        .collect();
    if dep_versions.len() > 1 {
        copies.push(format!(
            "{dep} appears from crates.io in {} versions ({})",
            dep_versions.len(),
            dep_versions.join(", ")
        ));
    }
    if copies.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the resolved graph has a crates.io copy of a workspace crate besides {dep}: {}; the path patch \
             was not used (version or features not satisfied), so the build would see two copies",
            copies.join(", ")
        ))
    }
}

/// The crates.io packages (`(name, version)`) that carry the name of a publishable member other than `dep`,
/// with that member.
fn sibling_copies<'a>(
    registry: &'a [(String, String)],
    members: &'a [Member],
    dep: &'a str,
) -> impl Iterator<Item = (&'a str, &'a str, &'a Member)> {
    registry
        .iter()
        .filter(move |(name, _)| name != dep)
        .filter_map(|(name, version)| {
            let member = members.iter().find(|m| &m.name == name && m.publishable)?;
            Some((name.as_str(), version.as_str(), member))
        })
}

/// The full message for a lock file that breaks the single-copy invariant, or `None` when it holds. Besides
/// [`registry_copies`]'s message it quotes the requirement of crates.io `dep` on each sibling that was
/// duplicated (and only those), read from the resolved `metadata`.
pub fn registry_failure(
    lock: &str,
    members: &[Member],
    dep: &str,
    metadata: &Value,
) -> Option<String> {
    let why = registry_copies(lock, members, dep).err()?;
    let registry: Vec<(String, String)> = lock_entries(lock)
        .into_iter()
        .filter(|(_, _, source)| source.starts_with("registry+"))
        .map(|(name, version, _)| (name, version))
        .collect();
    let needs: Vec<String> = sibling_copies(&registry, members, dep)
        .filter_map(|(name, _, _)| registry_requirement(metadata, dep, name))
        .collect();
    if needs.is_empty() {
        Some(why)
    } else {
        Some(format!(
            "{why}; {}, which this tree does not satisfy: release that crate built against this tree and \
             raise the requirement",
            needs.join("; ")
        ))
    }
}

/// The requirement that the crates.io copy of `dep` in `metadata` has on `sibling`, as a sentence for the
/// `registry_copies` failure. `None` when the document has no such package or dependency.
pub fn registry_requirement(metadata: &Value, dep: &str, sibling: &str) -> Option<String> {
    let packages = metadata.get("packages")?.as_array()?;
    let registry = packages.iter().find(|p| {
        p.get("name").and_then(Value::as_str) == Some(dep)
            && p.get("source")
                .and_then(Value::as_str)
                .is_some_and(|s| s.starts_with("registry+"))
    })?;
    let version = registry.get("version")?.as_str()?;
    let req = registry
        .get("dependencies")?
        .as_array()?
        .iter()
        .find(|d| {
            d.get("name").and_then(Value::as_str) == Some(sibling)
                && d.get("kind").is_none_or(Value::is_null)
        })?
        .get("req")?
        .as_str()?;
    Some(format!(
        "crates.io {dep} {version} requires {sibling} \"{req}\""
    ))
}

/// Reads the edges to check from `cargo metadata --format-version 1` output.
///
/// # Errors
///
/// Returns a message when the document lacks the expected fields or a requirement cannot be read.
pub fn edges(metadata: &Value) -> Result<Vec<Edge>, String> {
    let workspace = workspace_packages(metadata)?;
    let local_version = |name: &str| -> Option<Version> {
        workspace
            .iter()
            .find(|p| p.get("name").and_then(Value::as_str) == Some(name))
            .and_then(|p| p.get("version").and_then(Value::as_str))
            .and_then(Version::parse)
    };
    let mut out = Vec::new();
    for pkg in &workspace {
        // `publish = false` is `[]`; `null` means any registry.
        if pkg
            .get("publish")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty)
        {
            continue;
        }
        let from = pkg
            .get("name")
            .and_then(Value::as_str)
            .ok_or("a workspace package has no name")?;
        let deps = pkg
            .get("dependencies")
            .and_then(Value::as_array)
            .into_iter()
            .flatten();
        for dep in deps {
            let normal = dep.get("kind").is_none_or(Value::is_null);
            let has_path = dep.get("path").is_some_and(Value::is_string);
            let req = dep.get("req").and_then(Value::as_str).unwrap_or("*");
            let name = dep.get("name").and_then(Value::as_str).unwrap_or_default();
            if !normal || !has_path || req == "*" {
                continue;
            }
            let Some(local) = local_version(name) else {
                continue;
            };
            out.push(Edge {
                from: from.to_owned(),
                to: name.to_owned(),
                req: req.to_owned(),
                lower: lower_bound(req).map_err(|e| format!("{from} -> {name}: {e}"))?,
                local,
            });
        }
    }
    out.sort_by(|a, b| (&a.from, &a.to).cmp(&(&b.from, &b.to)));
    Ok(out)
}

/// A version listed in the sparse index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Published {
    /// The version string.
    pub vers: String,
    /// Whether it was yanked.
    pub yanked: bool,
}

/// What crates.io knows about a crate.
pub trait Registry {
    /// The versions of `name`, or `None` when the crate is not published (HTTP 404).
    ///
    /// # Errors
    ///
    /// Anything other than a 200 or a 404 is an error: the check fails closed.
    fn versions(&self, name: &str) -> Result<Option<Vec<Published>>, String>;
}

/// The sparse-index path of a crate name: `1/n`, `2/n`, `3/c/name` or `ab/cd/name`.
pub fn index_path(name: &str) -> String {
    let lower = name.to_ascii_lowercase();
    match lower.len() {
        0 => String::new(),
        1 | 2 => format!("{}/{lower}", lower.len()),
        3 => format!("3/{}/{lower}", &lower[..1]),
        _ => format!("{}/{}/{lower}", &lower[..2], &lower[2..4]),
    }
}

/// Parses the sparse-index body: one JSON object per line with `vers` and `yanked`.
///
/// # Errors
///
/// Returns a message for a line that is not such an object, or for an empty body.
pub fn parse_index(body: &str) -> Result<Vec<Published>, String> {
    let mut out = Vec::new();
    for line in body.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("invalid index line: {e}"))?;
        let vers = v
            .get("vers")
            .and_then(Value::as_str)
            .ok_or("an index line has no `vers`")?;
        let yanked = v.get("yanked").and_then(Value::as_bool).unwrap_or(false);
        out.push(Published {
            vers: vers.to_owned(),
            yanked,
        });
    }
    if out.is_empty() {
        return Err("the index answered 200 with no versions".to_owned());
    }
    Ok(out)
}

/// Queries `index.crates.io` through `curl`.
pub struct CurlRegistry;

impl Registry for CurlRegistry {
    fn versions(&self, name: &str) -> Result<Option<Vec<Published>>, String> {
        let url = format!("https://index.crates.io/{}", index_path(name));
        let output = Command::new("curl")
            .args(["--proto", "=https", "--max-time", "30", "--retry", "3"])
            .args(["--silent", "--show-error", "--user-agent", USER_AGENT])
            .args(["--write-out", "\n%{http_code}", &url])
            .output()
            .map_err(|e| format!("failed to run curl: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "curl {url} failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        interpret(&String::from_utf8_lossy(&output.stdout), &url)
    }
}

/// Splits curl's `body\nstatus` output and applies the fail-closed status rule.
fn interpret(stdout: &str, url: &str) -> Result<Option<Vec<Published>>, String> {
    let (body, status) = stdout
        .rsplit_once('\n')
        .ok_or_else(|| format!("{url}: no HTTP status in the curl output"))?;
    match status.trim() {
        "404" => Ok(None),
        "200" => parse_index(body).map(Some),
        other => Err(format!("{url}: unexpected HTTP status `{other}`")),
    }
}

/// What to do with one edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// D ships from this tree at exactly the required version.
    Pass,
    /// L is on crates.io, so C must build against it.
    Build,
    /// The edge fails, with the reason and the fix.
    Fail(String),
}

/// The decision table of D62, given what crates.io lists for D (`None`: not published).
pub fn decide(edge: &Edge, published: Option<&[Published]>) -> Verdict {
    let local = edge.local.to_string();
    let lower = edge.lower.to_string();
    let local_published = published.is_some_and(|p| p.iter().any(|v| v.vers == local));
    if !local_published && edge.lower == edge.local {
        return Verdict::Pass;
    }
    let lower_usable = published.is_some_and(|p| p.iter().any(|v| v.vers == lower && !v.yanked));
    if lower_usable {
        Verdict::Build
    } else {
        Verdict::Fail(format!(
            "requirement `{}` has lower bound {lower}, which is not on crates.io (or is yanked) and is not \
             the version in this tree; raise the requirement to {local}",
            edge.req
        ))
    }
}

/// Why an edge check failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// C does not compile against D at L: the output of `cargo check`.
    Build(String),
    /// The temporary workspace could not be set up or resolved, or two copies of a workspace crate remain.
    /// This says nothing about whether D should be released.
    Setup(String),
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self::Setup(message)
    }
}

/// Builds C against D at L.
pub trait Builder {
    /// Runs the build check for `edge`.
    ///
    /// # Errors
    ///
    /// Returns [`Failure::Build`] with the compiler output, or [`Failure::Setup`] with the setup problem.
    fn check(&self, edge: &Edge) -> Result<(), Failure>;
}

/// Checks every edge. Returns one problem line per failing edge.
///
/// # Errors
///
/// Returns a message when the registry cannot be queried (fail closed).
pub fn check_edges(
    edges: &[Edge],
    registry: &dyn Registry,
    builder: &dyn Builder,
) -> Result<Vec<String>, String> {
    let mut problems = Vec::new();
    for edge in edges {
        let published = registry.versions(&edge.to)?;
        match decide(edge, published.as_deref()) {
            Verdict::Pass => println!(
                "check-floors: {} -> {} `{}`: ok (ships from this tree)",
                edge.from, edge.to, edge.req
            ),
            Verdict::Fail(why) => problems.push(format!("{} -> {}: {why}", edge.from, edge.to)),
            Verdict::Build => match builder.check(edge) {
                Ok(()) => println!(
                    "check-floors: {} -> {} `{}`: ok (builds against {})",
                    edge.from, edge.to, edge.req, edge.lower
                ),
                Err(Failure::Build(output)) => problems.push(build_failure(edge, &output)),
                Err(Failure::Setup(why)) => {
                    problems.push(format!("{} -> {}: {why}", edge.from, edge.to));
                }
            },
        }
    }
    Ok(problems)
}

/// The problem line for an edge whose crate does not build against its lower bound. When the requirement is
/// already the version in this tree, raising it changes nothing: the published release lacks items that this
/// crate uses, so the dependency has to be released first.
fn build_failure(edge: &Edge, output: &str) -> String {
    if edge.lower == edge.local {
        format!(
            "{} -> {}: does not build against the published {} {}, which lacks items {} uses; release {} \
             first (release-plz bumps it), the requirement already names this tree's version\n{output}",
            edge.from, edge.to, edge.to, edge.lower, edge.from, edge.to
        )
    } else {
        format!(
            "{} -> {}: does not build against {} {}; raise the requirement to {}\n{output}",
            edge.from, edge.to, edge.to, edge.lower, edge.local
        )
    }
}

/// Rewrites a member's manifest text in the temporary workspace and checks that every `path` entry for `dep`
/// that cargo reported was rewritten, so no second copy of D survives an entry form this does not understand
/// (a table-form or multi-line entry).
///
/// `Pin::Exact(L)` is for C: the `dep` entries become `version = "=L"` with no `path`, in every dependencies
/// section. `Pin::Keep` is for the members C reaches: the `path` is dropped, the requirement and every other key
/// stay. Both apply to every dependencies section, dev included, because cargo rejects a member whose entries
/// for one package have different sources. A dev entry without a `version` therefore fails closed.
///
/// # Errors
///
/// Fails closed when no entry is found, one has a form this does not understand, or the number of paths removed
/// differs from the number of path entries cargo reports.
fn rewrite_member(manifest: &str, member: &Member, dep: &str, pin: &Pin) -> Result<String, String> {
    let (text, removed) = rewrite_entries(manifest, dep, pin)?;
    let expected = member
        .deps
        .iter()
        .filter(|d| d.name == dep && d.path)
        .count();
    if removed != expected {
        return Err(format!(
            "{}: removed the path of {removed} `{dep}` entries but cargo reports {expected} path entries; an \
             entry has a form this check does not understand",
            member.name
        ));
    }
    Ok(text)
}

/// What to do with the `version` of a rewritten dependency entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pin {
    /// `version = "=lower"`.
    Exact(Version),
    /// Leave the requirement as written.
    Keep,
}

/// Rewrites the inline `dep` entries (every dependencies section, dev included: cargo rejects a member whose
/// entries for one package have different sources) and returns the new text with the number of entries
/// whose `path` was removed (an inline entry without a path, such as a registry-only target entry, is still
/// rewritten but not counted). Fails closed on a renamed entry (`package = "dep"`) and on the table form
/// `[dependencies.dep]`.
fn rewrite_entries(manifest: &str, dep: &str, pin: &Pin) -> Result<(String, usize), String> {
    let path_re = Regex::new(r#"\s*path\s*=\s*"[^"]*"\s*,?"#).map_err(|e| e.to_string())?;
    let version_re = Regex::new(r#"version\s*=\s*"[^"]*""#).map_err(|e| e.to_string())?;
    let entry =
        Regex::new(&format!(r"^\s*{}\s*=\s*\{{", regex::escape(dep))).map_err(|e| e.to_string())?;
    let renamed = Regex::new(&format!(r#"package\s*=\s*["']{}["']"#, regex::escape(dep)))
        .map_err(|e| e.to_string())?;
    let trailing_comma = Regex::new(r",\s*\}\s*$").map_err(|e| e.to_string())?;
    let mut in_deps = false;
    let (mut matched, mut removed) = (0, 0);
    let mut out = String::with_capacity(manifest.len());
    for line in manifest.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            in_deps = trimmed.contains("dependencies");
            let header: String = trimmed.chars().filter(|c| !" \t\"'".contains(*c)).collect();
            if in_deps && header.trim_end_matches(']').ends_with(&format!(".{dep}")) {
                return Err(format!(
                    "cannot rewrite the table-form `{dep}` entry: {trimmed}"
                ));
            }
        }
        if in_deps && renamed.is_match(line) {
            return Err(format!("cannot rewrite a renamed `{dep}` entry: {trimmed}"));
        }
        if in_deps && entry.is_match(line) {
            if line.contains("workspace") || !version_re.is_match(line) {
                return Err(format!("cannot rewrite the `{dep}` entry: {trimmed}"));
            }
            if path_re.is_match(line) {
                removed += 1;
            }
            // `{ version = "0.1", path = ".." }` would leave a trailing comma, which TOML does not allow.
            let no_path = path_re.replace(line, "");
            let no_path = trailing_comma.replace(&no_path, " }");
            match pin {
                Pin::Exact(lower) => {
                    let rewritten =
                        version_re.replace(&no_path, format!(r#"version = "={lower}""#));
                    out.push_str(&rewritten);
                }
                Pin::Keep => out.push_str(&no_path),
            }
            matched += 1;
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    if matched == 0 {
        return Err(format!("found no `{dep}` dependency entry to rewrite"));
    }
    Ok((out, removed))
}

/// The `(name, version, source)` of every `[[package]]` in a `Cargo.lock`.
fn lock_entries(lock: &str) -> BTreeSet<(String, String, String)> {
    let mut out = BTreeSet::new();
    let (mut name, mut version, mut source) = (String::new(), String::new(), String::new());
    let mut flush = |n: &mut String, v: &mut String, s: &mut String| {
        if !n.is_empty() {
            out.insert((std::mem::take(n), std::mem::take(v), std::mem::take(s)));
        }
    };
    // Fields count only inside a `[[package]]`: any other header (such as a trailing `[[patch.unused]]`)
    // ends the package, and its own `name`/`version` lines are not packages.
    let mut in_package = false;
    for line in lock.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            flush(&mut name, &mut version, &mut source);
            in_package = line == "[[package]]";
        } else if !in_package {
            continue;
        } else if let Some(v) = line.strip_prefix("name = ") {
            name = v.trim_matches('"').to_owned();
        } else if let Some(v) = line.strip_prefix("version = ") {
            version = v.trim_matches('"').to_owned();
        } else if let Some(v) = line.strip_prefix("source = ") {
            source = v.trim_matches('"').to_owned();
        }
    }
    flush(&mut name, &mut version, &mut source);
    out
}

/// Checks that going from `before` to `after` removed or changed no locked package other than `dep`.
///
/// Packages may be added: D at L brings its own dependencies. A locked third-party package that moved
/// would mean the check ran against newer versions than the repository tests.
///
/// # Errors
///
/// Returns the packages that changed.
pub fn lock_diff_only_adds_or_touches(before: &str, after: &str, dep: &str) -> Result<(), String> {
    let (before, after) = (lock_entries(before), lock_entries(after));
    let changed: Vec<String> = before
        .difference(&after)
        .filter(|(name, _, _)| name != dep)
        .map(|(n, v, _)| format!("{n} {v}"))
        .collect();
    if changed.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "the temporary lock file changed packages other than `{dep}`: {}",
            changed.join(", ")
        ))
    }
}

/// Copies the workspace without the root's `target/` and `.git/`. A source directory that happens to be
/// called `target` further down (a module such as `src/target/`) is part of the workspace and is copied.
fn copy_tree(src: &Path, dst: &Path) -> Result<(), String> {
    copy_dir(src, dst, true)
}

fn copy_dir(src: &Path, dst: &Path, root: bool) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("create {}: {e}", dst.display()))?;
    let entries = fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        if root && (name == "target" || name == ".git") {
            continue;
        }
        let kind = entry.file_type().map_err(|e| e.to_string())?;
        let to = dst.join(&name);
        if kind.is_dir() {
            copy_dir(&entry.path(), &to, false)?;
        } else if kind.is_file() {
            fs::copy(entry.path(), &to)
                .map_err(|e| format!("copy {}: {e}", entry.path().display()))?;
        }
    }
    Ok(())
}

/// Builds C against D at L in a temporary copy of the workspace.
pub struct CargoBuilder {
    root: PathBuf,
    members: Vec<Member>,
}

impl CargoBuilder {
    /// A builder for the workspace at `root` with the given members.
    pub fn new(root: &Path, members: Vec<Member>) -> Self {
        Self {
            root: root.to_owned(),
            members,
        }
    }

    fn member(&self, name: &str) -> Result<&Member, String> {
        self.members
            .iter()
            .find(|m| m.name == name)
            .ok_or_else(|| format!("`{name}` is not a workspace member"))
    }

    /// Rewrites the manifest of `member` inside the temporary workspace `tmp`.
    fn rewrite_in(tmp: &Path, member: &Member, dep: &str, pin: &Pin) -> Result<(), String> {
        let path = tmp.join(&member.manifest);
        let text =
            fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let rewritten = rewrite_member(&text, member, dep, pin)?;
        fs::write(&path, rewritten).map_err(|e| format!("write {}: {e}", path.display()))
    }

    fn cargo(dir: &Path, args: &[&str]) -> Result<std::process::Output, String> {
        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
        Command::new("timeout")
            .arg("1800")
            .arg(cargo)
            .current_dir(dir)
            .args(args)
            .output()
            .map_err(|e| format!("failed to run cargo: {e}"))
    }

    /// The steps in the order of TRD 0004 section 3.
    fn check_in(&self, tmp: &Path, edge: &Edge) -> Result<(), Failure> {
        copy_tree(&self.root, tmp)?;
        let plan = plan(&self.members, edge)?;
        // 1. C's entries for D become `=L` from the registry.
        Self::rewrite_in(
            tmp,
            self.member(&edge.from)?,
            &edge.to,
            &Pin::Exact(edge.lower),
        )?;
        // 2. Every other member C reaches that has a path entry for D loses the path and keeps its requirement.
        for manifest in &plan.unpath {
            let member = self
                .members
                .iter()
                .find(|m| &m.manifest == manifest)
                .ok_or_else(|| format!("no member has the manifest {}", manifest.display()))?;
            Self::rewrite_in(tmp, member, &edge.to, &Pin::Keep)?;
        }
        // 3. Every other publishable member, also inside registry D, comes from this tree.
        let root_manifest = tmp.join("Cargo.toml");
        let text = fs::read_to_string(&root_manifest)
            .map_err(|e| format!("read the root manifest: {e}"))?;
        fs::write(&root_manifest, add_patch_section(&text, &plan.patches)?)
            .map_err(|e| format!("write the root manifest: {e}"))?;
        let lock_path = tmp.join("Cargo.lock");
        let before = fs::read_to_string(&lock_path).unwrap_or_default();
        // 4. An unlocked `cargo metadata` adds the registry copy of D to the lock file and leaves every
        // other locked package where it is; `cargo update --precise` cannot, as D is not in the lock yet.
        let meta = Self::cargo(tmp, &["metadata", "--format-version", "1"])?;
        if !meta.status.success() {
            return Err(Failure::Setup(format!(
                "resolution failed (a third-party or registry problem, or a requirement no version satisfies; not \
                 necessarily a floor failure):\n{}",
                String::from_utf8_lossy(&meta.stderr)
            )));
        }
        let after = fs::read_to_string(&lock_path).map_err(|e| e.to_string())?;
        // 5. Nothing but D (and what it needs) was added to the lock file.
        lock_diff_only_adds_or_touches(&before, &after, &edge.to)?;
        // 6. Every workspace crate other than D is a single copy from this tree.
        let resolved: Value = serde_json::from_slice(&meta.stdout).unwrap_or(Value::Null);
        if let Some(why) = registry_failure(&after, &self.members, &edge.to, &resolved) {
            return Err(Failure::Setup(why));
        }
        // 7. The build itself.
        let check = Self::cargo(tmp, &["check", "-p", &edge.from, "--locked"])?;
        if check.status.success() {
            Ok(())
        } else {
            Err(Failure::Build(
                String::from_utf8_lossy(&check.stderr).into_owned(),
            ))
        }
    }
}

impl Builder for CargoBuilder {
    fn check(&self, edge: &Edge) -> Result<(), Failure> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let tmp = std::env::temp_dir().join(format!(
            "check-floors-{}-{}-{nanos}",
            std::process::id(),
            edge.from
        ));
        let result = self.check_in(&tmp, edge);
        // Best effort: a leftover temp directory is not a check failure.
        let _ = fs::remove_dir_all(&tmp);
        result
    }
}

/// Reads the workspace edges to check with `cargo metadata --locked`.
///
/// # Errors
///
/// Returns a message when `cargo metadata` fails or its output cannot be read.
pub fn workspace_edges(root: &Path) -> Result<Vec<Edge>, String> {
    edges(&workspace_metadata(root)?)
}

/// Runs `cargo metadata --locked` in `root`.
fn workspace_metadata(root: &Path) -> Result<Value, String> {
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let output = Command::new(cargo)
        .current_dir(root)
        .args(["metadata", "--format-version", "1", "--locked"])
        .output()
        .map_err(|e| format!("failed to run cargo metadata: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo metadata failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_slice(&output.stdout).map_err(|e| format!("invalid cargo metadata: {e}"))
}

/// Runs the check over the workspace at `root`.
///
/// # Errors
///
/// Returns a message when `cargo metadata` or the registry cannot be read.
pub fn run(root: &Path) -> Result<Vec<String>, String> {
    let metadata = workspace_metadata(root)?;
    let edges = edges(&metadata)?;
    if edges.is_empty() {
        return Err("found no workspace dependency edge with a path and a version".to_owned());
    }
    let builder = CargoBuilder::new(root, members(&metadata)?);
    check_edges(&edges, &CurlRegistry, &builder)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use serde_json::json;

    use super::*;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    fn rewrite_manifest(manifest: &str, dep: &str, lower: Version) -> Result<String, String> {
        rewrite_entries(manifest, dep, &Pin::Exact(lower)).map(|(text, _)| text)
    }

    fn unpath_manifest(manifest: &str, dep: &str) -> Result<String, String> {
        rewrite_entries(manifest, dep, &Pin::Keep).map(|(text, _)| text)
    }

    fn edge(req: &str, local: &str) -> Edge {
        Edge {
            from: "client".into(),
            to: "core".into(),
            req: req.into(),
            lower: lower_bound(req).unwrap(),
            local: v(local),
        }
    }

    fn published(versions: &[&str]) -> Vec<Published> {
        versions
            .iter()
            .map(|s| Published {
                vers: (*s).into(),
                yanked: false,
            })
            .collect()
    }

    #[test]
    fn the_five_bound_forms() {
        assert_eq!(lower_bound("0.1").unwrap(), v("0.1.0"));
        assert_eq!(lower_bound("0.1.1").unwrap(), v("0.1.1"));
        assert_eq!(lower_bound("^0.1.2").unwrap(), v("0.1.2"));
        assert_eq!(lower_bound("=0.1.2").unwrap(), v("0.1.2"));
        assert_eq!(lower_bound(">=0.1, <0.3").unwrap(), v("0.1.0"));
    }

    #[test]
    fn other_requirement_shapes() {
        assert_eq!(lower_bound("~1.2").unwrap(), v("1.2.0"));
        assert_eq!(lower_bound("1").unwrap(), v("1.0.0"));
        assert_eq!(lower_bound(">=0.1.0, >=0.1.4, <0.2").unwrap(), v("0.1.4"));
        assert_eq!(lower_bound("0.1.*").unwrap(), v("0.1.0"));
        assert_eq!(lower_bound("1.2.3-alpha.1").unwrap(), v("1.2.3"));
        assert!(lower_bound("<0.3").is_err());
        assert!(lower_bound("not-a-version").is_err());
        assert_eq!(v("0.1.2").to_string(), "0.1.2");
    }

    #[test]
    fn index_paths() {
        assert_eq!(index_path("a"), "1/a");
        assert_eq!(index_path("ab"), "2/ab");
        assert_eq!(index_path("abc"), "3/a/abc");
        assert_eq!(index_path("llm-discovery"), "ll/m-/llm-discovery");
        assert_eq!(index_path("Serde"), "se/rd/serde");
    }

    #[test]
    fn index_bodies() {
        let body = "{\"name\":\"x\",\"vers\":\"0.1.0\",\"yanked\":false}\n{\"vers\":\"0.1.1\",\"yanked\":true}\n";
        let parsed = parse_index(body).unwrap();
        assert_eq!(parsed.len(), 2);
        assert!(parsed[1].yanked);
        assert!(parse_index("").is_err());
        assert!(parse_index("not json").is_err());
        assert!(parse_index("{\"yanked\":false}").is_err());
    }

    #[test]
    fn the_status_rule_fails_closed() {
        let body = "{\"vers\":\"0.1.0\"}\n";
        let ok = interpret(&format!("{body}\n200"), "u").unwrap().unwrap();
        assert_eq!(ok.len(), 1);
        assert_eq!(interpret("\n404", "u").unwrap(), None);
        for status in ["500", "503", "301", "000", ""] {
            assert!(
                interpret(&format!("{body}\n{status}"), "u").is_err(),
                "{status}"
            );
        }
        assert!(interpret("no newline", "u").is_err());
    }

    #[test]
    fn the_decision_table() {
        // D ships from this tree: unpublished local version, requirement equals it.
        let e = edge("0.1.2", "0.1.2");
        assert_eq!(decide(&e, Some(&published(&["0.1.1"]))), Verdict::Pass);
        assert_eq!(decide(&e, None), Verdict::Pass);
        // Local version already published: the lower bound must build.
        let e = edge("0.1.1", "0.1.1");
        assert_eq!(decide(&e, Some(&published(&["0.1.1"]))), Verdict::Build);
        // Lower bound on crates.io but below the local version.
        let e = edge("0.1", "0.1.2");
        assert_eq!(
            decide(&e, Some(&published(&["0.1.0", "0.1.1"]))),
            Verdict::Build
        );
        // Lower bound neither local nor published.
        let e = edge("0.1.5", "0.1.2");
        let Verdict::Fail(why) = decide(&e, Some(&published(&["0.1.1"]))) else {
            panic!("expected a failure");
        };
        assert!(why.contains("raise the requirement to 0.1.2"), "{why}");
        // Never published and requirement differs from the local version.
        assert!(matches!(
            decide(&edge("0.1.1", "0.1.2"), None),
            Verdict::Fail(_)
        ));
        // A yanked lower bound cannot be built against.
        let yanked = vec![Published {
            vers: "0.1.1".into(),
            yanked: true,
        }];
        assert!(matches!(
            decide(&edge("0.1.1", "0.1.1"), Some(&yanked)),
            Verdict::Fail(_)
        ));
    }

    struct FakeRegistry(Result<Option<Vec<Published>>, String>);

    impl Registry for FakeRegistry {
        fn versions(&self, _: &str) -> Result<Option<Vec<Published>>, String> {
            self.0.clone()
        }
    }

    struct FakeBuilder {
        result: Result<(), Failure>,
        calls: RefCell<u32>,
    }

    impl FakeBuilder {
        fn new(result: Result<(), Failure>) -> Self {
            Self {
                result,
                calls: RefCell::new(0),
            }
        }
    }

    impl Builder for FakeBuilder {
        fn check(&self, _: &Edge) -> Result<(), Failure> {
            *self.calls.borrow_mut() += 1;
            self.result.clone()
        }
    }

    #[test]
    fn a_registry_failure_fails_the_whole_check() {
        for why in ["HTTP 500", "timeout"] {
            let registry = FakeRegistry(Err(why.into()));
            let builder = FakeBuilder::new(Ok(()));
            let res = check_edges(&[edge("0.1.1", "0.1.1")], &registry, &builder);
            assert_eq!(res.unwrap_err(), why);
            assert_eq!(*builder.calls.borrow(), 0);
        }
    }

    #[test]
    fn a_failing_build_is_reported_with_the_fix() {
        let registry = FakeRegistry(Ok(Some(published(&["0.1.1"]))));
        let builder = FakeBuilder::new(Err(Failure::Build("error[E0599]: no method".into())));
        let problems = check_edges(&[edge("0.1.1", "0.1.2")], &registry, &builder).unwrap();
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("client -> core"));
        assert!(problems[0].contains("raise the requirement to 0.1.2"));
        assert!(problems[0].contains("E0599"));
    }

    #[test]
    fn a_setup_failure_is_reported_as_is_and_never_as_a_release_hint() {
        let registry = FakeRegistry(Ok(Some(published(&["0.1.1"]))));
        for local in ["0.1.1", "0.1.2"] {
            let builder = FakeBuilder::new(Err(Failure::Setup("two copies of x".into())));
            let problems = check_edges(&[edge("0.1.1", local)], &registry, &builder).unwrap();
            assert_eq!(problems, vec!["client -> core: two copies of x".to_owned()]);
            assert!(!problems[0].contains("release core first"));
            assert!(!problems[0].contains("raise the requirement to"));
        }
        assert_eq!(
            Failure::from("x".to_owned()),
            Failure::Setup("x".to_owned())
        );
    }

    #[test]
    fn a_failing_build_at_the_local_version_says_to_release_the_dependency_first() {
        // The requirement already names this tree's version and that version is published, so raising the
        // requirement would change nothing: the published release lacks items the crate uses.
        let registry = FakeRegistry(Ok(Some(published(&["0.1.1"]))));
        let builder = FakeBuilder::new(Err(Failure::Build("error[E0599]: no method".into())));
        let problems = check_edges(&[edge("0.1.1", "0.1.1")], &registry, &builder).unwrap();
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("client -> core"), "{}", problems[0]);
        assert!(
            problems[0].contains("lacks items client uses"),
            "{}",
            problems[0]
        );
        assert!(
            problems[0].contains("release core first"),
            "{}",
            problems[0]
        );
        assert!(
            !problems[0].contains("raise the requirement"),
            "{}",
            problems[0]
        );
        assert!(problems[0].contains("E0599"));
    }

    #[test]
    fn passing_edges_do_not_build_and_building_edges_pass() {
        let builder = FakeBuilder::new(Ok(()));
        let ship = FakeRegistry(Ok(None));
        assert!(
            check_edges(&[edge("0.1.0", "0.1.0")], &ship, &builder)
                .unwrap()
                .is_empty()
        );
        assert_eq!(*builder.calls.borrow(), 0);
        let live = FakeRegistry(Ok(Some(published(&["0.1.1"]))));
        assert!(
            check_edges(&[edge("0.1.1", "0.1.1")], &live, &builder)
                .unwrap()
                .is_empty()
        );
        assert_eq!(*builder.calls.borrow(), 1);
    }

    fn metadata() -> Value {
        json!({
            "workspace_root": "/w",
            "workspace_members": ["core 0.1.1", "client 0.1.0", "tui 0.1.1", "xtask 0.0.0"],
            "packages": [
                {"id": "core 0.1.1", "name": "core", "version": "0.1.1", "publish": null,
                 "manifest_path": "/w/core/Cargo.toml", "dependencies": []},
                {"id": "client 0.1.0", "name": "client", "version": "0.1.0", "publish": null,
                 "manifest_path": "/w/client/Cargo.toml", "dependencies": [
                    {"name": "core", "req": "^0.1.1", "kind": null, "path": "/w/core"},
                    {"name": "core", "req": "^0.1.1", "kind": "dev", "path": "/w/core"},
                    {"name": "serde", "req": "^1", "kind": null, "path": null}
                ]},
                {"id": "tui 0.1.1", "name": "tui", "version": "0.1.1", "publish": null,
                 "manifest_path": "/w/tui/Cargo.toml", "dependencies": [
                    {"name": "core", "req": "^0.1.1", "kind": null, "path": "/w/core"},
                    {"name": "client", "req": "^0.1", "kind": null, "path": "/w/client"}
                ]},
                {"id": "xtask 0.0.0", "name": "xtask", "version": "0.0.0", "publish": [],
                 "manifest_path": "/w/xtask/Cargo.toml", "dependencies": [
                    {"name": "core", "req": "^0.1.1", "kind": null, "path": "/w/core"}
                ]},
                {"id": "outsider 1.0.0", "name": "outsider", "version": "1.0.0", "dependencies": []}
            ]
        })
    }

    #[test]
    fn edges_are_normal_path_and_version_edges_of_publishable_packages() {
        let found = edges(&metadata()).unwrap();
        let names: Vec<(&str, &str, String)> = found
            .iter()
            .map(|e| (e.from.as_str(), e.to.as_str(), e.lower.to_string()))
            .collect();
        assert_eq!(
            names,
            vec![
                ("client", "core", "0.1.1".to_owned()),
                ("tui", "client", "0.1.0".to_owned()),
                ("tui", "core", "0.1.1".to_owned()),
            ]
        );
        assert_eq!(found[1].local, v("0.1.0"));
    }

    #[test]
    fn malformed_metadata_is_an_error() {
        assert!(edges(&json!({})).is_err());
        assert!(edges(&json!({"workspace_members": [], "packages": []})).is_err());
    }

    const CLIENT_MANIFEST: &str = r#"[package]
name = "client"

[dependencies]
llm-discovery = { path = "../llm-discovery", version = "0.1.1", default-features = false }
serde = "1"

[dev-dependencies]
llm-discovery = { path = "../llm-discovery", version = "0.1.1", features = ["blocking"] }
"#;

    #[test]
    fn the_manifest_rewrite_pins_the_floor_and_drops_the_path() {
        let out = rewrite_manifest(CLIENT_MANIFEST, "llm-discovery", v("0.1.1")).unwrap();
        assert!(
            out.contains(r#"llm-discovery = { version = "=0.1.1", default-features = false }"#)
        );
        assert!(out.contains(r#"llm-discovery = { version = "=0.1.1", features = ["blocking"] }"#));
        assert!(!out.contains("path ="));
        assert!(out.contains("serde = \"1\""));
    }

    #[test]
    fn the_manifest_rewrite_fails_closed() {
        assert!(rewrite_manifest(CLIENT_MANIFEST, "absent", v("0.1.1")).is_err());
        let ws = "[dependencies]\nllm-discovery = { workspace = true }\n";
        assert!(rewrite_manifest(ws, "llm-discovery", v("0.1.1")).is_err());
        let nov = "[dependencies]\nllm-discovery = { path = \"../x\" }\n";
        assert!(rewrite_manifest(nov, "llm-discovery", v("0.1.1")).is_err());
        let outside = "[package]\nllm-discovery = { path = \"x\", version = \"1\" }\n";
        assert!(rewrite_manifest(outside, "llm-discovery", v("0.1.1")).is_err());
    }

    #[test]
    fn the_lock_diff_may_only_touch_the_dependency() {
        let before = "[[package]]\nname = \"a\"\nversion = \"1.0.0\"\n\n[[package]]\nname = \"core\"\nversion = \"0.1.1\"\n";
        let added = format!(
            "{before}\n[[package]]\nname = \"core\"\nversion = \"0.1.1\"\nsource = \"registry+x\"\n\n[[package]]\nname = \"new\"\nversion = \"2.0.0\"\n"
        );
        assert!(lock_diff_only_adds_or_touches(before, &added, "core").is_ok());
        let moved = before.replace("1.0.0", "1.0.1");
        let err = lock_diff_only_adds_or_touches(before, &moved, "core").unwrap_err();
        assert!(err.contains("a 1.0.0"), "{err}");
        let dropped = "[[package]]\nname = \"a\"\nversion = \"1.0.0\"\n";
        assert!(lock_diff_only_adds_or_touches(before, dropped, "core").is_ok());
    }

    #[test]
    fn a_trailing_patch_unused_block_does_not_alter_the_last_package() {
        let lock = "[[package]]\nname = \"a\"\nversion = \"1.0.0\"\n\n[[package]]\nname = \"core\"\nversion = \"0.1.1\"\nsource = \"registry+x\"\ndependencies = [\n \"a\",\n]\n";
        let with_unused = format!(
            "{lock}\n[[patch.unused]]\nname = \"ghost\"\nversion = \"9.9.9\"\n\n[metadata]\nname = \"zzz\"\n"
        );
        assert_eq!(lock_entries(lock), lock_entries(&with_unused));
        assert_eq!(lock_entries(lock).len(), 2);
        assert!(lock_diff_only_adds_or_touches(lock, &with_unused, "core").is_ok());
    }

    fn meta_members() -> Vec<Member> {
        members(&metadata()).unwrap()
    }

    fn find_edge(from: &str, to: &str) -> Edge {
        edges(&metadata())
            .unwrap()
            .into_iter()
            .find(|e| e.from == from && e.to == to)
            .unwrap()
    }

    #[test]
    fn members_are_read_from_the_metadata() {
        let all = meta_members();
        let names: Vec<&str> = all.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["core", "client", "tui", "xtask"]);
        assert_eq!(all[1].manifest, PathBuf::from("client/Cargo.toml"));
        assert_eq!(all[1].rel_dir(), "client");
        assert!(all[0].publishable && !all[3].publishable);
        assert_eq!(all[1].version, v("0.1.0"));
        let kinds: Vec<DepKind> = all[1].deps.iter().map(|d| d.kind).collect();
        assert_eq!(kinds, [DepKind::Normal, DepKind::Dev, DepKind::Normal]);
        assert!(all[1].deps[0].path && !all[1].deps[2].path);
        assert_eq!(all[1].deps[0].req, "^0.1.1");
    }

    #[test]
    fn member_parsing_fails_closed() {
        let mut no_root = metadata();
        no_root.as_object_mut().unwrap().remove("workspace_root");
        assert!(members(&no_root).is_err());
        let mut outside = metadata();
        outside["packages"][0]["manifest_path"] = json!("/elsewhere/Cargo.toml");
        assert!(members(&outside).unwrap_err().contains("outside"));
        let mut bad_kind = metadata();
        bad_kind["packages"][1]["dependencies"][0]["kind"] = json!("weird");
        assert!(members(&bad_kind).is_err());
        let mut build = metadata();
        build["packages"][1]["dependencies"][2]["kind"] = json!("build");
        assert_eq!(members(&build).unwrap()[1].deps[2].kind, DepKind::Build);
        let mut no_manifest = metadata();
        no_manifest["packages"][0]
            .as_object_mut()
            .unwrap()
            .remove("manifest_path");
        assert!(members(&no_manifest).is_err());
    }

    #[test]
    fn the_root_member_is_patched_as_a_dot() {
        let mut root = meta_members();
        root[0].manifest = PathBuf::from("Cargo.toml");
        assert_eq!(root[0].rel_dir(), ".");
    }

    fn patch_names(plan: &Plan) -> Vec<&str> {
        plan.patches.iter().map(|(n, _)| n.as_str()).collect()
    }

    #[test]
    fn plan_for_tui_to_client_patches_core_and_tui() {
        let plan = plan(&meta_members(), &find_edge("tui", "client")).unwrap();
        assert_eq!(patch_names(&plan), ["core", "tui"]);
        assert_eq!(plan.patches[0], ("core".to_owned(), "core".to_owned()));
        assert!(plan.unpath.is_empty());
    }

    #[test]
    fn plan_for_tui_to_core_unpaths_the_client() {
        let plan = plan(&meta_members(), &find_edge("tui", "core")).unwrap();
        assert_eq!(patch_names(&plan), ["client", "tui"]);
        assert_eq!(plan.unpath, [PathBuf::from("client/Cargo.toml")]);
    }

    #[test]
    fn plan_for_client_to_core_unpaths_nothing() {
        let plan = plan(&meta_members(), &find_edge("client", "core")).unwrap();
        assert_eq!(patch_names(&plan), ["client", "tui"]);
        assert!(plan.unpath.is_empty());
    }

    #[test]
    fn plan_ignores_dev_only_reach_and_unknown_members() {
        // A dev dependency of C is not built by `cargo check -p C`, so it is not unpathed.
        let mut m = meta_members();
        let tui = m.iter_mut().find(|x| x.name == "tui").unwrap();
        tui.deps.retain(|d| d.name != "client");
        tui.deps.push(Dep {
            name: "client".into(),
            req: "^0.1".into(),
            kind: DepKind::Dev,
            path: true,
        });
        assert!(
            plan(&m, &find_edge("tui", "core"))
                .unwrap()
                .unpath
                .is_empty()
        );
        let ghost = Edge {
            from: "ghost".into(),
            ..find_edge("tui", "core")
        };
        assert!(plan(&m, &ghost).is_err());
        let ghost_to = Edge {
            to: "ghost".into(),
            ..find_edge("tui", "core")
        };
        assert!(plan(&m, &ghost_to).is_err());
    }

    #[test]
    fn plan_reports_the_upward_conflict_as_raise() {
        for req in ["^0.1.3", "^0.2.0"] {
            let mut m = metadata();
            m["packages"][1]["dependencies"][0]["req"] = json!(req);
            let found = members(&m).unwrap();
            // tui -> core has floor 0.1.1; the client it reaches requires core above that.
            let edge = edges(&m)
                .unwrap()
                .into_iter()
                .find(|e| e.from == "tui" && e.to == "core")
                .unwrap();
            let err = plan(&found, &edge).unwrap_err();
            assert!(err.contains("raise"), "{err}");
            assert!(err.contains("client requires core"), "{err}");
        }
        // A requirement at or below the floor is fine.
        let mut m = metadata();
        m["packages"][1]["dependencies"][0]["req"] = json!("^0.1.0");
        let found = members(&m).unwrap();
        assert!(plan(&found, &find_edge("tui", "core")).is_ok());
        // An unreadable requirement is an error too.
        m["packages"][1]["dependencies"][0]["req"] = json!("<0.3");
        assert!(plan(&members(&m).unwrap(), &find_edge("tui", "core")).is_err());
    }

    #[test]
    fn unpath_keeps_the_requirement_and_every_other_key() {
        let out = unpath_manifest(CLIENT_MANIFEST, "llm-discovery").unwrap();
        assert!(out.contains(r#"llm-discovery = { version = "0.1.1", default-features = false }"#));
        assert!(!out.contains("=0.1.1"));
        assert!(out.contains("serde = \"1\""));
        // Cargo rejects mixed sources for one package, so the dev entry is unpathed as well.
        assert!(out.contains(r#"llm-discovery = { version = "0.1.1", features = ["blocking"] }"#));
        assert!(!out.contains("path ="));
    }

    #[test]
    fn a_dev_only_path_entry_is_not_unpathed_and_a_version_less_dev_entry_fails_closed() {
        let manifest = "[dependencies]\ncore = { path = \"../core\", version = \"0.1\" }\n\n[dev-dependencies]\ncore = { path = \"../core\" }\n";
        assert!(unpath_manifest(manifest, "core").is_err());
        // A member whose only path entry is a dev entry is not unpathed.
        let mut m = metadata();
        m["packages"][1]["dependencies"][0]["kind"] = json!("dev");
        let found = members(&m).unwrap();
        let planned = plan(&found, &find_edge("tui", "core")).unwrap();
        assert!(planned.unpath.is_empty(), "{:?}", planned.unpath);
    }

    #[test]
    fn renamed_and_table_form_entries_fail_closed() {
        let renamed = "[dependencies]\ncore = { path = \"../core\", version = \"0.1\" }\nother = { package = \"core\", path = \"../core\", version = \"0.1\" }\n";
        for pin in [Pin::Keep, Pin::Exact(v("0.1.0"))] {
            let err = rewrite_entries(renamed, "core", &pin).unwrap_err();
            assert!(err.contains("renamed"), "{err}");
        }
        for header in [
            "[dependencies.core]",
            "[target.'cfg(unix)'.dependencies.core]",
            "[build-dependencies.\"core\"]",
        ] {
            let table = format!(
                "[dependencies]\ncore = {{ path = \"../core\", version = \"0.1\" }}\n\n{header}\npath = \"../core\"\n"
            );
            let err = rewrite_entries(&table, "core", &Pin::Keep).unwrap_err();
            assert!(err.contains("table-form"), "{err}");
        }
    }

    #[test]
    fn an_entry_that_cargo_reports_but_the_rewrite_missed_is_an_error() {
        // Cargo reports two path entries for tui -> core (the fixture has one; a second is added here).
        let mut m = metadata();
        let extra = json!({"name": "core", "req": "^0.1.1", "kind": null, "path": "/w/core"});
        m["packages"][2]["dependencies"]
            .as_array_mut()
            .unwrap()
            .push(extra);
        let member = members(&m)
            .unwrap()
            .into_iter()
            .find(|x| x.name == "tui")
            .unwrap();
        let expected = member
            .deps
            .iter()
            .filter(|d| d.name == "core" && d.path)
            .count();
        assert_eq!(expected, 2);
        // The manifest has only one inline path entry (the other would be a dotted `core.path = ".."`).
        let one = "[dependencies]\ncore = { path = \"../core\", version = \"0.1\" }\nmore = { path = \"../x\", version = \"1\" }\n";
        let err = rewrite_member(one, &member, "core", &Pin::Keep).unwrap_err();
        assert!(
            err.contains("removed the path of 1 `core` entries but cargo reports 2"),
            "{err}"
        );
        // A registry-only target entry is rewritten but must not hide the missed path entry.
        let hidden =
            format!("{one}[target.'cfg(unix)'.dependencies]\ncore = {{ version = \"0.1\" }}\n");
        assert!(rewrite_member(&hidden, &member, "core", &Pin::Keep).is_err());
        // Two path entries removed: equal to what cargo reports.
        let two = format!(
            "{one}[target.'cfg(unix)'.dependencies]\ncore = {{ path = \"../core\", version = \"0.1\" }}\n"
        );
        assert!(rewrite_member(&two, &member, "core", &Pin::Keep).is_ok());
        // More path lines than cargo reports is a mismatch too.
        let three = format!(
            "{two}[target.'cfg(windows)'.dependencies]\ncore = {{ path = \"../core\", version = \"0.1\" }}\n"
        );
        assert!(rewrite_member(&three, &member, "core", &Pin::Keep).is_err());
    }

    #[test]
    fn unpath_fails_closed() {
        assert!(unpath_manifest(CLIENT_MANIFEST, "absent").is_err());
        let ws = "[dependencies]\nllm-discovery = { workspace = true }\n";
        assert!(unpath_manifest(ws, "llm-discovery").is_err());
        let nov = "[dependencies]\nllm-discovery = { path = \"../x\" }\n";
        assert!(unpath_manifest(nov, "llm-discovery").is_err());
    }

    #[test]
    fn the_patch_section_is_appended_with_forward_slashes() {
        let patches = vec![
            ("core".to_owned(), "crates/core".to_owned()),
            ("tui".to_owned(), "crates/tui".to_owned()),
        ];
        let out = add_patch_section("[workspace]\nmembers = [\"crates/*\"]", &patches).unwrap();
        assert_eq!(
            out,
            "[workspace]\nmembers = [\"crates/*\"]\n\n[patch.crates-io]\ncore = { path = \"crates/core\" }\ntui = { path = \"crates/tui\" }\n"
        );
        for existing in [
            "[patch.crates-io]\nx = { path = \"x\" }\n",
            "[patch.\"crates-io\"]\n",
            "[ patch . crates-io ]\n",
            "[patch]\ncrates-io = { x = { path = \"x\" } }\n",
            "[patch.\"https://github.com/rust-lang/crates.io-index\"]\n",
            "patch.crates-io.x = { path = \"x\" }\n[workspace]\n",
        ] {
            let err = add_patch_section(existing, &patches).unwrap_err();
            assert!(err.contains("[patch.crates-io]"), "{err}");
        }
        // A patch for another registry is not ours to refuse.
        assert!(add_patch_section("[patch.\"https://example.com/idx\"]\n", &patches).is_ok());
    }

    #[test]
    fn patch_names_and_directories_are_escaped() {
        let patches = vec![
            ("odd name".to_owned(), "a\"b\\c".to_owned()),
            ("plain_1-x".to_owned(), "d".to_owned()),
        ];
        let out = add_patch_section("", &patches).unwrap();
        assert!(
            out.contains("\"odd name\" = { path = \"a\\\"b\\\\c\" }"),
            "{out}"
        );
        assert!(out.contains("plain_1-x = { path = \"d\" }"), "{out}");
        assert_eq!(toml_string("a\nb\t\r"), "\"a\\nb\\t\\r\"");
    }

    const REG: &str = "source = \"registry+https://github.com/rust-lang/crates.io-index\"";

    fn lock_pkg(name: &str, version: &str, registry: bool) -> String {
        let source = if registry {
            format!("{REG}\n")
        } else {
            String::new()
        };
        format!("[[package]]\nname = \"{name}\"\nversion = \"{version}\"\n{source}\n")
    }

    fn real_members() -> Vec<Member> {
        ["llm-discovery", "llm-discovery-client", "llm-discovery-tui"]
            .into_iter()
            .map(|name| Member {
                name: name.to_owned(),
                version: v("0.1.2"),
                publishable: true,
                manifest: PathBuf::from(format!("crates/{name}/Cargo.toml")),
                deps: Vec::new(),
            })
            .collect()
    }

    #[test]
    fn two_copies_of_a_sibling_fail_the_invariant() {
        // The failing shape of run 49017630768: path core, plus the registry core that the registry client uses.
        let lock = format!(
            "{}{}{}{}",
            lock_pkg("llm-discovery", "0.1.2", false),
            lock_pkg("llm-discovery", "0.1.2", true),
            lock_pkg("llm-discovery-client", "0.1.0", true),
            lock_pkg("llm-discovery-tui", "0.1.2", false)
        );
        let err = registry_copies(&lock, &real_members(), "llm-discovery-client").unwrap_err();
        assert!(err.contains("llm-discovery 0.1.2"), "{err}");
        assert!(!err.contains("llm-discovery-tui"), "{err}");
    }

    #[test]
    fn the_patched_shape_passes_the_invariant() {
        let lock = format!(
            "{}{}{}{}{}",
            lock_pkg("llm-discovery", "0.1.2", false),
            lock_pkg("llm-discovery-client", "0.1.0", true),
            lock_pkg("llm-discovery-tui", "0.1.2", false),
            lock_pkg("serde", "1.0.0", true),
            "[[patch.unused]]\nname = \"llm-discovery\"\nversion = \"0.1.2\"\n"
        );
        assert!(registry_copies(&lock, &real_members(), "llm-discovery-client").is_ok());
        // A registry entry for D itself is allowed.
        let own = lock_pkg("llm-discovery", "0.1.2", true);
        assert!(registry_copies(&own, &real_members(), "llm-discovery").is_ok());
    }

    #[test]
    fn only_publishable_members_count_and_dependency_may_not_appear_twice() {
        // A `publish = false` member of the same name as a registry crate is not a sibling copy.
        let mut members = real_members();
        members[1].publishable = false;
        let lock = format!(
            "{}{}",
            lock_pkg("llm-discovery", "0.1.2", false),
            lock_pkg("llm-discovery-client", "0.1.0", true)
        );
        assert!(registry_copies(&lock, &members, "llm-discovery").is_ok());
        assert!(registry_copies(&lock, &real_members(), "llm-discovery").is_err());
        // Two crates.io versions of D itself are two copies.
        let twice = format!(
            "{}{}",
            lock_pkg("llm-discovery", "0.1.0", true),
            lock_pkg("llm-discovery", "0.1.2", true)
        );
        let err = registry_copies(&twice, &real_members(), "llm-discovery").unwrap_err();
        assert!(err.contains("2 versions (0.1.0, 0.1.2)"), "{err}");
    }

    #[test]
    fn the_registry_requirement_is_read_from_the_metadata() {
        let m = json!({"packages": [
            {"name": "client", "version": "0.1.0", "source": "path+file:///w", "dependencies": []},
            {"name": "client", "version": "0.1.0",
             "source": "registry+https://github.com/rust-lang/crates.io-index",
             "dependencies": [
                {"name": "core", "req": "^0.1.2", "kind": "dev"},
                {"name": "core", "req": "^0.1.2", "kind": null}
             ]}
        ]});
        assert_eq!(
            registry_requirement(&m, "client", "core").unwrap(),
            "crates.io client 0.1.0 requires core \"^0.1.2\""
        );
        assert_eq!(registry_requirement(&m, "client", "other"), None);
        assert_eq!(registry_requirement(&m, "absent", "core"), None);
        assert_eq!(registry_requirement(&json!({}), "client", "core"), None);
    }

    #[test]
    fn the_failure_message_quotes_only_the_duplicated_siblings() {
        // Registry client 0.1.0 needs core ^0.1.2 and tui ^0.1.0; only core is duplicated in the lock.
        let metadata = json!({"packages": [
            {"name": "llm-discovery-client", "version": "0.1.0",
             "source": "registry+https://github.com/rust-lang/crates.io-index",
             "dependencies": [
                {"name": "llm-discovery", "req": "^0.1.2", "kind": null},
                {"name": "llm-discovery-tui", "req": "^0.1.0", "kind": null}
             ]}
        ]});
        let lock = format!(
            "{}{}{}{}",
            lock_pkg("llm-discovery", "0.1.2", false),
            lock_pkg("llm-discovery", "0.1.2", true),
            lock_pkg("llm-discovery-client", "0.1.0", true),
            lock_pkg("llm-discovery-tui", "0.1.2", false)
        );
        let msg =
            registry_failure(&lock, &real_members(), "llm-discovery-client", &metadata).unwrap();
        assert!(msg.contains("requires llm-discovery \"^0.1.2\""), "{msg}");
        assert!(!msg.contains("llm-discovery-tui \"^0.1.0\""), "{msg}");
        // Without the metadata the base message stands alone; a clean lock gives no message.
        let bare =
            registry_failure(&lock, &real_members(), "llm-discovery-client", &Value::Null).unwrap();
        assert!(!bare.contains("which this tree does not satisfy"), "{bare}");
        let clean = lock_pkg("llm-discovery", "0.1.2", false);
        assert_eq!(
            registry_failure(&clean, &real_members(), "llm-discovery-client", &metadata),
            None
        );
    }

    #[test]
    fn a_trailing_comma_after_dropping_the_path_is_removed() {
        let manifest = "[dependencies]\ncore = { version = \"0.1\", path = \"../core\" }\n";
        let out = unpath_manifest(manifest, "core").unwrap();
        assert!(out.contains("core = { version = \"0.1\" }"), "{out}");
        let exact = rewrite_manifest(manifest, "core", v("0.1.0")).unwrap();
        assert!(exact.contains("core = { version = \"=0.1.0\" }"), "{exact}");
    }

    #[test]
    fn copy_tree_skips_target_and_git() {
        let base = std::env::temp_dir().join(format!("check-floors-test-{}", std::process::id()));
        let (src, dst) = (base.join("src"), base.join("dst"));
        for dir in ["a", "target", ".git"] {
            fs::create_dir_all(src.join(dir)).unwrap();
            fs::write(src.join(dir).join("f.txt"), "x").unwrap();
        }
        fs::write(src.join("Cargo.toml"), "x").unwrap();
        // A module directory called `target` below the root is source, not build output.
        fs::create_dir_all(src.join("a/target")).unwrap();
        fs::write(src.join("a/target/mod.rs"), "x").unwrap();
        copy_tree(&src, &dst).unwrap();
        assert!(dst.join("a/f.txt").exists() && dst.join("Cargo.toml").exists());
        assert!(dst.join("a/target/mod.rs").exists());
        assert!(!dst.join("target").exists() && !dst.join(".git").exists());
        fs::remove_dir_all(&base).unwrap();
    }
}
