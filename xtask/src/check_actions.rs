//! `cargo xtask check-actions`: every `uses:` in the workflows and composite actions is pinned by a
//! 40-hex SHA (or a `sha256:` digest for `docker://`), and each SHA equals what `git ls-remote`
//! reports for the tag in the trailing comment. No GitHub auth is needed.
//!
//! The check fails closed: zero workflow files, zero `uses:` lines, an unreadable entry, or a line
//! that mentions `uses` but does not match the strict `uses: value` form are all errors.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// One `uses:` reference found in a workflow or composite action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionUse {
    /// The file, for messages.
    pub file: String,
    /// The 1-based line number.
    pub line: usize,
    /// `owner/repo` (any sub-path removed), or the image for `docker://`.
    pub repo: String,
    /// The ref after `@`.
    pub reference: String,
    /// The tag in the trailing `# vX.Y.Z` comment, if present.
    pub tag: Option<String>,
    /// True for a `docker://` reference.
    pub docker: bool,
}

/// The result of parsing one file.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Parsed {
    /// The references that parsed.
    pub uses: Vec<ActionUse>,
    /// Lines that mention `uses` but do not match the strict form.
    pub problems: Vec<String>,
}

/// Splits a line into its code and its trailing comment. A `#` starts a comment only at the start
/// of the line or after whitespace.
fn split_comment(line: &str) -> (&str, Option<&str>) {
    let mut prev_blank = true;
    for (idx, ch) in line.char_indices() {
        if ch == '#' && prev_blank {
            return (&line[..idx], Some(line[idx + 1..].trim()));
        }
        prev_blank = ch.is_whitespace();
    }
    (line, None)
}

/// True when `code` contains `uses` as a whole word.
fn mentions_uses(code: &str) -> bool {
    let bytes = code.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-';
    code.match_indices("uses").any(|(idx, _)| {
        let before_ok = idx == 0 || !is_word(bytes[idx - 1]);
        let after_ok = bytes.get(idx + 4).is_none_or(|b| !is_word(*b));
        before_ok && after_ok
    })
}

/// Extracts the value of a strict `uses: value` line (an optional `- ` and plain spaces only).
fn strict_value(code: &str) -> Option<&str> {
    let t = code.trim_start_matches(' ');
    let t = t
        .strip_prefix("- ")
        .map_or(t, |rest| rest.trim_start_matches(' '));
    let value = t.strip_prefix("uses: ")?.trim_matches(' ');
    let value = ['"', '\'']
        .iter()
        .find_map(|q| value.strip_prefix(*q).and_then(|v| v.strip_suffix(*q)))
        .unwrap_or(value);
    let bad = |c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '{' | '}' | '[' | ']' | ',');
    (!value.is_empty() && !value.contains(bad)).then_some(value)
}

/// Parses the `uses:` lines of one file. Local (`./`) references are skipped.
pub fn parse_uses(file: &str, text: &str) -> Parsed {
    let mut parsed = Parsed::default();
    for (idx, raw) in text.lines().enumerate() {
        let (code, comment) = split_comment(raw);
        if !mentions_uses(code) {
            continue;
        }
        let at = format!("{file}:{}", idx + 1);
        let Some(value) = strict_value(code) else {
            parsed.problems.push(format!(
                "{at}: line mentions `uses` but is not the strict `uses: owner/repo@sha # tag` form"
            ));
            continue;
        };
        if value.starts_with("./") {
            continue;
        }
        let tag = comment.filter(|c| !c.is_empty()).map(str::to_owned);
        let (docker, body) = match value.strip_prefix("docker://") {
            Some(rest) => (true, rest),
            None => (false, value),
        };
        let (path, reference) = body.split_once('@').unwrap_or((body, ""));
        let repo = if docker {
            path.to_owned()
        } else {
            path.split('/').take(2).collect::<Vec<_>>().join("/")
        };
        parsed.uses.push(ActionUse {
            file: file.to_owned(),
            line: idx + 1,
            repo,
            reference: reference.to_owned(),
            tag,
            docker,
        });
    }
    parsed
}

fn is_full_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_sha256_digest(s: &str) -> bool {
    s.strip_prefix("sha256:")
        .is_some_and(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Tags and repo names are restricted so they cannot be read as git options or glob patterns.
fn is_safe_tag(tag: &str) -> bool {
    !tag.is_empty()
        && !tag.starts_with(['-', '.'])
        && tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'+' | b'/'))
}

fn is_safe_repo(repo: &str) -> bool {
    let mut parts = repo.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    [owner, name].iter().all(|p| {
        !p.is_empty()
            && !p.starts_with(['-', '.'])
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    })
}

/// Resolves a tag to the commit SHA it points at.
pub trait TagResolver {
    /// Returns the commit SHA for `tag` in `repo` (`owner/repo`), or an error message.
    fn resolve(&self, repo: &str, tag: &str) -> Result<String, String>;
}

/// Resolves tags with `git ls-remote` against github.com.
pub struct GitLsRemote;

impl TagResolver for GitLsRemote {
    fn resolve(&self, repo: &str, tag: &str) -> Result<String, String> {
        if !is_safe_repo(repo) {
            return Err(format!("`{repo}` is not a plain owner/repo name"));
        }
        if !is_safe_tag(tag) {
            return Err(format!("`{tag}` is not a plain tag name"));
        }
        let url = format!("https://github.com/{repo}.git");
        let direct = format!("refs/tags/{tag}");
        let peeled = format!("refs/tags/{tag}^{{}}");
        let output = Command::new("git")
            .args(["ls-remote", &url, &direct, &peeled])
            .output()
            .map_err(|e| format!("failed to run git ls-remote: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "git ls-remote {url} failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        parse_ls_remote(&String::from_utf8_lossy(&output.stdout), tag)
    }
}

/// Picks the commit SHA for exactly `refs/tags/{tag}` from `git ls-remote` output, preferring the
/// peeled (`^{}`) entry that an annotated tag adds. Other refs are ignored.
pub fn parse_ls_remote(output: &str, tag: &str) -> Result<String, String> {
    let direct_name = format!("refs/tags/{tag}");
    let peeled_name = format!("refs/tags/{tag}^{{}}");
    let mut direct = None;
    let mut peeled = None;
    for line in output.lines() {
        let Some((sha, name)) = line.split_once('\t') else {
            continue;
        };
        if !is_full_sha(sha) {
            continue;
        }
        if name == peeled_name {
            peeled = Some(sha.to_owned());
        } else if name == direct_name {
            direct = Some(sha.to_owned());
        }
    }
    peeled
        .or(direct)
        .ok_or_else(|| format!("tag {tag} not found"))
}

/// Checks one reference. Returns an error message when it is not acceptable.
pub fn check_use(action: &ActionUse, resolver: &dyn TagResolver) -> Result<(), String> {
    let at = format!("{}:{} ({})", action.file, action.line, action.repo);
    if action.docker {
        return if is_sha256_digest(&action.reference) {
            Ok(())
        } else {
            Err(format!(
                "{at}: docker reference `{}` is not pinned by `@sha256:<64 hex>`",
                action.reference
            ))
        };
    }
    if !is_full_sha(&action.reference) {
        return Err(format!(
            "{at}: `{}` is not pinned by a 40-hex SHA",
            action.reference
        ));
    }
    let Some(tag) = &action.tag else {
        return Err(format!("{at}: missing `# vX.Y.Z` comment naming the tag"));
    };
    let expected = resolver
        .resolve(&action.repo, tag)
        .map_err(|e| format!("{at}: {e}"))?;
    if !expected.eq_ignore_ascii_case(&action.reference) {
        return Err(format!(
            "{at}: SHA {} does not match tag {tag} ({expected})",
            action.reference
        ));
    }
    Ok(())
}

fn is_yaml(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext == "yml" || ext == "yaml")
}

/// Lists `.yml`/`.yaml` files under `dir`, recursively when `recursive`. A missing directory is an
/// empty list; any unreadable entry is an error.
fn collect_yaml(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if !dir.exists() {
        return Ok(());
    }
    let entries = fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("cannot read an entry of {}: {e}", dir.display()))?;
        let path = entry.path();
        let kind = entry
            .file_type()
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?;
        if kind.is_dir() {
            if recursive {
                collect_yaml(&path, true, out)?;
            }
        } else if is_yaml(&path) {
            out.push(path);
        }
    }
    Ok(())
}

/// Checks every workflow under `<root>/.github/workflows` and every composite action under
/// `<root>/.github/actions`. Returns the problems found.
///
/// # Errors
///
/// Returns a message when a directory or file cannot be read, when there are no workflow files, or
/// when no `uses:` line is found at all (a parser that sees nothing must not report success).
pub fn run(root: &Path, resolver: &dyn TagResolver) -> Result<Vec<String>, String> {
    let mut workflows = Vec::new();
    collect_yaml(&root.join(".github/workflows"), false, &mut workflows)?;
    if workflows.is_empty() {
        return Err("no workflow files found under .github/workflows".to_owned());
    }
    let mut files = workflows;
    collect_yaml(&root.join(".github/actions"), true, &mut files)?;
    files.sort();
    let mut problems = Vec::new();
    let mut total = 0usize;
    for path in files {
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let name = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .into_owned();
        let parsed = parse_uses(&name, &text);
        total += parsed.uses.len();
        problems.extend(parsed.problems);
        for action in &parsed.uses {
            if let Err(problem) = check_use(action, resolver) {
                problems.push(problem);
            }
        }
    }
    if total == 0 {
        return Err(
            "found no `uses:` lines in any workflow; the parser must not see nothing".to_owned(),
        );
    }
    Ok(problems)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "3d3c42e5aac5ba805825da76410c181273ba90b1";
    const DIGEST: &str = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    struct Fixed(&'static str);

    impl TagResolver for Fixed {
        fn resolve(&self, _repo: &str, _tag: &str) -> Result<String, String> {
            Ok(self.0.to_owned())
        }
    }

    struct Failing;

    impl TagResolver for Failing {
        fn resolve(&self, _repo: &str, _tag: &str) -> Result<String, String> {
            Err("network down".to_owned())
        }
    }

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("check-actions-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join(".github/workflows")).unwrap();
        dir
    }

    #[test]
    fn parses_uses_lines_and_skips_local() {
        let text = format!(
            "steps:\n  - uses: actions/checkout@{SHA} # v7.0.1\n  - uses: ./local\n  - uses: a/b/sub@main\n"
        );
        let parsed = parse_uses("ci.yml", &text);
        assert!(parsed.problems.is_empty());
        let uses = parsed.uses;
        assert_eq!(uses.len(), 2);
        assert_eq!(uses[0].repo, "actions/checkout");
        assert_eq!(uses[0].reference, SHA);
        assert_eq!(uses[0].tag.as_deref(), Some("v7.0.1"));
        assert_eq!(uses[0].line, 2);
        assert_eq!(uses[1].repo, "a/b");
        assert_eq!(uses[1].reference, "main");
    }

    #[test]
    fn quoted_values_are_accepted() {
        let parsed = parse_uses(
            "ci.yml",
            &format!("  uses: \"actions/checkout@{SHA}\" # v1"),
        );
        assert!(parsed.problems.is_empty());
        assert_eq!(parsed.uses[0].reference, SHA);
    }

    #[test]
    fn evasive_forms_are_reported_not_skipped() {
        for line in [
            "-\tuses: actions/checkout@v4",
            "- {uses: actions/checkout@v4}",
            "\"uses\": actions/checkout@v4",
            "- uses : actions/checkout@v4",
            "uses:actions/checkout@v4",
            "- uses: actions/checkout@v4 extra",
            "uses: 'actions/checkout@v4",
        ] {
            let parsed = parse_uses("ci.yml", line);
            assert!(parsed.uses.is_empty(), "{line}");
            assert_eq!(parsed.problems.len(), 1, "{line}");
        }
    }

    #[test]
    fn comments_and_unrelated_words_are_ignored() {
        let parsed = parse_uses(
            "ci.yml",
            "# uses: not a step\nname: reuses-cache\n  run: echo misuses\n",
        );
        assert_eq!(parsed, Parsed::default());
    }

    #[test]
    fn docker_references_need_a_digest() {
        let ok = parse_uses("ci.yml", &format!("- uses: docker://alpine:3@{DIGEST}"));
        assert_eq!(ok.uses.len(), 1);
        assert!(check_use(&ok.uses[0], &Failing).is_ok());
        for bad in ["docker://alpine:3", "docker://alpine@sha256:abc"] {
            let parsed = parse_uses("ci.yml", &format!("- uses: {bad}"));
            let err = check_use(&parsed.uses[0], &Failing).unwrap_err();
            assert!(err.contains("sha256"), "{err}");
        }
    }

    #[test]
    fn pinned_and_matching_passes() {
        let parsed = parse_uses(
            "ci.yml",
            &format!("- uses: actions/checkout@{SHA} # v7.0.1"),
        );
        assert!(check_use(&parsed.uses[0], &Fixed(SHA)).is_ok());
    }

    #[test]
    fn unpinned_reference_fails() {
        for reference in ["v4", "main", "3d3c42e"] {
            let parsed = parse_uses(
                "ci.yml",
                &format!("- uses: actions/checkout@{reference} # v4"),
            );
            let err = check_use(&parsed.uses[0], &Fixed(SHA)).unwrap_err();
            assert!(err.contains("not pinned"), "{err}");
        }
    }

    #[test]
    fn wrong_sha_fails() {
        let parsed = parse_uses(
            "ci.yml",
            &format!("- uses: actions/checkout@{SHA} # v7.0.1"),
        );
        let err = check_use(
            &parsed.uses[0],
            &Fixed("0123456789012345678901234567890123456789"),
        )
        .unwrap_err();
        assert!(err.contains("does not match tag v7.0.1"), "{err}");
    }

    #[test]
    fn resolver_error_is_reported() {
        let parsed = parse_uses(
            "ci.yml",
            &format!("- uses: actions/checkout@{SHA} # v7.0.1"),
        );
        let err = check_use(&parsed.uses[0], &Failing).unwrap_err();
        assert!(err.contains("network down"), "{err}");
    }

    #[test]
    fn missing_tag_comment_fails() {
        let parsed = parse_uses("ci.yml", &format!("- uses: actions/checkout@{SHA}"));
        let err = check_use(&parsed.uses[0], &Fixed(SHA)).unwrap_err();
        assert!(err.contains("missing"), "{err}");
    }

    #[test]
    fn ls_remote_prefers_the_peeled_commit_and_matches_names_exactly() {
        let a = "a".repeat(40);
        let b = "b".repeat(40);
        let c = "c".repeat(40);
        let out = format!("{a}\trefs/tags/v1\n{b}\trefs/tags/v1^{{}}\n");
        assert_eq!(parse_ls_remote(&out, "v1").unwrap(), b);
        assert_eq!(
            parse_ls_remote(&format!("{c}\trefs/tags/v1\n"), "v1").unwrap(),
            c
        );
        // A different tag listed after the wanted one must not win.
        let out = format!("{a}\trefs/tags/v1\n{b}\trefs/tags/v10\n{c}\trefs/tags/v1-rc^{{}}\n");
        assert_eq!(parse_ls_remote(&out, "v1").unwrap(), a);
        assert!(parse_ls_remote("", "v1").is_err());
        assert!(parse_ls_remote("garbage\trefs/tags/v1\n", "v1").is_err());
    }

    #[test]
    fn unsafe_names_never_reach_git() {
        for tag in ["--upload-pack=x", "", "v1*", "v1 v2", ".hidden"] {
            assert!(
                GitLsRemote.resolve("actions/checkout", tag).is_err(),
                "{tag}"
            );
        }
        for repo in ["actions", "a/b/c", "-x/y", "a/b;c", "a b/c"] {
            assert!(GitLsRemote.resolve(repo, "v1").is_err(), "{repo}");
        }
    }

    #[test]
    fn run_reports_problems_per_workflow() {
        let dir = temp_root("problems");
        let wf = dir.join(".github/workflows");
        fs::write(wf.join("ci.yml"), "- uses: actions/checkout@v4\n").unwrap();
        fs::write(wf.join("notes.txt"), "- uses: ignored@v1\n").unwrap();
        let problems = run(&dir, &Fixed(SHA)).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("ci.yml:1"), "{problems:?}");
    }

    #[test]
    fn run_scans_composite_actions() {
        let dir = temp_root("composite");
        fs::write(
            dir.join(".github/workflows/ci.yml"),
            format!("- uses: actions/checkout@{SHA} # v7.0.1\n"),
        )
        .unwrap();
        let act = dir.join(".github/actions/setup");
        fs::create_dir_all(&act).unwrap();
        fs::write(act.join("action.yml"), "- uses: evil/action@main\n").unwrap();
        let problems = run(&dir, &Fixed(SHA)).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("action.yml"), "{problems:?}");
    }

    #[test]
    fn run_fails_closed_on_empty_inputs() {
        let dir = temp_root("empty");
        let err = run(&dir, &Fixed(SHA)).unwrap_err();
        assert!(err.contains("no workflow files"), "{err}");
        fs::write(dir.join(".github/workflows/ci.yml"), "name: x\n").unwrap();
        let err = run(&dir, &Fixed(SHA)).unwrap_err();
        assert!(err.contains("no `uses:`"), "{err}");
        let missing = dir.join("nowhere");
        let err = run(&missing, &Fixed(SHA)).unwrap_err();
        fs::remove_dir_all(&dir).unwrap();
        assert!(err.contains("no workflow files"), "{err}");
    }
}
