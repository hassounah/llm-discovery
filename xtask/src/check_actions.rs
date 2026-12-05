//! `cargo xtask check-actions`: every `uses:` in the workflows is pinned by a 40-hex SHA, and each
//! SHA equals what `git ls-remote` reports for the tag in the trailing comment. No GitHub auth is
//! needed.

use std::fs;
use std::path::Path;
use std::process::Command;

/// One `uses:` reference found in a workflow file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActionUse {
    /// The workflow file, for messages.
    pub file: String,
    /// The 1-based line number.
    pub line: usize,
    /// `owner/repo` (any sub-path removed).
    pub repo: String,
    /// The ref after `@`.
    pub reference: String,
    /// The tag in the trailing `# vX.Y.Z` comment, if present.
    pub tag: Option<String>,
}

/// Parses the `uses:` lines of one workflow. Local (`./`) and `docker://` references are skipped.
pub fn parse_uses(file: &str, text: &str) -> Vec<ActionUse> {
    let mut found = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim_start().trim_start_matches("- ").trim_start();
        let Some(rest) = line.strip_prefix("uses:") else {
            continue;
        };
        let (value, comment) = match rest.split_once('#') {
            Some((v, c)) => (v.trim(), Some(c.trim().to_owned())),
            None => (rest.trim(), None),
        };
        let value = value.trim_matches(['"', '\'']);
        if value.starts_with("./") || value.starts_with("docker://") {
            continue;
        }
        let (path, reference) = value.split_once('@').unwrap_or((value, ""));
        let repo = path.split('/').take(2).collect::<Vec<_>>().join("/");
        found.push(ActionUse {
            file: file.to_owned(),
            line: idx + 1,
            repo,
            reference: reference.to_owned(),
            tag: comment.filter(|c| !c.is_empty()),
        });
    }
    found
}

fn is_full_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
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

/// Picks the commit SHA from `git ls-remote` output, preferring the peeled (`^{}`) entry that an
/// annotated tag adds.
pub fn parse_ls_remote(output: &str, tag: &str) -> Result<String, String> {
    let mut direct = None;
    let mut peeled = None;
    for line in output.lines() {
        let Some((sha, name)) = line.split_once('\t') else {
            continue;
        };
        if name.ends_with("^{}") {
            peeled = Some(sha.to_owned());
        } else {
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

/// Checks every workflow under `<root>/.github/workflows`. Returns the problems found.
///
/// # Errors
///
/// Returns a message when the workflow directory cannot be read.
pub fn run(root: &Path, resolver: &dyn TagResolver) -> Result<Vec<String>, String> {
    let dir = root.join(".github/workflows");
    let entries = fs::read_dir(&dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut problems = Vec::new();
    let mut files: Vec<_> = entries.filter_map(Result::ok).map(|e| e.path()).collect();
    files.sort();
    for path in files {
        let is_workflow = path
            .extension()
            .is_some_and(|ext| ext == "yml" || ext == "yaml");
        if !is_workflow {
            continue;
        }
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        for action in parse_uses(&name, &text) {
            if let Err(problem) = check_use(&action, resolver) {
                problems.push(problem);
            }
        }
    }
    Ok(problems)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "3d3c42e5aac5ba805825da76410c181273ba90b1";

    struct Fixed(&'static str);

    impl TagResolver for Fixed {
        fn resolve(&self, _repo: &str, _tag: &str) -> Result<String, String> {
            Ok(self.0.to_owned())
        }
    }

    #[test]
    fn parses_uses_lines_and_skips_local_and_docker() {
        let text = format!(
            "steps:\n  - uses: actions/checkout@{SHA} # v7.0.1\n  - uses: ./local\n  - uses: docker://alpine:3\n  - uses: a/b/sub@main\n"
        );
        let uses = parse_uses("ci.yml", &text);
        assert_eq!(uses.len(), 2);
        assert_eq!(uses[0].repo, "actions/checkout");
        assert_eq!(uses[0].reference, SHA);
        assert_eq!(uses[0].tag.as_deref(), Some("v7.0.1"));
        assert_eq!(uses[0].line, 2);
        assert_eq!(uses[1].repo, "a/b");
        assert_eq!(uses[1].reference, "main");
    }

    #[test]
    fn pinned_and_matching_passes() {
        let uses = parse_uses(
            "ci.yml",
            &format!("- uses: actions/checkout@{SHA} # v7.0.1"),
        );
        assert!(check_use(&uses[0], &Fixed(SHA)).is_ok());
    }

    #[test]
    fn unpinned_reference_fails() {
        for reference in ["v4", "main", "3d3c42e"] {
            let uses = parse_uses(
                "ci.yml",
                &format!("- uses: actions/checkout@{reference} # v4"),
            );
            let err = check_use(&uses[0], &Fixed(SHA)).unwrap_err();
            assert!(err.contains("not pinned"), "{err}");
        }
    }

    #[test]
    fn wrong_sha_fails() {
        let uses = parse_uses(
            "ci.yml",
            &format!("- uses: actions/checkout@{SHA} # v7.0.1"),
        );
        let err =
            check_use(&uses[0], &Fixed("0123456789012345678901234567890123456789")).unwrap_err();
        assert!(err.contains("does not match tag v7.0.1"), "{err}");
    }

    #[test]
    fn missing_tag_comment_fails() {
        let uses = parse_uses("ci.yml", &format!("- uses: actions/checkout@{SHA}"));
        let err = check_use(&uses[0], &Fixed(SHA)).unwrap_err();
        assert!(err.contains("missing"), "{err}");
    }

    #[test]
    fn ls_remote_prefers_the_peeled_commit() {
        let out = "aaaa\trefs/tags/v1\nbbbb\trefs/tags/v1^{}\n";
        assert_eq!(parse_ls_remote(out, "v1").unwrap(), "bbbb");
        assert_eq!(
            parse_ls_remote("cccc\trefs/tags/v1\n", "v1").unwrap(),
            "cccc"
        );
        assert!(parse_ls_remote("", "v1").is_err());
    }

    #[test]
    fn run_reports_problems_per_workflow() {
        let dir = std::env::temp_dir().join(format!("check-actions-{}", std::process::id()));
        let wf = dir.join(".github/workflows");
        fs::create_dir_all(&wf).unwrap();
        fs::write(wf.join("ci.yml"), "- uses: actions/checkout@v4\n").unwrap();
        fs::write(wf.join("notes.txt"), "- uses: ignored@v1\n").unwrap();
        let problems = run(&dir, &Fixed(SHA)).unwrap();
        fs::remove_dir_all(&dir).unwrap();
        assert_eq!(problems.len(), 1);
        assert!(problems[0].starts_with("ci.yml:1"));
    }
}
