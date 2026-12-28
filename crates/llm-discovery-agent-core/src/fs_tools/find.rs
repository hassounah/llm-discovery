//! `find_files` (TRD 4.4.1, D226-D228): files and folders by glob, sorted depth-first.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::glob::Glob;
use super::key::sandbox_with;
use super::run::{Stop, blocking, in_range, refuse};
use super::text::{Capped, echo, join_path, normalize_base};
use super::walk::{DepthFirst, End, Flow, Item, depth_first};
use crate::config::OutputCap;
use crate::fs_sandbox::{Access, EntryKind, Sandbox};
use crate::ids::BoxFuture;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// What `type` selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum EntryType {
    File,
    Dir,
    Any,
}

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    pub(super) glob: String,
    #[serde(default)]
    pub(super) path: Option<String>,
    #[serde(default, rename = "type")]
    pub(super) kind: Option<EntryType>,
    #[serde(default)]
    pub(super) max_depth: Option<u32>,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "find_files",
        "Find files by name or path glob under a folder: \"*.rs\" matches at any depth, \"src/*.rs\" from the \
         folder. To find text inside files, use search_text.",
        json!({
            "type": "object",
            "properties": {
                "glob": {
                    "type": "string",
                    "description": "glob such as \"*.rs\""
                },
                "path": {"type": "string"},
                "type": {
                    "type": "string",
                    "enum": ["file", "dir", "any"],
                    "description": "what to return (default file); links are always listed"
                },
                "max_depth": {"type": "integer", "minimum": 1, "maximum": 32},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000}
            },
            "required": ["glob"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct FindFiles {
    access: FsAccess,
}

impl FindFiles {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for FindFiles {
    fn spec(&self) -> ToolSpec {
        spec()
    }

    fn traits(&self) -> ToolTraits {
        ToolTraits::new()
            .with_read_only(true)
            .with_parallel_safe(true)
            .with_untrusted_output(true)
            .with_timeout(Duration::from_secs(20))
            .with_output_cap(OutputCap::new(12_000))
    }

    fn call(
        &self,
        call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            let args: Args = decode_arguments(&call)?;
            let access = self.access.clone();
            let admission = cx.decision().clone();
            let live = cx.clone();
            let limits = self.access.limits().clone();
            let text = blocking(&self.access, cx.cancel(), move |stop| {
                let path = args.path.as_deref().unwrap_or(".");
                let grants = live.live_grants();
                let sandbox =
                    sandbox_with(&access, &admission, grants.as_ref(), path, Access::Read)?;
                run(&sandbox, &limits, &args, stop)
            })
            .await?;
            Ok(ToolOutput::text(text))
        })
    }
}

/// The bytes kept free for the lines after the paths.
const TAIL_RESERVE: usize = 700;

/// The line after a find that reached the output limit before `limit`.
pub(super) fn cut_output(shown: usize) -> String {
    format!(
        "[truncated: showed {shown} of at least {} matches; narrow the glob or the path]",
        shown + 1
    )
}

/// The hint after a no-match for a glob with a `/` (UX-M1, D263).
pub(super) fn slash_hint(path: &str) -> String {
    format!(
        "a glob with \"/\" is matched from {path}, not from a folder above it; to match a name anywhere, leave the folder out (for example \"*.md\")"
    )
}

/// The hint for a no-match of `glob` under `path` (as printed), shared by `find_files` and `search_text`; `None`
/// when it would mislead: a glob without `/`, a walk that stopped at the visit cap (the match may be further on),
/// or a glob that starts with `**` (it is not tied to the folder). A glob that starts with the last folder of
/// `path` is told what to write instead.
pub(super) fn glob_hint(path: &str, glob: &str, visit_capped: bool) -> Option<String> {
    if !glob.contains('/') || visit_capped || glob.starts_with("**") {
        return None;
    }
    let last = path.rsplit('/').next().unwrap_or("");
    let rest = if last.is_empty() || last == "." {
        None
    } else {
        glob.strip_prefix(last)
            .and_then(|tail| tail.strip_prefix('/'))
            .filter(|rest| !rest.is_empty())
    };
    let shown = echo(path);
    Some(match rest {
        Some(rest) => format!(
            "the glob is matched from {shown}, not from its parent: write \"{}\" instead of \"{}\"",
            echo(rest),
            echo(glob)
        ),
        None => slash_hint(&shown),
    })
}

/// What `kind` lets through. A link is reported for every `type`: its target is unknown, because links are never
/// followed.
fn wanted(kind: EntryType, entry: EntryKind) -> bool {
    match entry {
        EntryKind::Symlink => true,
        EntryKind::File => matches!(kind, EntryType::File | EntryType::Any),
        EntryKind::Dir => matches!(kind, EntryType::Dir | EntryType::Any),
        _ => false,
    }
}

/// One match as a line: the path as the model can pass it back, then what the entry is, when it needs saying.
fn line(base: &str, item: &Item<'_>) -> String {
    let path = join_path(base, item.shown);
    if item.name().is_none() {
        return format!("{path} (name not valid UTF-8; cannot be opened)");
    }
    match item.kind() {
        EntryKind::Dir if item.entry.other_mount() => format!("{path}/ (other file system)"),
        EntryKind::Dir => format!("{path}/"),
        EntryKind::Symlink => format!("{path} -> (link, not followed)"),
        _ => path,
    }
}

/// The paths under `args.path` that match `args.glob`, one per line, then a summary.
///
/// # Errors
///
/// `InvalidArguments` for a value out of range or a glob that is refused (a fixed text per class), `Failed` with
/// the sandbox's text for a path that is refused, and `Cancelled`.
pub(super) fn run(
    sandbox: &Sandbox,
    limits: &FsLimits,
    args: &Args,
    stop: &Stop,
) -> Result<String, ToolError> {
    let max_depth = in_range("max_depth", args.max_depth, 16, 1, 32)?;
    let limit = in_range("limit", args.limit, 200, 1, 1000)?;
    let kind = args.kind.unwrap_or(EntryType::File);
    let glob =
        Glob::parse(&args.glob).map_err(|error| ToolError::invalid_arguments(error.text()))?;
    let base = normalize_base(args.path.as_deref());
    let root = sandbox
        .open_dir(args.path.as_deref().unwrap_or("."))
        .map_err(refuse)?;
    let config = DepthFirst {
        max_depth,
        max_visited: limits.find_max_visited,
        prune: Some(&glob),
    };
    let mut out = Capped::new(limits.output_bytes, TAIL_RESERVE);
    let mut matched = 0usize;
    let mut full = false;
    let mut over_limit = false;
    let summary = depth_first(&root, &config, &|| stop.is_set(), &mut |item: &Item<'_>| {
        if !wanted(kind, item.kind()) || !glob.is_match(item.rel) {
            return Flow::Continue;
        }
        // the match after the last one shown tells that the limit cut the list
        if matched >= limit {
            over_limit = true;
            return Flow::Stop;
        }
        if !out.push_line(&line(&base, item)) {
            full = true;
            return Flow::Stop;
        }
        matched += 1;
        Flow::Continue
    });
    if summary.end == End::Cancelled {
        return Err(ToolError::Cancelled);
    }
    let shown_path = if base.is_empty() { "." } else { &base };
    if matched == 0 && !full {
        out.push_tail(&format!(
            "no files match \"{}\" under {}",
            echo(&args.glob),
            echo(shown_path)
        ));
        if let Some(hint) = glob_hint(shown_path, &args.glob, summary.end == End::VisitCap) {
            out.push_tail(&hint);
        }
    }
    if full {
        out.push_tail(&cut_output(matched));
    }
    let state = if over_limit || full {
        "limit reached".to_owned()
    } else if summary.end == End::VisitCap {
        "visit cap reached".to_owned()
    } else if summary.depth_capped > 0 {
        format!("depth cap reached in {} folders", summary.depth_capped)
    } else {
        "complete".to_owned()
    };
    let mut footer = summary_head(matched, summary.visited, &state);
    if summary.unreadable + summary.non_utf8 > 0 {
        footer.push_str(&format!(
            "; skipped: {} unreadable, {} non-UTF-8",
            summary.unreadable, summary.non_utf8
        ));
    }
    footer.push(']');
    out.push_tail(&footer);
    Ok(out.finish())
}

/// The summary line as `[matched 37; visited 4812; complete]`.
#[cfg(test)]
pub(super) fn summary(matched: usize, visited: usize, state: &str) -> String {
    format!("{}]", summary_head(matched, visited, state))
}

/// The summary line before its closing bracket.
fn summary_head(matched: usize, visited: usize, state: &str) -> String {
    format!("[matched {matched}; visited {visited}; {state}")
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    use std::ffi::OsStr;
    #[cfg(target_os = "linux")]
    use std::os::unix::ffi::OsStrExt;
    use std::time::{Duration, Instant};

    use super::super::fixture::{Tree, limits, never};
    use super::super::walk::hooks;
    use super::*;

    fn args(glob: &str) -> Args {
        Args {
            glob: glob.to_owned(),
            path: None,
            kind: None,
            max_depth: None,
            limit: None,
        }
    }

    fn typed(glob: &str, kind: EntryType) -> Args {
        Args {
            kind: Some(kind),
            ..args(glob)
        }
    }

    fn find(tree: &Tree, args: &Args) -> String {
        run(&tree.sandbox, &limits(), args, &never()).unwrap()
    }

    /// The path lines of an answer, without the notes and the summary.
    fn paths(text: &str) -> Vec<&str> {
        text.lines().filter(|l| !l.starts_with('[')).collect()
    }

    /// The two pathological globs of F56.
    fn pathological() -> [String; 2] {
        [
            format!("**/{}b", "*a".repeat(31)),
            format!("{}x", "**/".repeat(31)),
        ]
    }

    mod rows {
        use super::*;

        /// F50 (core): a name glob matches at any depth, a path glob from the folder, `type` filters.
        #[test]
        fn f50_names_match_at_any_depth_and_paths_from_the_folder() {
            let tree = Tree::new();
            tree.file("a.rs");
            tree.file("src/b.rs");
            tree.file("src/deep/c.rs");
            tree.file("src/deep/mod.rs");
            tree.file("docs/x.md");
            let text = find(&tree, &args("*.rs"));
            assert_eq!(
                paths(&text),
                ["a.rs", "src/b.rs", "src/deep/c.rs", "src/deep/mod.rs"]
            );
            assert!(text.ends_with("; complete]"), "{text}");
            let text = find(&tree, &args("src/**/mod.rs"));
            assert_eq!(paths(&text), ["src/deep/mod.rs"]);
            let text = find(&tree, &args("src/*.rs"));
            assert_eq!(paths(&text), ["src/b.rs"]);
            assert!(text.starts_with("src/b.rs\n[matched 1; visited "), "{text}");
            let dirs = find(&tree, &typed("d*", EntryType::Dir));
            assert_eq!(paths(&dirs), ["docs/", "src/deep/"]);
            let any = find(&tree, &typed("*d*", EntryType::Any));
            assert_eq!(
                paths(&any),
                ["docs/", "docs/x.md", "src/deep/", "src/deep/mod.rs"]
            );
        }

        /// F51: the order does not depend on how the tree was made.
        #[test]
        fn f51_the_order_is_sorted_depth_first_whatever_the_creation_order() {
            let one = Tree::new();
            let two = Tree::new();
            let names = ["z/1", "a/2", "m/n/3", "a/b/4", "b"];
            for name in names {
                one.file(name);
            }
            for name in names.iter().rev() {
                two.file(name);
            }
            let (a, b) = (find(&one, &args("*")), find(&two, &args("*")));
            assert_eq!(a, b);
            assert_eq!(paths(&a), ["a/2", "a/b/4", "b", "m/n/3", "z/1"]);
        }

        /// F52u: a 40-level tree holds at most `max_depth` handles, and the text says where it stopped.
        #[test]
        fn f52u_a_deep_tree_holds_at_most_max_depth_handles() {
            let tree = Tree::new();
            let chain: Vec<String> = (0..40).map(|i| format!("d{i}")).collect();
            tree.put(&format!("{}/leaf.txt", chain.join("/")), "x");
            let glob = Glob::parse("*").unwrap();
            for depth in [16usize, 32] {
                let config = DepthFirst {
                    max_depth: depth,
                    max_visited: 50_000,
                    prune: Some(&glob),
                };
                let root = tree.sandbox.open_dir(".").unwrap();
                let summary = depth_first(&root, &config, &|| false, &mut |_| Flow::Continue);
                assert!(
                    summary.peak_open <= depth,
                    "{} > {depth}",
                    summary.peak_open
                );
                assert_eq!(summary.depth_capped, 1);
            }
            let mut a = typed("*", EntryType::Any);
            a.max_depth = Some(16);
            let text = find(&tree, &a);
            assert_eq!(paths(&text).len(), 16);
            assert!(text.contains("; depth cap reached in 1 folders]"), "{text}");
        }

        /// F53: a literal leading part keeps the walk out of the other folders, and the result is the same.
        #[test]
        fn f53_a_literal_prefix_prunes_the_walk() {
            let tree = Tree::new();
            for i in 0..50 {
                tree.file(&format!("node_modules/p{i}/x"));
            }
            tree.file("vendor/a/x");
            tree.file("vendor/a/y");
            let text = find(&tree, &args("vendor/**/x"));
            assert_eq!(paths(&text), ["vendor/a/x"]);
            // the root's two names, vendor's one, and a's two
            assert_eq!(hooks::visits(), 5, "{text}");
            assert!(text.contains("visited 5;"), "{text}");
            let all = find(&tree, &args("**/x"));
            assert_eq!(paths(&all).len(), 51);
            assert!(hooks::visits() > 100);
        }

        /// F56 (correctness): a pathological glob over long names gives the right answer. The wall-clock half, over
        /// 50,000 names, is `perf_f56_`: a timing assertion is not stable in a debug build under load.
        #[test]
        fn f56_a_pathological_glob_gives_the_right_answer() {
            let tree = Tree::new();
            for i in 0..500 {
                tree.file(&format!("{i:06}{}", "a".repeat(249)));
            }
            for glob in pathological() {
                let text = find(&tree, &args(&glob));
                assert!(text.starts_with("no files match"), "{text}");
                assert!(text.ends_with("visited 500; complete]"), "{text}");
            }
            // the same shape without the final `b` matches every name
            let all = format!("**/{}", "*a".repeat(31));
            let text = find(&tree, &args(&all));
            assert!(paths(&text)[0].starts_with("000000a"), "{text}");
            assert!(text.contains("[truncated: showed "), "{text}");
            assert!(text.ends_with("limit reached]"), "{text}");
        }

        /// F62: the output limit comes before `limit`: a clean line boundary, a note, then the summary.
        #[test]
        fn f62_the_output_cap_stops_at_a_line_boundary() {
            let tree = Tree::new();
            for i in 0..120 {
                tree.file(&format!("{i:03}{}", "n".repeat(197)));
            }
            let mut a = args("*");
            a.limit = Some(1000);
            let text = find(&tree, &a);
            let shown = paths(&text).len();
            assert!((40..=60).contains(&shown), "{shown}");
            assert!(paths(&text).iter().all(|p| p.len() == 200));
            let notes: Vec<&str> = text.lines().filter(|l| l.starts_with('[')).collect();
            assert_eq!(
                notes[0],
                format!(
                    "[truncated: showed {shown} of at least {} matches; narrow the glob or the path]",
                    shown + 1
                )
            );
            assert!(
                notes[1].starts_with(&format!("[matched {shown}; visited ")),
                "{text}"
            );
            assert!(notes[1].ends_with("limit reached]"), "{text}");
            assert!(text.len() <= 11_000);
        }

        /// F63: no match, a glob that is too long, an unclosed class, a bad `type`, bad numbers.
        #[test]
        fn f63_no_match_and_refused_arguments() {
            let tree = Tree::new();
            tree.file("a.rs");
            let text = find(&tree, &args("*.zzz"));
            assert_eq!(
                text,
                "no files match \"*.zzz\" under .\n[matched 0; visited 1; complete]"
            );
            for glob in ["x".repeat(257), "[abc".to_owned(), "{a,b}".to_owned()] {
                let error = run(&tree.sandbox, &limits(), &args(&glob), &never()).unwrap_err();
                assert!(
                    matches!(error, ToolError::InvalidArguments { .. }),
                    "{error:?}"
                );
            }
            let bad_type = serde_json::from_value::<Args>(json!({"glob": "*", "type": "link"}));
            assert!(bad_type.is_err());
            for (depth, limit) in [
                (Some(0), None),
                (Some(33), None),
                (None, Some(0)),
                (None, Some(1001)),
            ] {
                let mut a = args("*");
                a.max_depth = depth;
                a.limit = limit;
                assert!(run(&tree.sandbox, &limits(), &a, &never()).is_err());
            }
        }

        /// F64: case follows the platform.
        #[test]
        fn f64_case_folds_only_where_the_sandbox_folds() {
            let tree = Tree::new();
            tree.file("readme.md");
            let text = find(&tree, &args("README*"));
            if cfg!(any(target_os = "macos", windows)) {
                assert_eq!(paths(&text), ["readme.md"]);
            } else {
                assert!(text.starts_with("no files match"), "{text}");
            }
        }

        /// F81: only a glob with a `/` gets the hint.
        #[test]
        fn f81_the_slash_hint_comes_only_with_a_slash_glob() {
            let tree = Tree::new();
            tree.file("src/a.rs");
            let with = find(&tree, &args("lib/*.rs"));
            assert!(
                with.contains(
                    "a glob with \"/\" is matched from ., not from a folder above it; to match a name anywhere, leave the folder out (for example \"*.md\")"
                ),
                "{with}"
            );
            let mut a = args("lib/*.rs");
            a.path = Some("src".to_owned());
            assert!(find(&tree, &a).contains("is matched from src, not"));
            let without = find(&tree, &args("*.zzz"));
            assert!(!without.contains("a glob with"), "{without}");
        }

        /// The hint names what to write when the glob repeats the folder of `path`, and is silent where it would mislead.
        #[test]
        fn the_glob_hint_says_what_to_write_and_is_silent_when_misleading() {
            assert_eq!(
                glob_hint("src", "src/*.rs", false).unwrap(),
                "the glob is matched from src, not from its parent: write \"*.rs\" instead of \"src/*.rs\""
            );
            assert_eq!(
                glob_hint("a/src", "src/x/*.rs", false).unwrap(),
                "the glob is matched from a/src, not from its parent: write \"x/*.rs\" instead of \"src/x/*.rs\""
            );
            // the folder is not the glob's first part: the generic text
            assert_eq!(
                glob_hint("src", "lib/*.rs", false).unwrap(),
                slash_hint("src")
            );
            assert_eq!(glob_hint(".", "src/*.rs", false).unwrap(), slash_hint("."));
            // no slash, a `**` start, or a walk cut by the visit cap
            assert!(glob_hint("src", "*.rs", false).is_none());
            assert!(glob_hint("src", "**/x", false).is_none());
            assert!(glob_hint("src", "src/*.rs", true).is_none());
        }

        #[test]
        fn f81_no_hint_when_the_visit_cap_ended_the_walk() {
            let tree = Tree::new();
            for i in 0..20 {
                tree.file(&format!("d{i:02}/f"));
            }
            let mut limits = limits();
            limits.find_max_visited = 5;
            let text = run(&tree.sandbox, &limits, &args("lib/*.rs"), &never()).unwrap();
            assert!(text.contains("visit cap reached"), "{text}");
            assert!(!text.contains("a glob with"), "{text}");
        }

        /// F54/F55 (core): a link is printed once, marked, for every type, and never followed.
        #[cfg(unix)]
        #[test]
        fn f54_f55_links_are_marked_for_every_type_and_never_followed() {
            let tree = Tree::new();
            tree.file("real/inner.txt");
            std::os::unix::fs::symlink("real", tree.root.join("loop")).unwrap();
            std::os::unix::fs::symlink("..", tree.root.join("real/up")).unwrap();
            for kind in [EntryType::File, EntryType::Dir, EntryType::Any] {
                let text = find(&tree, &typed("loop", kind));
                assert_eq!(paths(&text), ["loop -> (link, not followed)"], "{text}");
            }
            let text = find(&tree, &typed("*", EntryType::Any));
            assert_eq!(
                paths(&text),
                [
                    "loop -> (link, not followed)",
                    "real/",
                    "real/inner.txt",
                    "real/up -> (link, not followed)"
                ]
            );
        }

        /// F58: denied names never print, and a denied folder is not entered.
        #[test]
        fn f58_denied_names_are_never_printed() {
            let tree = Tree::new();
            tree.file("a.pem");
            tree.file(".env");
            tree.file("id_rsa");
            tree.file(".ssh/config");
            tree.file(".ssh/more/x");
            tree.file("ok.txt");
            let text = find(&tree, &typed("*", EntryType::Any));
            assert_eq!(paths(&text), ["ok.txt"], "{text}");
            assert!(!text.contains("pem") && !text.contains("ssh"));
        }

        /// F60: a non-UTF-8 name prints lossy and marked, and its folder is not entered.
        #[cfg(target_os = "linux")]
        #[test]
        fn f60_non_utf8_names_are_marked_and_not_entered() {
            let tree = Tree::new();
            std::fs::write(tree.root.join(OsStr::from_bytes(b"bad\xff.txt")), "x").unwrap();
            let dir = tree.root.join(OsStr::from_bytes(b"dir\xfe"));
            std::fs::create_dir(&dir).unwrap();
            std::fs::write(dir.join("in.txt"), "x").unwrap();
            let text = find(&tree, &args("*.txt"));
            assert_eq!(text.lines().count(), 2, "{text}");
            assert!(
                text.contains(".txt (name not valid UTF-8; cannot be opened)"),
                "{text}"
            );
            assert!(!text.contains("in.txt"));
            assert!(
                text.contains("skipped: 0 unreadable, 2 non-UTF-8"),
                "{text}"
            );
        }

        /// F61 (core): a cancelled walk is `Cancelled`.
        #[test]
        fn f61_a_cancelled_walk_ends_with_cancelled() {
            let tree = Tree::new();
            tree.file("a");
            let token = llm_discovery::CancelToken::new();
            token.cancel();
            let stop = Stop::from_token(&token);
            let error = run(&tree.sandbox, &limits(), &args("*"), &stop).unwrap_err();
            assert!(matches!(error, ToolError::Cancelled));
        }

        /// The limit: exactly `limit` matches is complete; one more says the limit cut the list.
        #[test]
        fn the_limit_is_reported_only_when_it_cut_the_list() {
            let tree = Tree::new();
            for name in ["a", "b", "c"] {
                tree.file(name);
            }
            let mut a = args("*");
            a.limit = Some(3);
            assert!(find(&tree, &a).ends_with("complete]"));
            a.limit = Some(2);
            let text = find(&tree, &a);
            assert_eq!(paths(&text), ["a", "b"]);
            assert!(text.ends_with("limit reached]"), "{text}");
        }

        /// The visit cap ends the walk and says so.
        #[test]
        fn the_visit_cap_is_reported() {
            let tree = Tree::new();
            for i in 0..30 {
                tree.file(&format!("f{i:02}"));
            }
            let limits = limits().with_find_max_visited(10);
            let text = run(&tree.sandbox, &limits, &args("*"), &never()).unwrap();
            assert_eq!(paths(&text).len(), 10);
            assert!(text.ends_with("visited 10; visit cap reached]"), "{text}");
        }

        /// A path argument prefixes every line and passes back unchanged.
        #[test]
        fn paths_carry_the_input_path() {
            let tree = Tree::new();
            tree.file("src/a.rs");
            let mut a = args("*.rs");
            a.path = Some("./src/".to_owned());
            assert_eq!(paths(&find(&tree, &a)), ["src/a.rs"]);
            let abs = tree.root.display().to_string();
            a.path = Some(abs.clone());
            // output paths use `/` on every platform: Windows `\` in the input is written as `/`
            let printed = if cfg!(windows) {
                abs.replace('\\', "/")
            } else {
                abs
            };
            assert_eq!(paths(&find(&tree, &a)), [format!("{printed}/src/a.rs")]);
        }
    }

    /// F56 at its full size, in release: 50,000 names, and the time follows the tree.
    #[test]
    #[ignore = "perf: run in release, alone"]
    fn perf_f56_pathological_globs_over_50000_names() {
        for glob in pathological() {
            let mut times = Vec::new();
            for count in [25_000, 50_000] {
                let tree = Tree::new();
                for i in 0..count {
                    tree.file(&format!("{i:06}{}", "a".repeat(249)));
                }
                let started = Instant::now();
                let text = find(&tree, &args(&glob));
                times.push(started.elapsed());
                assert!(text.starts_with("no files match"), "{text}");
            }
            assert!(times[1].as_secs() < 2, "{times:?}");
            assert!(
                times[1] < times[0] * 4 + Duration::from_millis(100),
                "{times:?}"
            );
        }
    }
}
