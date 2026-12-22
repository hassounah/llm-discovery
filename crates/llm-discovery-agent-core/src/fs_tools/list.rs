//! `list_files` (TRD 4.4, D250, D273): one folder, a few levels deep, breadth-first.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::key::sandbox_with;
use super::run::{Stop, blocking, human_size, in_range, refuse};
use super::text::{Capped, join_path, normalize_base};
use super::walk::{BreadthFirst, End, Flow, Item, breadth_first};
use crate::config::OutputCap;
use crate::fs_sandbox::{Access, EntryKind, Sandbox};
use crate::ids::BoxFuture;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// The bytes kept free for the lines after the entries.
const TAIL_RESERVE: usize = 900;

/// The text of an empty folder.
pub(super) const EMPTY: &str = "(empty folder)";
/// The line after a list that reached the output limit.
pub(super) const CUT_OUTPUT: &str =
    "[truncated: the list is longer than the output limit; list a sub-folder, or use find_files]";
/// The line after a list that stopped descending at the handle cap.
pub(super) const STOPPED_DESCENDING: &str =
    "[stopped descending: too many folders at once; list a sub-folder, or use find_files]";

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    #[serde(default)]
    pub(super) path: Option<String>,
    #[serde(default)]
    pub(super) max_depth: Option<u32>,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "list_files",
        "Show what is in one folder (names and sizes, a few levels deep). To find a file by name, use find_files.",
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "max_depth": {"type": "integer", "minimum": 1, "maximum": 8},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500}
            },
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct ListFiles {
    access: FsAccess,
}

impl ListFiles {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for ListFiles {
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

/// The list of `args.path`, as the model reads it.
///
/// # Errors
///
/// `InvalidArguments` for a value out of range, `Failed` with the sandbox's text for a path that is refused, and
/// `Cancelled`.
pub(super) fn run(
    sandbox: &Sandbox,
    limits: &FsLimits,
    args: &Args,
    stop: &Stop,
) -> Result<String, ToolError> {
    let max_depth = in_range("max_depth", args.max_depth, 3, 1, 8)?;
    let limit = in_range("limit", args.limit, 200, 1, 500)?;
    let base = normalize_base(args.path.as_deref());
    let root = sandbox
        .open_dir(args.path.as_deref().unwrap_or("."))
        .map_err(refuse)?;
    let config = BreadthFirst {
        max_depth,
        max_visited: limits.list_max_visited,
        max_open_dirs: limits.max_open_dirs,
    };
    let mut out = Capped::new(limits.output_bytes, TAIL_RESERVE);
    let mut shown = 0usize;
    let mut full = false;
    let mut at_limit = false;
    let summary = breadth_first(&root, &config, &|| stop.is_set(), &mut |item: &Item<'_>| {
        if !out.push_line(&line(&base, item)) {
            full = true;
            return Flow::Stop;
        }
        shown += 1;
        if shown >= limit {
            at_limit = true;
            return Flow::Stop;
        }
        Flow::Continue
    });
    if summary.end == End::Cancelled {
        return Err(ToolError::Cancelled);
    }
    if shown == 0 && !full && summary.end == End::Complete {
        out.push_line(EMPTY);
    }
    if full {
        out.push_tail(CUT_OUTPUT);
    } else if at_limit {
        out.push_tail(&limit_reached(limit));
    }
    if summary.end == End::VisitCap {
        out.push_tail(&format!(
            "[stopped: visited {} names, the most one call visits; list a sub-folder, or use find_files]",
            summary.visited
        ));
    }
    if summary.too_many_open {
        out.push_tail(STOPPED_DESCENDING);
    }
    if summary.depth_capped > 0 {
        out.push_tail(&format!(
            "[{} folder(s) at the depth limit were not opened; raise max_depth or list a sub-folder]",
            summary.depth_capped
        ));
    }
    if summary.unreadable + summary.non_utf8 > 0 {
        out.push_tail(&format!(
            "[skipped: {} unreadable folder(s); {} name(s) not valid UTF-8]",
            summary.unreadable, summary.non_utf8
        ));
    }
    Ok(out.finish())
}

/// The line after a list that stopped at `limit` entries.
pub(super) fn limit_reached(limit: usize) -> String {
    format!(
        "[truncated: the limit of {limit} entries was reached, so there may be more; list a sub-folder, or use find_files]"
    )
}

/// One entry as a line: the path as the model can pass it back, then what the entry is.
fn line(base: &str, item: &Item<'_>) -> String {
    let path = join_path(base, item.shown);
    let entry = item.entry;
    if item.name().is_none() {
        return format!("{path} (name not valid UTF-8; cannot be opened)");
    }
    match item.kind() {
        EntryKind::Dir if entry.other_mount() => format!("{path}/ (other file system)"),
        EntryKind::Dir => format!("{path}/"),
        EntryKind::File => format!("{path} ({})", human_size(entry.size())),
        EntryKind::Symlink => format!("{path} -> (link, not followed)"),
        _ if entry.unreadable() => format!("{path} (unreadable)"),
        _ => format!("{path} (not a regular file)"),
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{Tree, limits, never};
    use super::super::walk::hooks;
    use super::*;

    fn args(path: Option<&str>, max_depth: Option<u32>, limit: Option<u32>) -> Args {
        Args {
            path: path.map(str::to_owned),
            max_depth,
            limit,
        }
    }

    fn list(tree: &Tree, args: &Args) -> String {
        run(&tree.sandbox, &limits(), args, &never()).unwrap()
    }

    mod rows {
        use super::*;

        /// F01: a dir, a file, a link, `.env`, a temp name.
        #[cfg(unix)]
        #[test]
        fn f01_the_default_list_marks_dirs_files_and_links() {
            let tree = Tree::new();
            tree.put("src/main.rs", vec![b'x'; 4200]);
            tree.file("README.md");
            tree.file(".env");
            std::os::unix::fs::symlink("README.md", tree.root.join("link")).unwrap();
            let text = list(&tree, &args(None, None, None));
            assert_eq!(
                text,
                "README.md (1 B)\nlink -> (link, not followed)\nsrc/\nsrc/main.rs (4.1 KB)"
            );
            assert!(!text.contains(".env"));
        }

        #[test]
        fn an_empty_folder_says_so() {
            let tree = Tree::new();
            assert_eq!(list(&tree, &args(None, None, None)), EMPTY);
        }

        /// F03: output paths carry the input path.
        #[test]
        fn f03_paths_are_prefixed_with_the_input_path() {
            let tree = Tree::new();
            tree.file("sub/a.txt");
            let abs = tree.root.to_str().unwrap();
            let text = list(&tree, &args(Some(abs), None, None));
            // output paths use `/` on every platform: Windows `\` in the input is written as `/`
            let printed = if cfg!(windows) {
                abs.replace('\\', "/")
            } else {
                abs.to_owned()
            };
            assert_eq!(
                text,
                format!("{printed}/sub/\n{printed}/sub/a.txt (1 B)"),
                "the model's own path, joined"
            );
            let text = list(&tree, &args(Some("./sub/"), None, None));
            assert_eq!(text, "sub/a.txt (1 B)");
        }

        /// F04: a top-level `~name` is printed as `./~name`, and that path reads back.
        #[test]
        fn f04_a_tilde_name_at_the_top_prints_with_a_dot_slash() {
            let tree = Tree::new();
            tree.file("~$doc.docx");
            tree.file("sub/~x");
            let text = list(&tree, &args(None, None, None));
            assert!(text.contains("./~$doc.docx (1 B)"), "{text}");
            // below the top the name is not at the start of the path
            assert!(text.contains("sub/~x (1 B)"), "{text}");
            assert!(tree.sandbox.open_file("./~$doc.docx").is_ok());
        }

        #[test]
        fn f02i_depth_limit_and_bad_values() {
            let tree = Tree::new();
            tree.file("a/b/c/d.txt");
            let text = list(&tree, &args(None, Some(2), None));
            assert!(text.contains("a/b/"), "{text}");
            assert!(!text.contains("c/"), "{text}");
            assert!(text.contains("1 folder(s) at the depth limit"), "{text}");
            for bad in [
                args(None, Some(0), None),
                args(None, Some(9), None),
                args(None, None, Some(0)),
                args(None, None, Some(501)),
            ] {
                let error = run(&tree.sandbox, &limits(), &bad, &never()).unwrap_err();
                assert!(matches!(error, ToolError::InvalidArguments { .. }));
            }
        }

        #[test]
        fn f02i_the_limit_cuts_the_list_with_a_truncated_line() {
            let tree = Tree::new();
            for i in 0..30 {
                tree.file(&format!("f{i:02}"));
            }
            let text = list(&tree, &args(None, None, Some(10)));
            assert_eq!(text.lines().count(), 11, "{text}");
            assert!(text.ends_with(&limit_reached(10)), "{text}");
        }

        /// F02u: the walk stops visiting once the 10th entry is shown.
        #[test]
        fn f02u_visiting_stops_after_the_tenth_shown_entry() {
            let tree = Tree::new();
            for i in 0..10_000 {
                tree.file(&format!("d{}/f{i}", i % 50));
            }
            let text = list(&tree, &args(None, Some(8), Some(10)));
            assert_eq!(text.lines().count(), 11);
            // the 50 folders are one listing; nothing below them is looked at
            assert_eq!(hooks::visits(), 10, "visited past the limit");
        }

        #[test]
        fn a_denied_name_and_a_temp_name_are_hidden() {
            let tree = Tree::new();
            tree.file("ok.txt");
            tree.file(".env");
            tree.file(".ssh/key");
            tree.file(".f.0123456789abcdef.tmp");
            let text = list(&tree, &args(None, None, None));
            assert_eq!(text, "ok.txt (1 B)");
        }

        /// F80 (list half): at most `max_open_dirs` handles, and the stop line.
        #[test]
        fn f80_list_holds_at_most_the_handle_cap_and_says_so() {
            let tree = Tree::new();
            for i in 0..200 {
                tree.file(&format!("d{i:03}/f"));
            }
            let mut limits = limits();
            limits.max_open_dirs = 8;
            let text = run(
                &tree.sandbox,
                &limits,
                &args(None, Some(8), Some(500)),
                &never(),
            )
            .unwrap();
            assert!(text.contains(STOPPED_DESCENDING), "{text}");
            let opened = crate::fs_sandbox::hooks::open_dir_calls();
            assert!(opened < 8, "{opened}");
            // every folder is still shown, whether it was opened or not
            assert_eq!(text.lines().filter(|l| l.ends_with('/')).count(), 200);
        }

        /// Perf (B3): a walk of 20,000 entries, each printed, within 2 s: ten times inside the 20 s timeout.
        #[test]
        #[ignore = "perf: run in release, alone"]
        fn perf_list_walk_of_20000_entries() {
            let tree = Tree::new();
            // 50 folders of 400 files: under the 64-handle cap, so the whole tree is walked
            for dir in 0..50 {
                for file in 0..400 {
                    tree.file(&format!("d{dir:02}/f{file:03}"));
                }
            }
            let root = tree.sandbox.open_dir(".").unwrap();
            let config = BreadthFirst {
                max_depth: 8,
                max_visited: 25_000,
                max_open_dirs: 64,
            };
            let started = std::time::Instant::now();
            let mut shown = 0usize;
            let mut bytes = 0usize;
            let summary = breadth_first(&root, &config, &|| false, &mut |item: &Item<'_>| {
                bytes += line("", item).len();
                shown += 1;
                Flow::Continue
            });
            let took = started.elapsed();
            assert_eq!(summary.end, End::Complete);
            assert_eq!(shown, 50 + 50 * 400);
            assert!(
                took < Duration::from_secs(2),
                "{shown} entries, {bytes} bytes in {took:?}"
            );
        }

        /// F13 (list half): the output stays inside `output_bytes`, with the marker.
        #[test]
        fn f13_the_list_stays_inside_output_bytes() {
            let tree = Tree::new();
            for i in 0..200 {
                tree.file(&format!("a_rather_long_file_name_number_{i:03}.txt"));
            }
            let mut limits = limits();
            limits.output_bytes = 1_500;
            let text = run(
                &tree.sandbox,
                &limits,
                &args(None, None, Some(200)),
                &never(),
            )
            .unwrap();
            assert!(text.len() <= 1_500, "{}", text.len());
            assert!(text.ends_with(CUT_OUTPUT), "{text}");
        }

        #[test]
        fn a_cancelled_walk_ends_with_cancelled() {
            let tree = Tree::new();
            tree.file("a");
            let token = llm_discovery::CancelToken::new();
            token.cancel();
            let stop = Stop::from_token(&token);
            let error = run(&tree.sandbox, &limits(), &args(None, None, None), &stop).unwrap_err();
            assert!(matches!(error, ToolError::Cancelled));
        }

        #[test]
        fn a_path_outside_the_allowed_folders_is_refused_with_the_sandbox_text() {
            let tree = Tree::new();
            let error = run(
                &tree.sandbox,
                &limits(),
                &args(Some("/definitely/not/allowed"), None, None),
                &never(),
            )
            .unwrap_err();
            assert!(matches!(error, ToolError::Failed { .. }), "{error:?}");
        }
    }
}
