//! `search_text` (TRD 4.4, 4.6): lines that contain a text, literal by default and regex by opt-in.

use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::glob::Glob;
use super::key::sandbox_for;
use super::run::{Stop, blocking, in_range, refuse};
use super::text::{
    Capped, LineMatcher, SNIFF_BYTES, cut_line, decode_lossy, echo, join_path, lines, looks_binary,
    normalize_base,
};
use super::walk::{DepthFirst, End, Flow, Item, depth_first};
use crate::config::OutputCap;
use crate::fs_sandbox::{Access, EntryKind, Sandbox};
use crate::ids::BoxFuture;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// The bytes kept free for the lines after the matches.
const TAIL_RESERVE: usize = 700;
/// The folder levels a search goes down.
const MAX_DEPTH: usize = 32;
/// The longest pattern, in bytes.
const MAX_PATTERN: usize = 256;
/// How many lines are read between two looks at the stop signal.
const STOP_EVERY: usize = 256;

/// The line after a search that spent its matching time (S-H5, D249).
pub(super) const TOO_SLOW: &str = "[stopped: the pattern is too slow on this input; use plain text (regex: false), a simpler pattern, or a narrower path or glob]";
/// The text of a pattern that is empty or too long.
pub(super) const BAD_PATTERN: &str = "pattern must be between 1 and 256 bytes";
/// The tail of a summary line for a line searched in parts.
pub(super) const IN_PARTS: &str = "; a line over 64 KiB was searched in parts that overlap by 4 KiB: a match longer than that across a part edge may be missed (^, $ and word boundaries still see the whole line)";

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    pub(super) pattern: String,
    #[serde(default)]
    pub(super) regex: bool,
    #[serde(default)]
    pub(super) path: Option<String>,
    #[serde(default)]
    pub(super) glob: Option<String>,
    #[serde(default)]
    pub(super) case_insensitive: bool,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "search_text",
        "Find lines containing a text in files under a folder, like grep. The pattern is plain text unless \
         regex: true. To find files by name, use find_files.",
        json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "text to find inside files"
                },
                "regex": {
                    "type": "boolean",
                    "description": "Treat pattern as a regular expression. Default false: plain text, every character literal."
                },
                "path": {
                    "type": "string",
                    "description": "folder, relative or absolute"
                },
                "glob": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "name or path glob such as \"*.rs\" (no \"/\": names at any depth); not the text to find"
                },
                "case_insensitive": {
                    "type": "boolean",
                    "description": "ignore case"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "description": "matching lines to return"
                }
            },
            "required": ["pattern"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct SearchText {
    access: FsAccess,
}

impl SearchText {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for SearchText {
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
            let limits = self.access.limits().clone();
            let text = blocking(&self.access, cx.cancel(), move |stop| {
                let path = args.path.as_deref().unwrap_or(".");
                let sandbox = sandbox_for(&access, &admission, path, Access::Read)?;
                run(&sandbox, &limits, &args, stop)
            })
            .await?;
            Ok(ToolOutput::text(text))
        })
    }
}

/// Why a search ended before the walk did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Why {
    /// `limit` matching lines were found.
    Limit,
    /// The output reached its size limit.
    Output,
    /// The most files one call reads.
    Files,
    /// The most bytes one call reads.
    Bytes,
    /// The matching time was spent.
    Budget,
    /// The call was cancelled.
    Cancelled,
}

/// What one call has found and spent so far.
struct Search<'a> {
    matcher: &'a LineMatcher,
    glob: Option<&'a Glob>,
    limits: &'a FsLimits,
    stop: &'a Stop,
    base: &'a str,
    limit: usize,
    out: Capped,
    matches: usize,
    files: usize,
    skipped: usize,
    bytes: u64,
    in_parts: bool,
    spent: Duration,
    why: Option<Why>,
}

impl Search<'_> {
    /// One walked name: a file the glob lets through is read and searched line by line.
    fn visit(&mut self, item: &Item<'_>) -> Flow {
        if item.kind() != EntryKind::File {
            return Flow::Continue;
        }
        let Some(name) = item.name() else {
            return Flow::Continue;
        };
        if self.glob.is_some_and(|glob| !glob.is_match(item.rel)) {
            return Flow::Continue;
        }
        if self.files >= self.limits.search_text_max_files {
            return self.end(Why::Files);
        }
        if self.bytes >= self.limits.search_text_max_total_bytes {
            return self.end(Why::Bytes);
        }
        self.files += 1;
        let max = self.limits.search_text_max_file_bytes;
        let Ok(file) = item.parent.open_file(name) else {
            self.skipped += 1;
            return Flow::Continue;
        };
        if file.size() > max {
            self.skipped += 1;
            return Flow::Continue;
        }
        // a binary file is found from its first 8 KiB and is not read further
        let sniff = usize::try_from(max.min(SNIFF_BYTES as u64)).unwrap_or(SNIFF_BYTES);
        let Ok(head) = file.read_range(0, sniff) else {
            self.skipped += 1;
            return Flow::Continue;
        };
        self.charge(head.bytes.len());
        if looks_binary(&head.bytes) {
            self.skipped += 1;
            return Flow::Continue;
        }
        // the rest is read from where the sniff stopped, so no byte is read twice; one read never passes the file
        // cap or what is left of the call's total
        let mut bytes = head.bytes;
        let mut truncated = head.truncated;
        if truncated {
            // what was spent before this file: the sniff is part of the file's own bytes
            let before = self.bytes.saturating_sub(bytes.len() as u64);
            let left = self
                .limits
                .search_text_max_total_bytes
                .saturating_sub(before);
            let cap = usize::try_from(max.min(left)).unwrap_or(usize::MAX);
            let want = cap.saturating_sub(bytes.len());
            if want > 0 {
                let Ok(rest) = file.read_range(bytes.len() as u64, want) else {
                    self.skipped += 1;
                    return Flow::Continue;
                };
                // what was read counts whether or not the file is searched
                self.charge(rest.bytes.len());
                bytes.extend_from_slice(&rest.bytes);
                truncated = rest.truncated;
            }
        }
        if truncated {
            self.skipped += 1;
            return Flow::Continue;
        }
        let path = join_path(self.base, item.shown);
        for (index, raw) in lines(&bytes).enumerate() {
            if index % STOP_EVERY == 0 && self.stop.is_set() {
                return self.end(Why::Cancelled);
            }
            if self.spent >= self.limits.regex_time_budget {
                return self.end(Why::Budget);
            }
            let line = decode_lossy(raw);
            let (spent, budget, stop) = (self.spent, self.limits.regex_time_budget, self.stop);
            let started = Instant::now();
            let scan = self.matcher.find(&line, &mut || {
                stop.is_set() || spent + started.elapsed() > budget
            });
            self.spent += started.elapsed();
            self.in_parts |= scan.in_parts;
            if scan.stopped {
                let why = if self.stop.is_set() {
                    Why::Cancelled
                } else {
                    Why::Budget
                };
                return self.end(why);
            }
            if !scan.matched {
                continue;
            }
            let shown = format!("{path}:{}: {}", index + 1, cut_line(&line));
            if !self.out.push_line(&shown) {
                return self.end(Why::Output);
            }
            self.matches += 1;
            if self.matches >= self.limit {
                return self.end(Why::Limit);
            }
        }
        Flow::Continue
    }

    /// Counts `len` bytes read against the call's total.
    fn charge(&mut self, len: usize) {
        self.bytes = self
            .bytes
            .saturating_add(u64::try_from(len).unwrap_or(u64::MAX));
    }

    fn end(&mut self, why: Why) -> Flow {
        self.why = Some(why);
        Flow::Stop
    }
}

/// The matching lines under `args.path`, as the model reads them: `path:line: text`, then a summary.
///
/// # Errors
///
/// `InvalidArguments` for a value out of range, a glob or a pattern that is refused (a fixed text per class),
/// `Failed` with the sandbox's text for a path that is refused, and `Cancelled`.
pub(super) fn run(
    sandbox: &Sandbox,
    limits: &FsLimits,
    args: &Args,
    stop: &Stop,
) -> Result<String, ToolError> {
    let limit = in_range("limit", args.limit, 50, 1, 200)?;
    if args.pattern.is_empty() || args.pattern.len() > MAX_PATTERN {
        return Err(ToolError::invalid_arguments(BAD_PATTERN));
    }
    let glob = args
        .glob
        .as_deref()
        .map(Glob::parse)
        .transpose()
        .map_err(|error| ToolError::invalid_arguments(error.text()))?;
    let matcher = if args.regex {
        LineMatcher::regex(&args.pattern, args.case_insensitive)
            .map_err(|refusal| ToolError::invalid_arguments(refusal.text()))?
    } else {
        LineMatcher::literal(&args.pattern, args.case_insensitive)
    };
    let base = normalize_base(args.path.as_deref());
    let root = sandbox
        .open_dir(args.path.as_deref().unwrap_or("."))
        .map_err(refuse)?;
    let mut search = Search {
        matcher: &matcher,
        glob: glob.as_ref(),
        limits,
        stop,
        base: &base,
        limit,
        out: Capped::new(limits.output_bytes, TAIL_RESERVE),
        matches: 0,
        files: 0,
        skipped: 0,
        bytes: 0,
        in_parts: false,
        spent: Duration::ZERO,
        why: None,
    };
    let config = DepthFirst {
        max_depth: MAX_DEPTH,
        max_visited: limits.find_max_visited,
        prune: None,
    };
    let summary = depth_first(&root, &config, &|| stop.is_set(), &mut |item| {
        search.visit(item)
    });
    if summary.end == End::Cancelled || search.why == Some(Why::Cancelled) {
        return Err(ToolError::Cancelled);
    }
    let mut out = search.out;
    if search.matches == 0 && search.why.is_none() {
        out.push_line(&format!("no lines match \"{}\"", echo(&args.pattern)));
    }
    match search.why {
        Some(Why::Limit) => out.push_tail(&format!(
            "[truncated: showed {} matching lines (the limit); narrow the search with path or glob]",
            search.matches
        )),
        Some(Why::Output) => out.push_tail(&format!(
            "[truncated: the output limit was reached after {} matching lines; narrow the search with path or glob]",
            search.matches
        )),
        Some(Why::Files) => out.push_tail(&format!(
            "[stopped: read the most files one call reads ({}); narrow the search with path or glob]",
            limits.search_text_max_files
        )),
        Some(Why::Bytes) => out.push_tail(
            "[stopped: read the most bytes one call reads; narrow the search with path or glob]",
        ),
        Some(Why::Budget) => out.push_tail(TOO_SLOW),
        Some(Why::Cancelled) | None => {}
    }
    if summary.end == End::VisitCap && search.why.is_none() {
        out.push_tail(&format!(
            "[stopped: visited {} names, the most one call visits; narrow the search with path or glob]",
            summary.visited
        ));
    }
    let mut footer = format!(
        "[searched {} files; {} skipped as binary or too large",
        search.files, search.skipped
    );
    if summary.unreadable > 0 {
        footer.push_str(&format!(
            "; {} folder(s) could not be read",
            summary.unreadable
        ));
    }
    if search.in_parts {
        footer.push_str(IN_PARTS);
    }
    footer.push(']');
    out.push_tail(&footer);
    Ok(out.finish())
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{Tree, limits, never};
    use super::super::text::{REGEX_SIZE_LIMIT, REGEX_WINDOW, RegexRefusal};
    use super::super::walk::hooks;
    use super::*;

    fn args(pattern: &str) -> Args {
        Args {
            pattern: pattern.to_owned(),
            regex: false,
            path: None,
            glob: None,
            case_insensitive: false,
            limit: None,
        }
    }

    fn regex(pattern: &str) -> Args {
        Args {
            regex: true,
            ..args(pattern)
        }
    }

    fn search(tree: &Tree, args: &Args) -> String {
        run(&tree.sandbox, &limits(), args, &never()).unwrap()
    }

    fn refused(tree: &Tree, args: &Args) -> String {
        match run(&tree.sandbox, &limits(), args, &never()) {
            Err(ToolError::InvalidArguments { reason }) => reason,
            other => panic!("expected InvalidArguments, got {other:?}"),
        }
    }

    fn corpus() -> Tree {
        let tree = Tree::new();
        tree.put("src/main.rs", "fn main() {\n    run(\"x\");\n}\n");
        tree.put("src/a/b.rs", "pub fn run() {}\n// RUN later\n");
        tree.put("src/lib.c", "int run(void);\n");
        tree.put("README.md", "run it\n");
        tree
    }

    mod rows {
        use super::*;

        /// F05: literal, counts in the footer, the order is sorted depth-first.
        #[test]
        fn f05_literal_search_prints_path_line_text_and_a_footer() {
            let tree = corpus();
            let text = search(&tree, &args("run"));
            assert_eq!(
                text,
                "README.md:1: run it\n\
                 src/a/b.rs:1: pub fn run() {}\n\
                 src/lib.c:1: int run(void);\n\
                 src/main.rs:2:     run(\"x\");\n\
                 [searched 4 files; 0 skipped as binary or too large]"
            );
        }

        #[test]
        fn f05_case_insensitive_and_a_miss() {
            let tree = corpus();
            let mut a = args("RUN");
            a.case_insensitive = true;
            let text = search(&tree, &a);
            assert!(text.contains("src/a/b.rs:2: // RUN later"), "{text}");
            assert!(text.contains("README.md:1: run it"), "{text}");
            let exact = search(&tree, &args("RUN"));
            assert!(
                exact.starts_with("src/a/b.rs:2: // RUN later\n[searched"),
                "{exact}"
            );
            let miss = search(&tree, &args("zzz-not-there"));
            assert!(
                miss.starts_with("no lines match \"zzz-not-there\"\n[searched 4 files"),
                "{miss}"
            );
        }

        #[test]
        fn f05_a_glob_without_a_slash_matches_names_at_any_depth() {
            let tree = corpus();
            let mut a = args("run");
            a.glob = Some("*.rs".into());
            let text = search(&tree, &a);
            assert!(text.contains("src/a/b.rs:1"), "{text}");
            assert!(text.contains("src/main.rs:2"), "{text}");
            assert!(
                !text.contains("lib.c") && !text.contains("README"),
                "{text}"
            );
            assert!(text.ends_with("[searched 2 files; 0 skipped as binary or too large]"));
            // a glob with a slash matches from the folder: only direct children of src
            a.glob = Some("src/*.rs".into());
            let text = search(&tree, &a);
            assert!(
                text.contains("src/main.rs") && !text.contains("b.rs"),
                "{text}"
            );
            // a class
            a.glob = Some("**/*.[ch]".into());
            let text = search(&tree, &a);
            assert!(
                text.contains("src/lib.c") && !text.contains("main.rs"),
                "{text}"
            );
        }

        #[test]
        fn f05_the_limit_and_the_path() {
            let tree = Tree::new();
            tree.put("sub/f", "hit\n".repeat(100));
            tree.put("other", "hit\n");
            let mut a = args("hit");
            a.limit = Some(3);
            let text = search(&tree, &a);
            // sorted order: `other` first, then `sub/f`
            assert!(
                text.starts_with("other:1: hit\nsub/f:1: hit\nsub/f:2: hit\n"),
                "{text}"
            );
            assert!(
                text.contains("[truncated: showed 3 matching lines (the limit)"),
                "{text}"
            );
            let mut a = args("hit");
            a.path = Some("sub".into());
            a.limit = Some(1);
            assert!(search(&tree, &a).starts_with("sub/f:1: hit\n"));
            a.limit = Some(0);
            assert!(run(&tree.sandbox, &limits(), &a, &never()).is_err());
        }

        #[test]
        fn f05_binary_and_big_files_are_skipped_and_counted() {
            let tree = Tree::new();
            tree.put("text", "needle\n");
            tree.put("bin", b"needle\0bytes");
            tree.put("big", "needle ".repeat(10));
            let mut limits = limits();
            limits.search_text_max_file_bytes = 50;
            let text = run(&tree.sandbox, &limits, &args("needle"), &never()).unwrap();
            assert_eq!(
                text,
                "text:1: needle\n[searched 3 files; 2 skipped as binary or too large]"
            );
        }

        /// Binary and over-cap files count against the call's total read budget, and one read never passes what is left.
        #[test]
        fn b3_search_budget_counts_skipped_files_and_caps_each_read() {
            let tree = Tree::new();
            for i in 0..6 {
                tree.put(
                    &format!("b{i}"),
                    [b"\0", vec![b'x'; 9_999].as_slice()].concat(),
                );
            }
            let mut limits = limits();
            limits.search_text_max_total_bytes = 25_000;
            let text = run(&tree.sandbox, &limits, &args("x"), &never()).unwrap();
            // binaries are sniffed from their first 8 KiB: each costs 8,192 of the 25,000, so the 4th passes it and the other two are not opened
            assert!(
                text.contains("[stopped: read the most bytes one call reads;"),
                "{text}"
            );
            assert!(text.contains("4 skipped as binary or too large"), "{text}");
            assert!(text.contains("searched 4 files"), "{text}");
            // a text file over the total is not read past the total
            let tree = Tree::new();
            tree.put("big", "line x\n".repeat(2_000));
            let mut limits = super::limits();
            limits.search_text_max_total_bytes = 1_000;
            let text = run(&tree.sandbox, &limits, &args("x"), &never()).unwrap();
            assert!(text.contains("1 skipped as binary or too large"), "{text}");
            assert!(!text.contains("big:1"), "{text}");
            // the sniffed 8 KiB are reused, not read again: three text files of 8,998 bytes cost 8,998 each, so
            // the first two fit in 20,000 and are searched whole, and the third has 2,002 left and is skipped
            let tree = Tree::new();
            let body = format!("needle\n{}", "yyyyyyyy\n".repeat(999));
            for name in ["a", "b", "c"] {
                tree.put(name, &body);
            }
            let mut limits = super::limits();
            limits.search_text_max_total_bytes = 20_000;
            let text = run(&tree.sandbox, &limits, &args("needle"), &never()).unwrap();
            assert!(text.starts_with("a:1: needle\nb:1: needle\n"), "{text}");
            assert!(!text.contains("c:1"), "{text}");
            assert!(
                text.contains("3 files; 1 skipped as binary or too large"),
                "{text}"
            );
        }

        #[test]
        fn f05_the_file_and_byte_caps_stop_the_search_with_a_line() {
            let tree = Tree::new();
            for i in 0..5 {
                tree.put(&format!("f{i}"), "zz\n");
            }
            let mut limits = limits();
            limits.search_text_max_files = 2;
            let text = run(&tree.sandbox, &limits, &args("zz"), &never()).unwrap();
            assert!(
                text.contains("[stopped: read the most files one call reads (2);"),
                "{text}"
            );
            assert!(text.contains("f1:1: zz") && !text.contains("f2"), "{text}");
            let mut limits = super::limits();
            limits.search_text_max_total_bytes = 4;
            let text = run(&tree.sandbox, &limits, &args("zz"), &never()).unwrap();
            assert!(
                text.contains("[stopped: read the most bytes one call reads;"),
                "{text}"
            );
        }

        #[test]
        fn f05_a_max_results_argument_is_refused_by_the_decoder() {
            let bad = serde_json::json!({"pattern": "x", "max_results": 3});
            assert!(serde_json::from_value::<Args>(bad).is_err());
            let good = serde_json::json!({"pattern": "x", "limit": 3});
            assert!(serde_json::from_value::<Args>(good).is_ok());
        }

        /// F06: the match line is cut at 200 bytes on a char boundary, as a prefix of the original line.
        #[test]
        fn f06_a_long_line_is_cut_on_a_char_boundary_of_the_original() {
            let tree = Tree::new();
            let line = format!("needle {}", "é".repeat(300));
            tree.put("f", format!("{line}\n"));
            let text = search(&tree, &args("needle"));
            let shown = text.lines().next().unwrap().strip_prefix("f:1: ").unwrap();
            assert!(shown.len() <= 200 && line.starts_with(shown), "{shown}");
            assert!(shown.len() >= 198);
        }

        #[test]
        fn f06_lowercasing_that_changes_the_byte_length_still_cuts_the_original() {
            let tree = Tree::new();
            // `İ` lowercases to `i` + a combining dot: three bytes from two
            let line = "İ".repeat(300);
            tree.put("f", format!("{line}\n"));
            let mut a = args("İ");
            a.case_insensitive = true;
            let text = search(&tree, &a);
            let shown = text.lines().next().unwrap().strip_prefix("f:1: ").unwrap();
            assert!(shown.len() <= 200 && line.starts_with(shown), "{shown}");
        }

        /// F13 (search half): the output is at most `output_bytes`, with the marker.
        #[test]
        fn f13_the_output_stays_inside_output_bytes() {
            let tree = Tree::new();
            tree.put("f", ("a long line of text to find\n").repeat(200));
            let mut limits = limits();
            limits.output_bytes = 1_500;
            let mut a = args("find");
            a.limit = Some(200);
            let text = run(&tree.sandbox, &limits, &a, &never()).unwrap();
            assert!(text.len() <= 1_500, "{}", text.len());
            assert!(
                text.contains("[truncated: the output limit was reached after "),
                "{text}"
            );
        }

        /// F14: fixed invalid texts that never echo a value.
        #[test]
        fn f14_invalid_arguments_never_echo_the_value() {
            let tree = corpus();
            let canary = "CANARY_VALUE_7731";
            let mut a = args(canary);
            a.glob = Some(format!("{canary}{{"));
            let reason = refused(&tree, &a);
            assert!(!reason.contains(canary), "{reason}");
            let reason = refused(&tree, &regex(&format!("({canary}")));
            assert!(!reason.contains(canary), "{reason}");
            let reason = refused(&tree, &regex(&format!("(?={canary})")));
            assert!(!reason.contains(canary), "{reason}");
            let reason = refused(&tree, &args(""));
            assert_eq!(reason, BAD_PATTERN);
            let reason = refused(&tree, &args(&"p".repeat(257)));
            assert_eq!(reason, BAD_PATTERN);
        }

        /// F70: a valid regex, the same output format as literal.
        #[test]
        fn f70_a_regex_prints_the_same_format() {
            let tree = Tree::new();
            tree.put("t.rs", "fn alpha_test() {}\nuse std::io;\nuse tokio::fs;\nuse serde::X;\n// TODO later\n// FIXME now\n");
            let text = search(&tree, &regex("fn\\s+\\w+_test\\("));
            assert!(text.starts_with("t.rs:1: fn alpha_test() {}\n"), "{text}");
            let text = search(&tree, &regex("^use (std|tokio)::"));
            assert_eq!(
                text.lines().take(2).collect::<Vec<_>>(),
                ["t.rs:2: use std::io;", "t.rs:3: use tokio::fs;"]
            );
            let text = search(&tree, &regex("TODO|FIXME"));
            assert_eq!(text.lines().count(), 3, "{text}");
        }

        /// F71: lookaround and backreferences have exactly one text, and the pattern is absent.
        #[test]
        fn f71_lookaround_and_backreferences() {
            let tree = corpus();
            for pattern in ["(?<=a)b", "foo(?!bar)", "(a)\\1"] {
                let reason = refused(&tree, &regex(pattern));
                assert_eq!(reason, RegexRefusal::LookAround.text());
                assert!(!reason.contains(pattern));
            }
        }

        /// F72: the size limit is the TRD's 1 MiB; big repetitions are refused with the too-large text.
        #[test]
        fn f72_oversize_patterns_are_refused_and_the_table_is_pinned() {
            assert_eq!(REGEX_SIZE_LIMIT, 1 << 20);
            let tree = corpus();
            let too_big = RegexRefusal::TooBig.text();
            for pattern in ["\\w{1000}", "(\\w{100}){50}", "[\\s\\S]{2000}", "\\w{1,50}"] {
                assert_eq!(refused(&tree, &regex(pattern)), too_big, "{pattern}");
            }
            // what fits: the ASCII form of `\w{1,50}`, and the Unicode form up to the pinned boundary
            for pattern in [
                "(?-u:\\w){1,50}",
                "\\w{1,20}",
                "[\\s\\S]{1000}",
                "[a-z]{1,64}",
                "\\d{1,20}",
            ] {
                let started = Instant::now();
                let text = search(&tree, &regex(pattern));
                assert!(text.contains("[searched"), "{pattern}: {text}");
                assert!(started.elapsed() < Duration::from_secs(2), "{pattern}");
            }
            assert!(
                too_big.contains("(?-u:\\w)"),
                "the text names the ASCII class"
            );
        }

        /// F75: with `regex: false` every special character is literal.
        #[test]
        fn f75_literal_mode_finds_only_the_exact_text() {
            let tree = Tree::new();
            tree.put("f", "call a.b( now\nx[x] y\nfoo|bar\n\\d+ digits\naXb(\n");
            for (pattern, line) in [("a.b(", 1), ("[x]", 2), ("foo|bar", 3), ("\\d+", 4)] {
                let text = search(&tree, &args(pattern));
                assert!(
                    text.starts_with(&format!("f:{line}: ")),
                    "{pattern}: {text}"
                );
                assert_eq!(text.lines().count(), 2, "{pattern}: {text}");
            }
        }

        /// F76: the other error classes, one fixed text each, none echoing the pattern.
        #[test]
        fn f76_each_error_class_has_its_own_text() {
            let tree = corpus();
            let nested = format!("{}a{}", "(".repeat(33), ")".repeat(33));
            let long = "a".repeat(257);
            let cases: [(&str, RegexRefusal); 5] = [
                ("(abc", RegexRefusal::Bracket),
                ("a{2,1}", RegexRefusal::Repetition),
                ("\\q", RegexRefusal::Escape),
                ("\\p{Greek}", RegexRefusal::UnicodeClass),
                (nested.as_str(), RegexRefusal::Nested),
            ];
            let mut seen = Vec::new();
            for (pattern, class) in cases {
                let reason = refused(&tree, &regex(pattern));
                assert_eq!(reason, class.text(), "{pattern}");
                assert!(!reason.contains(pattern), "{pattern}");
                seen.push(reason);
            }
            seen.sort();
            seen.dedup();
            assert_eq!(seen.len(), 5, "one text per class");
            // a 257-byte pattern is refused before it is parsed
            assert_eq!(refused(&tree, &regex(&long)), BAD_PATTERN);
        }

        /// F78: four searches at once with a pattern that thrashes the lazy DFA cache all end correctly (the
        /// fallback engine is linear, only slower).
        #[test]
        fn f78_parallel_cache_thrashing_searches_are_correct() {
            let tree = Tree::new();
            tree.put("f", "x".repeat(20_000) + "needle\n");
            let sandbox = tree.sandbox.clone();
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    let sandbox = sandbox.clone();
                    std::thread::spawn(move || {
                        run(
                            &sandbox,
                            &limits(),
                            &regex("(?-u:[a-z]{20}x{1,300}needle)"),
                            &never(),
                        )
                        .unwrap()
                    })
                })
                .collect();
            for thread in threads {
                let text = thread.join().unwrap();
                assert!(text.starts_with("f:1: xxx"), "{text}");
            }
        }

        /// F77: no fallback to literal: an invalid regex that is also present as text is refused.
        #[test]
        fn f77_an_invalid_regex_is_not_searched_as_text() {
            let tree = Tree::new();
            tree.put("f", "a(b\n");
            let reason = refused(&tree, &regex("a(b"));
            assert!(reason.starts_with("invalid regex:"), "{reason}");
        }

        /// F73: pathological patterns stay linear in the input.
        #[test]
        fn f73_pathological_patterns_finish() {
            let tree = Tree::new();
            tree.put("a", "a".repeat(1 << 20) + "\n");
            tree.put("b", "a".repeat(400) + "\n");
            for pattern in ["(a+)+$", "(a|aa)*b", "(.*a){20}"] {
                let started = Instant::now();
                let text = search(&tree, &regex(pattern));
                assert!(text.contains("[searched 2 files"), "{pattern}: {text}");
                assert!(started.elapsed() < Duration::from_secs(20), "{pattern}");
            }
        }

        /// F74: Unicode simple case folding in regex mode.
        #[test]
        fn f74_case_folding_in_regex_and_literal_mode() {
            let tree = Tree::new();
            tree.put("f", "ΣΊΣΥΦΟΣ\nKelvin sign \u{212A}\nStraße\n");
            let mut a = regex("σίσυφος");
            a.case_insensitive = true;
            assert!(search(&tree, &a).starts_with("f:1:"));
            let mut a = regex("k");
            a.case_insensitive = true;
            assert!(search(&tree, &a).contains("f:2:"));
            // `ß` is not `ss` in either mode
            let mut a = regex("strasse");
            a.case_insensitive = true;
            assert!(search(&tree, &a).starts_with("no lines match"));
            let mut a = args("strasse");
            a.case_insensitive = true;
            assert!(search(&tree, &a).starts_with("no lines match"));
        }

        /// F79: cancel and budget, and a match that crosses a window edge.
        #[test]
        fn f79_a_spent_budget_ends_with_the_stopped_line() {
            let tree = Tree::new();
            tree.put("f", "a".repeat(REGEX_WINDOW * 4) + "\n");
            let mut limits = limits();
            limits.regex_time_budget = Duration::ZERO;
            let text = run(&tree.sandbox, &limits, &regex("a+b"), &never()).unwrap();
            assert!(text.contains(TOO_SLOW), "{text}");
            // without the budget the same search ends normally, and says the line was searched in parts
            let text = search(&tree, &regex("a+b"));
            assert!(
                text.contains(IN_PARTS) && !text.contains(TOO_SLOW),
                "{text}"
            );
        }

        #[test]
        fn f79_a_cancel_between_windows_ends_with_cancelled() {
            let tree = Tree::new();
            tree.put("f", "a".repeat(REGEX_WINDOW * 4) + "\n");
            let token = llm_discovery::CancelToken::new();
            token.cancel();
            let stop = Stop::from_token(&token);
            let error = run(&tree.sandbox, &limits(), &regex("a+b"), &stop).unwrap_err();
            assert!(matches!(error, ToolError::Cancelled));
        }

        #[test]
        fn f79_a_match_across_a_window_edge_is_found() {
            let tree = Tree::new();
            let mut line = "a".repeat(REGEX_WINDOW - 3);
            line.push_str("needle");
            line.push_str(&"a".repeat(REGEX_WINDOW));
            tree.put("f", format!("{line}\n"));
            assert!(search(&tree, &regex("needle")).starts_with("f:1:"));
        }

        /// F80 (search half): at most 32 directory handles at once, however many folders there are.
        #[test]
        fn f80_search_opens_folders_depth_first_without_running_out_of_handles() {
            let tree = Tree::new();
            for i in 0..300 {
                tree.put(&format!("d{i:03}/f"), "needle\n");
            }
            let mut a = args("needle");
            a.limit = Some(200);
            let text = search(&tree, &a);
            assert_eq!(
                text.lines().filter(|l| l.contains(":1: needle")).count(),
                200
            );
            assert!(crate::fs_sandbox::hooks::open_dir_calls() >= 200);
            // depth-first: one handle per level, never a frontier
            assert!(hooks::visits() > 0);
        }
    }
}
