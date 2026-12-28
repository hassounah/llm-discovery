//! `search_text` (TRD 4.4, 4.6): lines that contain a text, literal by default and regex by opt-in.

use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::find::glob_hint;
use super::glob::Glob;
use super::key::sandbox_with;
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

/// What a search prints (D380): the matching lines, the files that have one, or a count per file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Output {
    #[default]
    Lines,
    Files,
    Count,
}

impl Output {
    /// The `limit` when the call gives none (D381).
    fn default_limit(self) -> u32 {
        match self {
            Self::Lines => 50,
            Self::Files | Self::Count => 200,
        }
    }
}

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
    pub(super) output: Output,
    #[serde(default)]
    pub(super) case_insensitive: bool,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "search_text",
        "Find lines containing a text in files, like grep. The pattern is plain text unless \
         regex: true. To find files by name, use find_files.",
        json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256
                },
                "regex": {"type": "boolean", "description": "pattern is a regex"},
                "path": {"type": "string"},
                "glob": {
                    "type": "string",
                    "description": "glob such as \"*.rs\" or \"src/**/*.rs\"; not the text to find"
                },
                "output": {"type": "string", "enum": ["lines", "files", "count"], "description": "files or count: which files match"},
                "case_insensitive": {"type": "boolean"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200}
            },
            "required": ["pattern"],
            "additionalProperties": false
        }),
    )
}

/// Test probe: the lines the matcher has been run on, per thread.
#[cfg(test)]
mod probe {
    use std::cell::{Cell, RefCell};

    use llm_discovery::CancelToken;

    thread_local! {
        static LINES: Cell<usize> = const { Cell::new(0) };
        static SPEND_AFTER: Cell<Option<usize>> = const { Cell::new(None) };
        static CANCEL_AFTER: RefCell<Option<(usize, CancelToken)>> = const { RefCell::new(None) };
    }

    /// One line has been run through the matcher.
    pub(super) fn note_line() {
        let count = LINES.with(|count| {
            count.set(count.get() + 1);
            count.get()
        });
        CANCEL_AFTER.with(|slot| {
            if let Some((after, token)) = slot.borrow().as_ref()
                && count >= *after
            {
                token.cancel();
            }
        });
    }

    /// Whether the matching time is spent: it runs out after `lines` lines, however long they took, so a row can end
    /// a file mid-way without depending on the clock.
    pub(super) fn budget_gone() -> bool {
        SPEND_AFTER
            .with(Cell::get)
            .is_some_and(|after| LINES.with(Cell::get) >= after)
    }

    /// Spends the matching time once `lines` lines have been matched.
    pub(super) fn spend_budget_after(lines: usize) {
        SPEND_AFTER.with(|slot| slot.set(Some(lines)));
    }

    /// Cancels `token` once `lines` lines have been matched.
    pub(super) fn cancel_after(lines: usize, token: &CancelToken) {
        CANCEL_AFTER.with(|slot| *slot.borrow_mut() = Some((lines, token.clone())));
    }

    /// The count so far, reset to zero with both triggers.
    pub(super) fn take() -> usize {
        SPEND_AFTER.with(|slot| slot.set(None));
        CANCEL_AFTER.with(|slot| *slot.borrow_mut() = None);
        LINES.with(|count| count.replace(0))
    }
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

/// The text after a search the limit cut (D385). `shown` is the number of results listed.
pub(super) fn limit_text(output: Output, shown: usize) -> String {
    match output {
        Output::Lines => format!(
            "[truncated: showed {shown} matching lines (the limit); narrow the search with path or glob, or set output to \"count\" to see which files match]"
        ),
        Output::Files => format!(
            "[truncated: showed {shown} files (the limit), so there may be more; narrow the search with path or glob]"
        ),
        Output::Count => format!(
            "[truncated: counted {shown} files (the limit), so there may be more; narrow the search with path or glob]"
        ),
    }
}

/// The text after a search the output cap cut (D385). `shown` is the number of results listed.
pub(super) fn output_text(output: Output, shown: usize) -> String {
    match output {
        Output::Lines => format!(
            "[truncated: the output limit was reached after {shown} matching lines; narrow the search with path or glob, or set output to \"count\" to see which files match]"
        ),
        Output::Files | Output::Count => format!(
            "[truncated: the output limit was reached after {shown} files; narrow the search with path or glob]"
        ),
    }
}

/// What the footer of a search says (D389).
pub(super) struct Footer {
    /// The files that passed the glob and were tried.
    pub(super) searched: usize,
    /// `count` mode: the matching lines in the files listed, and how many files that is.
    pub(super) total: Option<(usize, usize)>,
    pub(super) binary: usize,
    pub(super) too_large: usize,
    pub(super) unreadable: usize,
    /// Folders the walk could not read.
    pub(super) folders: usize,
    pub(super) in_parts: bool,
    /// A `[truncated: ...]` or `[stopped: ...]` line is present, so a `count` total covers only the files listed.
    pub(super) cut: bool,
}

/// `1 file`, `2 files`.
fn plural(count: usize, noun: &str) -> String {
    if count == 1 {
        format!("{count} {noun}")
    } else {
        format!("{count} {noun}s")
    }
}

/// The last line of a search: what was searched, the skips by reason (zeros left out), the folders, the parts.
pub(super) fn footer(info: &Footer) -> String {
    let mut text = format!("[searched {}", plural(info.searched, "file"));
    if let Some((lines, files)) = info.total {
        let lines = plural(lines, "matching line");
        let files = plural(files, "file");
        if info.cut {
            text.push_str(&format!("; {lines} in the {files} listed"));
        } else {
            text.push_str(&format!("; {lines} in {files}"));
        }
    }
    let classes: Vec<String> = [
        (info.binary, "binary"),
        (info.too_large, "too large"),
        (info.unreadable, "unreadable"),
    ]
    .into_iter()
    .filter(|(count, _)| *count > 0)
    .map(|(count, name)| format!("{count} {name}"))
    .collect();
    if !classes.is_empty() {
        text.push_str(&format!("; skipped: {}", classes.join(", ")));
    }
    if info.folders > 0 {
        text.push_str(&format!(
            "; {} could not be read",
            plural(info.folders, "folder")
        ));
    }
    if info.in_parts {
        text.push_str(IN_PARTS);
    }
    text.push(']');
    text
}

/// The `count` line of one file.
fn count_line(path: &str, count: usize) -> String {
    if count == 1 {
        format!("{path}: 1 line")
    } else {
        format!("{path}: {count} lines")
    }
}

/// What one call has found and spent so far.
struct Search<'a> {
    matcher: &'a LineMatcher,
    glob: Option<&'a Glob>,
    limits: &'a FsLimits,
    stop: &'a Stop,
    base: &'a str,
    output: Output,
    limit: usize,
    out: Capped,
    /// The results listed: matching lines in `lines` mode, files in the others.
    matches: usize,
    /// `count` mode: the matching lines of the files listed.
    total_lines: usize,
    files: usize,
    binary: usize,
    too_large: usize,
    unreadable: usize,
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
            self.unreadable += 1;
            return Flow::Continue;
        };
        if file.size() > max {
            self.too_large += 1;
            return Flow::Continue;
        }
        // a binary file is found from its first 8 KiB and is not read further
        let sniff = usize::try_from(max.min(SNIFF_BYTES as u64)).unwrap_or(SNIFF_BYTES);
        let Ok(head) = file.read_range(0, sniff) else {
            self.unreadable += 1;
            return Flow::Continue;
        };
        self.charge(head.bytes.len());
        if looks_binary(&head.bytes) {
            self.binary += 1;
            return Flow::Continue;
        }
        // the rest is read from where the sniff stopped, so no byte is read twice; one read never passes the file
        // cap or what is left of the call's total
        let mut bytes = head.bytes;
        let mut truncated = head.truncated;
        // a file cut by the call's total, not by its own cap, ends the search (D389)
        let mut cut_by_total = false;
        if truncated {
            // what was spent before this file: the sniff is part of the file's own bytes
            let before = self.bytes.saturating_sub(bytes.len() as u64);
            let left = self
                .limits
                .search_text_max_total_bytes
                .saturating_sub(before);
            cut_by_total = left < max;
            let cap = usize::try_from(max.min(left)).unwrap_or(usize::MAX);
            let want = cap.saturating_sub(bytes.len());
            if want > 0 {
                let Ok(rest) = file.read_range(bytes.len() as u64, want) else {
                    self.unreadable += 1;
                    return Flow::Continue;
                };
                // what was read counts whether or not the file is searched
                self.charge(rest.bytes.len());
                bytes.extend_from_slice(&rest.bytes);
                truncated = rest.truncated;
            }
        }
        if truncated {
            if cut_by_total {
                return self.end(Why::Bytes);
            }
            self.too_large += 1;
            return Flow::Continue;
        }
        let path = join_path(self.base, item.shown);
        // `count` mode: the matching lines of this file so far
        let mut hits = 0usize;
        for (index, raw) in lines(&bytes).enumerate() {
            if index % STOP_EVERY == 0 && self.stop.is_set() {
                return self.end(Why::Cancelled);
            }
            #[cfg(test)]
            if probe::budget_gone() {
                self.spent = self.limits.regex_time_budget;
            }
            if self.spent >= self.limits.regex_time_budget {
                return self.end(Why::Budget);
            }
            let line = decode_lossy(raw);
            #[cfg(test)]
            probe::note_line();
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
            match self.output {
                Output::Lines => {
                    let shown = format!("{path}:{}: {}", index + 1, cut_line(&line));
                    if !self.out.push_line(&shown) {
                        return self.end(Why::Output);
                    }
                    self.matches += 1;
                    if self.matches >= self.limit {
                        return self.end(Why::Limit);
                    }
                }
                // one hit is all `files` needs from this file
                Output::Files => {
                    hits = 1;
                    break;
                }
                Output::Count => hits += 1,
            }
        }
        if hits == 0 {
            return Flow::Continue;
        }
        // a file is listed only after the whole of it is counted
        let shown = match self.output {
            Output::Count => count_line(&path, hits),
            _ => path,
        };
        if !self.out.push_line(&shown) {
            return self.end(Why::Output);
        }
        self.matches += 1;
        self.total_lines += hits;
        if self.matches >= self.limit {
            return self.end(Why::Limit);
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
    let limit = in_range("limit", args.limit, args.output.default_limit(), 1, 200)?;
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
        output: args.output,
        limit,
        out: Capped::new(limits.output_bytes, TAIL_RESERVE),
        matches: 0,
        total_lines: 0,
        files: 0,
        binary: 0,
        too_large: 0,
        unreadable: 0,
        bytes: 0,
        in_parts: false,
        spent: Duration::ZERO,
        why: None,
    };
    let config = DepthFirst {
        max_depth: MAX_DEPTH,
        max_visited: limits.find_max_visited,
        prune: glob.as_ref(),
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
        // a path glob that let no file through is the likely cause (D387)
        if let (0, Some(glob)) = (search.files, args.glob.as_deref()) {
            let shown_path = if base.is_empty() { "." } else { &base };
            if let Some(hint) = glob_hint(shown_path, glob, summary.end == End::VisitCap) {
                out.push_tail(&hint);
            }
        }
    }
    match search.why {
        Some(Why::Limit) => out.push_tail(&limit_text(args.output, search.matches)),
        Some(Why::Output) => out.push_tail(&output_text(args.output, search.matches)),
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
    out.push_tail(&footer(&Footer {
        searched: search.files,
        total: (args.output == Output::Count).then_some((search.total_lines, search.matches)),
        binary: search.binary,
        too_large: search.too_large,
        unreadable: search.unreadable,
        folders: summary.unreadable,
        in_parts: search.in_parts,
        cut: search.why.is_some() || summary.end == End::VisitCap,
    }));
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
            output: Output::Lines,
            case_insensitive: false,
            limit: None,
        }
    }

    fn with(output: Output, pattern: &str) -> Args {
        Args {
            output,
            ..args(pattern)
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
                 [searched 4 files]"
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
            assert!(text.ends_with("[searched 2 files]"));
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
                "text:1: needle\n[searched 3 files; skipped: 1 binary, 1 too large]"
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
            assert!(text.contains("skipped: 4 binary]"), "{text}");
            assert!(text.contains("searched 4 files"), "{text}");
            // a text file over the total is not read past the total
            let tree = Tree::new();
            tree.put("big", "line x\n".repeat(2_000));
            let mut limits = super::limits();
            limits.search_text_max_total_bytes = 1_000;
            let text = run(&tree.sandbox, &limits, &args("x"), &never()).unwrap();
            // a file cut by the total is not skipped: it ends the search (D389)
            assert!(
                text.contains("[stopped: read the most bytes one call reads;")
                    && !text.contains("skipped:"),
                "{text}"
            );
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
                text.contains("[searched 3 files]")
                    && text.contains("[stopped: read the most bytes one call reads;"),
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

    /// The survey modes (D380-D385).
    mod modes {
        use super::*;

        fn survey() -> Tree {
            let tree = Tree::new();
            tree.put("README.md", "run once\n");
            tree.put("src/m.rs", "run\nrun\nx\nrun\n");
            tree.put("src/none.rs", "nothing\n");
            tree
        }

        fn run_with(tree: &Tree, args: &Args, limits: &FsLimits) -> String {
            run(&tree.sandbox, limits, args, &never()).unwrap()
        }

        #[test]
        fn sm01_lines_is_the_default_and_the_explicit_form() {
            let tree = corpus();
            let plain = search(&tree, &args("run"));
            assert_eq!(plain, search(&tree, &with(Output::Lines, "run")));
            let decoded: Args =
                serde_json::from_value(serde_json::json!({"pattern": "run"})).unwrap();
            assert_eq!(decoded.output, Output::Lines);
        }

        #[test]
        fn sm02_files_lists_each_file_once_in_walk_order() {
            let tree = survey();
            let text = search(&tree, &with(Output::Files, "run"));
            assert_eq!(text, "README.md\nsrc/m.rs\n[searched 3 files]");
        }

        #[test]
        fn sm03_count_prints_lines_per_file_and_the_total() {
            let tree = survey();
            let text = search(&tree, &with(Output::Count, "run"));
            assert_eq!(
                text,
                "README.md: 1 line\nsrc/m.rs: 3 lines\n\
                 [searched 3 files; 4 matching lines in 2 files]"
            );
        }

        #[test]
        fn sm04_a_limit_counts_files_and_totals_only_the_listed() {
            let tree = Tree::new();
            for i in 0..5 {
                tree.put(&format!("f{i}"), "hit\nhit\n");
            }
            let mut a = with(Output::Files, "hit");
            a.limit = Some(2);
            let text = search(&tree, &a);
            assert!(text.starts_with("f0\nf1\n"), "{text}");
            assert!(text.contains(&limit_text(Output::Files, 2)), "{text}");
            assert!(!text.contains("f2"), "{text}");
            let mut a = with(Output::Count, "hit");
            a.limit = Some(2);
            let text = search(&tree, &a);
            assert!(text.starts_with("f0: 2 lines\nf1: 2 lines\n"), "{text}");
            assert!(text.contains(&limit_text(Output::Count, 2)), "{text}");
            assert!(
                text.contains("4 matching lines in the 2 files listed"),
                "{text}"
            );
        }

        #[test]
        fn sm05_the_default_limits_are_200_for_the_surveys_and_50_for_lines() {
            let tree = Tree::new();
            for i in 0..250 {
                tree.put(&format!("f{i:03}"), "hit\n");
            }
            let text = search(&tree, &with(Output::Files, "hit"));
            assert_eq!(text.lines().filter(|l| l.starts_with('f')).count(), 200);
            assert!(text.contains(&limit_text(Output::Files, 200)), "{text}");
            let text = search(&tree, &with(Output::Count, "hit"));
            assert!(text.contains(&limit_text(Output::Count, 200)), "{text}");
            let text = search(&tree, &args("hit"));
            assert_eq!(text.lines().filter(|l| l.contains(":1: hit")).count(), 50);
        }

        #[test]
        fn sm06_the_output_cap_cuts_the_surveys() {
            let tree = Tree::new();
            for i in 0..100 {
                tree.put(&format!("{}{i:03}", "d".repeat(60)), "hit\n");
            }
            let mut limits = limits();
            limits.output_bytes = 1_500;
            for output in [Output::Files, Output::Count] {
                let mut a = with(output, "hit");
                a.limit = Some(200);
                let text = run_with(&tree, &a, &limits);
                assert!(text.len() <= 1_500, "{}", text.len());
                assert!(
                    text.contains("[truncated: the output limit was reached after ")
                        && text.contains(" files;"),
                    "{text}"
                );
            }
        }

        #[test]
        fn sm07_files_stops_matching_a_file_at_its_first_hit() {
            let tree = Tree::new();
            tree.put("f", "x\nneedle\nneedle\nneedle\nneedle\n");
            probe::take();
            let text = search(&tree, &with(Output::Files, "needle"));
            assert!(text.starts_with("f\n"), "{text}");
            assert_eq!(probe::take(), 2, "lines matched = the first hit's line");
            search(&tree, &with(Output::Count, "needle"));
            assert_eq!(probe::take(), 5, "count reads every line");
        }

        #[test]
        fn sm08_count_does_not_list_a_file_the_budget_cut() {
            // the budget runs out after 5 lines: `a` (2 lines) is counted whole, `f` is cut after 3 hits
            let tree = Tree::new();
            tree.put("a", "hit\nhit\n");
            tree.put("f", "hit\n".repeat(10));
            probe::take();
            probe::spend_budget_after(5);
            let text = search(&tree, &with(Output::Count, "hit"));
            probe::take();
            assert!(text.starts_with("a: 2 lines\n"), "{text}");
            assert!(
                !text.contains("f:"),
                "the partly counted file is not listed: {text}"
            );
            assert!(text.contains(TOO_SLOW), "{text}");
            assert!(
                text.contains("; 2 matching lines in the 1 file listed"),
                "the total leaves the cut file out: {text}"
            );
            // `lines` keeps what it printed before the stop
            probe::spend_budget_after(5);
            let text = search(&tree, &args("hit"));
            probe::take();
            assert!(
                text.starts_with("a:1: hit\na:2: hit\nf:1: hit\nf:2: hit\nf:3: hit\n"),
                "{text}"
            );
            assert!(text.contains(TOO_SLOW), "{text}");
        }

        #[test]
        fn sm08b_a_cancel_after_hits_ends_a_count_search_with_cancelled() {
            let tree = Tree::new();
            tree.put("f", "hit\n".repeat(300));
            let token = llm_discovery::CancelToken::new();
            let stop = Stop::from_token(&token);
            probe::take();
            probe::cancel_after(5, &token);
            let result = run(&tree.sandbox, &limits(), &with(Output::Count, "hit"), &stop);
            probe::take();
            assert!(matches!(result, Err(ToolError::Cancelled)), "{result:?}");
        }

        #[test]
        fn sm13_the_byte_total_ends_files_and_count_without_listing_the_cut_file() {
            let tree = Tree::new();
            // the first line matches: an early hit must not list a file the total cut
            tree.put("big", "line x\n".repeat(2_000));
            let mut limits = limits();
            limits.search_text_max_total_bytes = 1_000;
            for output in [Output::Files, Output::Count] {
                let text = run_with(&tree, &with(output, "x"), &limits);
                assert!(
                    text.contains("[stopped: read the most bytes one call reads;"),
                    "{output:?}: {text}"
                );
                assert!(!text.contains("big"), "{output:?}: {text}");
            }
        }

        #[test]
        fn sm14_a_stop_line_makes_the_count_total_say_listed() {
            let tree = Tree::new();
            for i in 0..4 {
                tree.put(&format!("f{i}"), "hit\n");
            }
            let mut a = with(Output::Count, "hit");
            a.limit = Some(2);
            let text = search(&tree, &a);
            assert!(
                text.ends_with("[searched 2 files; 2 matching lines in the 2 files listed]"),
                "{text}"
            );
            let text = search(&tree, &with(Output::Count, "hit"));
            assert!(
                text.ends_with("[searched 4 files; 4 matching lines in 4 files]"),
                "{text}"
            );
        }

        #[test]
        fn sm15_one_file_and_one_line_read_in_the_singular() {
            let tree = Tree::new();
            tree.put("f", "hit\n");
            let text = search(&tree, &with(Output::Count, "hit"));
            assert_eq!(
                text,
                "f: 1 line\n[searched 1 file; 1 matching line in 1 file]"
            );
        }

        /// S-L2: the model's `path` is printed in every mode, so a control or invisible character in it must never
        /// reach the output. The sandbox refuses such a path before the walk, with one fixed text that does not echo it
        /// (an `echo` of the base would also cut a long path, so the printed paths would stop being usable).
        #[cfg(unix)]
        #[test]
        fn sm16_a_control_character_in_the_path_is_refused_in_every_mode() {
            let tree = Tree::new();
            tree.put("d\u{7}x/f", "hit\n");
            for output in [Output::Lines, Output::Files, Output::Count] {
                let mut a = with(output, "hit");
                a.path = Some("d\u{7}x".into());
                let error = run(&tree.sandbox, &limits(), &a, &never()).unwrap_err();
                let text = format!("{error:?}");
                assert!(text.contains("control or invisible"), "{output:?}: {text}");
                assert!(!text.contains('\u{7}'), "{output:?}: {text}");
            }
        }

        #[test]
        fn sm09_the_lines_texts_keep_their_prefix_and_name_the_survey() {
            let limit = limit_text(Output::Lines, 50);
            assert!(limit.starts_with("[truncated: showed 50 matching lines (the limit);"));
            assert!(limit.contains("set output to \"count\""));
            let cap = output_text(Output::Lines, 7);
            assert!(
                cap.starts_with("[truncated: the output limit was reached after 7 matching lines;")
            );
            assert!(cap.contains("set output to \"count\""));
            assert!(!output_text(Output::Files, 7).contains("count"));
        }

        #[test]
        fn sm10_the_decoder_takes_the_three_words_only() {
            for good in ["lines", "files", "count"] {
                let value = serde_json::json!({"pattern": "x", "output": good});
                assert!(serde_json::from_value::<Args>(value).is_ok(), "{good}");
            }
            for bad in [serde_json::json!("names"), serde_json::json!(1)] {
                let value = serde_json::json!({"pattern": "x", "output": bad});
                assert!(serde_json::from_value::<Args>(value).is_err(), "{bad}");
            }
        }

        #[test]
        fn sm11_the_modes_find_the_same_files_with_case_and_regex() {
            let tree = corpus();
            for (regex, case) in [(false, true), (true, true), (true, false)] {
                let mut a = Args {
                    regex,
                    case_insensitive: case,
                    ..args(if regex { "ru.$" } else { "RUN" })
                };
                let lines = search(&tree, &a);
                let mut from_lines: Vec<&str> = lines
                    .lines()
                    .filter(|l| !l.starts_with('['))
                    .filter_map(|l| l.split(':').next())
                    .collect();
                from_lines.dedup();
                a.output = Output::Files;
                let files = search(&tree, &a);
                let listed: Vec<&str> = files.lines().filter(|l| !l.starts_with('[')).collect();
                assert_eq!(listed, from_lines, "{regex} {case}");
                a.output = Output::Count;
                let counted = search(&tree, &a);
                let names: Vec<&str> = counted
                    .lines()
                    .filter(|l| !l.starts_with('['))
                    .filter_map(|l| l.split(": ").next())
                    .collect();
                assert_eq!(names, from_lines, "{regex} {case}");
            }
        }

        #[test]
        fn sm12_a_line_searched_in_windows_counts_once() {
            let tree = Tree::new();
            // two matches 3 windows apart on one 70 KiB line
            let line = format!("needle{}needle", "a".repeat(70 * 1024));
            tree.put("f", format!("{line}\n"));
            let text = search(
                &tree,
                &Args {
                    regex: true,
                    ..with(Output::Count, "needle")
                },
            );
            assert!(text.starts_with("f: 1 line\n"), "{text}");
            assert!(text.contains(IN_PARTS), "{text}");
        }
    }

    /// The path glob (D386-D388).
    mod paths {
        use super::super::super::find;
        use super::*;

        fn tree() -> Tree {
            let tree = Tree::new();
            tree.put("src/main.rs", "needle\n");
            tree.put("src/lib.rs", "needle\n");
            tree.put("src/a/mod.rs", "needle\n");
            tree.put("src/a/x/deep.rs", "needle\n");
            tree.put("src/b/m.rs", "needle\n");
            tree.put("src/c/n.rs", "needle\n");
            tree.put("x/y.txt", "needle\n");
            tree.put(".hidden", "needle\n");
            tree.put("vendor/a/b.rs", "needle\n");
            tree.put("node_modules/p/q.rs", "needle\n");
            tree
        }

        fn searched(tree: &Tree, glob: &str) -> Vec<String> {
            let mut a = with(Output::Files, "needle");
            a.glob = Some(glob.to_owned());
            search(tree, &a)
                .lines()
                .filter(|l| {
                    !l.starts_with('[')
                        && !l.starts_with("no lines match")
                        && !l.starts_with("a glob with")
                })
                .map(str::to_owned)
                .collect()
        }

        fn found(tree: &Tree, glob: &str) -> Vec<String> {
            let a = find::Args {
                glob: glob.to_owned(),
                path: None,
                kind: None,
                max_depth: None,
                limit: Some(1000),
            };
            find::run(&tree.sandbox, &limits(), &a, &never())
                .unwrap()
                .lines()
                .filter(|l| !l.starts_with('['))
                .map(str::to_owned)
                .collect()
        }

        #[test]
        fn sp01_the_files_searched_equal_what_find_files_matches() {
            let tree = tree();
            for glob in [
                "*.rs",
                "src/*.rs",
                "src/**/mod.rs",
                "**/x/**",
                "src/**",
                "[!.]*",
            ] {
                assert_eq!(searched(&tree, glob), found(&tree, glob), "{glob}");
            }
        }

        /// Every file of `tree` through an unpruned walk (a glob without `/` prunes nothing), filtered with the glob's
        /// own matcher: an oracle that shares no walking code with `find_files` or with the pruned search.
        fn unpruned(tree: &Tree, glob: &str) -> Vec<String> {
            let matcher = Glob::parse(glob).unwrap();
            searched(tree, "*")
                .into_iter()
                .filter(|path| matcher.is_match(path))
                .collect()
        }

        #[test]
        fn sp08_pruning_never_drops_a_file_the_glob_matches() {
            let tree = tree();
            for glob in [
                "src/*.rs",
                "src/**/*.rs",
                "src/a/x/*.rs",
                "src/a/x/y/*.rs",
                "src/a/x/deep.rs/z",
                "src/main.rs",
                "src/[ab]/*.rs",
                "src/?/m.rs",
                "vendor/**/*.rs",
                "x/*",
                "nope/**",
                "src/**/mod.rs",
            ] {
                assert_eq!(searched(&tree, glob), unpruned(&tree, glob), "{glob}");
            }
            // some of those match: the oracle is not trivially empty
            assert_eq!(
                unpruned(&tree, "src/[ab]/*.rs"),
                ["src/a/mod.rs", "src/b/m.rs"]
            );
            assert_eq!(unpruned(&tree, "src/a/x/*.rs"), ["src/a/x/deep.rs"]);
            assert_eq!(unpruned(&tree, "src/main.rs"), ["src/main.rs"]);
        }

        /// On a platform that folds case, a glob prefix of another case still finds the folder.
        #[test]
        fn sp09_a_folder_of_another_case_is_found_where_the_platform_folds() {
            let tree = Tree::new();
            tree.put("Src/up.rs", "needle\n");
            tree.put("Other/z.rs", "needle\n");
            for glob in ["src/*.rs", "SRC/*.rs", "Src/*.rs"] {
                assert_eq!(searched(&tree, glob), unpruned(&tree, glob), "{glob}");
            }
            let folds = cfg!(any(target_os = "macos", windows));
            assert_eq!(searched(&tree, "src/*.rs").len(), usize::from(folds));
            assert_eq!(searched(&tree, "Src/*.rs"), ["Src/up.rs"]);
        }

        #[test]
        fn sp02_a_literal_prefix_prunes_and_the_answer_is_unchanged() {
            let tree = tree();
            // each walk resets the visit count
            let narrow = searched(&tree, "vendor/**/*.rs");
            let narrow_visits = hooks::visits();
            let wide: Vec<String> = searched(&tree, "**/*.rs")
                .into_iter()
                .filter(|p| p.starts_with("vendor/"))
                .collect();
            assert_eq!(narrow, wide);
            assert_eq!(narrow, ["vendor/a/b.rs"]);
            assert!(narrow_visits < hooks::visits(), "{narrow_visits}");
        }

        #[test]
        fn sp03_a_path_glob_that_let_no_file_through_gets_the_hint() {
            let tree = tree();
            let mut a = args("needle");
            a.path = Some("src".into());
            a.glob = Some("src/*.rs".into());
            let text = search(&tree, &a);
            assert_eq!(
                text,
                format!(
                    "no lines match \"needle\"\n{}\n[searched 0 files]",
                    find::glob_hint("src", "src/*.rs", false).unwrap()
                )
            );
            assert!(
                text.contains("write \"*.rs\" instead of \"src/*.rs\""),
                "{text}"
            );
            // a path glob that does not repeat the folder gets the generic text
            a.glob = Some("lib/*.rs".into());
            let text = search(&tree, &a);
            assert!(text.contains(&find::slash_hint("src")), "{text}");
        }

        #[test]
        fn sp03b_no_hint_for_a_glob_that_starts_with_a_globstar() {
            let tree = tree();
            let mut a = args("needle");
            a.glob = Some("**/nothing/*.rs".into());
            let text = search(&tree, &a);
            assert!(!text.contains("matched from"), "{text}");
            assert!(text.ends_with("[searched 0 files]"), "{text}");
        }

        #[test]
        fn sp03c_no_hint_when_the_visit_cap_ended_the_walk() {
            let tree = Tree::new();
            for i in 0..20 {
                tree.put(&format!("d{i:02}/f"), "needle\n");
            }
            let mut limits = limits();
            limits.find_max_visited = 5;
            let mut a = args("needle");
            a.glob = Some("lib/*.rs".into());
            let text = run(&tree.sandbox, &limits, &a, &never()).unwrap();
            assert!(text.contains("visited 5 names"), "{text}");
            assert!(!text.contains("matched from"), "{text}");
        }

        #[test]
        fn sp04_no_hint_when_files_passed_or_the_glob_has_no_slash() {
            let tree = tree();
            let mut a = args("zzz");
            a.glob = Some("src/*.rs".into());
            let text = search(&tree, &a);
            assert!(
                text.starts_with("no lines match") && !text.contains("is matched from"),
                "{text}"
            );
            a.glob = Some("*.nothing".into());
            assert!(!search(&tree, &a).contains("is matched from"));
        }

        #[test]
        fn sp05_case_folds_only_where_the_platform_does() {
            let tree = tree();
            let hits = searched(&tree, "SRC/*.RS");
            if cfg!(any(target_os = "macos", windows)) {
                assert_eq!(hits, ["src/lib.rs", "src/main.rs"]);
            } else {
                assert!(hits.is_empty(), "{hits:?}");
            }
        }

        #[test]
        fn sp06_a_backslash_is_refused() {
            let tree = tree();
            let mut a = args("needle");
            a.glob = Some("src\\*.rs".into());
            assert!(!refused(&tree, &a).is_empty());
        }

        #[test]
        fn sp07_a_glob_without_a_slash_still_matches_at_any_depth() {
            let tree = tree();
            assert_eq!(searched(&tree, "*.rs"), found(&tree, "*.rs"),);
            assert!(searched(&tree, "*.rs").contains(&"src/a/x/deep.rs".to_owned()));
        }
    }

    /// The footer (D389).
    mod footers {
        use super::*;

        #[test]
        fn sf01_nothing_skipped() {
            let tree = corpus();
            assert!(search(&tree, &args("run")).ends_with("\n[searched 4 files]"));
        }

        #[test]
        fn sf02_binary_and_too_large_are_told_apart() {
            let tree = Tree::new();
            tree.put("bin", b"x\0y");
            tree.put("big", "x".repeat(100));
            tree.put("ok", "x\n");
            let mut limits = limits();
            limits.search_text_max_file_bytes = 50;
            let text = run(&tree.sandbox, &limits, &args("x"), &never()).unwrap();
            assert!(
                text.ends_with("[searched 3 files; skipped: 1 binary, 1 too large]"),
                "{text}"
            );
        }

        #[cfg(unix)]
        #[test]
        fn sf03_an_unreadable_file_is_counted_on_its_own() {
            use std::os::unix::fs::PermissionsExt;
            let tree = Tree::new();
            tree.put("secret", "x\n");
            tree.put("ok", "x\n");
            let path = tree.root.join("secret");
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o000)).unwrap();
            if std::fs::read(&path).is_ok() {
                // running as root: the mode does not bite
                return;
            }
            let text = search(&tree, &args("x"));
            assert!(
                text.ends_with("[searched 2 files; skipped: 1 unreadable]"),
                "{text}"
            );
        }

        #[test]
        fn sf04_a_file_cut_by_the_total_is_not_skipped() {
            let tree = Tree::new();
            tree.put("big", "line x\n".repeat(2_000));
            let mut limits = limits();
            limits.search_text_max_total_bytes = 1_000;
            let text = run(&tree.sandbox, &limits, &args("x"), &never()).unwrap();
            assert!(!text.contains("skipped"), "{text}");
            assert!(text.contains("[stopped: read the most bytes"), "{text}");
            assert!(text.ends_with("[searched 1 file]"), "{text}");
        }

        #[cfg(unix)]
        #[test]
        fn sf05_a_folder_that_cannot_be_read_comes_after_the_skips() {
            use std::os::unix::fs::PermissionsExt;
            let tree = Tree::new();
            tree.put("bin", b"x\0y");
            tree.put("locked/f", "x\n");
            let dir = tree.root.join("locked");
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o000)).unwrap();
            if std::fs::read_dir(&dir).is_ok() {
                std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
                return;
            }
            let text = search(&tree, &args("x"));
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(
                text.ends_with("; skipped: 1 binary; 1 folder could not be read]"),
                "{text}"
            );
        }

        #[test]
        fn sf06_the_parts_of_the_footer_come_in_a_fixed_order() {
            let text = footer(&Footer {
                searched: 9,
                total: Some((12, 3)),
                binary: 1,
                too_large: 2,
                unreadable: 3,
                folders: 4,
                in_parts: true,
                cut: false,
            });
            assert_eq!(
                text,
                format!(
                    "[searched 9 files; 12 matching lines in 3 files; skipped: 1 binary, 2 too large, 3 unreadable; 4 folders could not be read{IN_PARTS}]"
                )
            );
        }

        #[test]
        fn sf07_every_count_is_pluralised_by_one_rule() {
            let one = footer(&Footer {
                searched: 1,
                total: Some((1, 1)),
                binary: 0,
                too_large: 0,
                unreadable: 0,
                folders: 1,
                in_parts: false,
                cut: true,
            });
            assert_eq!(
                one,
                "[searched 1 file; 1 matching line in the 1 file listed; 1 folder could not be read]"
            );
        }
    }
}
