//! `read_file` (TRD 4.4): a text file, 400 lines at a time, with no line-number prefixes (D197).

use std::borrow::Cow;
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::key::sandbox_for;
use super::run::{Stop, blocking, in_range, refuse};
use super::text::{Capped, decode_lossy, echo, lines, looks_binary};
use crate::config::OutputCap;
use crate::fs_sandbox::{Access, Sandbox};
use crate::ids::BoxFuture;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolProgress, ToolSpec};

/// The bytes kept free for the line after the text.
const TAIL_RESERVE: usize = 200;
/// The longest line shown, in chars.
pub(super) const LINE_CHARS: usize = 2_000;
/// The text of a file that cannot be shown.
pub(super) const BINARY: &str = "binary file; it cannot be shown as text";
/// The note after a file with invalid UTF-8.
pub(super) const LOSSY_NOTE: &str =
    "[note: the file is not valid UTF-8; invalid bytes are shown as \u{FFFD}]";
/// The mark of a line that was cut.
pub(super) const LINE_CUT: &str = "… [line cut]";

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    pub(super) path: String,
    #[serde(default)]
    pub(super) offset: Option<u32>,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "read_file",
        "Read a text file, 400 lines at a time; use offset for more.",
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "file, relative or absolute"
                },
                "offset": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "first line to show"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2000,
                    "description": "lines to show"
                }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct ReadFile {
    access: FsAccess,
}

impl ReadFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for ReadFile {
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
            let done = blocking(&self.access, cx.cancel(), move |stop| {
                let sandbox = sandbox_for(&access, &admission, &args.path, Access::Read)?;
                run(&sandbox, &limits, &args, stop)
            })
            .await?;
            // a hard-linked file is read as any other; the note is for the person watching (D207)
            if let Some(links) = done.hard_links {
                cx.progress(ToolProgress::note(&format!(
                    "read_file: the file has {links} hard links; a write changes all of them"
                )));
            }
            Ok(ToolOutput::text(done.text))
        })
    }
}

/// What a read produced.
#[derive(Debug)]
pub(super) struct Done {
    /// The text for the model.
    pub(super) text: String,
    /// The link count of a file with more than one link.
    pub(super) hard_links: Option<u64>,
}

/// The lines `offset..offset + limit` of the file, under a `[path: lines a-b of N]` header.
///
/// # Errors
///
/// `InvalidArguments` for a value out of range, `Failed` with the sandbox's text for a path that is refused, with
/// [`BINARY`] for a binary file, and `Cancelled`.
pub(super) fn run(
    sandbox: &Sandbox,
    limits: &FsLimits,
    args: &Args,
    stop: &Stop,
) -> Result<Done, ToolError> {
    let offset = in_range("offset", args.offset, 1, 1, u32::MAX)?;
    let limit = in_range("limit", args.limit, 400, 1, 2000)?;
    let mut file = sandbox.open_file(&args.path).map_err(refuse)?;
    let hard_links = file.link_count().filter(|links| *links > 1);
    let read = file.read_capped(limits.read_max_bytes).map_err(refuse)?;
    if stop.is_set() {
        return Err(ToolError::Cancelled);
    }
    if looks_binary(&read.bytes) {
        return Err(ToolError::failed(BINARY));
    }
    let shown_path = echo(&args.path);
    let total = lines(&read.bytes).count();
    let of = if read.truncated {
        format!("of at least {total}")
    } else {
        format!("of {total}")
    };
    if total == 0 {
        return Ok(Done {
            text: format!("[{shown_path}: empty file]"),
            hard_links,
        });
    }
    if offset > total {
        return Ok(Done {
            text: format!(
                "[{shown_path}: no lines at offset {offset}; the file has {total} lines]"
            ),
            hard_links,
        });
    }
    let mut body = Capped::new(limits.output_bytes, TAIL_RESERVE);
    let mut lossy = false;
    let mut last = offset - 1;
    let mut cut_by_output = false;
    for (index, raw) in lines(&read.bytes).enumerate().skip(offset - 1).take(limit) {
        if index % 256 == 0 && stop.is_set() {
            return Err(ToolError::Cancelled);
        }
        let line = decode_lossy(raw);
        lossy |= matches!(line, Cow::Owned(_));
        if !body.push_line(&cut_chars(&line)) {
            cut_by_output = true;
            break;
        }
        last = index + 1;
    }
    let mut text = if last < offset {
        // not even the first line fits (a 2,000-char line cannot exceed the output, but a tiny `output_bytes` can)
        format!("[{shown_path}: lines {offset}-{offset} {of}]")
    } else {
        format!("[{shown_path}: lines {offset}-{last} {of}]")
    };
    let rendered = body.finish();
    if !rendered.is_empty() {
        text.push('\n');
        text.push_str(&rendered);
    }
    if cut_by_output {
        text.push_str(&format!(
            "\n[truncated: the output limit was reached; continue with offset={}]",
            last + 1
        ));
    }
    if lossy {
        text.push('\n');
        text.push_str(LOSSY_NOTE);
    }
    Ok(Done { text, hard_links })
}

/// `line` cut at [`LINE_CHARS`] chars, with the mark.
fn cut_chars(line: &str) -> String {
    match line.char_indices().nth(LINE_CHARS) {
        Some((at, _)) => format!("{}{LINE_CUT}", &line[..at]),
        None => line.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{Tree, limits, never};
    use super::*;

    fn args(path: &str, offset: Option<u32>, limit: Option<u32>) -> Args {
        Args {
            path: path.to_owned(),
            offset,
            limit,
        }
    }

    fn read(tree: &Tree, args: &Args) -> String {
        run(&tree.sandbox, &limits(), args, &never()).unwrap().text
    }

    mod rows {
        use super::*;

        fn numbered(n: usize) -> String {
            (1..=n).map(|i| format!("line {i}\n")).collect()
        }

        /// F07: offset, limit, the header, the 2,000-char cut, the lossy note, binary, the 8 MiB cap.
        #[test]
        fn f07_offset_limit_and_the_header() {
            let tree = Tree::new();
            tree.put("f.txt", numbered(1000));
            let text = read(&tree, &args("f.txt", None, None));
            assert!(
                text.starts_with("[f.txt: lines 1-400 of 1000]\nline 1\n"),
                "{text}"
            );
            assert!(text.ends_with("line 400"), "{text}");
            let text = read(&tree, &args("f.txt", Some(998), Some(10)));
            assert_eq!(
                text,
                "[f.txt: lines 998-1000 of 1000]\nline 998\nline 999\nline 1000"
            );
            let text = read(&tree, &args("f.txt", Some(5000), None));
            assert_eq!(
                text,
                "[f.txt: no lines at offset 5000; the file has 1000 lines]"
            );
            // no line-number prefixes (D197)
            assert!(!read(&tree, &args("f.txt", Some(2), Some(1))).contains("2:"));
        }

        #[test]
        fn f07_an_empty_file_and_a_file_without_a_final_newline() {
            let tree = Tree::new();
            tree.put("empty", b"");
            tree.put("tail", b"a\nb");
            assert_eq!(
                read(&tree, &args("empty", None, None)),
                "[empty: empty file]"
            );
            assert_eq!(
                read(&tree, &args("tail", None, None)),
                "[tail: lines 1-2 of 2]\na\nb"
            );
        }

        #[test]
        fn f07_a_long_line_is_cut_at_2000_chars() {
            let tree = Tree::new();
            tree.put("long", "é".repeat(3000));
            let text = read(&tree, &args("long", None, None));
            let body = text.lines().nth(1).unwrap();
            assert_eq!(body.chars().count(), LINE_CHARS + LINE_CUT.chars().count());
            assert!(body.ends_with(LINE_CUT));
        }

        #[test]
        fn f07_invalid_utf8_is_shown_lossy_with_a_note() {
            let tree = Tree::new();
            tree.put("odd", b"ok\xff\xfeend\n");
            let text = read(&tree, &args("odd", None, None));
            assert!(text.contains("ok\u{FFFD}\u{FFFD}end"), "{text}");
            assert!(text.ends_with(LOSSY_NOTE), "{text}");
        }

        #[test]
        fn f07_a_binary_file_is_refused() {
            let tree = Tree::new();
            tree.put("bin", b"abc\0def");
            let error =
                run(&tree.sandbox, &limits(), &args("bin", None, None), &never()).unwrap_err();
            assert_eq!(error.to_string(), BINARY);
        }

        #[test]
        fn f07_the_byte_cap_says_of_at_least() {
            let tree = Tree::new();
            tree.put("big", numbered(2000));
            let mut limits = limits();
            limits.read_max_bytes = 100;
            let text = run(&tree.sandbox, &limits, &args("big", None, None), &never())
                .unwrap()
                .text;
            assert!(text.contains(" of at least "), "{text}");
        }

        #[test]
        fn f07_the_output_limit_cuts_at_a_line_and_says_where_to_go_on() {
            let tree = Tree::new();
            tree.put("many", ("y".repeat(150) + "\n").repeat(300));
            let mut limits = limits();
            limits.output_bytes = 1_000;
            let text = run(
                &tree.sandbox,
                &limits,
                &args("many", None, Some(300)),
                &never(),
            )
            .unwrap()
            .text;
            assert!(text.len() <= 1_000 + 120, "{}", text.len());
            assert!(
                text.contains("[truncated: the output limit was reached; continue with offset=")
            );
        }

        #[test]
        fn bad_values_and_a_refused_path() {
            let tree = Tree::new();
            tree.file("f");
            for bad in [
                args("f", Some(0), None),
                args("f", None, Some(0)),
                args("f", None, Some(2001)),
            ] {
                let error = run(&tree.sandbox, &limits(), &bad, &never()).unwrap_err();
                assert!(matches!(error, ToolError::InvalidArguments { .. }));
            }
            let error = run(
                &tree.sandbox,
                &limits(),
                &args(".env", None, None),
                &never(),
            )
            .unwrap_err();
            assert!(matches!(error, ToolError::Failed { .. }), "{error:?}");
        }

        /// H89: a file with two links reads, with the link count for the progress note and none in the text.
        #[cfg(unix)]
        #[test]
        fn h89_a_hard_linked_file_reads_and_reports_its_links() {
            let tree = Tree::new();
            tree.put("a", "hello\n");
            std::fs::hard_link(tree.root.join("a"), tree.root.join("b")).unwrap();
            let done = run(&tree.sandbox, &limits(), &args("a", None, None), &never()).unwrap();
            assert_eq!(done.hard_links, Some(2));
            assert_eq!(done.text, "[a: lines 1-1 of 1]\nhello");
            assert!(!done.text.contains("link"));
            tree.put("solo", "x");
            let done = run(
                &tree.sandbox,
                &limits(),
                &args("solo", None, None),
                &never(),
            )
            .unwrap();
            assert_eq!(done.hard_links, None);
        }
    }
}
