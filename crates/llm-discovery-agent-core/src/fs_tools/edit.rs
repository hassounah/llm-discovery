//! `edit_file` (TRD 4.4, D265): replace an exact, unique piece of text.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::key::sandbox_for;
use super::run::{Stop, blocking, refuse};
use super::text::{cut_line, echo};
use crate::config::OutputCap;
use crate::fs_sandbox::{Access, Expect, Sandbox, WriteOptions};
use crate::ids::BoxFuture;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// The most bytes of `old` or `new`.
const MAX_PART: usize = 65_536;
/// The text of an edit with no match (UX-M7).
pub(super) const NOT_FOUND: &str = "the text to replace was not found; read the file again and copy the text exactly, including spaces and line ends";
/// The hint added when the file has `\r\n` and `old` has none.
pub(super) const CRLF_HINT: &str = " (the file uses \\r\\n line ends)";
/// The text of a file that is not UTF-8.
pub(super) const NOT_UTF8: &str = "the file is not valid UTF-8; edit_file only edits text files";
/// The text of a file over the read cap.
pub(super) const FILE_TOO_LARGE: &str = "the file is larger than 2 MiB; edit_file cannot read it";
/// The text of a result over the write cap (BE-L1).
pub(super) const RESULT_TOO_LARGE: &str =
    "the edited file would be larger than 2 MiB; make a smaller change";

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    pub(super) path: String,
    pub(super) old: String,
    pub(super) new: String,
    #[serde(default)]
    pub(super) replace_all: bool,
}

/// The text of an edit whose `old` matches `count` times.
pub(super) fn ambiguous(count: usize) -> String {
    format!(
        "the text to replace appears {count} times; include more of the surrounding lines so it appears once, or set replace_all: true"
    )
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "edit_file",
        "Replace an exact, unique piece of text in a file. Read the file first.",
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "file, relative or absolute"
                },
                "old": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 65_536,
                    "description": "exact text to replace, copied from the file"
                },
                "new": {
                    "type": "string",
                    "maxLength": 65_536,
                    "description": "replacement text"
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "replace every match, not just a unique one"
                }
            },
            "required": ["path", "old", "new"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct EditFile {
    access: FsAccess,
}

impl EditFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for EditFile {
    fn spec(&self) -> ToolSpec {
        spec()
    }

    fn traits(&self) -> ToolTraits {
        ToolTraits::new()
            .with_read_only(false)
            .with_parallel_safe(false)
            .with_untrusted_output(true)
            .with_timeout(Duration::from_secs(10))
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
                let sandbox = sandbox_for(&access, &admission, &args.path, Access::ReadWrite)?;
                run(&sandbox, &limits, &args, stop, &mut || {})
            })
            .await?;
            Ok(ToolOutput::text(text))
        })
    }
}

/// Reads the file, replaces `old` and writes the result back only if the file is still what was read.
/// `between` runs after the read and before the write: the row of the race (F10) changes the file there.
///
/// # Errors
///
/// `InvalidArguments` for an empty `old`; `Failed` with the fixed texts of UX-M7 (no match, many matches), the
/// size texts, or the sandbox's own text (a refused path, `Changed`); and `Cancelled`.
pub(super) fn run(
    sandbox: &Sandbox,
    limits: &FsLimits,
    args: &Args,
    stop: &Stop,
    between: &mut dyn FnMut(),
) -> Result<String, ToolError> {
    if args.old.is_empty() {
        return Err(ToolError::invalid_arguments("old must not be empty"));
    }
    if args.old.len() > MAX_PART || args.new.len() > MAX_PART {
        return Err(ToolError::invalid_arguments(
            "old and new must each be at most 65536 bytes",
        ));
    }
    let mut file = sandbox.open_file(&args.path).map_err(refuse)?;
    let cap = usize::try_from(limits.edit_max_file_bytes).unwrap_or(usize::MAX);
    let read = file.read_capped(cap).map_err(refuse)?;
    if read.truncated {
        return Err(ToolError::failed(FILE_TOO_LARGE));
    }
    if stop.is_set() {
        return Err(ToolError::Cancelled);
    }
    let Ok(text) = String::from_utf8(read.bytes) else {
        return Err(ToolError::failed(NOT_UTF8));
    };
    let count = text.matches(args.old.as_str()).count();
    if count == 0 {
        let mut message = NOT_FOUND.to_owned();
        if text.contains("\r\n") && !args.old.contains("\r\n") {
            message.push_str(CRLF_HINT);
        }
        return Err(ToolError::failed(message));
    }
    if count > 1 && !args.replace_all {
        return Err(ToolError::failed(ambiguous(count)));
    }
    // the size of the result is known before it is built: a replace_all of a short `old` by a long `new` over a big
    // file would otherwise allocate gigabytes first and be refused after
    let replacements = if args.replace_all { count } else { 1 };
    let grown = text
        .len()
        .checked_sub(replacements.saturating_mul(args.old.len()))
        .and_then(|rest| rest.checked_add(replacements.checked_mul(args.new.len())?));
    if grown.is_none_or(|size| u64::try_from(size).unwrap_or(u64::MAX) > limits.edit_max_file_bytes)
    {
        return Err(ToolError::failed(RESULT_TOO_LARGE));
    }
    let (edited, replacements) = if args.replace_all {
        (text.replace(args.old.as_str(), &args.new), count)
    } else {
        (text.replacen(args.old.as_str(), &args.new, 1), 1)
    };
    if u64::try_from(edited.len()).unwrap_or(u64::MAX) > limits.edit_max_file_bytes {
        return Err(ToolError::failed(RESULT_TOO_LARGE));
    }
    between();
    let options = WriteOptions::new()
        .with_expect(Expect::Unchanged(file.stamp()))
        .with_max_bytes(limits.edit_max_file_bytes);
    sandbox
        .write_file(&args.path, edited.as_bytes(), &options)
        .map_err(refuse)?;
    let first = text.find(args.old.as_str()).unwrap_or(0);
    let mut out = format!("edited {}: {replacements} replacement(s)", echo(&args.path));
    out.push_str(&context(&edited, first));
    Ok(out)
}

/// The line that holds byte `at` of `text`, with the line before and the line after, each cut: what the model
/// checks its edit against. A leading newline separates it from the first line of the answer.
fn context(text: &str, at: usize) -> String {
    let at = at.min(text.len());
    let line_start = text[..at].rfind('\n').map_or(0, |i| i + 1);
    let before = text[..line_start.saturating_sub(1)]
        .rsplit('\n')
        .next()
        .filter(|_| line_start > 0);
    let line_end = text[at..].find('\n').map_or(text.len(), |i| at + i);
    let after = if line_end < text.len() {
        text[line_end + 1..].split('\n').next()
    } else {
        None
    };
    let mut out = String::from("\n");
    for line in [before, Some(&text[line_start..line_end]), after]
        .into_iter()
        .flatten()
    {
        out.push_str(cut_line(line.trim_end_matches('\r')));
        out.push('\n');
    }
    out.pop();
    out
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{Tree, limits, never};
    use super::*;

    fn args(path: &str, old: &str, new: &str, replace_all: bool) -> Args {
        Args {
            path: path.to_owned(),
            old: old.to_owned(),
            new: new.to_owned(),
            replace_all,
        }
    }

    fn edit(tree: &Tree, args: &Args) -> Result<String, ToolError> {
        run(&tree.sandbox, &limits(), args, &never(), &mut || {})
    }

    fn failed(result: Result<String, ToolError>) -> String {
        match result {
            Err(ToolError::Failed { message }) => message,
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    mod rows {
        use super::*;

        /// F09: 0, 1 and 2 matches, `replace_all`, the CRLF hint.
        #[test]
        fn f09_one_match_is_replaced_with_three_lines_of_context() {
            let tree = Tree::new();
            tree.put("f.rs", "fn a() {}\nlet x = 1;\nfn b() {}\n");
            let text = edit(&tree, &args("f.rs", "x = 1", "x = 2", false)).unwrap();
            assert_eq!(
                text,
                "edited f.rs: 1 replacement(s)\nfn a() {}\nlet x = 2;\nfn b() {}"
            );
            assert_eq!(tree.read("f.rs"), b"fn a() {}\nlet x = 2;\nfn b() {}\n");
        }

        #[test]
        fn f09_the_context_at_the_edges_of_the_file() {
            let tree = Tree::new();
            tree.put("one", "only");
            assert_eq!(
                edit(&tree, &args("one", "only", "ONLY", false)).unwrap(),
                "edited one: 1 replacement(s)\nONLY"
            );
            tree.put("two", "a\nb");
            assert_eq!(
                edit(&tree, &args("two", "a", "A", false)).unwrap(),
                "edited two: 1 replacement(s)\nA\nb"
            );
            assert_eq!(
                edit(&tree, &args("two", "b", "B", false)).unwrap(),
                "edited two: 1 replacement(s)\nA\nB"
            );
        }

        #[test]
        fn f09_no_match_and_many_matches_have_their_fixed_texts() {
            let tree = Tree::new();
            tree.put("f", "a a a\n");
            assert_eq!(
                failed(edit(&tree, &args("f", "zzz", "y", false))),
                NOT_FOUND
            );
            assert_eq!(
                failed(edit(&tree, &args("f", "a", "b", false))),
                ambiguous(3)
            );
            assert_eq!(tree.read("f"), b"a a a\n", "nothing was written");
            let text = edit(&tree, &args("f", "a", "b", true)).unwrap();
            assert!(text.starts_with("edited f: 3 replacement(s)"), "{text}");
            assert_eq!(tree.read("f"), b"b b b\n");
        }

        #[test]
        fn f09_the_text_never_echoes_what_the_model_sent() {
            let tree = Tree::new();
            tree.put("f", "abc\n");
            let canary = "CANARY-OLD-TEXT";
            let message = failed(edit(&tree, &args("f", canary, "y", false)));
            assert!(!message.contains(canary), "{message}");
        }

        #[test]
        fn f09_a_crlf_file_gets_the_hint_only_when_old_has_no_crlf() {
            let tree = Tree::new();
            tree.put("f", "one\r\ntwo\r\n");
            let hinted = failed(edit(&tree, &args("f", "one\ntwo", "x", false)));
            assert_eq!(hinted, format!("{NOT_FOUND}{CRLF_HINT}"));
            let plain = failed(edit(&tree, &args("f", "nope", "x", false)));
            assert_eq!(plain, format!("{NOT_FOUND}{CRLF_HINT}"));
            tree.put("lf", "one\ntwo\n");
            assert_eq!(
                failed(edit(&tree, &args("lf", "nope", "x", false))),
                NOT_FOUND
            );
            // `old` with its own \r\n is not hinted
            assert_eq!(
                failed(edit(&tree, &args("f", "one\r\nnope", "x", false))),
                NOT_FOUND
            );
            edit(&tree, &args("f", "one\r\ntwo", "1\r\n2", false)).unwrap();
            assert_eq!(tree.read("f"), b"1\r\n2\r\n");
        }

        #[test]
        fn f09_a_file_that_is_not_utf8_is_refused() {
            let tree = Tree::new();
            tree.put("odd", b"ab\xffcd");
            assert_eq!(
                failed(edit(&tree, &args("odd", "ab", "x", false))),
                NOT_UTF8
            );
            assert_eq!(tree.read("odd"), b"ab\xffcd");
        }

        /// F09: the 2 MiB cap on the read, and on the result (BE-L1): a 1 MiB edit passes.
        #[test]
        fn f09_the_two_mib_caps() {
            let tree = Tree::new();
            tree.put("one_mib", "a".repeat(1 << 20) + "\nTARGET\n");
            let text = edit(&tree, &args("one_mib", "TARGET", "DONE", false)).unwrap();
            assert!(
                text.starts_with("edited one_mib: 1 replacement(s)"),
                "{text}"
            );
            assert!(tree.read("one_mib").ends_with(b"DONE\n"));
            // a file over the cap cannot be read
            tree.put("huge", "b".repeat((2 << 20) + 10));
            assert_eq!(
                failed(edit(&tree, &args("huge", "b", "c", false))),
                FILE_TOO_LARGE
            );
            // a result over the cap is refused with its text, and the file is untouched
            tree.put("near", "x".repeat((2 << 20) - 5) + "ZZ");
            let grow = args("near", "ZZ", &"y".repeat(100), false);
            assert_eq!(failed(edit(&tree, &grow)), RESULT_TOO_LARGE);
            assert!(tree.read("near").ends_with(b"xZZ"));
        }

        /// F10 (unix): the file changes between the read and the write: `Changed`, and the other write stays.
        #[cfg(unix)]
        #[test]
        fn f10_a_change_between_read_and_write_is_refused_and_the_other_write_stays() {
            let tree = Tree::new();
            tree.put("f", "alpha beta\n");
            let root = tree.root.clone();
            let result = run(
                &tree.sandbox,
                &limits(),
                &args("f", "alpha", "ALPHA", false),
                &never(),
                &mut || {
                    std::fs::write(root.join("f.other"), "alpha other\n").unwrap();
                    std::fs::rename(root.join("f.other"), root.join("f")).unwrap();
                },
            );
            let message = failed(result);
            assert!(message.contains("changed since you read it"), "{message}");
            assert_eq!(tree.read("f"), b"alpha other\n", "the other write is kept");
        }

        #[test]
        fn an_empty_old_is_invalid_and_a_refused_path_fails_with_the_sandbox_text() {
            let tree = Tree::new();
            tree.file("f");
            let error = edit(&tree, &args("f", "", "x", false)).unwrap_err();
            assert!(matches!(error, ToolError::InvalidArguments { .. }));
            let error = edit(&tree, &args("missing", "a", "b", false)).unwrap_err();
            assert!(matches!(error, ToolError::Failed { .. }), "{error:?}");
            let read_only = Tree::read_only();
            read_only.put("f", "abc");
            assert!(edit(&read_only, &args("f", "abc", "x", false)).is_err());
            assert_eq!(read_only.read("f"), b"abc");
        }

        /// A 1 MiB file, a 1-byte `old` and a 64 KiB `new` under replace_all would build about 64 GiB: refused from
        /// the arithmetic, at once, with nothing allocated and nothing written.
        #[test]
        fn b3_edit_result_size_checked_before_alloc_for_replace_all() {
            let tree = Tree::new();
            tree.put("f", "a".repeat(1 << 20));
            let started = std::time::Instant::now();
            let result = edit(&tree, &args("f", "a", &"b".repeat(65_536), true));
            assert_eq!(failed(result), RESULT_TOO_LARGE);
            assert!(started.elapsed() < std::time::Duration::from_secs(2));
            assert_eq!(tree.read("f").len(), 1 << 20, "nothing written");
            // the same file with a small `new` still edits
            edit(&tree, &args("f", "a", "b", true)).unwrap();
        }

        #[test]
        fn b3_edit_old_and_new_are_capped_up_front() {
            let tree = Tree::new();
            tree.put("f", "abc");
            for (old, new) in [
                ("a".repeat(65_537), "x".to_owned()),
                ("a".to_owned(), "x".repeat(65_537)),
            ] {
                let error = edit(&tree, &args("f", &old, &new, false)).unwrap_err();
                assert!(
                    matches!(error, ToolError::InvalidArguments { .. }),
                    "{error:?}"
                );
            }
            edit(&tree, &args("f", "a", &"x".repeat(65_536), false)).unwrap();
        }

        #[test]
        fn a_long_context_line_is_cut() {
            let tree = Tree::new();
            tree.put("f", "k".repeat(500) + "\n");
            let text = edit(&tree, &args("f", &"k".repeat(500), &"K".repeat(500), false)).unwrap();
            assert!(text.lines().nth(1).unwrap().len() <= 200, "{text}");
        }
    }
}
