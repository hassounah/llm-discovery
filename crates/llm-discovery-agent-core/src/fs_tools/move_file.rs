//! `move_file` (0012, TRD 4.1): move or rename a file, a symbolic link or a folder.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::key::{MOVE_TOOL, Side, sandbox_with_paths};
use super::manage::{OTHER_NAMES, TIMEOUT_SLACK, both_names, timed_out_move};
use super::run::{blocking_with_flag, refuse};
use super::text::echo;
use super::write::NOT_CONFIRMED;
use crate::config::OutputCap;
use crate::fs_sandbox::{EntryKind, RenameOptions, Sandbox, SandboxErrorKind};
use crate::ids::BoxFuture;
use crate::policy::GrantScope;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// The tool's timeout (D427): the tree scan of a folder move is what takes time.
const TIMEOUT: Duration = Duration::from_secs(30);

/// The arguments. Unknown fields are refused (D24); a missing flag is `false`, and an explicit `null` gets the
/// same type error as `write_file`'s `create_dirs` (B-L2).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    pub(super) from: String,
    pub(super) to: String,
    #[serde(default)]
    pub(super) overwrite: bool,
    #[serde(default)]
    pub(super) create_dirs: bool,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        MOVE_TOOL,
        "Move or rename a file, symbolic link or folder. to is the full new path. An existing to is refused unless overwrite is true, which replaces a file only.",
        json!({
            "type": "object",
            "properties": {
                "from": {"type": "string"},
                "to": {"type": "string"},
                "overwrite": {"type": "boolean", "description": "replace an existing file at to"},
                "create_dirs": {"type": "boolean", "description": "create missing folders"}
            },
            "required": ["from", "to"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct MoveFile {
    access: FsAccess,
}

impl MoveFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for MoveFile {
    fn spec(&self) -> ToolSpec {
        spec()
    }

    fn traits(&self) -> ToolTraits {
        ToolTraits::new()
            .with_read_only(false)
            .with_parallel_safe(false)
            .with_untrusted_output(true)
            .with_timeout(TIMEOUT)
            .with_output_cap(OutputCap::new(4_000))
            .with_max_grant_scope(GrantScope::Turn)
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
            let (from_input, to_input) = (args.from.clone(), args.to.clone());
            let started = Arc::new(AtomicBool::new(false));
            let work = blocking_with_flag(
                &self.access,
                cx.cancel(),
                Arc::clone(&started),
                move |stop| {
                    let _hook = access.worker_hook();
                    let grants = live.live_grants();
                    let sides = [
                        (args.from.as_str(), Side::MoveFrom),
                        (args.to.as_str(), Side::MoveTo),
                    ];
                    let options = options_of(&args, &limits, Arc::clone(&stop));
                    let sandbox = sandbox_with_paths(
                        &access,
                        &admission,
                        grants.as_ref(),
                        &sides,
                        Some(&options),
                    )?;
                    run(&sandbox, &args, &options)
                },
            );
            // The tool's own timer fires just before the dispatcher's, so the model gets `TIMED_OUT_MAYBE`;
            // dropping `work` sets the stop flag (D431).
            match tokio::time::timeout(TIMEOUT - TIMEOUT_SLACK, work).await {
                Ok(done) => Ok(ToolOutput::text(done?)),
                Err(_) => Err(ToolError::failed(timed_out_move(
                    &from_input,
                    &to_input,
                    started.load(Ordering::SeqCst),
                ))),
            }
        })
    }
}

/// The options of one call.
fn options_of(args: &Args, limits: &FsLimits, stop: Arc<AtomicBool>) -> RenameOptions {
    RenameOptions::new()
        .with_overwrite(args.overwrite)
        .with_create_dirs(args.create_dirs)
        .with_max_tree_entries(limits.move_max_tree_entries)
        .with_stop(stop)
}

/// What is at `path`, without following a link; `None` when nothing is, or when it cannot be checked.
fn kind_at(sandbox: &Sandbox, path: &str) -> Option<EntryKind> {
    sandbox
        .check_remove(path)
        .ok()
        .and_then(|checked| checked.target_kind())
}

/// The hint after `AlreadyExists` on `to` (D435): it fits the source, the flag and what is at `to`.
///
/// The policy's deny of a taken destination inside an entry uses it too, so both paths say the same.
///
/// `from_known` says whether the kind of the source may be read: the tool after approval always may, the policy
/// only for a source inside an entry. Without it only the hint that depends on `to` is given.
pub(super) fn exists_hint(
    sandbox: &Sandbox,
    from: &str,
    from_known: bool,
    to: &str,
    overwrite: bool,
) -> String {
    let from_kind = if from_known {
        kind_at(sandbox, from)
    } else {
        None
    };
    match (from_kind, kind_at(sandbox, to)) {
        (_, Some(EntryKind::Dir)) => {
            let name = from.rsplit(['/', '\\']).next().unwrap_or_default();
            format!(
                " To move into a folder, give the full new path, such as \"{}/{}\".",
                echo(to.trim_end_matches(['/', '\\'])),
                echo(name)
            )
        }
        (Some(EntryKind::Dir), Some(EntryKind::File)) => {
            " A folder cannot replace a file. Choose another name.".to_owned()
        }
        (Some(EntryKind::File), Some(EntryKind::File)) if !overwrite => {
            " To replace a file, set overwrite to true.".to_owned()
        }
        _ => String::new(),
    }
}

/// Moves the source and says what happened (§6.4).
///
/// # Errors
///
/// `Failed` with the sandbox's text (and, for `AlreadyExists`, the hint that fits the call) for a refused path or
/// a failed move.
pub(super) fn run(
    sandbox: &Sandbox,
    args: &Args,
    options: &RenameOptions,
) -> Result<String, ToolError> {
    let report = match sandbox.rename(&args.from, &args.to, options) {
        Ok(report) => report,
        Err(error) if error.kind() == SandboxErrorKind::AlreadyExists => {
            return Err(ToolError::failed(format!(
                "{error}{}",
                exists_hint(sandbox, &args.from, true, &args.to, args.overwrite)
            )));
        }
        Err(error) => return Err(refuse(error)),
    };
    let (from, to) = (echo(&args.from), echo(&args.to));
    let mut text = if report.case_only {
        format!("renamed {from} to {to}.")
    } else if report.kind == EntryKind::Dir {
        format!("moved the folder {from} to {to}, with everything in it.")
    } else if let Some(old) = report.replaced {
        format!("moved {from} to {to}, replacing the old file ({old} bytes).")
    } else {
        format!("moved {from} to {to}.")
    };
    if report.link_count.is_some_and(|links| links > 1) {
        text.push_str(OTHER_NAMES);
    }
    if report.created_dirs > 0 {
        text.push_str(&format!(
            " {} new folder(s) were created.",
            report.created_dirs
        ));
    }
    if report.both_names_left {
        text.push_str(&both_names(&args.from));
    } else if !report.durable {
        text.push_str(NOT_CONFIRMED);
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{Tree, limits};
    use super::*;

    fn args(from: &str, to: &str, overwrite: bool, create_dirs: bool) -> Args {
        Args {
            from: from.to_owned(),
            to: to.to_owned(),
            overwrite,
            create_dirs,
        }
    }

    fn mv(tree: &Tree, args: &Args) -> Result<String, ToolError> {
        let options = options_of(args, &limits(), Arc::new(AtomicBool::new(false)));
        run(&tree.sandbox, args, &options)
    }

    fn failed(result: Result<String, ToolError>) -> String {
        match result {
            Err(ToolError::Failed { message }) => message,
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    /// dt01: moved, replaced, and the note for new folders.
    #[test]
    fn dt01_the_outputs_are_the_texts_of_the_trd() {
        let tree = Tree::new();
        tree.put("a.txt", "hello");
        assert_eq!(
            mv(&tree, &args("a.txt", "b.txt", false, false)).unwrap(),
            "moved a.txt to b.txt."
        );
        tree.put("c.txt", "xy");
        assert_eq!(
            mv(&tree, &args("c.txt", "b.txt", true, false)).unwrap(),
            "moved c.txt to b.txt, replacing the old file (5 bytes)."
        );
        tree.put("e.txt", "1");
        assert_eq!(
            mv(&tree, &args("e.txt", "x/y/e.txt", false, true)).unwrap(),
            "moved e.txt to x/y/e.txt. 2 new folder(s) were created."
        );
    }

    /// dt01: a file with other names says so.
    // Windows reports no link count (`None`), so the note is never added there.
    #[cfg(unix)]
    #[test]
    fn dt01_a_file_with_other_names_adds_the_note() {
        let tree = Tree::new();
        tree.put("a.txt", "hi");
        std::fs::hard_link(tree.root.join("a.txt"), tree.root.join("a2.txt")).unwrap();
        let text = mv(&tree, &args("a.txt", "b.txt", false, false)).unwrap();
        assert_eq!(text, format!("moved a.txt to b.txt.{OTHER_NAMES}"));
    }

    /// dt04 / D435: the hint that fits the call is added to `AlreadyExists`.
    #[test]
    fn dt04_the_exists_hints_fit_the_call() {
        let tree = Tree::new();
        tree.put("a.txt", "1");
        tree.put("b.txt", "2");
        std::fs::create_dir(tree.root.join("d")).unwrap();
        // a file source, overwrite false, a file at `to`
        let message = failed(mv(&tree, &args("a.txt", "b.txt", false, false)));
        assert!(
            message.ends_with(" To replace a file, set overwrite to true."),
            "{message}"
        );
        // anything onto a folder gets the full-path hint
        let message = failed(mv(&tree, &args("a.txt", "d", false, false)));
        assert!(
            message
                .ends_with(" To move into a folder, give the full new path, such as \"d/a.txt\"."),
            "{message}"
        );
        assert!(tree.root.join("a.txt").exists());
    }

    /// dt04 (folder source cells): a folder never replaces a file, with or without `overwrite`.
    #[test]
    fn dt04_a_folder_cannot_replace_a_file() {
        let tree = Tree::new();
        std::fs::create_dir(tree.root.join("d")).unwrap();
        tree.put("f.txt", "1");
        for overwrite in [false, true] {
            let message = failed(mv(&tree, &args("d", "f.txt", overwrite, false)));
            assert!(
                message.ends_with(" A folder cannot replace a file. Choose another name."),
                "{message}"
            );
        }
    }

    /// D431: a flag that is already set gives `Stopped`, and nothing moves.
    #[test]
    fn d431_a_set_flag_stops_the_move() {
        let tree = Tree::new();
        tree.put("a.txt", "x");
        let args = args("a.txt", "b.txt", false, false);
        let options = options_of(&args, &limits(), Arc::new(AtomicBool::new(true)));
        let message = failed(run(&tree.sandbox, &args, &options));
        assert!(message.contains("stopped"), "{message}");
        assert!(tree.root.join("a.txt").exists() && !tree.root.join("b.txt").exists());
    }

    /// dt01: a missing source names `from`.
    #[test]
    fn dt01_a_missing_source_names_from() {
        let tree = Tree::new();
        let message = failed(mv(&tree, &args("nope.txt", "b.txt", false, false)));
        assert!(message.starts_with("from \"nope.txt\": "), "{message}");
    }
}
