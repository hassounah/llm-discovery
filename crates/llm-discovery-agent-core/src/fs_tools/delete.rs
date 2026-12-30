//! `delete_file` (0012, TRD 4.1): delete a file, a symbolic link or an empty folder.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::FsAccess;
use super::key::{DELETE_TOOL, Side, sandbox_with_paths};
use super::manage::{OTHER_NAMES, TIMEOUT_SLACK, timed_out_delete};
use super::run::{blocking_with_flag, refuse};
use super::text::echo;
use super::write::NOT_CONFIRMED;
use crate::config::OutputCap;
use crate::fs_sandbox::{EntryKind, RemoveOptions, Sandbox};
use crate::ids::BoxFuture;
use crate::policy::GrantScope;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// The tool's timeout (D427).
const TIMEOUT: Duration = Duration::from_secs(10);

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    pub(super) path: String,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        DELETE_TOOL,
        "Delete a file, a symbolic link (the link only) or an empty folder. A folder with anything in it is refused. There is no undo.",
        json!({
            "type": "object",
            "properties": { "path": {"type": "string"} },
            "required": ["path"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct DeleteFile {
    access: FsAccess,
}

impl DeleteFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for DeleteFile {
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
            .with_max_grant_scope(GrantScope::Once)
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
            let input = args.path.clone();
            let started = Arc::new(AtomicBool::new(false));
            let work = blocking_with_flag(
                &self.access,
                cx.cancel(),
                Arc::clone(&started),
                move |stop| {
                    let _hook = access.worker_hook();
                    let grants = live.live_grants();
                    let sides = [(args.path.as_str(), Side::Remove)];
                    let sandbox =
                        sandbox_with_paths(&access, &admission, grants.as_ref(), &sides, None)?;
                    run(&sandbox, &args, stop)
                },
            );
            // The tool's own timer fires just before the dispatcher's, so the model gets `TIMED_OUT_MAYBE`;
            // dropping `work` sets the stop flag (D431).
            match tokio::time::timeout(TIMEOUT - TIMEOUT_SLACK, work).await {
                Ok(done) => Ok(ToolOutput::text(done?)),
                Err(_) => Err(ToolError::failed(timed_out_delete(
                    &input,
                    started.load(Ordering::SeqCst),
                ))),
            }
        })
    }
}

/// Deletes the target and says what was deleted (§6.4).
///
/// # Errors
///
/// `Failed` with the sandbox's text for a refused path or a failed delete.
pub(super) fn run(
    sandbox: &Sandbox,
    args: &Args,
    stop: Arc<AtomicBool>,
) -> Result<String, ToolError> {
    let report = sandbox
        .remove(&args.path, &RemoveOptions::new().with_stop(stop))
        .map_err(refuse)?;
    let path = echo(&args.path);
    let mut text = match report.kind {
        EntryKind::Dir => format!("deleted the empty folder {path}."),
        EntryKind::Symlink => format!("deleted the link {path} (not what it pointed to)."),
        _ => format!("deleted {path} ({} bytes).", report.size),
    };
    if report.link_count.is_some_and(|links| links > 1) {
        text.push_str(OTHER_NAMES);
    }
    if !report.durable {
        text.push_str(NOT_CONFIRMED);
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::super::fixture::Tree;
    use super::*;

    fn delete(tree: &Tree, path: &str) -> Result<String, ToolError> {
        let args = Args {
            path: path.to_owned(),
        };
        run(&tree.sandbox, &args, Arc::new(AtomicBool::new(false)))
    }

    fn failed(result: Result<String, ToolError>) -> String {
        match result {
            Err(ToolError::Failed { message }) => message,
            other => panic!("expected a failure, got {other:?}"),
        }
    }

    /// dt01: the texts of a deleted file, folder and link.
    #[cfg(unix)]
    #[test]
    fn dt01_the_outputs_are_the_texts_of_the_trd() {
        let tree = Tree::new();
        tree.put("a.txt", "hello");
        std::fs::create_dir(tree.root.join("d")).unwrap();
        std::os::unix::fs::symlink(tree.root.join("a.txt"), tree.root.join("l")).unwrap();
        assert_eq!(delete(&tree, "a.txt").unwrap(), "deleted a.txt (5 bytes).");
        assert_eq!(delete(&tree, "d").unwrap(), "deleted the empty folder d.");
        assert_eq!(
            delete(&tree, "l").unwrap(),
            "deleted the link l (not what it pointed to)."
        );
    }

    /// dt01: a file with other names says so.
    // Windows reports no link count (`None`), so the note is never added there.
    #[cfg(unix)]
    #[test]
    fn dt01_a_file_with_other_names_adds_the_note() {
        let tree = Tree::new();
        tree.put("a.txt", "hi");
        std::fs::hard_link(tree.root.join("a.txt"), tree.root.join("b.txt")).unwrap();
        let text = delete(&tree, "a.txt").unwrap();
        assert_eq!(
            text,
            format!("deleted a.txt (2 bytes).{OTHER_NAMES}"),
            "{text}"
        );
        assert!(tree.root.join("b.txt").exists());
    }

    /// dt03: a folder with anything in it is refused, and stays.
    #[test]
    fn dt03_a_full_folder_is_refused_with_the_listing_hint() {
        let tree = Tree::new();
        std::fs::create_dir(tree.root.join("d")).unwrap();
        tree.put("d/f.txt", "x");
        let message = failed(delete(&tree, "d"));
        assert!(message.contains("not empty"), "{message}");
        assert!(tree.root.join("d/f.txt").exists());
    }

    /// dt01: a missing name is refused.
    #[test]
    fn dt01_a_missing_name_is_not_found() {
        let tree = Tree::new();
        let message = failed(delete(&tree, "nope.txt"));
        assert!(message.starts_with("nope.txt: "), "{message}");
    }

    /// D431: a flag that is already set gives `Stopped`, and the file stays.
    #[test]
    fn d431_a_set_flag_stops_the_delete() {
        let tree = Tree::new();
        tree.put("a.txt", "x");
        let flag = Arc::new(AtomicBool::new(true));
        flag.store(true, Ordering::SeqCst);
        let args = Args {
            path: "a.txt".to_owned(),
        };
        let message = failed(run(&tree.sandbox, &args, flag));
        assert!(message.contains("stopped"), "{message}");
        assert!(tree.root.join("a.txt").exists());
    }
}
