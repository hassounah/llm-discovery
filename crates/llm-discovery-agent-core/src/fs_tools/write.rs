//! `write_file` (TRD 4.4): create a file or replace a whole file.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::{FsAccess, FsLimits};
use super::key::sandbox_for;
use super::run::{Stop, blocking, refuse};
use super::text::echo;
use crate::config::OutputCap;
use crate::fs_sandbox::{Access, Sandbox, WriteOptions, WriteOutcome};
use crate::ids::BoxFuture;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// The note after a replaced file that keeps its execute bit (D206).
pub(super) const STAYS_EXECUTABLE: &str = " It stays executable.";
/// The note after a write that the system could not confirm on disk.
pub(super) const NOT_CONFIRMED: &str =
    " It is written, but the system could not confirm it is on disk.";

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    pub(super) path: String,
    pub(super) content: String,
    #[serde(default)]
    pub(super) create_dirs: bool,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "write_file",
        "Create a file or replace a whole file with the content you give. To change part of a file, use edit_file.",
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "file, relative or absolute"
                },
                "content": {
                    "type": "string",
                    "maxLength": 262_144,
                    "description": "the whole new content"
                },
                "create_dirs": {
                    "type": "boolean",
                    "description": "create missing folders"
                }
            },
            "required": ["path", "content"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct WriteFile {
    access: FsAccess,
}

impl WriteFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for WriteFile {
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
                run(&sandbox, &limits, &args, stop)
            })
            .await?;
            Ok(ToolOutput::text(text))
        })
    }
}

/// Writes the file and says what happened: `created <path> (M bytes)` or `replaced <path> (N -> M bytes)`.
///
/// # Errors
///
/// `Failed` with the sandbox's text for a path that is refused or content that is too large, and `Cancelled`.
pub(super) fn run(
    sandbox: &Sandbox,
    limits: &FsLimits,
    args: &Args,
    stop: &Stop,
) -> Result<String, ToolError> {
    if stop.is_set() {
        return Err(ToolError::Cancelled);
    }
    let options = WriteOptions::new()
        .with_create_dirs(args.create_dirs)
        .with_max_bytes(limits.write_max_bytes);
    let report = sandbox
        .write_file(&args.path, args.content.as_bytes(), &options)
        .map_err(refuse)?;
    let path = echo(&args.path);
    let mut text = match report.outcome {
        WriteOutcome::Created => format!("created {path} ({} bytes)", report.size),
        WriteOutcome::Overwrote { old_size } => {
            format!("replaced {path} ({old_size} -> {} bytes)", report.size)
        }
    };
    text.push('.');
    if report.created_dirs > 0 {
        text.push_str(&format!(
            " {} new folder(s) were created.",
            report.created_dirs
        ));
    }
    if report.executable {
        text.push_str(STAYS_EXECUTABLE);
    }
    if !report.durable {
        text.push_str(NOT_CONFIRMED);
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::super::fixture::{Tree, limits, never};
    use super::*;

    fn args(path: &str, content: &str, create_dirs: bool) -> Args {
        Args {
            path: path.to_owned(),
            content: content.to_owned(),
            create_dirs,
        }
    }

    fn write(tree: &Tree, args: &Args) -> Result<String, ToolError> {
        run(&tree.sandbox, &limits(), args, &never())
    }

    mod rows {
        #[cfg(unix)]
        use std::os::unix::fs::PermissionsExt;

        use super::*;

        /// F08: created, then replaced; `create_dirs`; the byte cap.
        #[test]
        fn f08_created_then_replaced() {
            let tree = Tree::new();
            assert_eq!(
                write(&tree, &args("a.txt", "hello", false)).unwrap(),
                "created a.txt (5 bytes)."
            );
            assert_eq!(
                write(&tree, &args("a.txt", "hi", false)).unwrap(),
                "replaced a.txt (5 -> 2 bytes)."
            );
            assert_eq!(tree.read("a.txt"), b"hi");
        }

        #[test]
        fn f08_missing_folders_need_create_dirs() {
            let tree = Tree::new();
            let error = write(&tree, &args("x/y/a.txt", "1", false)).unwrap_err();
            assert!(matches!(error, ToolError::Failed { .. }), "{error:?}");
            assert!(!tree.root.join("x").exists());
            assert_eq!(
                write(&tree, &args("x/y/a.txt", "1", true)).unwrap(),
                "created x/y/a.txt (1 bytes). 2 new folder(s) were created."
            );
        }

        #[test]
        fn f08_content_over_the_byte_cap_is_refused_before_anything_is_made() {
            let tree = Tree::new();
            let mut limits = limits();
            limits.write_max_bytes = 10;
            let big = "x".repeat(11);
            let error =
                run(&tree.sandbox, &limits, &args("big", &big, true), &never()).unwrap_err();
            assert!(
                error.to_string().contains("over the write limit"),
                "{error}"
            );
            assert!(!tree.root.join("big").exists());
            // exactly at the cap is fine
            run(
                &tree.sandbox,
                &limits,
                &args("ok", &"x".repeat(10), false),
                &never(),
            )
            .unwrap();
        }

        /// F08 (unix): a replaced executable stays executable, and the text says so.
        #[cfg(unix)]
        #[test]
        fn f08_a_replaced_executable_says_it_stays_executable() {
            let tree = Tree::new();
            tree.put("run.sh", "#!/bin/sh\n");
            std::fs::set_permissions(
                tree.root.join("run.sh"),
                std::fs::Permissions::from_mode(0o755),
            )
            .unwrap();
            let text = write(&tree, &args("run.sh", "#!/bin/sh\necho hi\n", false)).unwrap();
            assert!(text.ends_with(STAYS_EXECUTABLE), "{text}");
            let mode = std::fs::metadata(tree.root.join("run.sh"))
                .unwrap()
                .permissions()
                .mode();
            assert_ne!(mode & 0o111, 0);
            // a new file is never executable
            let text = write(&tree, &args("new.sh", "x", false)).unwrap();
            assert!(!text.contains("executable"), "{text}");
        }

        #[test]
        fn a_read_only_entry_and_a_denied_name_refuse_the_write() {
            let tree = Tree::read_only();
            let error = write(&tree, &args("a.txt", "x", false)).unwrap_err();
            assert!(matches!(error, ToolError::Failed { .. }), "{error:?}");
            let tree = Tree::new();
            assert!(write(&tree, &args(".env", "x", false)).is_err());
            assert!(!tree.root.join(".env").exists());
        }

        #[test]
        fn a_cancelled_call_writes_nothing() {
            let tree = Tree::new();
            let token = llm_discovery::CancelToken::new();
            token.cancel();
            let stop = Stop::from_token(&token);
            let error = run(&tree.sandbox, &limits(), &args("a", "x", false), &stop).unwrap_err();
            assert!(matches!(error, ToolError::Cancelled));
            assert!(!tree.root.join("a").exists());
        }
    }
}
