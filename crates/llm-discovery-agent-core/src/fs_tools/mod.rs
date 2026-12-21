//! The fs toolkit (TRD 4, D194-D210): six tools that list, find, search, read, write and edit files inside a
//! `fs_sandbox::Sandbox`, and the policy that asks before a path outside the allowed folders.
//!
//! Step 0 freezes the public signatures and the six tool schemas. Every body that is not written yet is a stub
//! at its fail-closed value (the plan's stub table): a tool answers `not implemented`, and the policy denies.

#![allow(dead_code)] // STUB(0008): the modules below are filled in by B2, B3, B5 and B4.

use crate::ids::BoxFuture;
use crate::tool::ToolError;
use crate::{ToolOutput, ToolSpec};

mod access;
mod edit;
mod find;
mod glob;
mod key;
mod list;
mod policy;
mod read;
mod search_text;
mod text;
mod walk;
mod write;

pub use access::{FsAccess, FsLimits};
pub use key::{KEY_DIR, KEY_OWNER, TOOLKIT, dir_key, entry_of, wide_grant_eligible};
pub use policy::AllowListPolicy;

/// The text of every stub answer (the crate-private twin of `testing::stub_not_implemented`).
pub(crate) const NOT_IMPLEMENTED: &str = "not implemented";

/// The answer of a tool that is not written yet.
fn stub_call() -> BoxFuture<'static, Result<ToolOutput, ToolError>> {
    // STUB(0008): B3, B5 and B4 write the tools.
    Box::pin(async { Err(ToolError::failed(NOT_IMPLEMENTED)) })
}

/// The six tool specs, in the order the toolkit lists them.
pub(crate) fn specs() -> Vec<ToolSpec> {
    vec![
        list::spec(),
        find::spec(),
        search_text::spec(),
        read::spec(),
        write::spec(),
        edit::spec(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::*;

        #[test]
        fn n03b_fs_tool_specs() {
            let specs = specs();
            let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
            assert_eq!(
                names,
                [
                    "list_files",
                    "find_files",
                    "search_text",
                    "read_file",
                    "write_file",
                    "edit_file"
                ]
            );
            for spec in &specs {
                assert_eq!(
                    spec.parameters["additionalProperties"],
                    serde_json::json!(false),
                    "{}",
                    spec.name
                );
            }
            insta::assert_json_snapshot!("n03b_fs_tool_specs", specs);
        }

        /// N05a: the fixed texts of the fs tools. B2 writes the glob and regex refusals; B3 and B5 append the tool
        /// texts (`edit_file`, the `[truncated: ...]` and `[stopped: ...]` lines, the `/` hint, the summary line).
        #[test]
        fn n05a_fs_fixed_texts() {
            use super::super::glob::GlobError;
            use super::super::text::RegexRefusal;

            let mut lines = vec!["# glob refusals".to_owned()];
            lines.extend(
                GlobError::ALL
                    .iter()
                    .map(|class| format!("{}: {}", class.name(), class.text())),
            );
            lines.push(String::new());
            lines.push("# regex refusals".to_owned());
            lines.extend(
                RegexRefusal::ALL
                    .iter()
                    .map(|class| format!("{}: {}", class.name(), class.text())),
            );
            insta::assert_snapshot!("n05a_fs_fixed_texts", lines.join("\n"));
        }

        #[test]
        fn n03c_stub_tools_fail_closed() {
            let result = futures_util::FutureExt::now_or_never(stub_call());
            assert!(matches!(result, Some(Err(_))));
        }
    }
}
