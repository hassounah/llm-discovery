//! The fs toolkit (TRD 4, D194-D210): six tools that list, find, search, read, write and edit files inside a
//! `fs_sandbox::Sandbox`, and the policy that asks before a path outside the allowed folders.
//!
//! The policy (`AllowListPolicy`, with the `fs/dir` grant key and the one eligibility rule) decides each call; the
//! tools re-check their path against the grants that admitted the call; `AgentBuilder::fs_tools` installs both and
//! protects the session store.

#[cfg(test)]
use crate::ToolSpec;

mod access;
mod delete;
mod edit;
mod find;
#[cfg(test)]
mod fixture;
mod glob;
mod key;
mod list;
mod manage;
#[cfg(test)]
#[cfg(unix)]
mod manage_calls;
mod move_file;
mod policy;
mod read;
mod run;
mod search_text;
mod text;
mod walk;
mod write;

pub use access::{FsAccess, FsLimits};
pub use key::{
    DELETE_TOOL, KEY_DIR, KEY_OWNER, MANAGE_TOOLKIT, MOVE_TOOL, TOOLKIT, WideRefusal, dir_key,
    entry_of, wide_grant_eligible, wide_grant_refusal,
};
pub use manage::{ManageAskCase, manage_ask_case};
pub use policy::AllowListPolicy;

/// The toolkit's guide (TRD 4.4, D268): what the descriptions cannot say. `anchor` is the working folder as the
/// sandbox displays it, at most 256 bytes.
pub(crate) fn guide(anchor: &str) -> String {
    format!(
        "Your working directory is {anchor}. Paths may be relative to it or absolute. \"~\", \"..\" and symbolic links \
         are refused. Files outside the allowed folders need the user's approval, which the tool asks for. \
         Secrets, build and start-up files, and this app's settings are always refused: tell the user instead \
         of trying another path. Read a file before you edit it."
    )
}

/// The six tool specs, in the order the toolkit lists them.
#[cfg(test)]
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

/// The two specs of the toolkit `fs_manage`, in the order it lists them.
#[cfg(test)]
pub(crate) fn manage_specs() -> Vec<ToolSpec> {
    vec![delete::spec(), move_file::spec()]
}

#[cfg(test)]
mod tests {
    use super::*;

    mod rows {
        use super::super::glob::GlobError;
        use super::super::text::RegexRefusal;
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

        /// F40a: the six specs, counted per spec as the budget counts them (BE-M8): at most 1,000 tokens and
        /// 2,900 bytes, and with the meta tools (a `load_toolkit` enum of 16 names of 8 bytes) at most 1,228.
        #[test]
        fn f40a_the_six_specs_fit_the_schema_budget() {
            let meta: u64 = {
                let loader = crate::ids::ToolName::new("load_toolkit").unwrap();
                let finder = crate::ids::ToolName::new("find_tools").unwrap();
                let names: Vec<crate::ids::ToolkitName> = (0..16)
                    .map(|i| crate::ids::ToolkitName::new(format!("toolkit{i:02}")).unwrap())
                    .collect();
                crate::toolkit::budget::spec_tokens(&crate::toolkit::load::load_toolkit_spec(
                    &loader,
                    Some(&names),
                )) + crate::toolkit::budget::spec_tokens(&crate::toolkit::load::find_tools_spec(
                    &finder,
                ))
            };
            let specs = specs();
            let bytes: usize = specs
                .iter()
                .map(|spec| serde_json::to_string(spec).unwrap().len())
                .sum();
            let tokens: u64 = specs.iter().map(crate::toolkit::budget::spec_tokens).sum();
            let counted: usize = specs
                .iter()
                .map(|spec| {
                    spec.name.len() + spec.description.len() + spec.parameters.to_string().len()
                })
                .sum();
            assert!(
                bytes <= 2_900 && tokens <= 1_000 && tokens + meta <= 1_228,
                "f40a: fs {tokens} tokens ({bytes} bytes serialized, {counted} counted), meta {meta} tokens, fs + meta {}; per spec {:?}",
                tokens + meta,
                specs
                    .iter()
                    .map(|s| (
                        s.name.as_str().to_owned(),
                        serde_json::to_string(s).unwrap().len(),
                        crate::toolkit::budget::spec_tokens(s)
                    ))
                    .collect::<Vec<_>>()
            );
        }

        /// F41a: the plain guide, the description and the tags.
        #[test]
        fn f41a_the_guide_the_description_and_the_tags() {
            assert_eq!(guide("").len(), 352);
            assert_eq!(guide(&"a".repeat(256)).len(), 352 + 256);
            assert!(guide("/srv/proj").contains("Your working directory is /srv/proj. "));
            assert!(guide("x").len() <= 1024);
            assert!(access::DESCRIPTION.len() <= 200);
            assert_eq!(access::TAGS.len(), 8);
        }

        /// F42: each look-around tool names the right one, and `write_file` names `edit_file` (UX-M6).
        #[test]
        fn f42_the_descriptions_name_the_other_tool() {
            let specs = specs();
            let text = |name: &str| {
                specs
                    .iter()
                    .find(|spec| spec.name.as_str() == name)
                    .unwrap()
                    .description
                    .clone()
            };
            assert!(text("list_files").contains("find_files"));
            assert!(text("find_files").contains("search_text"));
            assert!(text("search_text").contains("find_files"));
            assert!(text("write_file").contains("edit_file"));
        }

        /// dt05, the snapshot half (N03c): the two specs of `fs_manage`, frozen at G0.
        #[test]
        fn n03c_fs_manage_tool_specs() {
            let specs = manage_specs();
            let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
            assert_eq!(names, [DELETE_TOOL, MOVE_TOOL]);
            for spec in &specs {
                assert_eq!(
                    spec.parameters["additionalProperties"],
                    serde_json::json!(false),
                    "{}",
                    spec.name
                );
            }
            insta::assert_json_snapshot!("n03c_fs_manage_tool_specs", specs);
        }

        /// F40b: the two `fs_manage` specs, counted as F40a counts: at most 900 bytes serialized and 290 tokens.
        /// It runs with and without the `context` feature, which changes how tokens are counted.
        #[test]
        fn f40b_the_two_manage_specs_fit_the_schema_budget() {
            let specs = manage_specs();
            let bytes: usize = specs
                .iter()
                .map(|spec| serde_json::to_string(spec).unwrap().len())
                .sum();
            let tokens: u64 = specs.iter().map(crate::toolkit::budget::spec_tokens).sum();
            assert!(
                bytes <= 900 && tokens <= 290,
                "f40b: {tokens} tokens, {bytes} bytes serialized; per spec {:?}",
                specs
                    .iter()
                    .map(|s| (
                        s.name.as_str().to_owned(),
                        serde_json::to_string(s).unwrap().len(),
                        crate::toolkit::budget::spec_tokens(s)
                    ))
                    .collect::<Vec<_>>()
            );
        }

        /// dt07, the default: nothing changes for an app that does not opt in.
        #[test]
        fn dt07_the_opt_in_is_off_by_default_and_survives_the_builders() {
            let tmp = tempfile::tempdir().unwrap();
            let sandbox =
                crate::fs_sandbox::Sandbox::for_dir(tmp.path(), crate::fs_sandbox::Access::Read)
                    .unwrap();
            let plain = FsAccess::new(sandbox);
            assert!(!plain.delete_and_move());
            let on = plain.clone().with_delete_and_move(true);
            assert!(on.delete_and_move());
            assert!(on.clone().with_limits(FsLimits::new()).delete_and_move());
            assert!(on.clone().with_ask_writes(true).delete_and_move());
            assert!(on.clone().with_anchor_asks(true).delete_and_move());
            assert!(!on.with_delete_and_move(false).delete_and_move());
            assert_eq!(
                FsLimits::new().move_max_tree_entries,
                crate::fs_sandbox::MAX_MOVE_TREE_ENTRIES
            );
            assert_eq!(
                FsLimits::new()
                    .with_move_max_tree_entries(3)
                    .move_max_tree_entries,
                3
            );
        }

        /// The toolkit `fs_manage`: its name, description, tags, guide and its two tools (TRD 4.1).
        #[test]
        fn dt05_the_manage_toolkit_has_the_trd_shape() {
            assert_eq!(MANAGE_TOOLKIT, "fs_manage");
            assert_eq!((DELETE_TOOL, MOVE_TOOL), ("delete_file", "move_file"));
            assert!(crate::ids::ToolkitName::new(MANAGE_TOOLKIT).is_ok());
            assert!(access::MANAGE_DESCRIPTION.len() <= 200);
            assert_eq!(
                access::MANAGE_DESCRIPTION,
                "Delete, move or rename files and folders in the allowed folders."
            );
            assert_eq!(
                access::MANAGE_TAGS,
                ["delete", "remove", "move", "rename", "files", "folder"]
            );
            assert!(access::MANAGE_GUIDE.contains("only when it is empty"));
            assert!(access::MANAGE_GUIDE.contains("only a file"));
            let tmp = tempfile::tempdir().unwrap();
            let sandbox =
                crate::fs_sandbox::Sandbox::for_dir(tmp.path(), crate::fs_sandbox::Access::Read)
                    .unwrap();
            let toolkit = FsAccess::new(sandbox).manage_toolkit::<()>();
            let shown = format!("{toolkit:?}");
            assert!(shown.contains(MANAGE_TOOLKIT), "{shown}");
        }

        /// The traits of the two tools (TRD 4.1, D427, D416): writes, never parallel, the timeouts and the scopes.
        #[test]
        fn dt05_the_manage_tools_have_their_traits() {
            use crate::policy::GrantScope;
            use crate::tool::Tool;
            let tmp = tempfile::tempdir().unwrap();
            let sandbox =
                crate::fs_sandbox::Sandbox::for_dir(tmp.path(), crate::fs_sandbox::Access::Read)
                    .unwrap();
            let access = FsAccess::new(sandbox);
            let delete = Tool::<()>::traits(&delete::DeleteFile::new(access.clone()));
            let moved = Tool::<()>::traits(&move_file::MoveFile::new(access));
            for traits in [&delete, &moved] {
                assert!(!traits.read_only && !traits.parallel_safe && traits.untrusted_output);
            }
            assert_eq!(delete.timeout, Some(std::time::Duration::from_secs(10)));
            assert_eq!(moved.timeout, Some(std::time::Duration::from_secs(30)));
            assert_eq!(delete.max_grant_scope, GrantScope::Once);
            assert_eq!(moved.max_grant_scope, GrantScope::Turn);
        }

        /// The tools run through the `Tool` trait: arguments are decoded first (D24), then the sandbox does the work
        /// and the output is the text of §6.4.
        #[tokio::test]
        async fn p3_the_manage_tools_run_through_the_trait() {
            use crate::tool::{Tool, ToolContext, ToolError};
            let tmp = tempfile::tempdir().unwrap();
            std::fs::write(tmp.path().join("a"), b"x").unwrap();
            let sandbox = crate::fs_sandbox::Sandbox::for_dir(
                tmp.path(),
                crate::fs_sandbox::Access::ReadWrite,
            )
            .unwrap();
            let access = FsAccess::new(sandbox);
            let call = |name: &str, args: serde_json::Value| crate::ToolCall::new("c1", name, args);
            let delete = delete::DeleteFile::new(access.clone());
            let moved = move_file::MoveFile::new(access);
            let cx = || -> ToolContext<()> { crate::testing::tool_context((), "c1") };
            let out = Tool::<()>::call(
                &moved,
                call(MOVE_TOOL, serde_json::json!({"from": "a", "to": "b"})),
                cx(),
            )
            .await;
            assert_eq!(
                out.unwrap(),
                crate::ToolOutput::text("moved a to b.".to_owned())
            );
            let out = Tool::<()>::call(
                &delete,
                call(DELETE_TOOL, serde_json::json!({"path": "b"})),
                cx(),
            )
            .await;
            assert_eq!(
                out.unwrap(),
                crate::ToolOutput::text("deleted b (1 bytes).".to_owned())
            );
            assert!(!tmp.path().join("b").exists());
            // An unknown field is refused before the body runs.
            let out = Tool::<()>::call(
                &delete,
                call(
                    DELETE_TOOL,
                    serde_json::json!({"path": "a", "recursive": true}),
                ),
                cx(),
            )
            .await;
            assert!(matches!(out, Err(ToolError::InvalidArguments { .. })));
        }

        /// The worker hook slot (SP-H1): a hook set by a test runs on the thread that asks for the guard, and what
        /// it returns lives as long as the guard.
        #[test]
        fn p0_the_worker_hook_runs_where_the_guard_is_taken_and_drops_with_it() {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicUsize, Ordering};

            struct Dropped(Arc<AtomicUsize>);
            impl Drop for Dropped {
                fn drop(&mut self) {
                    self.0.fetch_add(100, Ordering::SeqCst);
                }
            }

            let tmp = tempfile::tempdir().unwrap();
            let sandbox =
                crate::fs_sandbox::Sandbox::for_dir(tmp.path(), crate::fs_sandbox::Access::Read)
                    .unwrap();
            let access = FsAccess::new(sandbox);
            // No hook: the guard is empty.
            drop(access.worker_hook());
            let count = Arc::new(AtomicUsize::new(0));
            let seen = Arc::clone(&count);
            access.set_worker_hook_for_test(move || {
                seen.fetch_add(1, Ordering::SeqCst);
                Box::new(Dropped(Arc::clone(&seen)))
            });
            let worker = access.clone();
            std::thread::spawn(move || {
                let guard = worker.worker_hook();
                drop(guard);
            })
            .join()
            .unwrap();
            assert_eq!(count.load(Ordering::SeqCst), 101);
        }

        /// N05a: the fixed texts of the fs tools. B2 writes the glob and regex refusals; B3 and B5 append the tool
        /// texts (`edit_file`, the `[truncated: ...]` and `[stopped: ...]` lines, the `/` hint, the summary line).
        #[test]
        fn n05a_fs_fixed_texts() {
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
            lines.push(String::new());
            lines.push("# tool texts".to_owned());
            let tool_texts = [
                ("list_files empty", list::EMPTY.to_owned()),
                ("list_files cut", list::CUT_OUTPUT.to_owned()),
                ("list_files limit", list::limit_reached(200)),
                ("list_files handles", list::STOPPED_DESCENDING.to_owned()),
                ("search_text pattern", search_text::BAD_PATTERN.to_owned()),
                ("search_text too slow", search_text::TOO_SLOW.to_owned()),
                ("search_text parts", search_text::IN_PARTS.to_owned()),
                (
                    "search_text limit (lines)",
                    search_text::limit_text(search_text::Output::Lines, 50),
                ),
                (
                    "search_text limit (files)",
                    search_text::limit_text(search_text::Output::Files, 200),
                ),
                (
                    "search_text limit (count)",
                    search_text::limit_text(search_text::Output::Count, 200),
                ),
                (
                    "search_text cut (lines)",
                    search_text::output_text(search_text::Output::Lines, 37),
                ),
                (
                    "search_text cut (files)",
                    search_text::output_text(search_text::Output::Files, 37),
                ),
                (
                    "search_text footer (none skipped)",
                    search_text::footer(&search_text::Footer {
                        searched: 12,
                        total: None,
                        binary: 0,
                        too_large: 0,
                        unreadable: 0,
                        folders: 0,
                        in_parts: false,
                        cut: false,
                    }),
                ),
                (
                    "search_text footer (one file)",
                    search_text::footer(&search_text::Footer {
                        searched: 1,
                        total: None,
                        binary: 0,
                        too_large: 0,
                        unreadable: 0,
                        folders: 1,
                        in_parts: false,
                        cut: false,
                    }),
                ),
                (
                    "search_text footer (all classes)",
                    search_text::footer(&search_text::Footer {
                        searched: 12,
                        total: None,
                        binary: 2,
                        too_large: 1,
                        unreadable: 1,
                        folders: 3,
                        in_parts: false,
                        cut: false,
                    }),
                ),
                (
                    "search_text count total",
                    search_text::footer(&search_text::Footer {
                        searched: 40,
                        total: Some((312, 12)),
                        binary: 2,
                        too_large: 0,
                        unreadable: 0,
                        folders: 0,
                        in_parts: false,
                        cut: false,
                    }),
                ),
                (
                    "search_text count total (one)",
                    search_text::footer(&search_text::Footer {
                        searched: 1,
                        total: Some((1, 1)),
                        binary: 0,
                        too_large: 0,
                        unreadable: 0,
                        folders: 0,
                        in_parts: false,
                        cut: false,
                    }),
                ),
                (
                    "search_text count total (cut)",
                    search_text::footer(&search_text::Footer {
                        searched: 40,
                        total: Some((312, 12)),
                        binary: 0,
                        too_large: 0,
                        unreadable: 0,
                        folders: 0,
                        in_parts: false,
                        cut: true,
                    }),
                ),
                (
                    "path glob hint (named folder)",
                    find::glob_hint("src", "src/*.rs", false).unwrap(),
                ),
                ("edit_file header (1)", edit::header("<path>", 1, &[12], 0)),
                (
                    "edit_file header (many on one line)",
                    edit::header("<path>", 3, &[4], 0),
                ),
                (
                    "edit_file header (capped)",
                    edit::header("<path>", 7, &[3, 9, 14, 20, 31], 2),
                ),
                ("read_file binary", read::BINARY.to_owned()),
                ("read_file lossy", read::LOSSY_NOTE.to_owned()),
                ("read_file line cut", read::LINE_CUT.to_owned()),
                ("write_file executable", write::STAYS_EXECUTABLE.to_owned()),
                ("write_file unconfirmed", write::NOT_CONFIRMED.to_owned()),
                ("find_files slash hint", find::slash_hint("<path>")),
                ("find_files truncated", find::cut_output(37)),
                ("find_files summary", find::summary(37, 4_812, "complete")),
                ("edit_file not found", edit::NOT_FOUND.to_owned()),
                ("edit_file crlf", edit::CRLF_HINT.to_owned()),
                ("edit_file many", edit::ambiguous(2)),
                ("edit_file not utf8", edit::NOT_UTF8.to_owned()),
                ("edit_file file too large", edit::FILE_TOO_LARGE.to_owned()),
                (
                    "edit_file result too large",
                    edit::RESULT_TOO_LARGE.to_owned(),
                ),
                (
                    "delete_file/move_file other names",
                    manage::OTHER_NAMES.to_owned(),
                ),
                (
                    "delete_file timed out",
                    manage::timed_out_delete("<path>", true),
                ),
                (
                    "delete_file timed out before it started",
                    manage::timed_out_delete("<path>", false),
                ),
                (
                    "move_file timed out",
                    manage::timed_out_move("<from>", "<to>", true),
                ),
                (
                    "move_file timed out before it started",
                    manage::timed_out_move("<from>", "<to>", false),
                ),
                ("move_file both names", manage::both_names("<from>")),
            ];
            lines.extend(
                tool_texts
                    .iter()
                    .map(|(name, text)| format!("{name}: {text}")),
            );
            insta::assert_snapshot!("n05a_fs_fixed_texts", lines.join("\n"));
        }
    }
}
