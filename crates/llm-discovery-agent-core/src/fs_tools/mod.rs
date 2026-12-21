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
#[cfg(test)]
mod fixture;
mod glob;
mod key;
mod list;
mod policy;
mod read;
mod run;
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
        #[ignore = "pending owner decision F40a: spec budget"]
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
            println!(
                "f40a: fs {tokens} tokens ({bytes} bytes), meta {meta} tokens, fs + meta {}",
                tokens + meta
            );
            assert!(
                bytes <= 2_900 && tokens <= 1_000 && tokens + meta <= 1_228,
                "{bytes} bytes serialized, {counted} counted, {tokens} tokens, fs + meta {}; per spec {:?}",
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
            ];
            lines.extend(
                tool_texts
                    .iter()
                    .map(|(name, text)| format!("{name}: {text}")),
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
