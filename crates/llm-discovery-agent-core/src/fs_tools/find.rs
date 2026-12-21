//! `find_files` (TRD 4.4.1, D226-D228): files and folders by glob, sorted depth-first. B5 writes the body.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::FsAccess;
use crate::config::OutputCap;
use crate::ids::BoxFuture;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// What `type` selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum EntryType {
    File,
    Dir,
    Any,
}

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    pub(super) glob: String,
    #[serde(default)]
    pub(super) path: Option<String>,
    #[serde(default, rename = "type")]
    pub(super) kind: Option<EntryType>,
    #[serde(default)]
    pub(super) max_depth: Option<u32>,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "find_files",
        "Find files whose name or path matches a glob, anywhere under a folder: \"*.rs\" matches at any depth, \
         \"src/*.rs\" matches from the folder. Returns paths only. To find text inside files, use search_text.",
        json!({
            "type": "object",
            "properties": {
                "glob": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "a name or path glob such as \"*.rs\"; a glob without \"/\" matches names at any depth"
                },
                "path": {
                    "type": "string",
                    "default": ".",
                    "description": "the folder to search under, relative to the working folder or absolute"
                },
                "type": {
                    "type": "string",
                    "enum": ["file", "dir", "any"],
                    "default": "file",
                    "description": "what to return: files, folders or both"
                },
                "max_depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 32,
                    "default": 16,
                    "description": "folder levels to search; deeper than list_files because it prints only matches"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1000,
                    "default": 200,
                    "description": "paths to return"
                }
            },
            "required": ["glob"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct FindFiles {
    access: FsAccess,
}

impl FindFiles {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for FindFiles {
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
        let _ = (&self.access, call, cx);
        super::stub_call()
    }
}
