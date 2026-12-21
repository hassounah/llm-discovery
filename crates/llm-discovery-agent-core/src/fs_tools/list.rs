//! `list_files` (TRD 4.4, D250, D273): one folder, a few levels deep, breadth-first. B3 writes the body.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::FsAccess;
use crate::config::OutputCap;
use crate::ids::BoxFuture;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    #[serde(default)]
    pub(super) path: Option<String>,
    #[serde(default)]
    pub(super) max_depth: Option<u32>,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "list_files",
        "Show what is in one folder (names and sizes, a few levels deep). To find a file by name, use find_files.",
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "default": ".",
                    "description": "the folder to show, relative to the working folder or absolute"
                },
                "max_depth": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 8,
                    "default": 3,
                    "description": "folder levels to show"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 500,
                    "default": 200,
                    "description": "entries to show"
                }
            },
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct ListFiles {
    access: FsAccess,
}

impl ListFiles {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for ListFiles {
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
