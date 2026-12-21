//! `write_file` (TRD 4.4): create a file or replace a whole file. B3 writes the body.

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
                    "description": "the file to write, relative to the working folder or absolute"
                },
                "content": {
                    "type": "string",
                    "maxLength": 262_144,
                    "description": "the whole new content of the file"
                },
                "create_dirs": {
                    "type": "boolean",
                    "default": false,
                    "description": "create missing folders on the way"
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
        let _ = (&self.access, call, cx);
        super::stub_call()
    }
}
