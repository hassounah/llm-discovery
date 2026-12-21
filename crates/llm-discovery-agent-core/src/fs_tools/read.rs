//! `read_file` (TRD 4.4): a text file, 400 lines at a time, with no line-number prefixes (D197). B3 writes the body.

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
    #[serde(default)]
    pub(super) offset: Option<u32>,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "read_file",
        "Read a text file, 400 lines at a time; use offset for more.",
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "the file to read, relative to the working folder or absolute"
                },
                "offset": {
                    "type": "integer",
                    "minimum": 1,
                    "default": 1,
                    "description": "the first line to show"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 2000,
                    "default": 400,
                    "description": "lines to show"
                }
            },
            "required": ["path"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct ReadFile {
    access: FsAccess,
}

impl ReadFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for ReadFile {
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
