//! `edit_file` (TRD 4.4, D265): replace an exact, unique piece of text. B3 writes the body.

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
    pub(super) old: String,
    pub(super) new: String,
    #[serde(default)]
    pub(super) replace_all: bool,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "edit_file",
        "Replace an exact, unique piece of text in a file. Read the file first.",
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "the file to edit, relative to the working folder or absolute"
                },
                "old": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 65_536,
                    "description": "the exact text to replace, copied from the file"
                },
                "new": {
                    "type": "string",
                    "maxLength": 65_536,
                    "description": "the text to put in its place"
                },
                "replace_all": {
                    "type": "boolean",
                    "default": false,
                    "description": "replace every match instead of requiring exactly one"
                }
            },
            "required": ["path", "old", "new"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct EditFile {
    access: FsAccess,
}

impl EditFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for EditFile {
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
