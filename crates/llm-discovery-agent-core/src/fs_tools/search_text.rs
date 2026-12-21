//! `search_text` (TRD 4.4, 4.6): lines that contain a text, literal by default and regex by opt-in. B3 writes
//! the literal search; the regex path follows in B3 with the glob and the walker of B2.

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
    pub(super) pattern: String,
    #[serde(default)]
    pub(super) regex: bool,
    #[serde(default)]
    pub(super) path: Option<String>,
    #[serde(default)]
    pub(super) glob: Option<String>,
    #[serde(default)]
    pub(super) case_insensitive: bool,
    #[serde(default)]
    pub(super) limit: Option<u32>,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        "search_text",
        "Find lines that contain a text inside files under a folder, like grep. The pattern is plain text unless \
         you set regex: true. To find files by name, use find_files.",
        json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "the text to find inside files"
                },
                "regex": {
                    "type": "boolean",
                    "default": false,
                    "description": "Treat pattern as a regular expression. Default false: plain text, every character literal."
                },
                "path": {
                    "type": "string",
                    "default": ".",
                    "description": "the folder to search under, relative to the working folder or absolute"
                },
                "glob": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "a name or path glob such as \"*.rs\"; a glob without \"/\" matches names at any depth; this is not the text to find"
                },
                "case_insensitive": {
                    "type": "boolean",
                    "default": false,
                    "description": "ignore upper and lower case"
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200,
                    "default": 50,
                    "description": "matching lines to return"
                }
            },
            "required": ["pattern"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct SearchText {
    access: FsAccess,
}

impl SearchText {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for SearchText {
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
