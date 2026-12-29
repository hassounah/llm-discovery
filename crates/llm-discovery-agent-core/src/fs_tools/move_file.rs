//! `move_file` (0012, TRD 4.1): move or rename a file, a symbolic link or a folder. The body lands in P3.2; until
//! then the call fails closed.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::FsAccess;
use super::key::MOVE_TOOL;
use crate::config::OutputCap;
use crate::ids::BoxFuture;
use crate::policy::GrantScope;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// What the tool says until its body lands (P3.2): it does nothing.
pub(super) const NOT_READY: &str = "refused: move_file is not available yet";

/// The arguments. Unknown fields are refused (D24); a missing flag is `false`, and an explicit `null` gets the
/// same type error as `write_file`'s `create_dirs` (B-L2).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    #[expect(dead_code, reason = "read by P3.2")]
    pub(super) from: String,
    #[expect(dead_code, reason = "read by P3.2")]
    pub(super) to: String,
    #[serde(default)]
    #[expect(dead_code, reason = "read by P3.2")]
    pub(super) overwrite: bool,
    #[serde(default)]
    #[expect(dead_code, reason = "read by P3.2")]
    pub(super) create_dirs: bool,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        MOVE_TOOL,
        "Move or rename a file, symbolic link or folder. to is the full new path. An existing to is refused unless overwrite is true, which replaces a file only.",
        json!({
            "type": "object",
            "properties": {
                "from": {"type": "string"},
                "to": {"type": "string"},
                "overwrite": {"type": "boolean", "description": "replace an existing file at to"},
                "create_dirs": {"type": "boolean", "description": "create missing folders"}
            },
            "required": ["from", "to"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct MoveFile {
    #[expect(dead_code, reason = "read by P3.2")]
    access: FsAccess,
}

impl MoveFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for MoveFile {
    fn spec(&self) -> ToolSpec {
        spec()
    }

    fn traits(&self) -> ToolTraits {
        ToolTraits::new()
            .with_read_only(false)
            .with_parallel_safe(false)
            .with_untrusted_output(true)
            .with_timeout(Duration::from_secs(30))
            .with_output_cap(OutputCap::new(4_000))
            .with_max_grant_scope(GrantScope::Turn)
    }

    fn call(
        &self,
        call: ToolCall,
        _cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(async move {
            let _args: Args = decode_arguments(&call)?;
            // Fails closed until P3.2.
            Err(ToolError::failed(NOT_READY))
        })
    }
}
