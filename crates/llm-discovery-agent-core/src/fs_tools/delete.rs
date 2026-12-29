//! `delete_file` (0012, TRD 4.1): delete a file, a symbolic link or an empty folder. The body lands in P3.2; until
//! then the call fails closed.

use std::time::Duration;

use serde::Deserialize;
use serde_json::json;

use super::access::FsAccess;
use super::key::DELETE_TOOL;
use crate::config::OutputCap;
use crate::ids::BoxFuture;
use crate::policy::GrantScope;
use crate::tool::{Tool, ToolContext, ToolError, ToolTraits, decode_arguments};
use crate::{ToolCall, ToolOutput, ToolSpec};

/// What the tool says until its body lands (P3.2): it does nothing.
pub(super) const NOT_READY: &str = "refused: delete_file is not available yet";

/// The arguments. Unknown fields are refused (D24).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Args {
    #[expect(dead_code, reason = "read by P3.2")]
    pub(super) path: String,
}

/// The model-facing spec.
pub(super) fn spec() -> ToolSpec {
    ToolSpec::new(
        DELETE_TOOL,
        "Delete a file, a symbolic link (the link only) or an empty folder. A folder with anything in it is refused. There is no undo.",
        json!({
            "type": "object",
            "properties": { "path": {"type": "string"} },
            "required": ["path"],
            "additionalProperties": false
        }),
    )
}

/// The tool.
pub(super) struct DeleteFile {
    #[expect(dead_code, reason = "read by P3.2")]
    access: FsAccess,
}

impl DeleteFile {
    pub(super) fn new(access: FsAccess) -> Self {
        Self { access }
    }
}

impl<C: Send + Sync + 'static> Tool<C> for DeleteFile {
    fn spec(&self) -> ToolSpec {
        spec()
    }

    fn traits(&self) -> ToolTraits {
        ToolTraits::new()
            .with_read_only(false)
            .with_parallel_safe(false)
            .with_untrusted_output(true)
            .with_timeout(Duration::from_secs(10))
            .with_output_cap(OutputCap::new(4_000))
            .with_max_grant_scope(GrantScope::Once)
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
