//! This crate must NOT compile. It hands a `Tool<App>` to a builder whose context type is `()`, and the
//! compiler must show the `on_unimplemented` text of `Tool` (TRD 4.8). `cargo xtask check-diagnostics` builds
//! it and looks for both phrases of that text.

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{Agent, BoxFuture, ModelPool, Tool, ToolCall, ToolContext, ToolError, ToolOutput, ToolSpec};

struct App;

struct AppTool;

impl Tool<App> for AppTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new("app_tool", "a tool that needs the app context", serde_json::json!({"type": "object"}))
    }

    fn call(&self, _call: ToolCall, _cx: ToolContext<App>) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(async { Ok(ToolOutput::text("ok")) })
    }
}

fn main() {
    let pool = ModelPool::single(MockChatModel::new("m"));
    // `Agent::builder` builds an `AgentBuilder<()>`, which needs `Tool<()>`.
    let _builder = Agent::builder(pool).tool(AppTool);
}
