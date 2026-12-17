// cargo run -p llm-discovery-agent --example app_context -- <base-url> <model> [admin|guest]
//! An app context: the app's own struct travels with every turn, a tool and a policy are written over it, and the
//! policy narrows which tools the model is offered for the principal who asked.

use llm_discovery_agent::{
    Agent, AgentBuilder, AgentEvent, BoxFuture, DiscoveredModel, ModelPool, RunContext,
    SlotOptions, Tool, ToolCall, ToolContext, ToolError, ToolOutput, ToolPolicy, ToolSpec,
    ToolTraits, TurnContext, TurnInput, Verdict,
};
use serde_json::json;

/// The app's context: who is asking.
struct App {
    principal: String,
    admin: bool,
}

/// A tool generic over the context: it only needs something that says who is asking.
trait Principal {
    fn principal(&self) -> &str;
}

impl Principal for App {
    fn principal(&self) -> &str {
        &self.principal
    }
}

struct WhoAmI;

impl<C: Principal + Send + Sync + 'static> Tool<C> for WhoAmI {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            "who_am_i",
            "The name of the user asking",
            json!({"type": "object"}),
        )
    }

    fn traits(&self) -> ToolTraits {
        ToolTraits::new().with_read_only(true)
    }

    fn call(
        &self,
        _call: ToolCall,
        cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        let name = cx.app().principal().to_owned();
        Box::pin(async move { Ok(ToolOutput::text(name)) })
    }
}

struct AdminReport;

impl<C: Send + Sync + 'static> Tool<C> for AdminReport {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            "admin_report",
            "A report only admins may read",
            json!({"type": "object"}),
        )
    }

    fn call(
        &self,
        _call: ToolCall,
        _cx: ToolContext<C>,
    ) -> BoxFuture<'_, Result<ToolOutput, ToolError>> {
        Box::pin(async { Ok(ToolOutput::text("quarterly numbers")) })
    }
}

/// The policy narrows the tools per principal. A tool it hides is not offered, and is refused if the model
/// names it anyway.
struct ByPrincipal;

impl ToolPolicy<App> for ByPrincipal {
    fn visible(&self, spec: &ToolSpec, cx: &TurnContext<App>) -> bool {
        cx.app().admin || !spec.name.starts_with("admin_")
    }

    fn check<'a>(
        &'a self,
        _call: &'a ToolCall,
        _spec: &'a ToolSpec,
        _cx: &'a TurnContext<App>,
    ) -> BoxFuture<'a, Verdict> {
        Box::pin(async { Verdict::Allow })
    }
}

#[tokio::main]
async fn main() {
    // print the error with `Display`: it is for the person running this (a store error can name a file path)
    if let Err(error) = run().await {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    // The server's context window (`num_ctx`). Without it the window is assumed to be 4096 tokens.
    const WINDOW: u64 = 8192;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base_url, model, rest @ ..] = args.as_slice() else {
        eprintln!(
            "usage: cargo run -p llm-discovery-agent --example app_context -- <base-url> <model> [admin|guest]"
        );
        std::process::exit(2);
    };
    let admin = rest.first().is_some_and(|role| role == "admin");
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(WINDOW))?
        .build()?;

    let agent: Agent<App> = AgentBuilder::<App>::new(pool)
        .tool(WhoAmI)
        .tool(AdminReport)
        .policy(ByPrincipal)
        .build()?;

    let app = App {
        principal: if admin { "ada" } else { "guest" }.to_owned(),
        admin,
    };
    let mut run = agent.run(
        Vec::new(),
        TurnInput::text("Who am I? Then read me the admin report if you can."),
        RunContext::new(app),
    );
    while let Some(event) = run.next().await {
        match &event {
            AgentEvent::Finished(outcome) => println!("\n{}", outcome.stop),
            AgentEvent::Failed(error) => eprintln!("[failed: {error}]"),
            other => {
                if let Some(text) = other.text_delta() {
                    print!("{text}");
                }
            }
        }
    }
    Ok(())
}
