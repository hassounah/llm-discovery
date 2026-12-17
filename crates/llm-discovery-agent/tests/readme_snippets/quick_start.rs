use std::io::Write;

use llm_discovery_agent::{
    Agent, AgentEvent, ApprovalDecision, ApproverFn, DiscoveredModel, ModelPool, Opened,
    ProviderId, RunContext, Session, SessionId, Skill, SkillName, SkillSet, SkillTrust, SlotOptions,
    ToolName, ToolOutput, ToolSet, ToolSpec, ToolTraits, TurnInput,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Weather {
    city: String,
}

#[derive(Deserialize)]
struct Alert {
    city: String,
    text: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A model found by `llm-discovery` (or written by hand, as here).
    let mut record = DiscoveredModel::at("http://127.0.0.1:11434", "qwen3:8b")?;
    record.endpoint = record.endpoint.with_provider(ProviderId::OLLAMA);
    // The server's num_ctx. Without it the window is assumed to be 4096 tokens.
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(32_768))?
        .build()?;

    let city = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]});
    let alert = json!({"type":"object","properties":{"city":{"type":"string"},"text":{"type":"string"}},"required":["city","text"]});
    let tools = ToolSet::new()
        .function(
            ToolSpec::new("weather", "Weather for a city", city),
            |args: Weather, _cx| async move { Ok(ToolOutput::text(format!("Sunny in {}", args.city))) },
        )
        // Marked: the library asks the approver before every call, whatever the policy says.
        .function_with(
            ToolSpec::new("send_alert", "Send a weather alert", alert),
            ToolTraits::new().with_requires_approval(true),
            |args: Alert, _cx| async move {
                Ok(ToolOutput::text(format!("alert sent for {}: {}", args.city, args.text)))
            },
        );

    // The app's own skills are trusted, so the always-loaded body goes into the system prompt.
    let skills = SkillSet::new().with_trust(SkillTrust::Trusted).with(
        Skill::new(
            SkillName::new("forecast")?,
            "Answer weather questions",
            "Call `weather` once per city; answer in one line.",
        )
        .with_triggers(vec!["weather".into()])
        .with_required_tools(vec![ToolName::new("weather")?])
        .with_always_loaded(true),
    )?;

    let agent = Agent::builder(pool)
        .system("You are terse.")
        .tools(tools)
        .skills(skills)
        .approver(ApproverFn::blocking(|request, _app: &()| {
            // `Display` and `display_arguments` are cut and cleaned of control characters; the raw call is not.
            eprintln!("approve {request}? [y/N]");
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            if line.trim() == "y" {
                ApprovalDecision::Approve
            } else {
                ApprovalDecision::deny("declined")
            }
        }))
        .build()?;

    // `agent.file_store(..)` gives the store the agent's redactor, so it scrubs what the agent knows.
    let store = std::sync::Arc::new(agent.file_store("./sessions").build()?);
    let Opened { session, report, .. } =
        Session::open_or_create(store, SessionId::new("demo")?).await?;
    if !report.is_clean() {
        eprintln!("[recovered session: {report:?}]");
    }

    let mut run = agent.run_in(&session, TurnInput::text("Weather in Oslo?"), RunContext::default());
    while let Some(event) = run.next().await {
        if let Some(text) = event.text_delta() {
            print!("{text}");
            let _ = std::io::stdout().flush();
        }
        match &event {
            AgentEvent::SkillLoaded { name, .. } => eprintln!("[skill {}]", name.as_str()),
            AgentEvent::Finished(outcome) if !outcome.stop.is_completed() => {
                eprintln!("\n[stopped: {}]", outcome.stop)
            }
            AgentEvent::Failed(error) => eprintln!("\n[failed: {error}]"),
            _ => {}
        }
    }
    Ok(())
}
