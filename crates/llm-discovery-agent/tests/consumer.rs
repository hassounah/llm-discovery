//! Compile-only consumer check (Decision 4, PC8). It never runs: it proves that the TRD section 4.20 quick
//! start and the `mock` example's shape compile against the facade's public API.
//!
//! Statements that use an item that has not landed yet sit in `#[cfg(any())]` blocks, each with a comment
//! naming the step that removes the gate. The steps are: 2.2 (`Agent::ask`, `redactor()`), 2.2b (tools,
//! approver, `build()`), 2.4b (`record_with`), 3.1 (`Session::open_or_create`, `run_in`), 3.2
//! (`FileStore::builder(..).redactor(..)`), 4.6a (skills). Each of those steps removes its gate and keeps
//! this file compiling. At step 4.5 no gate is left.

#![allow(
    dead_code,
    unused_imports,
    unused_variables,
    unreachable_code,
    clippy::diverging_sub_expression
)]

use std::io::Write;

#[cfg(feature = "file-store")]
use llm_discovery_agent::FileStore;
use llm_discovery_agent::mock::MockChatModel;
use llm_discovery_agent::{
    Agent, AgentError, AgentEvent, ApprovalDecision, ApproverFn, DiscoveredModel, ModelPool,
    Opened, ProviderId, RunContext, Session, SessionId, Skill, SkillName, SkillSet, SkillTrust,
    SlotOptions, ToolName, ToolOutput, ToolSet, ToolSpec, ToolTraits, TurnInput,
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

/// The shape of the `mock` example: an agent over a `MockChatModel` with one marked tool, an approver that
/// prints the request through its `Display`, and one `ask`. Never called.
async fn mock_shape() -> Result<(), AgentError> {
    let spec = ToolSpec::new("weather", "Weather for a city", json!({"type": "object"}));
    let tools = ToolSet::new().function_with(
        spec,
        ToolTraits::new().with_requires_approval(true),
        |args: Weather, _cx| async move { Ok(ToolOutput::text(format!("Sunny in {}", args.city))) },
    );
    let agent = Agent::builder(ModelPool::single(MockChatModel::new("mock")))
        .system("You are terse.")
        .tools(tools)
        .approver(ApproverFn::new(|request, _cx| async move {
            println!("approve {request}");
            ApprovalDecision::Approve
        }))
        .build()?;
    let outcome = agent.ask("Weather in Oslo?").outcome().await?;
    println!("{}", outcome.stop);
    Ok(())
}

/// The quick start of TRD section 4.20, never called.
async fn quick_start() -> Result<(), AgentError> {
    let mut record = DiscoveredModel::at("http://127.0.0.1:11434", "qwen3:8b")?;
    record.endpoint = record.endpoint.with_provider(ProviderId::OLLAMA);
    // The server's num_ctx. Without it the window is assumed to be 4096 (D88).
    // Step 2.4b removes this gate and the stand-in pool below it.
    #[cfg(any())]
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(32_768))?
        .build()?;
    #[cfg(not(any()))]
    let pool = ModelPool::single(MockChatModel::new("stand-in"));

    let city = json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]});
    let alert = json!({"type":"object","properties":{"city":{"type":"string"},"text":{"type":"string"}},"required":["city","text"]});
    let tools =
        ToolSet::new()
            .function(
                ToolSpec::new("weather", "Weather for a city", city),
                |args: Weather, _cx| async move {
                    Ok(ToolOutput::text(format!("Sunny in {}", args.city)))
                },
            )
            // Marked: the library asks the approver before every call, whatever the policy (D78).
            .function_with(
                ToolSpec::new("send_alert", "Send a weather alert", alert),
                ToolTraits::new().with_requires_approval(true),
                |args: Alert, _cx| async move {
                    Ok(ToolOutput::text(format!(
                        "alert sent for {}: {}",
                        args.city, args.text
                    )))
                },
            );

    // The app's own skills: trusted, so the always-loaded body goes into the system prompt (D95).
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
            eprintln!("approve {request}? [y/N]"); // Display sanitizes the arguments (D79)
            let mut line = String::new();
            let _ = std::io::stdin().read_line(&mut line);
            if line.trim() == "y" {
                ApprovalDecision::Approve
            } else {
                ApprovalDecision::deny("declined")
            }
        }))
        .build()?;

    // Step 3.2 removed the `FileStore` gate; step 2.2b removes the `Session::open_or_create` one (it needs the
    // agent's tools and approver to be wired), and with it the stand-in below.
    #[cfg(feature = "file-store")]
    let store = std::sync::Arc::new(
        FileStore::builder("./sessions")
            .redactor(agent.redactor())
            .build()?,
    );
    #[cfg(any())]
    let Opened {
        session, report, ..
    } = Session::open_or_create(store, SessionId::new("demo")?).await?;
    #[cfg(any())]
    if !report.is_clean() {
        eprintln!("[recovered session: {report:?}]");
    }
    #[cfg(not(any()))]
    let session: Session = todo!("steps 3.1 and 3.2");

    let mut run = agent.run_in(
        &session,
        TurnInput::text("Weather in Oslo?"),
        RunContext::default(),
    );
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
            AgentEvent::Finished(outcome) => println!("\n[{} tokens]", outcome.usage.input_tokens),
            AgentEvent::Failed(error) => eprintln!("\n[failed: {error}]"),
            _ => {}
        }
    }
    Ok(())
}
