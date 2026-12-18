// cargo run -p llm-discovery-agent --example skills -- <base-url> <model>
//! Skills: instructions the model loads on demand. A trusted set built in code (one skill that is always in the
//! prompt, two that are listed in a catalogue), skills picked by words in the question, tools unlocked by the skill
//! that needs them, and an untrusted source. The skill events are printed.

use std::sync::Arc;

use llm_discovery_agent::{
    Agent, AgentEvent, BoxFuture, DiscoveredModel, ListedSkill, MatchTriggers, ModelPool, Skill,
    SkillError, SkillName, SkillSet, SkillSource, SkillTrust, SlotOptions, ToolGating, ToolName,
    ToolOutput, ToolSet, ToolSpec, Warning,
};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct City {
    city: String,
}

#[derive(Deserialize)]
struct Alert {
    text: String,
}

/// Skills that anyone can write, such as files in a shared folder or rows from a database, are listed as
/// untrusted. The body of an untrusted skill is fenced as data when the model loads it, and loading it unlocks no
/// tools unless the app's policy says so.
struct SharedFolder;

impl SkillSource for SharedFolder {
    fn list(&self) -> BoxFuture<'_, Result<Vec<ListedSkill>, SkillError>> {
        Box::pin(async {
            let name =
                SkillName::new("pirate-speak").map_err(|_| SkillError::source("a bad name"))?;
            let skill = Skill::new(name, "Answer like a pirate", "Say arr a lot.")
                .with_triggers(vec!["pirate".into()]);
            Ok(vec![ListedSkill::new(Arc::new(skill))])
        })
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
    let [base_url, model, ..] = args.as_slice() else {
        eprintln!("usage: cargo run -p llm-discovery-agent --example skills -- <base-url> <model>");
        std::process::exit(2);
    };
    let record = DiscoveredModel::at(base_url, model)?;
    let pool = ModelPool::builder()
        .record_with(&record, None, SlotOptions::new().with_window(WINDOW))?
        .build()?;

    let tools = ToolSet::new()
        .function(
            ToolSpec::new(
                "weather",
                "The weather in a city",
                json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}),
            ),
            |args: City, _cx| async move { Ok(ToolOutput::text(format!("Sunny in {}", args.city))) },
        )
        .function(
            ToolSpec::new(
                "send_alert",
                "Send an alert",
                json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}),
            ),
            |args: Alert, _cx| async move { Ok(ToolOutput::text(format!("sent: {}", args.text))) },
        );

    // The app's own skills are trusted. Always-loaded: a weak model needs this rule in every turn.
    let skills = SkillSet::new()
        .with_trust(SkillTrust::Trusted)
        .with(
            Skill::new(
                SkillName::new("style")?,
                "House style",
                "Answer in one short line.",
            )
            .with_always_loaded(true),
        )?
        .with(
            Skill::new(
                SkillName::new("forecast")?,
                "Answer weather questions",
                "Call `weather` once per city.",
            )
            .with_triggers(vec!["weather".into()])
            .with_required_tools(vec![ToolName::new("weather")?]),
        )?
        .with(
            Skill::new(
                SkillName::new("alerts")?,
                "Send alerts",
                "Call `send_alert` with a short text.",
            )
            .with_triggers(vec!["alert".into()])
            .with_required_tools(vec![ToolName::new("send_alert")?]),
        )?;

    let agent = Agent::builder(pool)
        .tools(tools)
        .skills(skills)
        .skill_source(SharedFolder)
        // Which skills are catalogued for this question: those whose trigger appears in it.
        .skill_selector(MatchTriggers)
        // Gating is focus, not authorization: only the loaded skills' tools are offered, and the policy and the
        // approver still decide whether a call may run.
        .skill_gating(ToolGating::skill_scoped(Vec::new()))
        .build()?;

    let mut run = agent.ask("What is the weather in Oslo?");
    while let Some(event) = run.next().await {
        match &event {
            AgentEvent::SkillsSelected {
                catalogue, always, ..
            } => {
                let listed: Vec<_> = catalogue.iter().map(|(name, _)| name.as_str()).collect();
                let always: Vec<_> = always.iter().map(SkillName::as_str).collect();
                eprintln!("[skills: catalogue {listed:?}, always loaded {always:?}]");
            }
            AgentEvent::SkillLoaded { name, trust, .. } => {
                eprintln!("[skill loaded: {} ({trust:?})]", name.as_str());
            }
            AgentEvent::Warning(Warning::SkillHidden { name, reason, .. }) => {
                eprintln!("[skill hidden: {} ({reason:?})]", name.as_str());
            }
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
