//! The live suite (T13, §M20): the loop against a real server.
//!
//! Every test is `#[ignore]`, so `cargo test` never runs one. They are for the nightly `live-llama` job and for a
//! hand run before a release:
//!
//! ```text
//! LLM_DISCOVERY_AGENT_LIVE=http://127.0.0.1:8080 LLM_DISCOVERY_AGENT_LIVE_MODEL=tiny \
//!   cargo test -p llm-discovery-agent-core --locked --test live -- --ignored
//! ```
//!
//! Variables:
//! - `LLM_DISCOVERY_AGENT_LIVE`: the server's base URL, without `/v1` (required);
//! - `LLM_DISCOVERY_AGENT_LIVE_MODEL`: the chat model id (required);
//! - `LLM_DISCOVERY_AGENT_LIVE_PROVIDER`: a provider id, default `llama_cpp`;
//! - `LLM_DISCOVERY_AGENT_LIVE_KEY`: an API key, when the server wants one. It is read into an `ApiKey` and never
//!   printed.
//!
//! The tests check plumbing, not model choices (N6): a turn ends, its events are well formed, a gated tool is
//! never used before its skill is loaded, and a store round-trips. A tiny model may answer anything, so no test
//! depends on what it says or on whether it calls a tool.

#![allow(clippy::expect_used)] // test helpers outside `#[test]` fns

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use llm_discovery_agent_core::testing::EventLog;
use llm_discovery_agent_core::{
    Agent, AgentEvent, ApiKey, ContextConfig, DiscoveredModel, FileStore, ModelPool, Opened,
    ProviderId, RunContext, Session, SessionId, Skill, SkillName, SkillSet, SkillTrust,
    SlotOptions, StagedContext, ToolGating, ToolName, ToolOutput, ToolSet, ToolSpec, TurnInput,
    Url,
};
use serde::Deserialize;
use serde_json::json;

const BASE: &str = "LLM_DISCOVERY_AGENT_LIVE";
const MODEL: &str = "LLM_DISCOVERY_AGENT_LIVE_MODEL";
const PROVIDER: &str = "LLM_DISCOVERY_AGENT_LIVE_PROVIDER";
const KEY: &str = "LLM_DISCOVERY_AGENT_LIVE_KEY";

/// Whether the two required variables are set. With `--ignored` and no server named, a test says why it did
/// nothing and returns, so a hand run without a server is not a wall of panics. The nightly job sets both, so
/// a server that is missing there still fails loudly (the first request errors).
fn configured() -> bool {
    let missing: Vec<&str> = [BASE, MODEL]
        .into_iter()
        .filter(|name| std::env::var(name).is_err())
        .collect();
    if missing.is_empty() {
        return true;
    }
    eprintln!("skipped: {} not set", missing.join(" and "));
    false
}

fn required(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run the live suite"))
}

/// A pool over the server named by the environment.
fn pool(options: SlotOptions) -> ModelPool {
    let base = required(BASE);
    let provider = std::env::var(PROVIDER).unwrap_or_else(|_| "llama_cpp".to_owned());
    let provider: ProviderId = provider
        .parse()
        .unwrap_or_else(|_| panic!("{PROVIDER} is not a provider id"));
    let mut record = DiscoveredModel::at(&base, &required(MODEL)).expect("a usable base URL");
    record.endpoint = record.endpoint.with_provider(provider);
    record.endpoint.openai_base_url = Some(
        Url::parse(&format!("{}/v1", base.trim_end_matches('/'))).expect("the OpenAI base URL"),
    );
    let key = ApiKey::from_env(KEY).expect("the live key variable holds a usable key");
    ModelPool::builder()
        .record_with(&record, key, options)
        .expect("a client for the record")
        .build()
        .expect("a pool")
}

/// The well-formedness every run must have: one terminal event, last, and a `TurnStarted` before any step.
fn assert_well_formed(log: &EventLog) {
    assert!(log.ends_once(), "the stream did not end exactly once");
    let events = log.events();
    let started = events
        .iter()
        .position(|e| matches!(e, AgentEvent::TurnStarted { .. }));
    let first_step = events
        .iter()
        .position(|e| matches!(e, AgentEvent::StepStarted { .. }));
    if let (Some(started), Some(step)) = (started, first_step) {
        assert!(started < step, "a step began before the turn started");
    }
    // every tool that started also finished
    let started = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::ToolStarted { .. }))
        .count();
    let finished = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::ToolFinished(_)))
        .count();
    assert!(
        started <= finished,
        "{started} tools started, {finished} finished"
    );
}

#[derive(Deserialize)]
struct Echo {
    text: String,
}

fn echo_tools(calls: &Arc<AtomicUsize>) -> ToolSet<()> {
    let calls = Arc::clone(calls);
    ToolSet::new().function(
        ToolSpec::new(
            "echo",
            "Repeats the text it is given",
            json!({"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}),
        ),
        move |args: Echo, _cx| {
            let calls = Arc::clone(&calls);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutput::text(args.text))
            }
        },
    )
}

/// A tool round trip: when the model calls the tool, the call runs once per call and its result comes back.
#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn a_tool_round_trip_ends_well_formed() {
    if !configured() {
        return;
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let agent = Agent::builder(pool(SlotOptions::new()))
        .tools(echo_tools(&calls))
        .build()
        .expect("an agent");
    let log =
        EventLog::collect(agent.ask("Call the echo tool with the text hello, then say done."))
            .await;
    assert_well_formed(&log);
    let outcome = log.outcome().expect("the turn finished");
    // what the tool ran is what the loop reports, whatever the model chose to do
    assert_eq!(
        outcome.usage.tool_calls as usize,
        calls.load(Ordering::SeqCst)
    );
}

/// A skill load followed by its gated tool: the tool is offered only after the skill is loaded, so a call to it
/// can only come after a `SkillLoaded`.
#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn a_gated_tool_is_used_only_after_its_skill_is_loaded() {
    if !configured() {
        return;
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let echo = ToolName::new("echo").expect("a name");
    let skills = SkillSet::new()
        .with_trust(SkillTrust::Trusted)
        .with(
            Skill::new(
                SkillName::new("echoing").expect("a name"),
                "How to repeat text",
                "Use the echo tool to repeat text the user gives you.",
            )
            .with_triggers(vec!["echo".into()])
            .with_required_tools(vec![echo]),
        )
        .expect("a skill set");
    let agent = Agent::builder(pool(SlotOptions::new()))
        .tools(echo_tools(&calls))
        .skills(skills)
        .skill_selector(llm_discovery_agent_core::MatchTriggers)
        .skill_gating(ToolGating::skill_scoped(Vec::new()))
        .build()
        .expect("an agent");
    let log = EventLog::collect(agent.ask("Use the echo skill to repeat the word hello.")).await;
    assert_well_formed(&log);
    let mut loaded = false;
    for event in log.events() {
        match event {
            AgentEvent::SkillLoaded { .. } => loaded = true,
            AgentEvent::ToolStarted { call, .. } if call.name == "echo" => {
                assert!(loaded, "the gated tool ran before its skill was loaded");
            }
            _ => {}
        }
    }
}

/// A multi-turn session in a `FileStore`, with one reset: the history before the reset is hidden, the history
/// after it is there, and a second open of the files reads the same.
#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn a_file_store_session_survives_a_reset_and_a_reopen() {
    if !configured() {
        return;
    }
    let dir = tempfile::tempdir().expect("a temp dir");
    let agent = Agent::builder(pool(SlotOptions::new()))
        .build()
        .expect("an agent");
    let store = Arc::new(
        FileStore::builder(dir.path().join("sessions"))
            .redactor(agent.redactor())
            .build()
            .expect("a file store"),
    );
    let id = SessionId::new("live").expect("an id");
    let Opened {
        session, report, ..
    } = Session::open_or_create(Arc::clone(&store) as _, id.clone())
        .await
        .expect("the session opens");
    assert!(report.is_clean());

    for text in ["Say one.", "Say two."] {
        let log = EventLog::collect(agent.chat(&session, text)).await;
        assert_well_formed(&log);
    }
    let before = session.history().await.expect("the history");
    assert!(!before.is_empty(), "two turns left no history");

    session.reset().await.expect("the reset");
    assert!(
        session.history().await.expect("the history").is_empty(),
        "the history is hidden after a reset"
    );
    let log = EventLog::collect(agent.chat(&session, "Say three.")).await;
    assert_well_formed(&log);
    let after = session.history().await.expect("the history");
    assert!(!after.is_empty() && after.len() < before.len() + 4);

    // close and open again: the files hold the same history
    drop(session);
    let reopened = Session::open_or_create(store as _, id)
        .await
        .expect("the session opens again");
    assert!(reopened.report.is_clean());
    let again = reopened.session.history().await.expect("the history");
    assert_eq!(again.len(), after.len());
}

/// A context fit: with a window far smaller than the conversation, the manager works, and every turn still ends
/// well formed (it may complete or stop with a context overflow; the stage is not the model's choice).
#[tokio::test]
#[ignore = "needs a live server: see the module docs"]
async fn a_small_window_fits_or_stops_cleanly() {
    if !configured() {
        return;
    }
    let agent = Agent::builder(pool(SlotOptions::new()))
        .context(StagedContext::new(
            ContextConfig::default().with_window_override(1_024),
        ))
        .build()
        .expect("an agent");
    let session = Session::transient();
    let filler = "The quick brown fox jumps over the lazy dog. ".repeat(40);
    for n in 0..3 {
        let input = TurnInput::text(format!("{filler} Question {n}: reply with one word."));
        let log = EventLog::collect(agent.run_in(&session, input, RunContext::default())).await;
        assert_well_formed(&log);
        assert!(log.outcome().is_some(), "turn {n} produced no outcome");
    }
}
