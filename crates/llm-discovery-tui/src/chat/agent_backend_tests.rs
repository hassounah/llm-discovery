//! The agent backend: option choices, conversations over a scripted model, and the failures that
//! happen before a turn starts.

use llm_discovery::{CredentialTier, ModelFeature, ProviderId, TlsStatus};
use llm_discovery_agent::mock::{MockChatModel, MockFailure};
use llm_discovery_agent::{
    AiMessage, ChatEvent, ChatModel, ChatResponse, FinishReason, Usage as ClientUsage,
};

use super::*;
use crate::chat::key_choice;
use crate::chat::state::{ChatState, Entry, Outcome};
use crate::chat::task::{RawStop, Usage, forward};
use crate::keymap::Action;

const KEY_CANARY: &str = "sk-canary-0123456789";
const OTHER_KEY: &str = "sk-other-key-9876";

fn model_with(tls: TlsStatus) -> DiscoveredModel {
    let mut model = DiscoveredModel::at("https://127.0.0.1:9", "tiny").expect("record");
    model.endpoint = model.endpoint.with_provider(ProviderId::OLLAMA);
    model.endpoint.tls = tls;
    model
}

fn options_text(backend: &AgentBackend, model: &DiscoveredModel) -> String {
    format!("{:?}", backend.client_options(model).expect("options"))
}

fn reply(text: &str) -> ChatResponse {
    ChatResponse::new(AiMessage::new(text), FinishReason::Stop)
        .with_usage(ClientUsage::new(Some(3), Some(2)))
}

/// A backend whose one model is `mock`, which the test keeps to read the requests.
fn over(mock: &Arc<MockChatModel>) -> AgentBackend {
    let mock = Arc::clone(mock);
    AgentBackend::with_models(move |_| Arc::clone(&mock) as Arc<dyn ChatModel>)
}

fn record() -> DiscoveredModel {
    model_with(TlsStatus::Verified)
}

/// Everything a turn sends, until its task ends.
async fn drain(handle: &mut ChatHandle) -> Vec<RawEvent> {
    tokio::time::timeout(Duration::from_secs(30), async {
        let mut all = Vec::new();
        while let Some(event) = handle.events.recv().await {
            all.push(event);
        }
        all
    })
    .await
    .expect("the turn ends")
}

/// Reads events until the first step starts: the turn is running then. The window note may come first.
async fn await_step(handle: &mut ChatHandle) {
    tokio::time::timeout(Duration::from_secs(30), async {
        while let Some(event) = handle.events.recv().await {
            if event == RawEvent::StepStarted {
                return;
            }
        }
        panic!("the turn ended before a step started");
    })
    .await
    .expect("a step starts");
}

fn text_of(events: &[RawEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            RawEvent::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

fn last_stop(events: &[RawEvent]) -> &RawStop {
    match events.last() {
        Some(RawEvent::Done { stop, .. }) => stop,
        other => panic!("the turn did not end in a Done: {other:?}"),
    }
}

fn human_texts(mock: &MockChatModel, request: usize) -> Vec<String> {
    mock.requests()[request]
        .messages
        .iter()
        .filter_map(|message| match message {
            Message::Human(human) => Some(format!("{human:?}")),
            _ => None,
        })
        .collect()
}

// ---- options ----

#[test]
fn insecure_applies_only_where_the_scan_did_not_verify_the_certificate() {
    let insecure = AgentBackend::new(true, None, None, None);
    let careful = AgentBackend::new(false, None, None, None);
    for (tls, accepts) in [
        (TlsStatus::Verified, false),
        (TlsStatus::Unverified, true),
        (TlsStatus::Unknown, true),
        (TlsStatus::None, true),
    ] {
        let text = options_text(&insecure, &model_with(tls.clone()));
        assert_eq!(
            text.contains("accept_invalid_certs: true"),
            accepts,
            "--insecure on {tls:?}: {text}"
        );
        assert!(
            options_text(&careful, &model_with(tls)).contains("accept_invalid_certs: false"),
            "no --insecure keeps verification on"
        );
    }
}

#[test]
fn a_key_is_never_allowed_over_unverified_tls_and_the_stream_and_timers_are_set() {
    let text = options_text(
        &AgentBackend::new(true, None, None, None),
        &model_with(TlsStatus::Unverified),
    );
    assert!(
        text.contains("send_key_over_unverified_tls: false"),
        "{text}"
    );
    assert!(
        text.contains(&format!("max_stream_bytes: {MAX_STREAM_BYTES}")),
        "{text}"
    );
    assert_eq!(MAX_STREAM_BYTES, 8 * 1024 * 1024);
    assert_eq!(FIRST_BYTE_TIMEOUT, Duration::from_secs(600));
    assert_eq!(STREAM_IDLE_TIMEOUT, Duration::from_secs(300));
    assert!(text.contains("first_byte_timeout: Some(600s)"), "{text}");
    assert!(text.contains("stream_idle_timeout: Some(300s)"), "{text}");
    assert!(text.contains("request_timeout: None"), "{text}");
}

#[test]
fn the_context_length_becomes_the_slot_window() {
    let with = AgentBackend::new(false, None, Some(8192), None);
    assert!(
        format!("{:?}", with.slot_options()).contains("8192"),
        "{:?}",
        with.slot_options()
    );
    let without = AgentBackend::new(false, None, None, None);
    assert_eq!(
        format!("{:?}", without.slot_options()),
        format!("{:?}", SlotOptions::new())
    );
}

#[test]
fn tools_go_only_to_a_card_that_reports_them_and_only_with_a_hub() {
    let mut model = record();
    let hub = crate::chat::tools::ToolsHub::build(crate::chat::tools::HubInput::from_env(
        std::env::temp_dir(),
        crate::chat::tools::CliDirs::default(),
    ));
    let with_hub = AgentBackend::new(false, None, None, hub.clone());
    let without = AgentBackend::new(false, None, None, None);
    assert!(with_hub.tools_hub_for(&model).is_none());
    model.card.features.insert(ModelFeature::Tools);
    assert!(without.tools_hub_for(&model).is_none());
    assert_eq!(with_hub.tools_hub_for(&model).is_some(), hub.is_some());
}

// ---- refusals before a turn starts ----

#[test]
fn a_missing_ca_file_is_an_error_not_a_silent_default() {
    let backend = AgentBackend::new(
        false,
        Some(PathBuf::from("/nonexistent/ca.pem")),
        None,
        None,
    );
    let mut conversation = backend.open(&record(), None);
    let error = conversation
        .start(TurnRequest::Send("hi".into()))
        .expect_err("refused");
    assert!(!error.is_empty());
}

#[test]
fn a_record_the_client_cannot_use_is_refused_with_a_reason() {
    // No provider and no OpenAI base URL: nothing to talk to.
    let bare = DiscoveredModel::at("http://127.0.0.1:9", "tiny").expect("record");
    let mut conversation = AgentBackend::default().open(&bare, None);
    let error = conversation
        .start(TurnRequest::Send("hi".into()))
        .expect_err("refused");
    assert!(!error.is_empty());
}

#[test]
fn a_bad_key_is_refused_and_never_echoed() {
    for key in [String::new(), format!("{KEY_CANARY} with a space")] {
        let mut conversation = AgentBackend::default().open(&record(), Some(key));
        let error = conversation
            .start(TurnRequest::Send("hi".into()))
            .expect_err("refused");
        assert!(!error.is_empty());
        assert!(!error.contains(KEY_CANARY), "{error}");
    }
}

#[tokio::test]
async fn an_unreachable_port_ends_the_turn_with_exactly_one_error() {
    let mut model = DiscoveredModel::at("http://127.0.0.1:1", "tiny").expect("record");
    model.endpoint = model.endpoint.with_provider(ProviderId::VLLM);
    model.endpoint.openai_base_url =
        Some(llm_discovery_agent::Url::parse("http://127.0.0.1:1/v1").expect("url"));
    let mut conversation = AgentBackend::default().open(&model, None);
    let mut handle = conversation
        .start(TurnRequest::Send("hi".into()))
        .expect("the agent builds");
    let events = drain(&mut handle).await;
    // The failure arrives as the end of the turn, once, after the retries.
    let failures = events
        .iter()
        .filter(|event| {
            matches!(
                event,
                RawEvent::Done {
                    stop: RawStop::Failure(_),
                    ..
                } | RawEvent::Error(_)
            )
        })
        .count();
    assert_eq!(failures, 1, "{events:?}");
    assert!(
        matches!(
            events.last(),
            Some(RawEvent::Done {
                stop: RawStop::Failure(_),
                ..
            })
        ),
        "{events:?}"
    );
}

// ---- conversations over a scripted model ----

#[tokio::test]
async fn a_reply_streams_and_ends_with_usage() {
    let mock = Arc::new(MockChatModel::new("tiny").reply(reply("pong")));
    let mut conversation = over(&mock).open(&record(), None);
    let mut handle = conversation
        .start(TurnRequest::Send("ping".into()))
        .expect("starts");
    let events = drain(&mut handle).await;
    assert!(events.contains(&RawEvent::StepStarted), "{events:?}");
    assert_eq!(text_of(&events), "pong");
    assert_eq!(
        events.last(),
        Some(&RawEvent::Done {
            stop: RawStop::Completed,
            usage: Some(Usage {
                input: 3,
                output: 2
            }),
        })
    );
}

#[tokio::test]
async fn stopping_a_hung_turn_ends_it_as_stopped() {
    let mock = Arc::new(MockChatModel::new("tiny").hang());
    let mut conversation = over(&mock).open(&record(), None);
    let mut handle = conversation
        .start(TurnRequest::Send("ping".into()))
        .expect("starts");
    // The turn is running once its first event arrives.
    await_step(&mut handle).await;
    handle.stop();
    let events = drain(&mut handle).await;
    assert_eq!(last_stop(&events), &RawStop::Stopped, "{events:?}");
}

#[tokio::test]
async fn a_stop_before_the_run_exists_still_cancels_it() {
    let mock = Arc::new(MockChatModel::new("tiny").hang());
    let mut conversation = over(&mock).open(&record(), None);
    let mut handle = conversation
        .start(TurnRequest::Send("ping".into()))
        .expect("starts");
    // No yield since `start`: the task has not run yet.
    handle.stop();
    let events = drain(&mut handle).await;
    assert_eq!(last_stop(&events), &RawStop::Stopped, "{events:?}");
}

#[tokio::test]
async fn a_retry_after_a_reply_sends_the_question_once() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("first"))
            .reply(reply("second")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let mut first = conversation
        .start(TurnRequest::Send("q".into()))
        .expect("starts");
    drain(&mut first).await;
    let mut again = conversation
        .start(TurnRequest::Retry { text: "q".into() })
        .expect("starts");
    let events = drain(&mut again).await;
    assert_eq!(text_of(&events), "second");
    let requests = mock.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        requests[1].messages.len(),
        1,
        "the model sees [human], not [human, ai, human]: {:?}",
        requests[1].messages
    );
    assert_eq!(human_texts(&mock, 1).len(), 1);
}

#[tokio::test]
async fn a_retry_mid_stream_waits_for_the_old_turn_and_sends_the_question_once() {
    let mock = Arc::new(MockChatModel::new("tiny").hang().reply(reply("fresh")));
    let mut conversation = over(&mock).open(&record(), None);
    let mut first = conversation
        .start(TurnRequest::Send("q".into()))
        .expect("starts");
    await_step(&mut first).await;
    // What the loop does for Alt-A: stop the turn, then start the retry.
    first.stop();
    let mut again = conversation
        .start(TurnRequest::Retry { text: "q".into() })
        .expect("starts");
    let events = drain(&mut again).await;
    assert_eq!(text_of(&events), "fresh");
    assert_eq!(last_stop(&events), &RawStop::Completed);
    assert_eq!(mock.requests()[1].messages.len(), 1);
}

#[tokio::test]
async fn a_retry_when_nothing_was_stored_sends_a_new_message() {
    let mock = Arc::new(MockChatModel::new("tiny").reply(reply("ok")));
    let mut conversation = over(&mock).open(&record(), None);
    let mut handle = conversation
        .start(TurnRequest::Retry { text: "q".into() })
        .expect("starts");
    let events = drain(&mut handle).await;
    assert_eq!(text_of(&events), "ok");
    assert_eq!(mock.requests()[0].messages.len(), 1);
}

#[tokio::test]
async fn clear_starts_a_session_that_holds_only_the_new_message() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("a"))
            .reply(reply("b")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let mut first = conversation
        .start(TurnRequest::Send("one".into()))
        .expect("starts");
    drain(&mut first).await;
    conversation.clear();
    let mut second = conversation
        .start(TurnRequest::Send("two".into()))
        .expect("starts");
    drain(&mut second).await;
    assert_eq!(mock.requests()[1].messages.len(), 1);
}

#[tokio::test]
async fn a_conversation_keeps_its_history_across_turns() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("a"))
            .reply(reply("b")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    for text in ["one", "two"] {
        let mut handle = conversation
            .start(TurnRequest::Send(text.into()))
            .expect("starts");
        drain(&mut handle).await;
    }
    assert_eq!(mock.requests()[1].messages.len(), 3);
}

#[tokio::test]
async fn a_rebind_rebuilds_the_agent_and_keeps_the_session() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("a"))
            .reply(reply("b")),
    );
    let mut backend_conversation = AgentConversation::new(over(&mock), record(), None);
    assert!(backend_conversation.matches(&record(), None));
    assert!(!backend_conversation.matches(&record(), Some(OTHER_KEY)));
    assert!(!backend_conversation.matches(&model_with(TlsStatus::Unverified), None));
    let mut first = backend_conversation
        .start(TurnRequest::Send("one".into()))
        .expect("starts");
    drain(&mut first).await;
    backend_conversation.rebind(&record(), Some(OTHER_KEY.to_owned()));
    assert!(backend_conversation.matches(&record(), Some(OTHER_KEY)));
    let mut second = backend_conversation
        .start(TurnRequest::Send("two".into()))
        .expect("starts");
    drain(&mut second).await;
    assert_eq!(
        mock.requests()[1].messages.len(),
        3,
        "the history survives the rebind"
    );
}

#[tokio::test]
async fn a_rebind_to_a_server_whose_certificate_is_no_longer_verified_starts_over() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("a"))
            .reply(reply("b")),
    );
    let mut conversation = AgentConversation::new(over(&mock), record(), None);
    let mut first = conversation
        .start(TurnRequest::Send("one".into()))
        .expect("starts");
    drain(&mut first).await;
    assert_eq!(
        conversation.rebind(&model_with(TlsStatus::Unverified), None),
        Rebound::Restarted
    );
    let mut second = conversation
        .start(TurnRequest::Send("two".into()))
        .expect("starts");
    drain(&mut second).await;
    assert_eq!(
        mock.requests()[1].messages.len(),
        1,
        "the earlier conversation is not sent to the weaker server"
    );
}

#[test]
fn only_a_change_of_trust_restarts_a_rebind() {
    let verified = record();
    let mut other_provider = record();
    other_provider.endpoint = other_provider.endpoint.with_provider(ProviderId::VLLM);
    let mut new_version = record();
    new_version.endpoint.version = Some("9.9".into());
    assert!(trust_changed(&verified, &model_with(TlsStatus::Unverified)));
    assert!(trust_changed(&verified, &model_with(TlsStatus::None)));
    assert!(trust_changed(&verified, &other_provider));
    assert!(!trust_changed(&verified, &new_version), "same server");
    assert!(!trust_changed(&verified, &verified));
    assert!(
        !trust_changed(&model_with(TlsStatus::Unverified), &verified),
        "a certificate that became verified is stronger, not weaker"
    );
}

#[tokio::test]
async fn an_overflow_that_cannot_be_refit_says_the_conversation_is_too_long() {
    let mock = Arc::new(
        MockChatModel::new("tiny").fail(MockFailure::ContextOverflow {
            limit: Some(4096),
            requested: Some(9000),
        }),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let mut handle = conversation
        .start(TurnRequest::Send("long".into()))
        .expect("starts");
    let events = drain(&mut handle).await;
    let RawStop::Failure(text) = last_stop(&events) else {
        panic!("not a failure: {events:?}");
    };
    assert!(text.contains("too long for the model"), "{text}");
    assert!(text.contains("Alt-X"), "{text}");
    assert!(text_of(&events).is_empty());
}

#[tokio::test]
async fn a_401_names_the_variable_and_never_the_key() {
    let mut keyed = record();
    keyed.endpoint.credential_tier = Some(CredentialTier::Provider);
    let mock = Arc::new(MockChatModel::new("tiny").fail(MockFailure::Unauthorized));
    let mut conversation = over(&mock).open(&keyed, Some(KEY_CANARY.to_owned()));
    let mut handle = conversation
        .start(TurnRequest::Send("hi".into()))
        .expect("starts");
    let events = drain(&mut handle).await;
    let all = format!("{events:?}");
    assert!(
        all.contains("the key from LLM_DISCOVERY_TOKEN_OLLAMA was refused"),
        "{all}"
    );
    assert!(!all.contains(KEY_CANARY), "{all}");

    let mock = Arc::new(MockChatModel::new("tiny").fail(MockFailure::Unauthorized));
    let mut conversation = over(&mock).open(&record(), None);
    let mut handle = conversation
        .start(TurnRequest::Send("hi".into()))
        .expect("starts");
    let events = drain(&mut handle).await;
    assert_eq!(
        last_stop(&events),
        &RawStop::Failure(key_choice::required_notice(Some(&ProviderId::OLLAMA)))
    );
}

#[tokio::test]
async fn the_window_note_appears_once_per_conversation() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("a"))
            .reply(reply("b")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let mut notes = 0;
    for text in ["one", "two"] {
        let mut handle = conversation
            .start(TurnRequest::Send(text.into()))
            .expect("starts");
        notes += drain(&mut handle)
            .await
            .iter()
            .filter(|event| matches!(event, RawEvent::Note(note) if note.contains("assuming")))
            .count();
    }
    assert!(notes <= 1, "{notes}");
}

#[tokio::test]
async fn dropping_the_handle_stops_the_turn_and_frees_the_session() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("a"))
            .reply(reply("b")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let handle = conversation
        .start(TurnRequest::Send("one".into()))
        .expect("starts");
    // Dropping the handle stops the turn cooperatively; the next turn must still find the session free.
    drop(handle);
    let mut second = conversation
        .start(TurnRequest::Send("two".into()))
        .expect("starts");
    let events = drain(&mut second).await;
    assert!(
        events
            .iter()
            .all(|event| !matches!(event, RawEvent::Error(_))),
        "{events:?}"
    );
}

#[tokio::test]
async fn the_task_runs_its_turn_to_the_end_after_the_receiver_is_gone() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("a"))
            .reply(reply("b")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let mut first = conversation
        .start(TurnRequest::Send("one".into()))
        .expect("starts");
    // Only the receiver goes; the handle stays, so nothing asks the turn to stop.
    drop(first.take_events());
    let mut second = conversation
        .start(TurnRequest::Send("two".into()))
        .expect("starts");
    let events = drain(&mut second).await;
    assert_eq!(text_of(&events), "b");
    assert_eq!(
        mock.requests()[1].messages.len(),
        3,
        "the first turn stored its reply with no one listening: {:?}",
        mock.requests()[1].messages
    );
    drop(first);
}

// Real time: the grace is 3 s.
#[tokio::test]
async fn a_turn_that_ignores_the_stop_is_aborted_after_the_grace_and_the_next_one_runs() {
    let mock = Arc::new(MockChatModel::new("tiny").hang().reply(reply("fresh")));
    let mut conversation = over(&mock).open(&record(), None);
    let mut first = conversation
        .start(TurnRequest::Send("one".into()))
        .expect("starts");
    await_step(&mut first).await;
    // The first turn is never stopped and its model never answers: the next turn waits STOP_GRACE,
    // then aborts it.
    let started = tokio::time::Instant::now();
    let mut second = conversation
        .start(TurnRequest::Send("two".into()))
        .expect("starts");
    let events = drain(&mut second).await;
    assert!(started.elapsed() >= STOP_GRACE, "it waited the grace first");
    assert_eq!(text_of(&events), "fresh");
    assert_eq!(last_stop(&events), &RawStop::Completed, "{events:?}");
    assert!(
        events
            .iter()
            .all(|event| !matches!(event, RawEvent::Error(_))),
        "no SessionBusy: {events:?}"
    );
    let humans = human_texts(&mock, 1);
    assert_eq!(
        humans
            .iter()
            .filter(|text| text.contains("\"two\""))
            .count(),
        1,
        "{humans:?}"
    );
    drop(first);
}

#[test]
fn the_debug_output_names_no_key() {
    let backend = AgentBackend::new(true, Some(PathBuf::from("/ca.pem")), Some(4096), None);
    let text = format!("{backend:?}");
    assert!(text.contains("4096") && text.contains("ca.pem"), "{text}");
}

#[test]
fn the_last_human_is_the_last_stored_human_message() {
    assert_eq!(last_human(&[], "q"), None);
}

#[tokio::test]
async fn a_retry_of_a_message_that_was_never_stored_sends_it_and_not_the_earlier_one() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply(reply("answer to a"))
            .reply(reply("answer to b")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let mut first = conversation
        .start(TurnRequest::Send("a".into()))
        .expect("starts");
    drain(&mut first).await;
    // The pane's last message is "b", but its turn stopped before the session stored it.
    let mut again = conversation
        .start(TurnRequest::Retry { text: "b".into() })
        .expect("starts");
    let events = drain(&mut again).await;
    assert_eq!(text_of(&events), "answer to b");
    let humans = human_texts(&mock, 1);
    assert_eq!(humans.len(), 2, "[a, b], not a retry of a: {humans:?}");
    assert!(humans[1].contains("\"b\""), "{humans:?}");
}

#[tokio::test]
async fn a_transient_failure_shows_the_retry_note_and_the_step_starting_over() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .fail(MockFailure::Status(503))
            .reply(reply("pong")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let mut handle = conversation
        .start(TurnRequest::Send("ping".into()))
        .expect("starts");
    let events = drain(&mut handle).await;
    // The delay is jittered, so only its start and its end are fixed.
    assert!(
        events.iter().any(|event| matches!(event,
            RawEvent::Note(note) if note.starts_with("no reply yet: server error; trying again in ")
                && note.ends_with("(attempt 2 of 3)"))),
        "{events:?}"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, RawEvent::StepReset { .. })),
        "{events:?}"
    );
    assert_eq!(text_of(&events), "pong");
    assert_eq!(last_stop(&events), &RawStop::Completed);
}

/// What the user sees: the turn's events through `forward` into a `ChatState`.
#[tokio::test]
async fn the_retry_note_is_still_on_screen_after_the_step_starts_over() {
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .fail(MockFailure::Status(503))
            .reply(reply("pong")),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let now = std::time::Instant::now();
    let mut chat = ChatState::new();
    for c in "ping".chars() {
        chat.apply(Action::Insert(c), now);
    }
    let Outcome::Start { generation, .. } = chat.apply(Action::ChatSend, now) else {
        panic!("sending did not start a turn");
    };
    let mut handle = conversation
        .start(TurnRequest::Send("ping".into()))
        .expect("starts");
    let (out, mut seen) = mpsc::channel(64);
    forward(generation, handle.take_events(), out).await;
    while let Some(envelope) = seen.recv().await {
        chat.on_msg(envelope, now);
    }
    let shown: Vec<&str> = chat
        .entries()
        .iter()
        .filter_map(|entry| match entry {
            Entry::Note(text) | Entry::Assistant(text) => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let retry_at = shown
        .iter()
        .position(|text| text.starts_with("no reply yet: server error; trying again in "));
    let over_at = shown
        .iter()
        .position(|text| *text == "the reply started over after an error (attempt 2 of 3)");
    assert!(retry_at.is_some(), "{shown:?}");
    assert!(retry_at < over_at, "{shown:?}");
    assert!(shown.contains(&"pong"), "{shown:?}");
    assert!(!chat.streaming());
}

#[tokio::test]
async fn an_overflow_the_server_reports_makes_the_agent_refit_and_the_reply_start_over() {
    // The assumed window is 4096 (`--context-length`), so the agent's own estimate lets a short history
    // through. The server then refuses the request with a smaller window (2048). The agent learns that,
    // refits the view and runs the step again: the user sees the reset note, then the reply.
    //
    // Whether the refit also leaves older turns out is not asserted here. That is the library's stage 3
    // (its own tests cover it), and a history that fits the learned window needs no trimming, so this
    // test pins the part the TUI owns: the reset note, the second step and the reply, in that order.
    const TURNS: usize = 4;
    let filler = "word ".repeat(50);
    let big = "word ".repeat(200);
    let mut script = MockChatModel::new("tiny");
    for _ in 0..TURNS {
        script = script.reply(reply(&filler));
    }
    let mock = Arc::new(
        script
            .fail(MockFailure::ContextOverflow {
                limit: Some(2048),
                requested: Some(2600),
            })
            .reply(reply("final answer")),
    );
    let backend = AgentBackend {
        context_length: Some(4096),
        ..over(&mock)
    };
    let mut conversation = backend.open(&record(), None);
    for n in 0..TURNS {
        let mut handle = conversation
            .start(TurnRequest::Send(format!("q{n} {filler}")))
            .expect("starts");
        let events = drain(&mut handle).await;
        assert_eq!(last_stop(&events), &RawStop::Completed, "turn {n}");
    }
    let before = mock.requests().len();
    let mut handle = conversation
        .start(TurnRequest::Send(format!("and now? {big}")))
        .expect("starts");
    let events = drain(&mut handle).await;

    assert_eq!(last_stop(&events), &RawStop::Completed, "{events:?}");
    assert_eq!(text_of(&events), "final answer");
    let reset = RawEvent::StepReset {
        note: "the reply started over to fit the model's window".into(),
    };
    let started: Vec<usize> = events
        .iter()
        .enumerate()
        .filter(|(_, event)| **event == RawEvent::StepStarted)
        .map(|(at, _)| at)
        .collect();
    let reset_at = events.iter().position(|event| *event == reset);
    assert_eq!(started.len(), 2, "one step, started twice: {events:?}");
    assert!(
        reset_at.is_some_and(|at| started[0] < at && at < started[1]),
        "the reset note sits between the two starts: {events:?}"
    );
    // The refused request and the one after the refit both carry the new message.
    assert_eq!(mock.requests().len(), before + 2);
    for request in [before, before + 1] {
        let humans = human_texts(&mock, request);
        assert!(
            humans.last().is_some_and(|last| last.contains("and now?")),
            "request {request} keeps the new message: {humans:?}"
        );
    }
}

/// Runs `turns` turns of `words` words each in a 1536-token window and returns each turn's events.
async fn long_chat(mock: &Arc<MockChatModel>, turns: usize, words: usize) -> Vec<Vec<RawEvent>> {
    let filler = "word ".repeat(words);
    let backend = AgentBackend {
        context_length: Some(1536),
        ..over(mock)
    };
    let mut conversation = backend.open(&record(), None);
    let mut all = Vec::new();
    for n in 0..turns {
        let mut handle = conversation
            .start(TurnRequest::Send(format!("q{n} {filler}")))
            .expect("starts");
        all.push(drain(&mut handle).await);
    }
    all
}

#[tokio::test]
async fn a_long_history_in_a_small_window_leaves_the_older_turns_out() {
    // `--context-length 1536`: the history outgrows the window by the fourth turn. The agent must leave the
    // oldest turns out and say so once, not stop the turn.
    const TURNS: usize = 6;
    let mut script = MockChatModel::new("tiny");
    for _ in 0..TURNS {
        // no usage, so the agent's estimate is not recalibrated (see the ignored test below)
        script = script.reply(ChatResponse::new(
            AiMessage::new("word ".repeat(120)),
            FinishReason::Stop,
        ));
    }
    let mock = Arc::new(script);
    let turns = long_chat(&mock, TURNS, 120).await;

    for (n, events) in turns.iter().enumerate() {
        assert_eq!(
            last_stop(events),
            &RawStop::Completed,
            "turn {n}: {events:?}"
        );
    }
    let trimmed = |events: &[RawEvent]| {
        events.iter().any(|event| {
            matches!(event, RawEvent::Note(note) if note.contains("older messages were left out"))
        })
    };
    assert!(
        !trimmed(&turns[0]),
        "nothing to leave out on the first turn"
    );
    assert!(
        turns.iter().any(|events| trimmed(events)),
        "a trim note is shown: {turns:?}"
    );
    assert_eq!(
        turns.iter().filter(|events| trimmed(events)).count(),
        1,
        "the note is said once per conversation"
    );
    // The last request carries the newest message and fewer than all six questions.
    let last = human_texts(&mock, TURNS - 1);
    assert!(
        last.last().is_some_and(|text| text.contains("q5")),
        "{last:?}"
    );
    assert!(
        last.len() < TURNS,
        "older turns were left out: {} humans",
        last.len()
    );
    assert!(!last.iter().any(|text| text.contains("q0 ")), "{last:?}");
}

#[tokio::test]
async fn a_server_that_reports_few_tokens_does_not_make_the_history_too_long() {
    // The scripted replies report 3 input tokens, far below the agent's estimate. The fit learns that and
    // counts the history low; the re-count after it must count the same way (D130), or it would stop the
    // turn with "too long (about 1244 of 1024 tokens)".
    const TURNS: usize = 6;
    let mut script = MockChatModel::new("tiny");
    for _ in 0..TURNS {
        script = script.reply(reply(&"word ".repeat(120)));
    }
    let mock = Arc::new(script);
    let turns = long_chat(&mock, TURNS, 120).await;
    for (n, events) in turns.iter().enumerate() {
        assert_eq!(
            last_stop(events),
            &RawStop::Completed,
            "turn {n}: {events:?}"
        );
    }
}

/// Escapes, an OSC title, a bell, a right-to-left override, a zero-width space and a BOM.
const HOSTILE: &str = "a\u{1b}[2Jred\u{1b}]0;pwned\u{7}\u{202e}evil\u{200b}\u{feff}z\r\u{9b}";

fn assert_clean(chat: &ChatState) -> usize {
    let mut checked = 0;
    for entry in chat.entries() {
        let text = match entry {
            Entry::User(text)
            | Entry::Assistant(text)
            | Entry::Reasoning(text)
            | Entry::Note(text)
            | Entry::Error(text) => text,
            // Tool lines hold only `SafeText` fields; their rows are checked in the state's own rows.
            Entry::Tool(_) => continue,
        };
        for c in text.as_str().chars() {
            assert!(
                !c.is_control() || c == '\n' || c == '\t',
                "{c:?} in {entry:?}"
            );
            assert!(
                !matches!(c, '\u{202e}' | '\u{200b}' | '\u{feff}'),
                "{c:?} in {entry:?}"
            );
        }
        checked += 1;
    }
    checked
}

/// Sends `text` through `conversation` into `chat`, as the event loop does.
async fn send_into(conversation: &mut Box<dyn Conversation>, chat: &mut ChatState, text: &str) {
    let now = std::time::Instant::now();
    for c in text.chars() {
        chat.apply(Action::Insert(c), now);
    }
    let Outcome::Start { generation, .. } = chat.apply(Action::ChatSend, now) else {
        panic!("sending did not start a turn");
    };
    let mut handle = conversation
        .start(TurnRequest::Send(text.into()))
        .expect("starts");
    let (out, mut seen) = mpsc::channel(64);
    forward(generation, handle.take_events(), out).await;
    while let Some(envelope) = seen.recv().await {
        chat.on_msg(envelope, now);
    }
}

#[tokio::test]
async fn hostile_server_text_reaches_the_pane_without_control_or_bidi_characters() {
    // A streamed reply with hostile text and reasoning, then a failure whose body is hostile too: both go
    // through the agent backend, `forward` and the state, and nothing but plain text lands in the entries.
    let mock = Arc::new(
        MockChatModel::new("tiny")
            .reply_stream(vec![
                ChatEvent::TextDelta(HOSTILE.into()),
                ChatEvent::ReasoningDelta(HOSTILE.into()),
                ChatEvent::Done(ChatResponse::new(
                    AiMessage::new(HOSTILE),
                    FinishReason::Other(format!("{HOSTILE}\nnext line")),
                )),
            ])
            .fail(MockFailure::StatusWithBody {
                status: 400,
                body: HOSTILE,
            }),
    );
    let mut conversation = over(&mock).open(&record(), None);
    let mut chat = ChatState::new();
    send_into(&mut conversation, &mut chat, "first").await;
    let after_reply = assert_clean(&chat);
    let has = |chat: &ChatState, want: fn(&Entry) -> bool| chat.entries().iter().any(want);
    assert!(has(
        &chat,
        |e| matches!(e, Entry::Assistant(t) if t.as_str().contains("red"))
    ));
    assert!(has(
        &chat,
        |e| matches!(e, Entry::Reasoning(t) if t.as_str().contains("evil"))
    ));

    send_into(&mut conversation, &mut chat, "second").await;
    assert!(
        assert_clean(&chat) > after_reply,
        "the failure added entries"
    );
    assert!(
        has(&chat, |e| matches!(e, Entry::Error(_))),
        "{:?}",
        chat.entries()
    );
    assert!(!chat.streaming());
}
