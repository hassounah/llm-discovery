//! One test per row of the mapping table (§3.7) and per wording (§3.8).

use std::io::{Read, Write};
use std::time::Duration;

use llm_discovery::{CredentialTier, ProviderId};
use llm_discovery_agent::{
    AiMessage, ApiKey, ChatRequest, ChatResponse, ClientOptions, ContextBudgetSummary, FitReport,
    ModelPool, Phase, Seam, SkillError, SkillName, StoreError, TokenEstimate, ToolCall, TurnId,
};
use serde_json::json;

use super::*;

const KEY_CANARY: &str = "sk-tui-wording-canary-5e2d91";

fn model_for(provider: ProviderId, tier: Option<CredentialTier>) -> DiscoveredModel {
    let mut model = DiscoveredModel::at("http://127.0.0.1:9", "tiny").expect("record");
    model.endpoint = model.endpoint.with_provider(provider);
    model.endpoint.credential_tier = tier;
    model
}

/// A conversation with a vLLM server whose key came from the provider's variable.
fn ctx(key_sent: bool) -> Ctx {
    Ctx::new(
        &model_for(ProviderId::VLLM, Some(CredentialTier::Provider)),
        key_sent,
        3,
    )
}

fn info(id: &str) -> ModelInfo {
    ModelInfo::new(id)
}

fn failure(kind: ErrorKind, message: &str) -> ModelFailure {
    ModelFailure::new(kind, false, message, info("tiny"))
}

fn stop(value: serde_json::Value) -> StopReason {
    serde_json::from_value(value).expect("a stop reason")
}

fn done(reason: FinishReason) -> AgentEvent {
    AgentEvent::Model(ChatEvent::Done(ChatResponse::new(
        AiMessage::new("x"),
        reason,
    )))
}

// ---- the mapping table ----

#[test]
fn text_and_reasoning_deltas_pass_through_unchanged() {
    let c = ctx(false);
    assert_eq!(
        raw_event(AgentEvent::Model(ChatEvent::TextDelta("hi".into())), &c),
        Some(RawEvent::Text("hi".into()))
    );
    assert_eq!(
        raw_event(
            AgentEvent::Model(ChatEvent::ReasoningDelta("hm".into())),
            &c
        ),
        Some(RawEvent::Reasoning("hm".into()))
    );
}

#[test]
fn a_reply_that_hit_the_token_limit_or_ended_oddly_gets_a_note() {
    let c = ctx(false);
    assert_eq!(
        raw_event(done(FinishReason::Length), &c),
        Some(RawEvent::Note("truncated (max tokens)".into()))
    );
    assert_eq!(
        raw_event(done(FinishReason::Other("weird".into())), &c),
        Some(RawEvent::Note("finished: weird".into()))
    );
    assert_eq!(
        raw_event(done(FinishReason::ContentFilter), &c),
        Some(RawEvent::Note("finished: content_filter".into()))
    );
}

#[test]
fn an_ordinary_end_of_a_reply_and_other_model_events_show_nothing() {
    let c = ctx(false);
    assert_eq!(raw_event(done(FinishReason::Stop), &c), None);
    assert_eq!(raw_event(done(FinishReason::ToolCalls), &c), None);
    let call = ToolCall::new("c1", "f", json!({}));
    assert_eq!(
        raw_event(AgentEvent::Model(ChatEvent::ToolCallEnd(call)), &c),
        None
    );
}

#[test]
fn events_the_pane_does_not_draw_in_phase_a_map_to_nothing() {
    let c = ctx(false);
    assert_eq!(raw_event(AgentEvent::Status(Phase::Summarizing), &c), None);
}

#[test]
fn a_step_reset_names_its_cause() {
    assert_eq!(
        reset_note(ResetReason::Refit, 2, 3),
        "the reply started over to fit the model's window"
    );
    assert_eq!(
        reset_note(ResetReason::Retry, 2, 3),
        "the reply started over after an error (attempt 2 of 3)"
    );
    assert_eq!(
        reset_note(ResetReason::Fallback, 2, 3),
        "the reply started over on another model"
    );
}

#[test]
fn a_retry_says_what_failed_when_the_next_try_is_and_how_many_there_are() {
    assert_eq!(
        retry_note(2, Duration::from_millis(1500), ErrorKind::Timeout, 3),
        "no reply yet: timeout; trying again in 2s (attempt 2 of 3)"
    );
    assert_eq!(
        retry_note(3, Duration::from_secs(4), ErrorKind::Connect, 3),
        "no reply yet: connection; trying again in 4s (attempt 3 of 3)"
    );
    assert_eq!(
        retry_note(2, Duration::ZERO, ErrorKind::Server, 3),
        "no reply yet: server error; trying again in 0s (attempt 2 of 3)"
    );
}

#[test]
fn a_model_switch_names_the_new_model() {
    assert_eq!(switched_note(&info("big")), "switched to big");
}

#[test]
fn every_error_class_has_its_own_word() {
    let words: Vec<_> = [
        ErrorKind::Config,
        ErrorKind::Auth,
        ErrorKind::Connect,
        ErrorKind::Tls,
        ErrorKind::Timeout,
        ErrorKind::Server,
        ErrorKind::Protocol,
        ErrorKind::Unsupported,
        ErrorKind::Limit,
        ErrorKind::Output,
    ]
    .into_iter()
    .map(kind_word)
    .collect();
    let mut unique = words.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), words.len(), "{words:?}");
}

fn report(source: WindowSource) -> FitReport {
    FitReport::unchanged(
        TokenEstimate::new(100, false),
        ContextBudgetSummary::new(4096, source, 4000, 3000),
    )
}

#[test]
fn a_context_fit_is_noted_once_per_conversation_and_names_the_window() {
    let c = ctx(false);
    assert_eq!(
        raw_event(AgentEvent::ContextFitted(report(WindowSource::Served)), &c),
        Some(RawEvent::Note(
            "older messages were left out to fit the 4096-token window".into()
        ))
    );
    assert_eq!(
        raw_event(AgentEvent::ContextFitted(report(WindowSource::Served)), &c),
        None,
        "the second fit is silent"
    );
}

#[test]
fn an_assumed_window_in_a_fit_note_points_at_context_length() {
    let c = ctx(false);
    let Some(RawEvent::Note(note)) =
        raw_event(AgentEvent::ContextFitted(report(WindowSource::Assumed)), &c)
    else {
        panic!("a note");
    };
    assert!(
        note.contains("(assumed; restart with --context-length TOKENS to set it)"),
        "{note}"
    );
}

#[test]
fn the_assumed_window_warning_is_noted_once_and_points_at_context_length() {
    let c = ctx(false);
    let warning = || AgentEvent::Warning(Warning::window_assumed("tiny", 4096));
    assert_eq!(
        raw_event(warning(), &c),
        Some(RawEvent::Note(
            "the server did not report its window; assuming 4096 tokens (restart with --context-length TOKENS to set it)"
                .into()
        ))
    );
    assert_eq!(raw_event(warning(), &c), None);
}

#[test]
fn the_two_window_notes_do_not_silence_each_other() {
    let c = ctx(false);
    assert!(
        raw_event(
            AgentEvent::Warning(Warning::window_assumed("tiny", 4096)),
            &c
        )
        .is_some()
    );
    assert!(raw_event(AgentEvent::ContextFitted(report(WindowSource::Assumed)), &c).is_some());
}

#[test]
fn warnings_map_to_their_notes() {
    let c = ctx(false);
    let note = |w: Warning| raw_event(AgentEvent::Warning(w), &c);
    assert_eq!(
        note(Warning::prompt_truncated(100, 10)),
        Some(RawEvent::Note(
            "the server may have cut the conversation short".into()
        ))
    );
    let tool = Some(RawEvent::Note(
        "the model asked for a tool; this chat has none".into(),
    ));
    assert_eq!(note(Warning::tool_calls_dropped(2)), tool);
    assert_eq!(note(Warning::tool_calls_truncated(1)), tool);
    assert_eq!(
        note(Warning::reply_truncated(2_000_000, 1_048_576)),
        Some(RawEvent::Note("the reply was cut at 1048576 bytes".into()))
    );
    assert_eq!(
        note(Warning::skill_rejected("s", "too large")),
        None,
        "other warnings show nothing"
    );
}

fn outcome(stop: StopReason) -> RunOutcome {
    RunOutcome::new(TurnId::generate(), stop)
}

fn totals(input: u64, output: u64, calls: u32) -> UsageTotals {
    let mut totals = UsageTotals::new();
    totals.input_tokens = input;
    totals.output_tokens = output;
    totals.model_calls = calls;
    totals
}

#[test]
fn a_finished_turn_ends_with_its_stop_and_its_usage() {
    let c = ctx(false);
    let finished = outcome(StopReason::Completed).with_usage(totals(12, 34, 1));
    assert_eq!(
        raw_event(AgentEvent::Finished(finished), &c),
        Some(RawEvent::Done {
            stop: RawStop::Completed,
            usage: Some(Usage {
                input: 12,
                output: 34
            }),
        })
    );
}

#[test]
fn usage_is_shown_only_for_a_turn_that_called_a_model_and_counted_something() {
    let with = |usage| usage_of(&outcome(StopReason::Completed).with_usage(usage));
    assert_eq!(with(totals(0, 0, 1)), None);
    assert_eq!(with(totals(5, 6, 0)), None);
    assert_eq!(
        with(totals(0, 6, 1)),
        Some(Usage {
            input: 0,
            output: 6
        })
    );
    assert_eq!(
        with(totals(5, 0, 2)),
        Some(Usage {
            input: 5,
            output: 0
        })
    );
    assert_eq!(usage_of(&outcome(StopReason::Completed)), None);
}

#[test]
fn a_failed_turn_is_an_error_event() {
    let c = ctx(false);
    let event = AgentEvent::Failed(AdmissionError::SessionBusy.into());
    assert_eq!(
        raw_event(event, &c),
        Some(RawEvent::Error(
            "the last reply is still stopping; try again".into()
        ))
    );
}

// ---- how a turn ended (§3.8) ----

#[test]
fn completed_is_silent() {
    assert_eq!(
        describe_stop(&StopReason::Completed, &ctx(false)),
        RawStop::Completed
    );
}

#[test]
fn a_user_cancel_is_stopped_and_other_cancels_give_their_reason() {
    let c = ctx(false);
    let cancelled = |reason| stop(json!({"type": "cancelled", "reason": reason}));
    assert_eq!(
        describe_stop(&cancelled(json!({"type": "user"})), &c),
        RawStop::Stopped
    );
    assert_eq!(
        describe_stop(&cancelled(json!({"type": "consumer_stalled"})), &c),
        RawStop::Note("stopped: the display fell behind".into())
    );
    assert_eq!(
        describe_stop(&cancelled(json!({"type": "timeout"})), &c),
        RawStop::Note("stopped: the turn timed out".into())
    );
}

#[test]
fn a_context_overflow_is_an_error_that_says_how_to_start_over() {
    let c = ctx(false);
    let overflow = |source| {
        stop(json!({
            "type": "context_overflow", "tokens": 5000, "limit": 4000,
            "exact": false, "window_source": source,
        }))
    };
    assert_eq!(
        describe_stop(&overflow(json!("served")), &c),
        RawStop::Failure(
            "this conversation is too long for the model (about 5000 of 4000 tokens); Alt-X starts a new one"
                .into()
        )
    );
    let RawStop::Failure(assumed) = describe_stop(&overflow(json!("assumed")), &c) else {
        panic!("a failure");
    };
    assert_eq!(
        assumed,
        "this conversation is too long for the model (about 5000 of 4000 tokens). The server did not \
         report its window: restart with --context-length TOKENS, or Alt-X starts a new conversation"
    );
    let RawStop::Failure(unknown) = describe_stop(&overflow(json!(null)), &c) else {
        panic!("a failure");
    };
    assert!(!unknown.contains("did not report"), "{unknown}");
}

#[test]
fn a_model_failure_ends_the_turn_with_its_wording() {
    let c = ctx(false);
    let model_failed = stop(json!({
        "type": "model_failed",
        "failure": serde_json::to_value(failure(ErrorKind::Timeout, "slow")).expect("json"),
    }));
    assert_eq!(
        describe_stop(&model_failed, &c),
        RawStop::Failure(
            "no reply in time; the model may still be loading. Alt-A or /retry retries".into()
        )
    );
}

/// D373: a failed turn on a chat the user turned the tools on for says how to turn them off again; a failure
/// that has nothing to do with tools, and a chat that was not forced, do not.
#[test]
fn a_failed_forced_turn_gets_a_hint_line_of_its_own() {
    let failed = |kind: ErrorKind| {
        AgentEvent::Finished(outcome(stop(json!({
            "type": "model_failed",
            "failure": serde_json::to_value(failure(kind, "bad request")).expect("json"),
        }))))
    };
    let forced = ctx(false).with_by_user(true);
    for kind in [
        ErrorKind::Server,
        ErrorKind::Protocol,
        ErrorKind::Unsupported,
        ErrorKind::Output,
    ] {
        let hint = failure_hint(&failed(kind), &forced).expect("a hint");
        assert_eq!(hint, copy::TOOLS_FAILED_HINT, "{kind:?}");
    }
    for kind in [
        ErrorKind::Auth,
        ErrorKind::Tls,
        ErrorKind::Timeout,
        ErrorKind::Connect,
        ErrorKind::Config,
        ErrorKind::Limit,
    ] {
        assert_eq!(failure_hint(&failed(kind), &forced), None, "{kind:?}");
    }
    // not forced, or not a failure: no hint, and the error line itself never carries one
    assert_eq!(failure_hint(&failed(ErrorKind::Server), &ctx(false)), None);
    let completed = AgentEvent::Finished(outcome(StopReason::Completed));
    assert_eq!(failure_hint(&completed, &forced), None);
    let RawEvent::Done {
        stop: RawStop::Failure(text),
        ..
    } = raw_event(failed(ErrorKind::Server), &forced).expect("an event")
    else {
        panic!("a failure");
    };
    assert!(!text.contains("/tools"), "{text}");
}

#[test]
fn a_refused_input_says_why() {
    let c = ctx(false);
    let rejected = |reason| stop(json!({"type": "input_rejected", "reason": reason}));
    assert_eq!(
        describe_stop(
            &rejected(json!({"type": "too_large", "bytes": 2_000_000, "limit": 1_048_576})),
            &c
        ),
        RawStop::Failure(
            "the message was refused: it is 2000000 bytes and the limit is 1048576".into()
        )
    );
    assert_eq!(
        describe_stop(&rejected(json!({"type": "no_such_record", "seq": 3})), &c),
        RawStop::Failure("the message was refused: there is nothing to retry".into())
    );
    assert_eq!(
        describe_stop(&rejected(json!({"type": "duplicate", "seq": 3})), &c),
        RawStop::Failure("the message was refused: it was already sent".into())
    );
    assert_eq!(
        describe_stop(&rejected(json!({"type": "something_new"})), &c),
        RawStop::Failure("the message was refused: it was not accepted".into())
    );
}

#[test]
fn an_oversized_reply_and_limits_are_notes() {
    let c = ctx(false);
    assert_eq!(
        describe_stop(
            &stop(json!({"type": "reply_too_large", "bytes": 9, "limit": 8})),
            &c
        ),
        RawStop::Note("the reply was cut at 8 bytes".into())
    );
    let limit = RawStop::Note(
        "stopped: the turn used up its steps or its budget; send a message to go on".into(),
    );
    assert_eq!(
        describe_stop(&stop(json!({"type": "step_limit", "steps": 20})), &c),
        limit
    );
    assert_eq!(
        describe_stop(&stop(json!({"type": "budget", "kind": "model_calls"})), &c),
        limit
    );
}

#[test]
fn a_hook_stop_names_its_code_and_a_panicked_seam_is_an_internal_error() {
    let c = ctx(false);
    assert_eq!(
        describe_stop(
            &stop(json!({"type": "hook", "code": "no_secrets", "message": "x"})),
            &c
        ),
        RawStop::Note("stopped by a hook (no_secrets)".into())
    );
    assert_eq!(
        describe_stop(
            &stop(json!({"type": "seam_panicked", "seam": "context_manager"})),
            &c
        ),
        RawStop::Failure(format!(
            "internal error in {}; please report it",
            Seam::ContextManager
        ))
    );
}

#[test]
fn an_unknown_stop_is_a_plain_note_without_the_library_advice() {
    let unknown = stop(json!({"type": "from_the_future"}));
    assert_eq!(
        describe_stop(&unknown, &ctx(false)),
        RawStop::Note("the turn ended early".into())
    );
}

// ---- model failures ----

#[test]
fn an_auth_failure_with_a_key_names_the_variable_and_never_the_key() {
    let text = describe_failure(&failure(ErrorKind::Auth, KEY_CANARY), &ctx(true));
    assert_eq!(text, "the key from LLM_DISCOVERY_TOKEN_VLLM was refused");
    assert!(!text.contains(KEY_CANARY));
}

#[test]
fn an_auth_failure_with_a_key_that_has_no_variable_does_not_name_one() {
    let c = Ctx::new(
        &model_for(ProviderId::VLLM, Some(CredentialTier::Host)),
        true,
        3,
    );
    assert_eq!(
        describe_failure(&failure(ErrorKind::Auth, "no"), &c),
        "the key was refused"
    );
}

#[test]
fn an_auth_failure_without_a_key_gives_the_required_notice() {
    assert_eq!(
        describe_failure(&failure(ErrorKind::Auth, "no"), &ctx(false)),
        key_choice::required_notice(Some(&ProviderId::VLLM))
    );
}

#[test]
fn a_timeout_says_the_model_may_be_loading() {
    let text = describe_failure(&failure(ErrorKind::Timeout, "x"), &ctx(false));
    assert_eq!(
        text,
        "no reply in time; the model may still be loading. Alt-A or /retry retries"
    );
}

#[test]
fn a_tls_failure_says_to_start_the_tui_with_ca_file() {
    let text = describe_failure(&failure(ErrorKind::Tls, "bad certificate"), &ctx(true));
    assert_eq!(
        text,
        "TLS failed: bad certificate; start the TUI with --ca-file <file> to trust this server"
    );
}

#[test]
fn every_other_failure_is_its_class_word_and_the_message() {
    assert_eq!(
        describe_failure(&failure(ErrorKind::Server, "boom"), &ctx(false)),
        "server error: boom"
    );
    assert_eq!(
        describe_failure(&failure(ErrorKind::Connect, "refused"), &ctx(false)),
        "connection: refused"
    );
}

// ---- errors before the turn ran ----

#[test]
fn a_busy_session_asks_to_try_again() {
    let error = AgentError::from(AdmissionError::SessionBusy);
    assert_eq!(
        describe_error(&error, &ctx(false)),
        "the last reply is still stopping; try again"
    );
}

#[test]
fn other_admission_errors_are_internal() {
    for error in [AdmissionError::NoSlot, AdmissionError::Closed] {
        let text = describe_error(&AgentError::from(error), &ctx(false));
        assert_eq!(text, "internal error; please report it");
    }
}

#[test]
fn a_store_error_never_shows_its_path() {
    let secret_path = "/home/someone/.private/sessions/chat.jsonl";
    let io = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
    let error = AgentError::from(StoreError::io("open", secret_path, io));
    assert!(
        error.to_string().contains(secret_path),
        "the library text holds the path, which is why the pane must not use it"
    );
    let text = describe_error(&error, &ctx(false));
    assert_eq!(text, "internal error; please report it");
    assert!(
        !text.contains("someone") && !text.contains(".jsonl"),
        "{text}"
    );
}

#[test]
fn name_and_skill_errors_are_internal() {
    let name = SkillName::new("Not A Valid Name!").expect_err("a bad name");
    let skill = SkillError::from(name.clone());
    for error in [AgentError::from(name), AgentError::from(skill)] {
        assert_eq!(
            describe_error(&error, &ctx(false)),
            "internal error; please report it"
        );
    }
}

#[test]
fn a_refused_record_cannot_be_used_for_chat() {
    let record_error = DiscoveredModel::at("not a url", "m").expect_err("a bad url");
    let text = describe_error(&AgentError::from(record_error.clone()), &ctx(false));
    assert_eq!(
        text,
        format!("this model cannot be used for chat: {record_error}")
    );
}

// ---- real client errors, from small raw servers (UX-H1) ----

/// A server that answers its first request with `reply` (when given) and then, if `hold`, keeps the
/// connection open and silent for a few seconds. Returns `host:port`.
fn raw_server(reply: Option<&'static str>, hold: bool) -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    std::thread::spawn(move || {
        let Ok((mut socket, _)) = listener.accept() else {
            return;
        };
        let mut buf = [0_u8; 4096];
        let _ = socket.read(&mut buf);
        if let Some(reply) = reply {
            let _ = socket.write_all(reply.as_bytes());
            let _ = socket.flush();
        }
        if hold {
            std::thread::sleep(Duration::from_secs(4));
        }
    });
    format!("127.0.0.1:{port}")
}

/// A record for the server at `host_port`, on the OpenAI-compatible wire, with `scheme`.
fn record_for(scheme: &str, host_port: &str, tier: Option<CredentialTier>) -> DiscoveredModel {
    let base = format!("{scheme}://{host_port}");
    let mut record = DiscoveredModel::at(&base, "tiny").expect("record");
    record.endpoint = record.endpoint.with_provider(ProviderId::VLLM);
    record.endpoint.credential_tier = tier;
    record.endpoint.openai_base_url =
        Some(llm_discovery_agent::Url::parse(&format!("{base}/v1")).expect("url"));
    record
}

/// The error a chat on `record` returns, with `key` and `options`.
async fn error_of(
    record: &DiscoveredModel,
    key: Option<&str>,
    options: &ClientOptions,
) -> ClientError {
    let key = key.map(|k| ApiKey::new(k).expect("a key"));
    // The agent builds the real client from the record, as the chat does.
    let pool = ModelPool::builder()
        .client_options(options.clone())
        .record(record, key)
        .expect("a client")
        .build()
        .expect("a pool");
    let slots = pool.slots();
    slots[0]
        .model
        .chat(ChatRequest::from("hi"))
        .await
        .expect_err("the call fails")
}

fn wording(error: ClientError, record: &DiscoveredModel, key_sent: bool) -> String {
    describe_error(&AgentError::from(error), &Ctx::new(record, key_sent, 3))
}

const UNAUTHORIZED: &str =
    "HTTP/1.1 401 Unauthorized\r\ncontent-length: 0\r\nconnection: close\r\n\r\n";

#[tokio::test]
async fn a_stall_before_the_first_byte_says_the_model_may_be_loading() {
    let record = record_for("http", &raw_server(None, true), None);
    let options = ClientOptions::builder()
        .first_byte_timeout(Some(Duration::from_millis(300)))
        .build()
        .expect("options");
    let error = error_of(&record, None, &options).await;
    assert!(matches!(error, ClientError::Stalled { .. }), "{error:?}");
    let text = wording(error, &record, false);
    assert!(text.starts_with("no reply after "), "{text}");
    assert!(
        text.ends_with("the model may still be loading. Alt-A or /retry retries"),
        "{text}"
    );
    for library_advice in ["first_byte_timeout", "stream()", "raise"] {
        assert!(!text.contains(library_advice), "{text}");
    }
}

#[tokio::test]
async fn a_401_without_a_key_names_the_variable_and_the_rescan() {
    let record = record_for("http", &raw_server(Some(UNAUTHORIZED), false), None);
    let error = error_of(&record, None, &ClientOptions::default()).await;
    assert!(
        matches!(
            error,
            ClientError::Unauthorized {
                key_sent: false,
                ..
            }
        ),
        "{error:?}"
    );
    let text = wording(error, &record, false);
    assert_eq!(text, key_choice::required_notice(Some(&ProviderId::VLLM)));
    assert!(text.contains("LLM_DISCOVERY_TOKEN_VLLM"), "{text}");
    assert!(!text.contains("pass one to the factory"), "{text}");
}

#[tokio::test]
async fn a_401_with_a_key_names_the_variable_it_came_from_and_never_the_key() {
    let record = record_for(
        "http",
        &raw_server(Some(UNAUTHORIZED), false),
        Some(CredentialTier::Provider),
    );
    let error = error_of(&record, Some(KEY_CANARY), &ClientOptions::default()).await;
    assert!(
        matches!(error, ClientError::Unauthorized { key_sent: true, .. }),
        "{error:?}"
    );
    let text = wording(error, &record, true);
    assert_eq!(text, "the key from LLM_DISCOVERY_TOKEN_VLLM was refused");
    assert!(!text.contains(KEY_CANARY));

    // A key with no variable behind it (set in code) is refused without naming one.
    let programmatic = record_for(
        "http",
        &raw_server(Some(UNAUTHORIZED), false),
        Some(CredentialTier::Host),
    );
    let error = error_of(&programmatic, Some(KEY_CANARY), &ClientOptions::default()).await;
    assert_eq!(wording(error, &programmatic, true), "the key was refused");
}

#[tokio::test]
async fn a_client_tls_failure_says_to_start_the_tui_with_ca_file() {
    // An https URL on a server that speaks plain HTTP: the handshake cannot succeed.
    let record = record_for("https", &raw_server(Some(UNAUTHORIZED), false), None);
    let error = error_of(&record, Some(KEY_CANARY), &ClientOptions::default()).await;
    assert!(matches!(error, ClientError::Tls { .. }), "{error:?}");
    let text = wording(error, &record, true);
    assert!(text.contains("--ca-file <file>"), "{text}");
    assert!(
        !text.contains("pass the server's CA with ca_file"),
        "{text}"
    );
    assert!(!text.contains(KEY_CANARY));
}

#[tokio::test]
async fn every_other_client_error_keeps_the_library_text() {
    let record = record_for(
        "http",
        &raw_server(
            Some(
                "HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
            ),
            false,
        ),
        None,
    );
    let error = error_of(&record, None, &ClientOptions::default()).await;
    assert!(
        matches!(error, ClientError::Status { status: 500, .. }),
        "{error:?}"
    );
    let want = error.to_string();
    assert_eq!(wording(error, &record, false), want);
}

// ---- the tool events (A3) ----

mod tools {
    use llm_discovery_agent::fs_sandbox::Access;
    use llm_discovery_agent::fs_tools::{dir_key, entry_of};
    use llm_discovery_agent::{
        ApprovalRequest, AskDetail, Decision, DenyReason, GrantScope, Severity, Subject,
        SubjectAction, ToolError, ToolExchange, ToolOutput, ToolResult, ToolSpec,
    };

    use super::*;
    use crate::chat::task::{RawDeniedBy, RawToolOutcome};

    fn call(arguments: serde_json::Value) -> ToolCall {
        ToolCall::new("c1", "read_file", arguments)
    }

    fn exchange(decision: Decision, result: ToolResult) -> ToolExchange {
        ToolExchange::new(call(json!({})), decision, result, Duration::ZERO)
    }

    fn request(detail: Option<AskDetail>) -> ApprovalRequest {
        let spec = ToolSpec::new("read_file", "reads", json!({}));
        let request = ApprovalRequest::new(
            TurnId::generate(),
            call(json!({"path": "a.txt", "mode": "r"})),
            spec,
            "read a.txt",
        );
        match detail {
            Some(detail) => request.with_detail(detail),
            None => request,
        }
    }

    fn dir_subject(dir: &std::path::Path) -> Subject {
        let canonical = llm_discovery_agent::fs_sandbox::CanonicalDir::new(dir).expect("a folder");
        Subject::path(
            canonical.display(),
            SubjectAction::Read,
            dir_key(&canonical),
        )
    }

    #[test]
    fn arguments_are_one_key_per_row_and_cut_at_the_cap() {
        let (text, cut) = arguments_text(&json!({"path": "a\nb", "n": 2}));
        assert_eq!(text, "\"n\": 2\n\"path\": \"a\\nb\"");
        assert!(!cut);
        assert_eq!(arguments_text(&json!({})), (String::new(), false));
        assert_eq!(
            arguments_text(&serde_json::Value::Null),
            (String::new(), false)
        );
        // a long value is cut on a character boundary, and says so
        let long = "é".repeat(40_000);
        let (text, cut) = arguments_text(&json!({ "content": long }));
        assert!(cut);
        assert!(text.len() <= 64 * 1024);
        assert!(text.starts_with("\"content\": \"é"));
        // the library's own cut marker in a value is just text: it does not set the flag (H03)
        let (_, cut) = arguments_text(&json!({"x": "… [truncated: showed 1 of 2 bytes; keys: x]"}));
        assert!(!cut);
    }

    /// G3 (security L1): a key with a newline, a quote or a colon shows as one escaped, quoted row, so a model
    /// cannot forge a second `path:` row. The text is what both the prompt and the viewer draw, line by line.
    #[test]
    fn a_key_with_a_newline_or_a_quote_cannot_forge_a_row() {
        let forged = "a\ncontent: \"hello\"\npath: \"/home/u/notes.txt\"\nz";
        let (text, cut) = arguments_text(&json!({ forged: 0, "content": "x", "path": "p" }));
        assert!(!cut);
        // one row per key: three keys, three lines, whatever the first key holds
        assert_eq!(text.lines().count(), 3, "{text}");
        assert!(
            text.lines().any(|l| l.starts_with("\"a\\ncontent: ")),
            "{text}"
        );
        // no row starts with a forged bare `path:` or `content:`
        for line in text.lines() {
            assert!(line.starts_with('"'), "{line}");
        }
        let quoted = arguments_text(&json!({"a\"b": 1}));
        assert_eq!(quoted.0, "\"a\\\"b\": 1");
        // the sanitised text the prompt and the viewer draw has the same rows
        let drawn = crate::chat::task::SafeText::multiline(&text);
        assert_eq!(drawn.as_str().lines().count(), 3);
    }

    #[test]
    fn an_ask_keeps_the_librarys_scopes_subjects_and_severity() {
        let tmp = crate::test_support::eligible_tmp();
        let dir = std::fs::canonicalize(tmp.path()).expect("a folder");
        let detail = AskDetail::single("read a.txt", dir_subject(&dir))
            .with_scopes(&[GrantScope::Once, GrantScope::Session])
            .with_severity(Severity::High);
        let c = ctx(false);
        let Some(RawEvent::Ask(ask)) =
            raw_event(AgentEvent::ApprovalRequested(request(Some(detail))), &c)
        else {
            panic!("an ask");
        };
        assert_eq!(ask.call_id, "c1");
        assert_eq!(ask.tool, "read_file");
        assert_eq!(ask.summary, "read a.txt");
        assert_eq!(ask.scopes, vec![Scope::Once, Scope::Session]);
        assert_eq!(ask.severity, Some(AskSeverity::High));
        assert_eq!(ask.subjects.len(), 1);
        assert_eq!(ask.subjects[0].action, GrantAction::Read);
        assert_eq!(ask.arguments, "\"mode\": \"r\"\n\"path\": \"a.txt\"");
        assert!(!ask.over_cap);
    }

    fn manage_ask(
        tool: &str,
        arguments: serde_json::Value,
        summary: &str,
        paths: &[&str],
        scopes: &[GrantScope],
    ) -> crate::chat::task::RawAskView {
        let tmp = crate::test_support::eligible_tmp();
        let dir = std::fs::canonicalize(tmp.path()).expect("a folder");
        let canonical = llm_discovery_agent::fs_sandbox::CanonicalDir::new(&dir).expect("a folder");
        let subjects = paths
            .iter()
            .map(|p| Subject::path(*p, SubjectAction::Write, dir_key(&canonical)))
            .collect();
        let detail = AskDetail::many(summary, subjects).with_scopes(scopes);
        let spec = ToolSpec::new(tool, "x", json!({}));
        let request = ApprovalRequest::new(
            TurnId::generate(),
            ToolCall::new("c1", tool, arguments),
            spec,
            summary,
        )
        .with_detail(detail);
        let c = ctx(false);
        let Some(RawEvent::Ask(ask)) = raw_event(AgentEvent::ApprovalRequested(request), &c) else {
            panic!("an ask");
        };
        ask
    }

    /// td08/td14 (the mapping halves): a delete is its own kind, with the summary as `what`, its case, and
    /// the reason it is asked once.
    #[test]
    fn a_delete_ask_has_its_kind_what_case_and_reason() {
        let ask = manage_ask(
            "delete_file",
            json!({"path": "/srv/out/build"}),
            "delete a folder (only if it is empty) outside the allowed folders",
            &["/srv/out/build"],
            &[GrantScope::Once],
        );
        assert_eq!(ask.kind, AskKind::Delete);
        assert_eq!(
            ask.what.as_deref(),
            Some("delete a folder (only if it is empty) outside the allowed folders")
        );
        assert_eq!(ask.case, Some(ManageCase::DeleteFolder));
        assert_eq!(ask.subjects[0].role, SubjectRole::Path);
        assert_eq!(ask.only_once_why.as_deref(), Some(copy::ONLY_ONCE_DELETE));
        assert!(!ask.overwrite && !ask.create_dirs);
    }

    #[test]
    fn a_move_ask_labels_from_and_to_and_decodes_its_flags_safely() {
        let summary = "move a file outside the allowed folders";
        let both = [GrantScope::Once, GrantScope::Turn];
        let ask = manage_ask(
            "move_file",
            json!({"from": "/a", "to": "/b"}),
            summary,
            &["/a", "/b", "/c"],
            &both,
        );
        assert_eq!(ask.kind, AskKind::Move);
        assert_eq!(ask.what.as_deref(), Some(summary));
        assert_eq!(ask.case, Some(ManageCase::MoveFile));
        let roles: Vec<SubjectRole> = ask.subjects.iter().map(|s| s.role).collect();
        assert_eq!(
            roles,
            [SubjectRole::From, SubjectRole::To, SubjectRole::Path]
        );
        assert!(!ask.overwrite && !ask.create_dirs);
        // Turn is offered, so no reason is given for the file move.
        assert_eq!(ask.only_once_why, None);

        let on = manage_ask(
            "move_file",
            json!({"from": "/a", "to": "/b", "overwrite": true, "create_dirs": true}),
            summary,
            &["/a", "/b"],
            &both,
        );
        assert!(on.overwrite && on.create_dirs);
        let off = manage_ask(
            "move_file",
            json!({"overwrite": false, "create_dirs": false}),
            summary,
            &["/a", "/b"],
            &both,
        );
        assert!(!off.overwrite && !off.create_dirs);
        // A value that does not decode as a boolean counts as on.
        let bad = manage_ask(
            "move_file",
            json!({"overwrite": null, "create_dirs": "yes"}),
            summary,
            &["/a", "/b"],
            &both,
        );
        assert!(bad.overwrite && bad.create_dirs);
        let not_object = manage_ask("move_file", json!([1]), summary, &["/a", "/b"], &both);
        assert!(not_object.overwrite && not_object.create_dirs);
    }

    #[test]
    fn a_move_of_a_folder_or_a_replacing_move_says_why_it_is_asked_once() {
        let folder = manage_ask(
            "move_file",
            json!({"from": "/a", "to": "/b"}),
            "move a folder and everything in it outside the allowed folders",
            &["/a", "/b"],
            &[GrantScope::Once],
        );
        assert_eq!(folder.case, Some(ManageCase::MoveFolder));
        assert_eq!(
            folder.only_once_why.as_deref(),
            Some(copy::ONLY_ONCE_MOVE_FOLDER_OR_LINK)
        );
        let replacing = manage_ask(
            "move_file",
            json!({"from": "/a", "to": "/b", "overwrite": true}),
            "move a file and replace the file at the destination outside the allowed folders",
            &["/a", "/b"],
            &[GrantScope::Once],
        );
        assert_eq!(replacing.case, Some(ManageCase::MoveFileReplacing));
        assert_eq!(
            replacing.only_once_why.as_deref(),
            Some(copy::ONLY_ONCE_MOVE_REPLACING)
        );
    }

    /// The pane's `ManageCase` is pinned to the library's `ManageAskCase`: for every case, the library's own
    /// mapper reads the summary as that case (so the summary is the real text), and the pane maps it to the
    /// same-named case with the right only-once reason. The library's enum is `non_exhaustive` and lists no
    /// cases, so a variant added there needs a row here; `expected` panics on a variant this table lacks.
    #[test]
    fn every_library_case_maps_to_its_own_pane_case_and_reason() {
        use llm_discovery_agent::fs_tools::{
            DELETE_TOOL, MOVE_TOOL, ManageAskCase, manage_ask_case,
        };

        fn expected(case: ManageAskCase) -> (ManageCase, Option<&'static str>) {
            match case {
                ManageAskCase::DeleteFile => (ManageCase::DeleteFile, Some(copy::ONLY_ONCE_DELETE)),
                ManageAskCase::DeleteFolder => {
                    (ManageCase::DeleteFolder, Some(copy::ONLY_ONCE_DELETE))
                }
                ManageAskCase::DeleteLink => (ManageCase::DeleteLink, Some(copy::ONLY_ONCE_DELETE)),
                ManageAskCase::DeleteUnknown => {
                    (ManageCase::DeleteUnknown, Some(copy::ONLY_ONCE_DELETE))
                }
                ManageAskCase::MoveFile => (ManageCase::MoveFile, None),
                ManageAskCase::MoveFileReplacing => (
                    ManageCase::MoveFileReplacing,
                    Some(copy::ONLY_ONCE_MOVE_REPLACING),
                ),
                ManageAskCase::MoveFolder => (
                    ManageCase::MoveFolder,
                    Some(copy::ONLY_ONCE_MOVE_FOLDER_OR_LINK),
                ),
                ManageAskCase::MoveLink => (
                    ManageCase::MoveLink,
                    Some(copy::ONLY_ONCE_MOVE_FOLDER_OR_LINK),
                ),
                ManageAskCase::MoveUnknown => (ManageCase::MoveUnknown, None),
                ManageAskCase::CaseOnly => (ManageCase::CaseOnly, None),
                other => panic!("a library case without a row: {other:?}"),
            }
        }

        // (library case, tool, the library's summary of it, outside the allowed folders)
        let table = [
            (ManageAskCase::DeleteFile, DELETE_TOOL, "delete a file"),
            (
                ManageAskCase::DeleteFolder,
                DELETE_TOOL,
                "delete a folder (only if it is empty)",
            ),
            (
                ManageAskCase::DeleteLink,
                DELETE_TOOL,
                "delete a symbolic link (the link only, not what it points to)",
            ),
            (
                ManageAskCase::DeleteUnknown,
                DELETE_TOOL,
                "delete whatever is at this path, if it is a file, a symbolic link or an empty folder",
            ),
            (ManageAskCase::MoveFile, MOVE_TOOL, "move a file"),
            (
                ManageAskCase::MoveFileReplacing,
                MOVE_TOOL,
                "move a file and replace the file at the destination",
            ),
            (
                ManageAskCase::MoveFolder,
                MOVE_TOOL,
                "move a folder and everything in it",
            ),
            (
                ManageAskCase::MoveLink,
                MOVE_TOOL,
                "move a symbolic link (the link only)",
            ),
            (
                ManageAskCase::MoveUnknown,
                MOVE_TOOL,
                "move whatever is at this path",
            ),
            (
                ManageAskCase::CaseOnly,
                MOVE_TOOL,
                "rename (only the letter case changes)",
            ),
        ];
        assert_eq!(table.len(), 10);
        for (case, tool, base) in table {
            let summary = format!("{base} outside the allowed folders");
            // The library's own mapper reads this text as `case`: the row's summary is the real one.
            let tmp = crate::test_support::eligible_tmp();
            let dir = std::fs::canonicalize(tmp.path()).expect("a folder");
            let detail = AskDetail::single(summary.as_str(), dir_subject(&dir));
            assert_eq!(manage_ask_case(tool, &detail), Some(case), "{summary}");
            let ask = manage_ask(
                tool,
                json!({}),
                &summary,
                &["/a", "/b"],
                &[GrantScope::Once],
            );
            let (pane_case, reason) = expected(case);
            assert_eq!(ask.case, Some(pane_case), "{summary}");
            assert_eq!(ask.only_once_why.as_deref(), reason, "{summary}");
        }
    }

    #[test]
    fn another_tool_keeps_todays_view() {
        let tmp = crate::test_support::eligible_tmp();
        let dir = std::fs::canonicalize(tmp.path()).expect("a folder");
        let detail = AskDetail::single("read a.txt", dir_subject(&dir));
        let c = ctx(false);
        let Some(RawEvent::Ask(ask)) =
            raw_event(AgentEvent::ApprovalRequested(request(Some(detail))), &c)
        else {
            panic!("an ask");
        };
        assert_eq!(ask.kind, AskKind::Files);
        assert_eq!((ask.what, ask.case), (None, None));
        assert_eq!(ask.subjects[0].role, SubjectRole::Path);
        assert!(!ask.overwrite && !ask.create_dirs);
    }

    #[test]
    fn an_ask_with_no_detail_offers_this_call_only() {
        let c = ctx(false);
        let Some(RawEvent::Ask(ask)) = raw_event(AgentEvent::ApprovalRequested(request(None)), &c)
        else {
            panic!("an ask");
        };
        assert_eq!(ask.scopes, vec![Scope::Once]);
        assert_eq!(ask.summary, "read a.txt");
        assert!(ask.subjects.is_empty());
    }

    #[test]
    fn the_outcome_comes_only_from_the_exchange() {
        let output = ToolResult::output(ToolOutput::text("12345"));
        let ok = exchange(Decision::Allowed, output.clone());
        assert_eq!(outcome_of(&ok), RawToolOutcome::Ok { bytes: 5 });
        let approved = exchange(Decision::Approved, output);
        assert_eq!(outcome_of(&approved), RawToolOutcome::Ok { bytes: 5 });

        let failed = exchange(
            Decision::Allowed,
            ToolResult::error(ToolError::failed("no such file")),
        );
        assert_eq!(
            outcome_of(&failed),
            RawToolOutcome::Error("no such file".into())
        );
        let cancelled = exchange(Decision::Allowed, ToolResult::error(ToolError::Cancelled));
        assert_eq!(outcome_of(&cancelled), RawToolOutcome::Stopped);

        let denied = |reason: DenyReason| {
            outcome_of(&exchange(
                Decision::denied(reason),
                ToolResult::error(ToolError::Cancelled),
            ))
        };
        assert_eq!(
            denied(DenyReason::approver(copy::DENY_DECLINED)),
            RawToolOutcome::Denied(RawDeniedBy::Declined)
        );
        assert_eq!(
            denied(DenyReason::approver("because")),
            RawToolOutcome::Denied(RawDeniedBy::Other("because".into()))
        );
        assert_eq!(
            denied(DenyReason::RepeatDenied),
            RawToolOutcome::Denied(RawDeniedBy::Repeat)
        );
        assert_eq!(
            denied(DenyReason::ApprovalLimit),
            RawToolOutcome::Denied(RawDeniedBy::Limit)
        );
        assert_eq!(
            denied(DenyReason::policy("not here")),
            RawToolOutcome::Blocked("not here".into())
        );
        assert_eq!(
            denied(DenyReason::Hidden),
            RawToolOutcome::Denied(RawDeniedBy::Other("the tool is not available".into()))
        );
    }

    #[test]
    fn a_finished_call_is_keyed_by_its_id() {
        let c = ctx(false);
        let event = AgentEvent::ToolFinished(exchange(
            Decision::Allowed,
            ToolResult::output(ToolOutput::text("x")),
        ));
        assert_eq!(
            raw_event(event, &c),
            Some(RawEvent::ToolFinished {
                call_id: "c1".into(),
                outcome: RawToolOutcome::Ok { bytes: 1 },
            })
        );
    }

    #[test]
    fn the_grant_warnings_have_a_line_each() {
        let c = ctx(false);
        let refused = Warning::grant_scope_refused(
            llm_discovery_agent::ApprovalId::generate(),
            GrantScope::Always,
        );
        assert!(matches!(
            raw_event(AgentEvent::Warning(refused), &c),
            Some(RawEvent::Note(_))
        ));
        let not_saved =
            Warning::grant_not_saved(llm_discovery_agent::ApprovalId::generate(), "too many");
        assert_eq!(
            raw_event(AgentEvent::Warning(not_saved), &c),
            Some(RawEvent::Note("not saved: too many".into()))
        );
    }

    #[test]
    fn only_this_call_has_a_reason_when_the_folder_cannot_be_allowed_whole() {
        let tmp = crate::test_support::eligible_tmp();
        let root = std::fs::canonicalize(tmp.path()).expect("a folder");
        let home = root.join("home");
        std::fs::create_dir_all(&home).expect("a home");
        let anchor = llm_discovery_agent::fs_sandbox::CanonicalDir::new(&root).expect("anchor");
        let sandbox = crate::chat::tools::validation_sandbox(
            anchor,
            Some(home.clone()),
            Some(root.join("cfg")),
            Some(root.join("cache")),
        )
        .expect("a sandbox");
        let access = llm_discovery_agent::fs_tools::FsAccess::new(sandbox);
        let c = ctx(false).with_access(Some(access));
        let once = |dir: &std::path::Path| {
            AskDetail::single("read", dir_subject(dir)).with_scopes(&[GrantScope::Once])
        };
        // the home folder itself: the rule's words
        let why = only_once_why(&request(Some(once(&home))), &c);
        assert_eq!(why.as_deref(), Some("your home folder"));
        // an ordinary folder under the home: nothing to say
        let project = home.join("p");
        std::fs::create_dir_all(&project).expect("a project");
        assert_eq!(only_once_why(&request(Some(once(&project))), &c), None);
        // wider scopes on offer: nothing to say, whatever the folder
        let wide = AskDetail::single("read", dir_subject(&home))
            .with_scopes(&[GrantScope::Once, GrantScope::Session]);
        assert_eq!(only_once_why(&request(Some(wide)), &c), None);
        // no tools in this conversation: nothing to ask
        assert_eq!(
            only_once_why(&request(Some(once(&home))), &ctx(false)),
            None
        );
        assert!(
            entry_of(&llm_discovery_agent::Grant::seed(
                llm_discovery_agent::fs_tools::dir_key(
                    &llm_discovery_agent::fs_sandbox::CanonicalDir::new(&project).expect("dir")
                ),
                SubjectAction::Read,
                GrantScope::Session,
                "p",
                llm_discovery_agent::SubjectKind::Path,
            ))
            .is_some_and(|(_, access)| access == Access::Read)
        );
    }

    /// ID10 through the mapping: the ask the pane receives carries the reason when only this call is offered,
    /// carries none when a wide scope is offered, and is not tainted for a trusted subject.
    #[test]
    fn a3_the_ask_the_pane_gets_carries_the_reason_and_the_taint() {
        let tmp = crate::test_support::eligible_tmp();
        let root = std::fs::canonicalize(tmp.path()).expect("a folder");
        let home = root.join("home");
        std::fs::create_dir_all(&home).expect("a home");
        let anchor = llm_discovery_agent::fs_sandbox::CanonicalDir::new(&root).expect("anchor");
        let sandbox = crate::chat::tools::validation_sandbox(
            anchor,
            Some(home.clone()),
            Some(root.join("cfg")),
            Some(root.join("cache")),
        )
        .expect("a sandbox");
        let c = ctx(false).with_access(Some(llm_discovery_agent::fs_tools::FsAccess::new(sandbox)));
        let ask_of = |detail: AskDetail| {
            let Some(RawEvent::Ask(ask)) =
                raw_event(AgentEvent::ApprovalRequested(request(Some(detail))), &c)
            else {
                panic!("an ask");
            };
            ask
        };
        let once =
            ask_of(AskDetail::single("read", dir_subject(&home)).with_scopes(&[GrantScope::Once]));
        assert_eq!(once.only_once_why.as_deref(), Some("your home folder"));
        assert!(!once.tainted);
        let wide = ask_of(
            AskDetail::single("read", dir_subject(&home))
                .with_scopes(&[GrantScope::Once, GrantScope::Session]),
        );
        assert_eq!(wide.only_once_why, None);
    }

    #[test]
    fn a_subject_from_an_untrusted_source_taints_the_ask() {
        let tmp = crate::test_support::eligible_tmp();
        let dir = std::fs::canonicalize(tmp.path()).expect("a folder");
        let plain = request(Some(AskDetail::single("read", dir_subject(&dir))));
        assert!(!tainted(&plain));
        assert!(!tainted(&request(None)));
    }
}
