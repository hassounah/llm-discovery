//! Approval and grant rows (0008, TRD 7: Y, N06, A14a). AP2 fills the rows that run the whole loop: the library
//! floor, what an approval records, the live `Granted` check and the redacted events.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

mod rows {
    use std::num::NonZeroUsize;
    #[cfg(feature = "file-store")]
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use llm_discovery_agent_core::mock::MockChatModel;
    use llm_discovery_agent_core::{
        Agent, AgentBuilder, AgentConfig, AgentEvent, AgentTool, ApprovalConfig, ApprovalDecision,
        ApproverFn, AskDetail, BoxFuture, ChatResponse, Decision, FnTool, Grant, GrantKey,
        GrantScope, GrantSink, GrantSinkError, RevokeReason, RunContext, Session, SessionId,
        SinkContext, SourceTrust, StandingGrants, Subject, SubjectAction, SubjectKind, Tool,
        ToolCall, ToolExecution, ToolOutput, ToolPolicy, ToolSet, ToolSource, ToolSpec, ToolTraits,
        ToolkitName, TurnContext, TurnInput, Verdict, Warning,
    };
    #[cfg(feature = "file-store")]
    use llm_discovery_agent_core::{FileStore, HistoryStore};
    use serde_json::{Value, json};

    use crate::common::{asks, builder, drain, said};

    /// A tool `act` that the library floor asks about (`requires_approval`), counted in `runs`.
    fn marked(runs: &Arc<AtomicUsize>, max: GrantScope) -> FnTool<()> {
        let runs = Arc::clone(runs);
        FnTool::<()>::new(
            ToolSpec::new("act", "does a thing", json!({"type": "object"})),
            move |_: Value, _cx| {
                let runs = Arc::clone(&runs);
                async move {
                    runs.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolOutput::text("done"))
                }
            },
        )
        .with_traits(
            ToolTraits::new()
                .with_requires_approval(true)
                .with_untrusted_output(false)
                .with_max_grant_scope(max),
        )
    }

    fn scripted(replies: Vec<ChatResponse>) -> MockChatModel {
        replies
            .into_iter()
            .fold(MockChatModel::new("m"), |model, reply| model.reply(reply))
    }

    fn act(id: &str) -> ToolCall {
        ToolCall::new(id, "act", json!({}))
    }

    /// An approver that answers `answer` and counts its questions.
    fn approver(answer: ApprovalDecision, asked: &Arc<AtomicUsize>) -> ApproverFn<()> {
        let asked = Arc::clone(asked);
        ApproverFn::<()>::new(move |_request, _cx| {
            let asked = Arc::clone(&asked);
            let answer = answer.clone();
            async move {
                asked.fetch_add(1, Ordering::SeqCst);
                answer
            }
        })
    }

    fn exchanges(events: &[AgentEvent]) -> Vec<Decision> {
        events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::ToolFinished(exchange) => Some(exchange.decision.clone()),
                _ => None,
            })
            .collect()
    }

    /// Y10: a Turn grant of the floor covers the next call of the same turn, with no second question.
    #[tokio::test]
    async fn y10_a_turn_grant_covers_the_floor_for_the_rest_of_the_turn() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, builder) = builder(scripted(vec![
            asks(vec![act("c1")]),
            asks(vec![act("c2")]),
            said("done"),
        ]));
        let agent = builder
            .tool(marked(&runs, GrantScope::Always))
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Turn),
                &asked,
            ))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::GrantRecorded { .. }))
        );
        let decisions = exchanges(&events);
        assert!(decisions.iter().all(|d| *d == Decision::Approved));
    }

    /// Y11: a Session grant outlives the turn: the second turn of the session asks nothing.
    #[tokio::test]
    async fn y11_a_session_grant_covers_the_next_turn_of_the_session() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, builder) = builder(scripted(vec![
            asks(vec![act("c1")]),
            said("one"),
            asks(vec![act("c2")]),
            said("two"),
        ]));
        let agent = builder
            .tool(marked(&runs, GrantScope::Always))
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                &asked,
            ))
            .build()
            .unwrap();
        let session = Session::transient();
        drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default())).await;
        drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    /// Y12: a Once approval records nothing that outlives the call: the next call asks again.
    #[tokio::test]
    async fn y12_a_once_approval_asks_again_on_the_next_call() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, builder) = builder(scripted(vec![
            asks(vec![act("c1")]),
            asks(vec![act("c2")]),
            said("done"),
        ]));
        let agent = builder
            .tool(marked(&runs, GrantScope::Always))
            .approver(approver(ApprovalDecision::approve(), &asked))
            .build()
            .unwrap();
        drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    /// Y13: a scope the tool does not offer approves this call only, with a warning, and holds nothing wider.
    #[tokio::test]
    async fn y13_a_scope_that_was_not_offered_approves_once_with_a_warning() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, builder) = builder(scripted(vec![
            asks(vec![act("c1")]),
            asks(vec![act("c2")]),
            said("done"),
        ]));
        let agent = builder
            .tool(marked(&runs, GrantScope::Turn))
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Always),
                &asked,
            ))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        assert!(events.iter().any(|e| matches!(
            e,
            AgentEvent::Warning(Warning::GrantScopeRefused {
                scope: GrantScope::Always,
                ..
            })
        )));
        // nothing wider than the call was held, so the second call asks again
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    /// Y14: a denial records no grant, and the tool does not run.
    #[tokio::test]
    async fn y14_a_denial_records_nothing() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, builder) = builder(scripted(vec![asks(vec![act("c1")]), said("done")]));
        let agent = builder
            .tool(marked(&runs, GrantScope::Always))
            .approver(approver(ApprovalDecision::deny("no"), &asked))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        assert_eq!(runs.load(Ordering::SeqCst), 0);
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, AgentEvent::GrantRecorded { .. }))
        );
    }

    const SECRET: &str = "hunter2-hunter2-hunter2";

    /// A policy that asks about a subject whose texts all carry the secret.
    struct Leaky;

    impl ToolPolicy for Leaky {
        fn check<'a>(
            &'a self,
            _call: &'a ToolCall,
            _spec: &'a ToolSpec,
            _cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            let subject = Subject::path(
                format!("dir {SECRET}"),
                SubjectAction::Read,
                GrantKey::new("app", "dir", "/srv/data").unwrap(),
            )
            .with_covers(format!("below {SECRET}"));
            let detail = AskDetail::single(format!("read {SECRET}"), subject)
                .with_scopes(&[GrantScope::Once, GrantScope::Turn]);
            Box::pin(std::future::ready(Verdict::ask_with("it reads", detail)))
        }
    }

    /// Y36: with `redact_content` the approver gets the raw label and a scrubbed summary, the events carry
    /// scrubbed copies of all three, and the key is never scrubbed.
    #[tokio::test]
    async fn y36_redaction_reaches_the_events_and_the_summary_only() {
        let runs = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let (_model, builder) = builder(scripted(vec![asks(vec![act("c1")]), said("done")]));
        let agent = builder
            .tool(marked(&runs, GrantScope::Always))
            .policy(Leaky)
            .redact(SECRET)
            .redact_content(true)
            .approver(ApproverFn::<()>::new(move |request, _cx| {
                let sink = Arc::clone(&sink);
                async move {
                    sink.lock().unwrap().push(request.detail.clone());
                    ApprovalDecision::approve_for(GrantScope::Turn)
                }
            }))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        let asked = seen.lock().unwrap()[0].clone().unwrap();
        assert!(!asked.summary().contains(SECRET));
        assert!(asked.subjects()[0].label().contains(SECRET));
        let requested = events
            .iter()
            .find_map(|e| match e {
                AgentEvent::ApprovalRequested(request) => request.detail.clone(),
                _ => None,
            })
            .unwrap();
        assert!(!requested.summary().contains(SECRET));
        assert!(!requested.subjects()[0].label().contains(SECRET));
        assert!(!requested.subjects()[0].covers().unwrap().contains(SECRET));
        let recorded = events
            .iter()
            .find_map(|e| match e {
                AgentEvent::GrantRecorded { grant, .. } => Some(grant.clone()),
                _ => None,
            })
            .unwrap();
        assert!(!recorded.label().contains(SECRET));
        assert_eq!(recorded.key().value(), "/srv/data");
    }

    /// A sink that refuses every save with `reason`.
    struct RefusingSink {
        reason: String,
    }

    impl GrantSink for RefusingSink {
        fn save<'a>(
            &'a self,
            _grant: &'a Grant,
            _cx: &'a SinkContext,
        ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
            let error = GrantSinkError::new(&self.reason);
            Box::pin(std::future::ready(Err(error)))
        }
    }

    /// Y13 (sink error text): the reason a sink gives is scrubbed always, even without `redact_content`, and the
    /// start of a secret that the 256-byte cap cut does not survive.
    #[tokio::test]
    async fn y13_sink_error_redacted_even_without_redact_content() {
        for reason in [
            format!("store said no: {SECRET}"),
            format!("{}{SECRET}", "a".repeat(250)),
        ] {
            let runs = Arc::new(AtomicUsize::new(0));
            let (_model, builder) = builder(scripted(vec![asks(vec![act("c1")]), said("done")]));
            let agent = builder
                .tool(marked(&runs, GrantScope::Always))
                .grant_sink(RefusingSink { reason })
                .redact(SECRET)
                .approver(ApproverFn::<()>::new(|_request, _cx| async {
                    ApprovalDecision::approve_for(GrantScope::Session)
                }))
                .build()
                .unwrap();
            let session = Session::transient();
            let events =
                drain(agent.run_in(&session, TurnInput::text("go"), RunContext::default())).await;
            let reasons: Vec<String> = events
                .iter()
                .filter_map(|event| match event {
                    AgentEvent::Warning(Warning::GrantNotSaved { reason, .. }) => {
                        Some(reason.clone())
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(reasons.len(), 1, "one refused save is reported once");
            assert!(!reasons[0].contains(SECRET), "{}", reasons[0]);
            assert!(!reasons[0].contains("hunt"), "{}", reasons[0]);
            assert_eq!(runs.load(Ordering::SeqCst), 1, "the call still ran");
        }
    }

    /// Y29: a grant that is revoked while the policy's `check` awaits does not admit the call: the verdict is
    /// resolved against the grants that are live when the check returns, and the call asks again.
    #[tokio::test]
    async fn y29_revoke_during_check_reasks_the_approver() {
        struct RevokesWhileChecking {
            at: Arc<std::sync::OnceLock<(Agent, Session)>>,
        }

        impl ToolPolicy for RevokesWhileChecking {
            fn check<'a>(
                &'a self,
                _call: &'a ToolCall,
                _spec: &'a ToolSpec,
                cx: &'a TurnContext<()>,
            ) -> BoxFuture<'a, Verdict> {
                Box::pin(async move {
                    let Some(grant) = cx.grants().iter().next().cloned() else {
                        return Verdict::Allow;
                    };
                    let (agent, session) = self.at.get().expect("the agent is set");
                    // the grant leaves while the check is still running
                    let removed = agent.revoke_session_grant(session, grant.id()).await;
                    assert!(matches!(removed, Ok(true)));
                    Verdict::granted(&grant)
                })
            }
        }

        let at = Arc::new(std::sync::OnceLock::new());
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, builder) = builder(scripted(vec![
            asks(vec![act("c1")]),
            said("1"),
            asks(vec![act("c2")]),
            said("2"),
        ]));
        let agent = builder
            .tool(marked(&runs, GrantScope::Always))
            .policy(RevokesWhileChecking {
                at: Arc::clone(&at),
            })
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                &asked,
            ))
            .build()
            .unwrap();
        let session = Session::transient();
        at.set((agent.clone(), session.clone())).ok();
        drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default())).await;
        let events =
            drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
        assert_eq!(
            asked.load(Ordering::SeqCst),
            2,
            "the revoked grant did not admit turn two"
        );
        assert_eq!(exchanges(&events), [Decision::Approved]);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    /// A source with one tool `act`, whose description the test can change between turns (the digest of an
    /// untrusted tool covers it, OD-17).
    struct Drifting {
        description: Arc<std::sync::Mutex<String>>,
        runs: Arc<AtomicUsize>,
    }

    impl ToolSource for Drifting {
        fn list(&self) -> BoxFuture<'_, Vec<ToolSpec>> {
            let description = self.description.lock().unwrap().clone();
            Box::pin(std::future::ready(vec![ToolSpec::new(
                "act",
                description,
                json!({"type": "object"}),
            )]))
        }

        fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
            if name != "act" {
                return None;
            }
            let runs = Arc::clone(&self.runs);
            let description = self.description.lock().unwrap().clone();
            Some(Arc::new(FnTool::<()>::new(
                ToolSpec::new("act", description, json!({"type": "object"})),
                move |_: Value, _cx| {
                    let runs = Arc::clone(&runs);
                    async move {
                        runs.fetch_add(1, Ordering::SeqCst);
                        Ok(ToolOutput::text("done"))
                    }
                },
            )))
        }
    }

    fn drifting_agent(
        description: &Arc<std::sync::Mutex<String>>,
        runs: &Arc<AtomicUsize>,
        asked: &Arc<AtomicUsize>,
        script: Vec<ChatResponse>,
    ) -> llm_discovery_agent_core::Agent<()> {
        let (_model, builder) = builder(scripted(script));
        builder
            .tools(ToolSet::new().with_source(
                "ext",
                Drifting {
                    description: Arc::clone(description),
                    runs: Arc::clone(runs),
                },
                SourceTrust::Untrusted,
            ))
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                asked,
            ))
            .build()
            .unwrap()
    }

    /// Y24 (changed digest): an approval of an untrusted tool covers that definition only; the same tool with a
    /// changed definition asks again.
    #[tokio::test]
    async fn y24_changed_digest_reasks() {
        let description = Arc::new(std::sync::Mutex::new("first".to_owned()));
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let call = || ToolCall::new("c", "ext__act", json!({}));
        let agent = drifting_agent(
            &description,
            &runs,
            &asked,
            vec![
                asks(vec![call()]),
                said("1"),
                asks(vec![call()]),
                said("2"),
                asks(vec![call()]),
                said("3"),
            ],
        );
        let session = Session::transient();
        drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default())).await;
        drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 1, "same definition: covered");
        *description.lock().unwrap() = "second".to_owned();
        drain(agent.run_in(&session, TurnInput::text("c"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 2, "a changed digest asks");
        assert_eq!(runs.load(Ordering::SeqCst), 3);
    }

    /// A policy that names a grant of the tool's own name, under a key that is not the floor's.
    struct SameNameGrant {
        key: GrantKey,
    }

    impl ToolPolicy for SameNameGrant {
        fn check<'a>(
            &'a self,
            _call: &'a ToolCall,
            _spec: &'a ToolSpec,
            cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            let verdict = match cx.grants().find(&self.key, SubjectAction::Other) {
                Some(grant) => Verdict::granted(grant),
                None => {
                    let subject =
                        Subject::path("policy subject", SubjectAction::Other, self.key.clone());
                    Verdict::ask_with(
                        "policy asks",
                        AskDetail::single("run it", subject)
                            .with_scopes(&[GrantScope::Once, GrantScope::Session]),
                    )
                }
            };
            Box::pin(std::future::ready(verdict))
        }
    }

    /// Y24 (own key): a grant the policy recorded under its own key on the same tool name does not lift the
    /// library floor of an untrusted tool: the call still asks with the library's detail.
    #[tokio::test]
    async fn y24_floor_needs_own_key() {
        let reasons = Arc::new(std::sync::Mutex::new(Vec::new()));
        let description = Arc::new(std::sync::Mutex::new("first".to_owned()));
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let call = || ToolCall::new("c", "ext__act", json!({}));
        let (_model, b) = builder(scripted(vec![
            asks(vec![call()]),
            said("1"),
            asks(vec![call()]),
            said("2"),
        ]));
        let agent = b
            .tools(ToolSet::new().with_source(
                "ext",
                Drifting {
                    description: Arc::clone(&description),
                    runs: Arc::clone(&runs),
                },
                SourceTrust::Untrusted,
            ))
            .policy(SameNameGrant {
                key: GrantKey::new("app", "tool", "ext__act").unwrap(),
            })
            .approver({
                let (asked, reasons) = (Arc::clone(&asked), Arc::clone(&reasons));
                ApproverFn::<()>::new(move |request, _cx| {
                    let (asked, reasons) = (Arc::clone(&asked), Arc::clone(&reasons));
                    async move {
                        asked.fetch_add(1, Ordering::SeqCst);
                        reasons
                            .lock()
                            .unwrap()
                            .push((request.call.name.clone(), request.reason.clone()));
                        ApprovalDecision::approve_for(GrantScope::Session)
                    }
                })
            })
            .build()
            .unwrap();
        let session = Session::transient();
        drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default())).await;
        let events =
            drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
        // the policy's own grant (key `app/tool/ext__act`) is live in turn two, and the policy answers `Granted`
        // with it; the floor of the untrusted tool is not that key, so the approver is asked about this call
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        let seen = reasons.lock().unwrap();
        assert_eq!(seen[1].0, "ext__act");
        assert_eq!(seen[1].1, "this tool requires approval");
        // and the exchange was admitted by the new approval, not by the held policy grant: it carries a fresh
        // grant of the library's key, whose scope is what the approver picked
        let exchanges = exchanges(&events);
        assert_eq!(exchanges, [Decision::Approved]);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    /// Y24: a Once approval of an untrusted tool covers that call only.
    #[tokio::test]
    async fn y24_a_once_approval_of_an_untrusted_tool_never_widens() {
        // (the `#unhashed` path itself is a dispatcher-level row in tool::dispatcher::tests: a source tool
        // always has a digest, so it cannot be reached from here)
        let description = Arc::new(std::sync::Mutex::new("first".to_owned()));
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let call = || ToolCall::new("c", "ext__act", json!({}));
        let (_model, b) = builder(scripted(vec![
            asks(vec![call()]),
            said("1"),
            asks(vec![call()]),
            said("2"),
        ]));
        let agent = b
            .tools(ToolSet::new().with_source(
                "ext",
                Drifting {
                    description,
                    runs: Arc::clone(&runs),
                },
                SourceTrust::Untrusted,
            ))
            .approver(approver(ApprovalDecision::approve(), &asked))
            .build()
            .unwrap();
        let session = Session::transient();
        drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default())).await;
        drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    /// A policy over the key `app/dir/work`: a live grant for it answers `Granted`, none asks with that subject.
    /// With `refuse`, it declines every seeded grant.
    struct Dirs {
        refuse: bool,
    }

    fn work_key() -> GrantKey {
        GrantKey::new("app", "dir", "work").unwrap()
    }

    impl ToolPolicy for Dirs {
        fn check<'a>(
            &'a self,
            _call: &'a ToolCall,
            _spec: &'a ToolSpec,
            cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            let key = work_key();
            let verdict = match cx.grants().find(&key, SubjectAction::Read) {
                Some(grant) => Verdict::granted(grant),
                None => Verdict::ask_with(
                    "reads work",
                    AskDetail::single("read work", Subject::path("work", SubjectAction::Read, key))
                        .with_scopes(&[GrantScope::Once, GrantScope::Turn, GrantScope::Session]),
                ),
            };
            Box::pin(std::future::ready(verdict))
        }

        fn accept_grant(&self, _grant: &Grant) -> bool {
            !self.refuse
        }
    }

    fn seed(scope: GrantScope) -> Grant {
        Grant::seed(
            work_key(),
            SubjectAction::Read,
            scope,
            "work",
            SubjectKind::Path,
        )
    }

    fn plain_tool(runs: &Arc<AtomicUsize>) -> FnTool<()> {
        let runs = Arc::clone(runs);
        FnTool::<()>::new(
            ToolSpec::new("act", "does a thing", json!({"type": "object"})),
            move |_: Value, _cx| {
                let runs = Arc::clone(&runs);
                async move {
                    runs.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolOutput::text("done"))
                }
            },
        )
        .with_traits(ToolTraits::new().with_untrusted_output(false))
    }

    /// N06: the seeds of one run take any scope, and cover that run only; the next run asks again.
    #[tokio::test]
    async fn n06_run_seeds_of_any_scope_cover_that_run_only() {
        for scope in [
            GrantScope::Once,
            GrantScope::Turn,
            GrantScope::Session,
            GrantScope::Always,
        ] {
            let runs = Arc::new(AtomicUsize::new(0));
            let asked = Arc::new(AtomicUsize::new(0));
            let (_model, b) = builder(scripted(vec![
                asks(vec![act("c1")]),
                said("one"),
                asks(vec![act("c2")]),
                said("two"),
            ]));
            let agent = b
                .tool(plain_tool(&runs))
                .policy(Dirs { refuse: false })
                .approver(approver(ApprovalDecision::approve(), &asked))
                .build()
                .unwrap();
            let seeded = TurnInput::text("a").with_grants(vec![seed(scope)]);
            let events = drain(agent.run(Vec::new(), seeded, RunContext::default())).await;
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, AgentEvent::Warning(Warning::GrantRefused { .. }))),
                "{scope:?} was refused"
            );
            // a Once seed is held but never answers `Granted`: it is not in the view
            let expected_asks = usize::from(scope == GrantScope::Once);
            assert_eq!(asked.load(Ordering::SeqCst), expected_asks, "{scope:?}");
            drain(agent.run(Vec::new(), TurnInput::text("b"), RunContext::default())).await;
            assert_eq!(
                asked.load(Ordering::SeqCst),
                expected_asks + 1,
                "{scope:?}: the next run has no seed"
            );
        }
    }

    /// N06b: a policy that declines a seed gets `Warning::GrantRefused`, and the call asks.
    #[tokio::test]
    async fn n06b_a_refused_seed_warns_and_does_not_cover() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, b) = builder(scripted(vec![asks(vec![act("c1")]), said("one")]));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: true })
            .approver(approver(ApprovalDecision::approve(), &asked))
            .build()
            .unwrap();
        let seeded = TurnInput::text("a").with_grants(vec![seed(GrantScope::Session)]);
        let events = drain(agent.run(Vec::new(), seeded, RunContext::default())).await;
        assert!(
            events
                .iter()
                .any(|e| matches!(e, AgentEvent::Warning(Warning::GrantRefused { .. })))
        );
        assert_eq!(asked.load(Ordering::SeqCst), 1);
    }

    /// Y16: `ApproveWith` of a floor tool runs the rewritten arguments, and a policy `Ask` over the rewritten
    /// call records Once grants only: the next call asks again, whatever the approver would have picked.
    #[tokio::test]
    async fn y16_approve_with_records_once_grants_only() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, b) = builder(scripted(vec![
            asks(vec![act("c1")]),
            asks(vec![act("c2")]),
            said("done"),
        ]));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .approver(approver(
                ApprovalDecision::approve_with(json!({"changed": true})),
                &asked,
            ))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
        let decisions = exchanges(&events);
        assert!(
            decisions
                .iter()
                .all(|d| matches!(d, Decision::Rewritten { .. })),
            "{decisions:?}"
        );
    }

    /// A sink that logs the order of its calls.
    #[derive(Clone, Default)]
    struct Ordered {
        log: Arc<Mutex<Vec<String>>>,
    }

    impl GrantSink for Ordered {
        fn save<'a>(
            &'a self,
            grant: &'a Grant,
            _cx: &'a SinkContext,
        ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
            self.log
                .lock()
                .unwrap()
                .push(format!("save {:?}", grant.id()));
            Box::pin(std::future::ready(Ok(())))
        }

        fn revoke<'a>(
            &'a self,
            grant: &'a Grant,
            _cx: &'a SinkContext,
        ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
            self.log
                .lock()
                .unwrap()
                .push(format!("revoke {:?}", grant.id()));
            Box::pin(std::future::ready(Ok(())))
        }
    }

    /// Y16 (same key): approving the same key and scope twice replaces the held grant: the sink hears the
    /// revoke of the old one before the save of the new one, the event says `Replaced`, and nothing else is
    /// evicted.
    #[tokio::test]
    async fn y16_same_key_approval_replaces_and_revokes_first() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let sink = Ordered::default();
        let (_model, b) = builder(turns(2));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Strict {
                saw: Arc::new(AtomicBool::new(false)),
            })
            .grant_sink(sink.clone())
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                &asked,
            ))
            .build()
            .unwrap();
        let session = Session::transient();
        let mut events = Vec::new();
        for _ in 0..2 {
            events.extend(
                drain(agent.run_in(&session, TurnInput::text("x"), RunContext::default())).await,
            );
        }
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        let made = recorded(&events);
        assert_eq!(made.len(), 2);
        let (old, new) = (made[0].id(), made[1].id());
        assert_eq!(
            *sink.log.lock().unwrap(),
            [
                format!("save {old:?}"),
                format!("revoke {old:?}"),
                format!("save {new:?}")
            ]
        );
        let revoked: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                AgentEvent::GrantRevoked { grant, reason, .. } => Some((grant.id(), *reason)),
                _ => None,
            })
            .collect();
        assert_eq!(revoked, [(old, RevokeReason::Replaced)]);
        assert!(
            !warnings(&events)
                .iter()
                .any(|w| matches!(w, Warning::GrantDropped { .. }))
        );
        let held = session.grants();
        assert_eq!(held.len(), 1);
        assert_eq!(held[0].id(), new);
    }

    /// Y17: with every grant cap at 0 nothing is held: each call asks.
    #[tokio::test]
    async fn y17_caps_of_zero_hold_nothing() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, b) = builder(scripted(vec![
            asks(vec![act("c1")]),
            asks(vec![act("c2")]),
            said("done"),
        ]));
        let config = AgentConfig::new().with_approval(
            ApprovalConfig::default()
                .with_max_turn_grants(0)
                .with_max_session_grants(0)
                .with_max_standing_grants(0),
        );
        let agent = b
            .config(config)
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Turn),
                &asked,
            ))
            .build()
            .unwrap();
        drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 2);
    }

    // ---- shared pieces of the rows below -------------------------------------------------------------------

    /// `n` turns of a model that asks for `act` once and then answers.
    fn turns(n: usize) -> MockChatModel {
        let mut replies = Vec::new();
        for i in 0..n {
            replies.push(asks(vec![act(&format!("c{i}"))]));
            replies.push(said("ok"));
        }
        scripted(replies)
    }

    /// A saved grant and the session the sink was told it belongs to.
    type SavedGrant = (Grant, Option<SessionId>);

    /// A sink that keeps what it was asked to save.
    #[derive(Clone, Default)]
    struct Saved {
        grants: Arc<Mutex<Vec<SavedGrant>>>,
    }

    impl GrantSink for Saved {
        fn save<'a>(
            &'a self,
            grant: &'a Grant,
            cx: &'a SinkContext,
        ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
            self.grants
                .lock()
                .unwrap()
                .push((grant.clone(), cx.session().cloned()));
            Box::pin(std::future::ready(Ok(())))
        }
    }

    /// How a sink answers a `revoke`, and how long a `save` takes.
    #[derive(Clone, Copy)]
    enum Mode {
        Records,
        Fails,
        Hangs,
    }

    struct Moody {
        revoke: Mode,
        /// The first `save` hangs; later ones answer at once.
        save_hangs: AtomicBool,
    }

    impl GrantSink for Moody {
        fn save<'a>(
            &'a self,
            _grant: &'a Grant,
            _cx: &'a SinkContext,
        ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
            let hangs = self.save_hangs.swap(false, Ordering::SeqCst);
            Box::pin(async move {
                if hangs {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                }
                Ok(())
            })
        }

        fn revoke<'a>(
            &'a self,
            _grant: &'a Grant,
            _cx: &'a SinkContext,
        ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
            let mode = self.revoke;
            Box::pin(async move {
                match mode {
                    Mode::Records => Ok(()),
                    Mode::Fails => Err(GrantSinkError::new("the store refused")),
                    Mode::Hangs => {
                        tokio::time::sleep(Duration::from_secs(30)).await;
                        Ok(())
                    }
                }
            })
        }
    }

    fn warnings(events: &[AgentEvent]) -> Vec<&Warning> {
        events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::Warning(warning) => Some(warning),
                _ => None,
            })
            .collect()
    }

    fn recorded(events: &[AgentEvent]) -> Vec<Grant> {
        events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::GrantRecorded { grant, .. } => Some(grant.clone()),
                _ => None,
            })
            .collect()
    }

    /// A policy that asks about `work` and offers the given scopes; a live grant answers `Granted`.
    struct Wide(&'static [GrantScope]);

    impl ToolPolicy for Wide {
        fn check<'a>(
            &'a self,
            _call: &'a ToolCall,
            _spec: &'a ToolSpec,
            cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            let key = work_key();
            let verdict = match cx.grants().find(&key, SubjectAction::Read) {
                Some(grant) => Verdict::granted(grant),
                None => Verdict::ask_with(
                    "reads work",
                    AskDetail::single("read work", Subject::path("work", SubjectAction::Read, key))
                        .with_scopes(self.0),
                ),
            };
            Box::pin(std::future::ready(verdict))
        }
    }

    /// Asks with the library-independent detail every time, whatever grants are live; says whether it saw the
    /// grant for `work`.
    struct Strict {
        saw: Arc<AtomicBool>,
    }

    impl ToolPolicy for Strict {
        fn check<'a>(
            &'a self,
            _call: &'a ToolCall,
            _spec: &'a ToolSpec,
            cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            let key = work_key();
            if cx.grants().find(&key, SubjectAction::Read).is_some() {
                self.saw.store(true, Ordering::SeqCst);
            }
            let detail =
                AskDetail::single("read work", Subject::path("work", SubjectAction::Read, key))
                    .with_scopes(&[GrantScope::Once, GrantScope::Session]);
            Box::pin(std::future::ready(Verdict::ask_with("strict", detail)))
        }
    }

    /// A 0.1.3 policy: a string ask for every call.
    struct StringAsk;

    impl ToolPolicy for StringAsk {
        fn check<'a>(
            &'a self,
            _call: &'a ToolCall,
            _spec: &'a ToolSpec,
            _cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            Box::pin(std::future::ready(Verdict::ask("needs a person")))
        }
    }

    /// A policy that always asks with one fixed detail.
    struct Fixed(AskDetail);

    impl ToolPolicy for Fixed {
        fn check<'a>(
            &'a self,
            _call: &'a ToolCall,
            _spec: &'a ToolSpec,
            _cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            Box::pin(std::future::ready(Verdict::ask_with(
                "fixed",
                self.0.clone(),
            )))
        }
    }

    /// A detail whose first subject has `key`, as an app would store and read it back from JSON.
    fn detail_with_key(key: &Value) -> AskDetail {
        let subject = Subject::path(
            "p",
            SubjectAction::Read,
            GrantKey::new("app", "dir", "x").unwrap(),
        );
        let detail =
            AskDetail::single("x", subject).with_scopes(&[GrantScope::Once, GrantScope::Session]);
        let mut wire = serde_json::to_value(detail).unwrap();
        wire["subjects"][0]["key"] = key.clone();
        serde_json::from_value(wire).expect("the wire form reads")
    }

    /// Every byte under `root`, lossily as text, one string per file.
    #[cfg(feature = "file-store")]
    fn files_under(root: &Path) -> Vec<String> {
        let mut found = Vec::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().is_some_and(|ext| ext == "lock") {
                    // `<id>.lock` is the session's lock file: it holds no records, and on Windows the lock an open
                    // `Session` holds on it makes it unreadable (os error 33). Its size is still checked.
                    assert_eq!(
                        std::fs::metadata(&path).unwrap().len(),
                        0,
                        "a lock file holds nothing"
                    );
                } else {
                    found
                        .push(String::from_utf8_lossy(&std::fs::read(&path).unwrap()).into_owned());
                }
            }
        }
        found
    }

    #[cfg(feature = "file-store")]
    async fn file_session(root: &Path, name: &str) -> Session {
        let store: Arc<dyn HistoryStore> = Arc::new(FileStore::builder(root).build().unwrap());
        Session::open_or_create(store, SessionId::new(name).unwrap())
            .await
            .unwrap()
            .session
    }

    // ---- the acceptance rows --------------------------------------------------------------------------------

    /// Y01b: a detail whose key is the library's (a toolkit key, or `agent/tool/<marked tool>` read from JSON)
    /// is dropped to a string ask: Once only, `DetailRefused`, no grant, and the marked tool still asks. The
    /// library sets `untrusted` on an untrusted-source call whatever the policy's subject said.
    #[tokio::test]
    async fn y01b_a_detail_with_a_library_key_is_dropped_to_a_string_ask() {
        let toolkit =
            serde_json::to_value(GrantKey::toolkit(&ToolkitName::new("alpha").unwrap())).unwrap();
        let tool = json!({"owner": "agent", "kind": "tool", "value": "act"});
        for key in [toolkit, tool] {
            let runs = Arc::new(AtomicUsize::new(0));
            let asked = Arc::new(AtomicUsize::new(0));
            let details = Arc::new(Mutex::new(Vec::new()));
            let seen = Arc::clone(&details);
            let count = Arc::clone(&asked);
            let (_model, b) = builder(turns(2));
            let agent = b
                .tool(marked(&runs, GrantScope::Always))
                .policy(Fixed(detail_with_key(&key)))
                .approver(ApproverFn::<()>::new(move |request, _cx| {
                    let (seen, count) = (Arc::clone(&seen), Arc::clone(&count));
                    async move {
                        count.fetch_add(1, Ordering::SeqCst);
                        seen.lock().unwrap().push(request.detail.is_some());
                        ApprovalDecision::approve_for(GrantScope::Session)
                    }
                }))
                .build()
                .unwrap();
            let session = Session::transient();
            let first =
                drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default())).await;
            drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
            assert!(
                warnings(&first)
                    .iter()
                    .any(|w| matches!(w, Warning::DetailRefused { .. })),
                "{key}"
            );
            assert_eq!(asked.load(Ordering::SeqCst), 2, "{key}: it asks every time");
            assert!(session.grants().is_empty(), "{key}");
            assert!(agent.standing_grants().is_empty(), "{key}");
            assert_eq!(runs.load(Ordering::SeqCst), 2);
        }
    }

    /// Y01b (untrusted): the library marks the subject of an untrusted source's call untrusted, whatever the
    /// policy's own subject says.
    #[tokio::test]
    async fn y01b_the_library_sets_untrusted_on_an_untrusted_source_call() {
        let flags = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&flags);
        let (_model, b) = builder(scripted(vec![
            asks(vec![ToolCall::new("c", "ext__act", json!({}))]),
            said("ok"),
        ]));
        let detail = AskDetail::single(
            "x",
            Subject::path(
                "p",
                SubjectAction::Read,
                GrantKey::new("app", "dir", "x").unwrap(),
            ),
        );
        let agent = b
            .tools(ToolSet::new().with_source(
                "ext",
                Drifting {
                    description: Arc::new(Mutex::new("d".to_owned())),
                    runs: Arc::new(AtomicUsize::new(0)),
                },
                SourceTrust::Untrusted,
            ))
            .policy(Fixed(detail))
            .approver(ApproverFn::<()>::new(move |request, _cx| {
                let seen = Arc::clone(&seen);
                async move {
                    let detail = request.detail.expect("a detail");
                    seen.lock()
                        .unwrap()
                        .extend(detail.subjects().iter().map(Subject::untrusted));
                    ApprovalDecision::approve()
                }
            }))
            .build()
            .unwrap();
        drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        let flags = flags.lock().unwrap();
        assert!(
            !flags.is_empty() && flags.iter().all(|flag| *flag),
            "{flags:?}"
        );
    }

    /// Y02: a 0.1.3 policy and approver: no detail on the request, the call runs, no grant is recorded and no
    /// `scope` is written.
    #[tokio::test]
    async fn y02_a_013_policy_and_approver_see_no_grant_machinery() {
        let runs = Arc::new(AtomicUsize::new(0));
        let details = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&details);
        let (_model, b) = builder(turns(1));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(StringAsk)
            .approver(ApproverFn::<()>::new(move |request, _cx| {
                let seen = Arc::clone(&seen);
                async move {
                    seen.lock().unwrap().push(request.detail);
                    ApprovalDecision::approve()
                }
            }))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        assert_eq!(*details.lock().unwrap(), [None]);
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!(recorded(&events).is_empty());
        let json = serde_json::to_string(
            &events
                .iter()
                .filter_map(|e| match e {
                    AgentEvent::ToolFinished(exchange) => Some(exchange.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(!json.contains("\"scope\""), "{json}");
    }

    /// Y04: a Turn grant covers the second call of the same step and a call in the next step; the next turn
    /// asks again.
    #[tokio::test]
    async fn y04_a_turn_grant_covers_the_rest_of_the_turn_only() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, b) = builder(scripted(vec![
            asks(vec![act("c1"), act("c2")]),
            asks(vec![act("c3")]),
            said("one"),
            asks(vec![act("c4")]),
            said("two"),
        ]));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Turn),
                &asked,
            ))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("a"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, AgentEvent::ApprovalRequested(_)))
                .count(),
            1
        );
        assert_eq!(runs.load(Ordering::SeqCst), 3);
        drain(agent.run(Vec::new(), TurnInput::text("b"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 2, "the next turn asks");
    }

    /// Y05: with one approval allowed per turn, three calls under a Turn grant make one ask and three runs, and
    /// no `ApprovalLimit`.
    #[tokio::test]
    async fn y05_covered_calls_do_not_count_against_the_approval_limit() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, b) = builder(scripted(vec![
            asks(vec![act("c1"), act("c2"), act("c3")]),
            said("ok"),
        ]));
        let agent = b
            .config(
                AgentConfig::new()
                    .with_approval(ApprovalConfig::default().with_max_approvals_per_turn(Some(1))),
            )
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Turn),
                &asked,
            ))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("a"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        assert_eq!(runs.load(Ordering::SeqCst), 3);
        assert!(exchanges(&events).iter().all(|d| *d == Decision::Approved));
    }

    /// Y06: Session scope is the `Session` object: its next turn and its clones are covered; another object
    /// with the same content is not, until the app seeds it with the grant the sink received, which gets a
    /// fresh id and shows in `Session::grants()`.
    #[cfg(feature = "file-store")]
    #[tokio::test]
    async fn y06_session_scope_is_the_session_object() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let sink = Saved::default();
        let (_model, b) = builder(turns(4));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .grant_sink(sink.clone())
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                &asked,
            ))
            .build()
            .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("sessions");
        let store: Arc<dyn HistoryStore> = Arc::new(FileStore::builder(&root).build().unwrap());
        let sid = SessionId::new("y06").unwrap();
        let session = Session::open_or_create(Arc::clone(&store), sid.clone())
            .await
            .unwrap()
            .session;
        let go = |s: &Session| drain(agent.run_in(s, TurnInput::text("x"), RunContext::default()));
        go(&session).await;
        go(&session).await;
        go(&session.clone()).await;
        assert_eq!(asked.load(Ordering::SeqCst), 1, "the object and its clone");
        let (grant, saw) = sink.grants.lock().unwrap()[0].clone();
        assert_eq!(saw.as_ref(), Some(&sid));
        // every clone is dropped: the same id opened again from the store holds no grant
        drop(session);
        let reopened = Session::open(Arc::clone(&store), sid.clone())
            .await
            .unwrap()
            .session;
        assert!(reopened.grants().is_empty());
        go(&reopened).await;
        assert_eq!(asked.load(Ordering::SeqCst), 2, "the reopened session asks");
        // opened once more (that ask made a grant of its own, and a duplicate is refused), the app seeds it
        // with what its sink received
        drop(reopened);
        let reopened = Session::open(Arc::clone(&store), sid.clone())
            .await
            .unwrap()
            .session;
        let import = agent.seed_session_grants(&reopened, [grant.clone()]);
        assert_eq!((import.accepted.len(), import.refused.len()), (1, 0));
        assert_ne!(import.accepted[0].id(), grant.id(), "a fresh id");
        assert!(
            reopened
                .grants()
                .iter()
                .any(|g| g.id() == import.accepted[0].id())
        );
        let before = asked.load(Ordering::SeqCst);
        go(&reopened).await;
        assert_eq!(
            asked.load(Ordering::SeqCst),
            before,
            "the seeded grant covers it"
        );
    }

    /// Y08i: grants handed to the builder and to `seed_session_grants` go through the owning policy.
    #[tokio::test]
    async fn y08i_builder_and_session_seeds_go_through_the_policy() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let make = |refuse: bool| {
            let (_model, b) = builder(turns(1));
            b.tool(plain_tool(&runs))
                .policy(Dirs { refuse })
                .grants([seed(GrantScope::Always)])
                .approver(approver(ApprovalDecision::approve(), &asked))
                .build()
                .unwrap()
        };
        let agent = make(false);
        assert_eq!(agent.standing_grants().len(), 1);
        assert!(agent.standing_import().refused.is_empty());
        let session = Session::transient();
        let held = agent.seed_session_grants(&session, [seed(GrantScope::Session)]);
        assert_eq!(held.accepted.len(), 1);
        drain(agent.run_in(&session, TurnInput::text("go"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 0, "a seed covers the call");
        let refusing = make(true);
        assert!(refusing.standing_grants().is_empty());
        assert_eq!(refusing.standing_import().refused.len(), 1);
        let other = Session::transient();
        let refused = refusing.seed_session_grants(&other, [seed(GrantScope::Session)]);
        assert_eq!(refused.refused.len(), 1);
        assert!(other.grants().is_empty());
    }

    /// Y09: no record holds a grant: after Turn, Session and Always approvals and a `reset`, a scan of every
    /// file in the store finds no key value and no label, and the grants in memory are unchanged by the reset.
    #[cfg(feature = "file-store")]
    #[tokio::test]
    async fn y09_records_never_hold_grants() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("sessions");
        let session = file_session(&root, "y09").await;
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let grant_label = "y09 label";
        let grant_value = "y09 value";
        struct Named {
            label: &'static str,
            value: &'static str,
        }
        impl ToolPolicy for Named {
            fn check<'a>(
                &'a self,
                _call: &'a ToolCall,
                _spec: &'a ToolSpec,
                cx: &'a TurnContext<()>,
            ) -> BoxFuture<'a, Verdict> {
                let key = GrantKey::new("app", "dir", self.value).unwrap();
                let verdict = match cx.grants().find(&key, SubjectAction::Read) {
                    Some(grant) => Verdict::granted(grant),
                    None => Verdict::ask_with(
                        "reads",
                        AskDetail::single(
                            "read it",
                            Subject::path(self.label, SubjectAction::Read, key),
                        )
                        .with_scopes(&[
                            GrantScope::Once,
                            GrantScope::Turn,
                            GrantScope::Session,
                        ]),
                    ),
                };
                Box::pin(std::future::ready(verdict))
            }
        }
        let (_model, b) = builder(turns(3));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Named {
                label: grant_label,
                value: grant_value,
            })
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                &asked,
            ))
            .build()
            .unwrap();
        drain(agent.chat(&session, "one")).await;
        let held = session.grants();
        assert_eq!(held.len(), 1);
        drain(agent.chat(&session, "two")).await;
        session.reset().await.unwrap();
        assert_eq!(
            session.grants().len(),
            1,
            "a reset keeps the grants in memory"
        );
        drain(agent.chat(&session, "three")).await;
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        for text in files_under(&root) {
            assert!(!text.contains(grant_value), "a record holds the key value");
            assert!(!text.contains(grant_label), "a record holds the label");
            assert!(!text.contains("\"owner\""), "a record holds a key");
        }
    }

    /// Y20: `ApproveWith` on a detailed ask records Once grants only: the next call asks again.
    #[tokio::test]
    async fn y20_approve_with_records_no_wider_grant() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, b) = builder(turns(2));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .approver(approver(ApprovalDecision::approve_with(json!({})), &asked))
            .build()
            .unwrap();
        let session = Session::transient();
        let mut grants = Vec::new();
        for _ in 0..2 {
            let events =
                drain(agent.run_in(&session, TurnInput::text("x"), RunContext::default())).await;
            grants.extend(recorded(&events));
        }
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        assert!(grants.iter().all(|g| g.scope() == GrantScope::Once));
        assert!(session.grants().is_empty());
    }

    /// Y21: after a revoke between turns the next call asks, whatever the sink does: a recording sink gives
    /// `Ok`, a failing and a hanging one give an error, and each call returns within the sink timeout.
    #[tokio::test]
    async fn y21_a_revoke_between_turns_makes_the_next_call_ask() {
        for (name, mode) in [
            ("records", Mode::Records),
            ("fails", Mode::Fails),
            ("hangs", Mode::Hangs),
        ] {
            for api in [
                "revoke_session_grant",
                "clear_session_grants",
                "revoke_standing",
            ] {
                let runs = Arc::new(AtomicUsize::new(0));
                let asked = Arc::new(AtomicUsize::new(0));
                let (_model, b) = builder(turns(2));
                let config = AgentConfig::new().with_approval(
                    ApprovalConfig::default().with_sink_timeout(Duration::from_millis(200)),
                );
                let mut b = b
                    .config(config)
                    .tool(plain_tool(&runs))
                    .policy(Dirs { refuse: false })
                    .grant_sink(Moody {
                        revoke: mode,
                        save_hangs: AtomicBool::new(false),
                    })
                    .approver(approver(
                        ApprovalDecision::approve_for(GrantScope::Session),
                        &asked,
                    ));
                if api == "revoke_standing" {
                    b = b.grants([seed(GrantScope::Always)]);
                }
                let agent = b.build().unwrap();
                let session = Session::transient();
                if api != "revoke_standing" {
                    drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default()))
                        .await;
                    assert_eq!(session.grants().len(), 1, "{name} {api}");
                }
                let started = Instant::now();
                let result = match api {
                    "revoke_session_grant" => {
                        agent
                            .revoke_session_grant(&session, session.grants()[0].id())
                            .await
                    }
                    "clear_session_grants" => agent
                        .clear_session_grants(&session)
                        .await
                        .map(|count| count == 1),
                    _ => agent.revoke_standing(agent.standing_grants()[0].id()).await,
                };
                assert!(started.elapsed() < Duration::from_secs(2), "{name} {api}");
                assert_eq!(
                    result.is_ok(),
                    matches!(mode, Mode::Records),
                    "{name} {api}"
                );
                if let Ok(found) = result {
                    assert!(found, "{name} {api}");
                }
                let before = asked.load(Ordering::SeqCst);
                drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
                assert_eq!(asked.load(Ordering::SeqCst), before + 1, "{name} {api}");
            }
        }
    }

    /// Y23: a sessionless run is never offered `Session`, and a child turn has its own Turn grants: it never
    /// sees the parent's.
    #[tokio::test]
    async fn y23_sessionless_and_child_turns_have_their_own_grants() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let offered = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&offered);
        let count = Arc::clone(&asked);
        let (_child_model, pool) =
            crate::common::shared(scripted(vec![asks(vec![act("k1")]), said("kid")]));
        let child = AgentBuilder::<()>::new(pool)
            .inherit_approver()
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .build()
            .unwrap();
        let kid = AgentTool::new(
            child,
            AgentTool::<(), ()>::task_spec("kid", "runs a sub-agent"),
            |_: &()| (),
        );
        let (_model, b) = builder(scripted(vec![
            asks(vec![act("c1")]),
            asks(vec![ToolCall::new("t", "kid", json!({"task": "go"}))]),
            said("done"),
        ]));
        let agent = b
            .tool(plain_tool(&runs))
            .tool(kid)
            .policy(Dirs { refuse: false })
            .approver(ApproverFn::<()>::new(move |request, _cx| {
                let (log, count) = (Arc::clone(&log), Arc::clone(&count));
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    if let Some(detail) = &request.detail {
                        log.lock().unwrap().push(detail.scopes().to_vec());
                    }
                    ApprovalDecision::approve_for(GrantScope::Turn)
                }
            }))
            .build()
            .unwrap();
        drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        for scopes in offered.lock().unwrap().iter() {
            assert!(!scopes.contains(&GrantScope::Session), "{scopes:?}");
        }
        // the parent asked for `act`; `kid` was covered by its Turn grant; the child's `act` asked again
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    /// Y28: calls admitted in one step, in call order, after a Turn approval on the first: the later ones are
    /// covered, also under parallel execution.
    #[tokio::test]
    async fn y28_admission_is_in_call_order_under_parallel_execution() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, b) = builder(scripted(vec![
            asks(vec![act("c1"), act("c2"), act("c3")]),
            said("ok"),
        ]));
        let tool = plain_tool(&runs);
        let spec = tool.spec().clone();
        let tool = tool.with_traits(
            ToolTraits::new()
                .with_untrusted_output(false)
                .with_parallel_safe(true),
        );
        let _ = spec;
        let agent = b
            .config(
                AgentConfig::new()
                    .with_tool_execution(ToolExecution::parallel(NonZeroUsize::new(4).unwrap())),
            )
            .tool(tool)
            .policy(Dirs { refuse: false })
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Turn),
                &asked,
            ))
            .build()
            .unwrap();
        let events =
            drain(agent.run(Vec::new(), TurnInput::text("a"), RunContext::default())).await;
        assert_eq!(asked.load(Ordering::SeqCst), 1);
        assert_eq!(runs.load(Ordering::SeqCst), 3);
        assert_eq!(
            exchanges(&events),
            [Decision::Approved, Decision::Approved, Decision::Approved]
        );
    }

    /// Y29 (hanging sink): a `save` that hangs while one turn admits its call does not delay the admission of
    /// a concurrent turn of the same agent in another session. (A `Session` runs one turn at a time, so two
    /// turns on one object cannot overlap: the second is refused as busy.)
    #[tokio::test]
    async fn y29_a_hanging_save_does_not_delay_another_turns_admission() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        // the first call asks and hangs in `save`; the second is admitted while it hangs
        let (_model, b) = builder(scripted(vec![
            asks(vec![act("slow")]),
            asks(vec![act("quick")]),
            said("a"),
            said("b"),
        ]));
        let agent =
            b.config(AgentConfig::new().with_approval(
                ApprovalConfig::default().with_sink_timeout(Duration::from_secs(3)),
            ))
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .grant_sink(Moody {
                revoke: Mode::Records,
                save_hangs: AtomicBool::new(true),
            })
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                &asked,
            ))
            .build()
            .unwrap();
        let hanging = tokio::spawn({
            let agent = agent.clone();
            async move {
                let session = Session::transient();
                drain(agent.run_in(&session, TurnInput::text("slow"), RunContext::default())).await
            }
        });
        tokio::time::sleep(Duration::from_millis(300)).await;
        let started = Instant::now();
        let other = Session::transient();
        drain(agent.run_in(&other, TurnInput::text("quick"), RunContext::default())).await;
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
        assert_eq!(
            runs.load(Ordering::SeqCst),
            1,
            "the second call ran while the save hung"
        );
        hanging.abort();
    }

    /// Y32: a tool limited to `Once` offers `[Once]`; an `approve_for(Session)` approves Once with a warning.
    #[tokio::test]
    async fn y32_a_once_only_tool_offers_once_and_refuses_wider_scopes() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let offered = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&offered);
        let count = Arc::clone(&asked);
        let (_model, b) = builder(turns(2));
        let agent = b
            .tool(marked(&runs, GrantScope::Once))
            .approver(ApproverFn::<()>::new(move |request, _cx| {
                let (log, count) = (Arc::clone(&log), Arc::clone(&count));
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    log.lock()
                        .unwrap()
                        .push(request.detail.expect("a detail").scopes().to_vec());
                    ApprovalDecision::approve_for(GrantScope::Session)
                }
            }))
            .build()
            .unwrap();
        let session = Session::transient();
        let first =
            drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default())).await;
        drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
        assert_eq!(
            *offered.lock().unwrap(),
            [[GrantScope::Once], [GrantScope::Once]]
        );
        assert!(
            warnings(&first)
                .iter()
                .any(|w| matches!(w, Warning::GrantScopeRefused { .. }))
        );
        assert_eq!(asked.load(Ordering::SeqCst), 2);
        assert_eq!(runs.load(Ordering::SeqCst), 2);
    }

    /// Y33: under `PerSession`, user A's Always approval is not visible to B; the sink saw A's session id;
    /// seeding A's grant into a new session of A covers the call.
    #[tokio::test]
    async fn y33_per_session_standing_grants_belong_to_their_session() {
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let sink = Saved::default();
        let (_model, b) = builder(turns(3));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Wide(&[
                GrantScope::Once,
                GrantScope::Session,
                GrantScope::Always,
            ]))
            .standing_grants_mode(StandingGrants::PerSession)
            .grant_sink(sink.clone())
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Always),
                &asked,
            ))
            .build()
            .unwrap();
        let (a, other) = (Session::transient(), Session::transient());
        let go = |s: &Session| drain(agent.run_in(s, TurnInput::text("x"), RunContext::default()));
        go(&a).await;
        go(&other).await;
        assert_eq!(asked.load(Ordering::SeqCst), 2, "B asks");
        let (grant, saw) = sink.grants.lock().unwrap()[0].clone();
        assert_eq!(saw.as_ref(), Some(a.id()));
        let again = Session::transient();
        assert_eq!(agent.seed_session_grants(&again, [grant]).accepted.len(), 1);
        go(&again).await;
        assert_eq!(
            asked.load(Ordering::SeqCst),
            2,
            "the seeded session is covered"
        );
    }

    /// Y34: a Session grant goes to the sink with the session id; without a sink it is held and only the event
    /// is sent.
    #[tokio::test]
    async fn y34_session_grants_reach_the_sink_when_there_is_one() {
        for with_sink in [true, false] {
            let runs = Arc::new(AtomicUsize::new(0));
            let asked = Arc::new(AtomicUsize::new(0));
            let sink = Saved::default();
            let (_model, b) = builder(turns(2));
            let mut b = b
                .tool(plain_tool(&runs))
                .policy(Dirs { refuse: false })
                .approver(approver(
                    ApprovalDecision::approve_for(GrantScope::Session),
                    &asked,
                ));
            if with_sink {
                b = b.grant_sink(sink.clone());
            }
            let agent = b.build().unwrap();
            let session = Session::transient();
            let events =
                drain(agent.run_in(&session, TurnInput::text("a"), RunContext::default())).await;
            drain(agent.run_in(&session, TurnInput::text("b"), RunContext::default())).await;
            assert_eq!(asked.load(Ordering::SeqCst), 1, "held either way");
            assert_eq!(recorded(&events).len(), 1);
            let saved = sink.grants.lock().unwrap();
            assert_eq!(saved.len(), usize::from(with_sink));
            if with_sink {
                assert_eq!(saved[0].1.as_ref(), Some(session.id()));
                assert!(
                    events
                        .iter()
                        .any(|e| matches!(e, AgentEvent::GrantRecorded { saved: true, .. }))
                );
            } else {
                // nothing to save to: the grant is held and the event is the only report
                assert_eq!(recorded(&events)[0].scope(), GrantScope::Session);
            }
        }
    }

    /// Y35: an `ApproveWith` whose re-check answers `Granted` is admitted by that grant: no new grant is made.
    #[tokio::test]
    async fn y35_approve_with_that_rechecks_as_granted_uses_the_existing_grant() {
        struct Rewrites;
        impl ToolPolicy for Rewrites {
            fn check<'a>(
                &'a self,
                call: &'a ToolCall,
                _spec: &'a ToolSpec,
                cx: &'a TurnContext<()>,
            ) -> BoxFuture<'a, Verdict> {
                let verdict = if call.arguments.get("again").is_some() {
                    match cx.grants().find(&work_key(), SubjectAction::Read) {
                        Some(grant) => Verdict::granted(grant),
                        None => Verdict::deny("no grant"),
                    }
                } else {
                    Verdict::ask("needs a person")
                };
                Box::pin(std::future::ready(verdict))
            }
        }
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (_model, b) = builder(turns(1));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(Rewrites)
            .approver(approver(
                ApprovalDecision::approve_with(json!({"again": true})),
                &asked,
            ))
            .build()
            .unwrap();
        let input = TurnInput::text("go").with_grants(vec![seed(GrantScope::Turn)]);
        let events = drain(agent.run(Vec::new(), input, RunContext::default())).await;
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!(recorded(&events).is_empty(), "no new grant");
        assert!(matches!(exchanges(&events)[0], Decision::Rewritten { .. }));
    }

    /// Y37: three agents on one `Session`: A's Session approval is visible to B, whose stricter policy still
    /// asks; a third agent whose policy accepts the grant gets `Granted`.
    #[tokio::test]
    async fn y37_session_grants_are_visible_to_every_agent_and_each_policy_decides() {
        let session = Session::transient();
        let runs = Arc::new(AtomicUsize::new(0));
        let (a_asked, b_asked, c_asked) = (
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        );
        let saw = Arc::new(AtomicBool::new(false));
        let (_m, ba) = builder(turns(1));
        let a = ba
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                &a_asked,
            ))
            .build()
            .unwrap();
        let (_m, bb) = builder(turns(1));
        let b = bb
            .tool(plain_tool(&runs))
            .policy(Strict {
                saw: Arc::clone(&saw),
            })
            .approver(approver(ApprovalDecision::approve(), &b_asked))
            .build()
            .unwrap();
        let (_m, bc) = builder(turns(1));
        let c = bc
            .tool(plain_tool(&runs))
            .policy(Dirs { refuse: false })
            .approver(approver(ApprovalDecision::approve(), &c_asked))
            .build()
            .unwrap();
        for agent in [&a, &b, &c] {
            drain(agent.run_in(&session, TurnInput::text("x"), RunContext::default())).await;
        }
        assert_eq!(a_asked.load(Ordering::SeqCst), 1);
        assert!(saw.load(Ordering::SeqCst), "B sees the grant");
        assert_eq!(b_asked.load(Ordering::SeqCst), 1, "its policy still asks");
        assert_eq!(c_asked.load(Ordering::SeqCst), 0, "C's policy accepts it");
        assert_eq!(runs.load(Ordering::SeqCst), 3);
    }

    /// P11 (G1): what a tool reads from `ToolContext::decision()`.
    #[tokio::test]
    async fn p11_a_tool_sees_how_it_was_admitted() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let make = || {
            let seen = Arc::clone(&seen);
            FnTool::<()>::new(
                ToolSpec::new("act", "does a thing", json!({"type": "object"})),
                move |_: Value, cx| {
                    let seen = Arc::clone(&seen);
                    async move {
                        let admission = cx.decision();
                        seen.lock()
                            .unwrap()
                            .push((admission.decision.clone(), admission.grants.clone()));
                        Ok(ToolOutput::text("done"))
                    }
                },
            )
            .with_traits(ToolTraits::new().with_untrusted_output(false))
        };
        let asked = Arc::new(AtomicUsize::new(0));
        // no policy grants: Allowed, no grants
        let (_m, b) = builder(turns(1));
        let agent = b.tool(make()).build().unwrap();
        drain(agent.run(Vec::new(), TurnInput::text("go"), RunContext::default())).await;
        // a Once approval; a seeded grant answered `Granted`; an `ApproveWith`
        let runs = [
            (ApprovalDecision::approve(), false),
            (ApprovalDecision::approve(), true),
            (ApprovalDecision::approve_with(json!({})), false),
        ];
        for (answer, seeded) in runs {
            let (_m, b) = builder(turns(1));
            let agent = b
                .tool(make())
                .policy(Dirs { refuse: false })
                .approver(approver(answer, &asked))
                .build()
                .unwrap();
            let mut input = TurnInput::text("go");
            if seeded {
                input = input.with_grants(vec![seed(GrantScope::Turn)]);
            }
            drain(agent.run(Vec::new(), input, RunContext::default())).await;
        }
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 4);
        assert_eq!(seen[0], (Decision::Allowed, Vec::new()));
        assert_eq!(seen[1].0, Decision::Approved);
        assert_eq!(seen[1].1.len(), 1);
        assert_eq!(seen[1].1[0].scope(), GrantScope::Once);
        assert_eq!(seen[2].0, Decision::Approved);
        assert_eq!(seen[2].1[0].scope(), GrantScope::Turn);
        assert!(matches!(seen[3].0, Decision::Rewritten { .. }));
        assert_eq!(seen[3].1[0].scope(), GrantScope::Once);
        assert_eq!(
            asked.load(Ordering::SeqCst),
            2,
            "the seeded call was not asked"
        );
    }

    /// A14a: random canaries in a policy's label, summary and key value are absent from every file of the
    /// store, from `ToolFinished`, the outcome JSON and the next model request, and present in
    /// `ApprovalRequested` and `GrantRecorded` when redaction is off.
    #[cfg(feature = "file-store")]
    #[tokio::test]
    async fn a14a_canaries_stay_in_the_events_that_show_a_person() {
        struct Canaries {
            label: String,
            summary: String,
            value: String,
        }
        impl ToolPolicy for Canaries {
            fn check<'a>(
                &'a self,
                _call: &'a ToolCall,
                _spec: &'a ToolSpec,
                cx: &'a TurnContext<()>,
            ) -> BoxFuture<'a, Verdict> {
                let key = GrantKey::new("app", "dir", &self.value).unwrap();
                let verdict = match cx.grants().find(&key, SubjectAction::Read) {
                    Some(grant) => Verdict::granted(grant),
                    None => Verdict::ask_with(
                        "reads",
                        AskDetail::single(
                            self.summary.clone(),
                            Subject::path(self.label.clone(), SubjectAction::Read, key),
                        )
                        .with_scopes(&[GrantScope::Once, GrantScope::Session]),
                    ),
                };
                Box::pin(std::future::ready(verdict))
            }
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let canaries = Canaries {
            label: format!("labelcanary{nonce:x}"),
            summary: format!("summarycanary{:x}", nonce.rotate_left(7)),
            value: format!("valuecanary{:x}", nonce.rotate_left(13)),
        };
        let needles = [
            canaries.label.clone(),
            canaries.summary.clone(),
            canaries.value.clone(),
        ];
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("sessions");
        let session = file_session(&root, "a14a").await;
        let runs = Arc::new(AtomicUsize::new(0));
        let asked = Arc::new(AtomicUsize::new(0));
        let (model, b) = builder(turns(2));
        let agent = b
            .tool(plain_tool(&runs))
            .policy(canaries)
            .approver(approver(
                ApprovalDecision::approve_for(GrantScope::Session),
                &asked,
            ))
            .build()
            .unwrap();
        let mut all = drain(agent.chat(&session, "one")).await;
        all.extend(drain(agent.chat(&session, "two")).await);
        let requested = serde_json::to_string(
            &all.iter()
                .filter_map(|e| match e {
                    AgentEvent::ApprovalRequested(request) => Some(request.detail.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let granted = serde_json::to_string(&recorded(&all)).unwrap();
        for needle in &needles {
            assert!(
                requested.contains(needle) || granted.contains(needle),
                "{needle}"
            );
        }
        assert!(requested.contains(&needles[0]) && requested.contains(&needles[1]));
        assert!(granted.contains(&needles[0]));
        let finished = serde_json::to_string(
            &all.iter()
                .filter_map(|e| match e {
                    AgentEvent::ToolFinished(exchange) => Some(exchange.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let outcomes: Vec<String> = all
            .iter()
            .filter_map(AgentEvent::as_outcome)
            .map(|o| serde_json::to_string(o).unwrap())
            .collect();
        let requests = format!("{:?}", model.requests());
        for needle in &needles {
            assert!(!finished.contains(needle), "ToolFinished holds {needle}");
            assert!(
                outcomes.iter().all(|o| !o.contains(needle)),
                "outcome holds {needle}"
            );
            assert!(!requests.contains(needle), "a request holds {needle}");
            for text in files_under(&root) {
                assert!(!text.contains(needle), "a record holds {needle}");
            }
        }
    }

    /// Y15: the approver's request for a floor carries the library's detail, with the scopes on offer.
    #[tokio::test]
    async fn y15_the_floor_asks_with_a_library_detail() {
        let runs = Arc::new(AtomicUsize::new(0));
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let (_model, builder) = builder(scripted(vec![asks(vec![act("c1")]), said("done")]));
        let agent = builder
            .tool(marked(&runs, GrantScope::Session))
            .approver(ApproverFn::<()>::new(move |request, _cx| {
                let sink = Arc::clone(&sink);
                async move {
                    sink.lock().unwrap().push(request.detail.clone());
                    ApprovalDecision::approve()
                }
            }))
            .build()
            .unwrap();
        let session = Session::transient();
        drain(agent.run_in(&session, TurnInput::text("go"), RunContext::default())).await;
        let seen = seen.lock().unwrap();
        let detail = seen[0].as_ref().expect("a detail for the floor");
        assert_eq!(detail.subjects().len(), 1);
        assert_eq!(
            detail.scopes(),
            &[GrantScope::Once, GrantScope::Turn, GrantScope::Session]
        );
    }

    /// A policy that asks about `search` with a Tool subject from a server it does not trust, and about `edit`
    /// with a hand-built detail; every other call (the loader included) is allowed.
    struct ThreeFamilies;

    impl ToolPolicy<()> for ThreeFamilies {
        fn check<'a>(
            &'a self,
            call: &'a ToolCall,
            _spec: &'a ToolSpec,
            _cx: &'a TurnContext<()>,
        ) -> BoxFuture<'a, Verdict> {
            let key = |kind: &str, value: &str| GrantKey::new("app", kind, value).unwrap();
            let verdict = match call.name.as_str() {
                "search" => Verdict::ask_with(
                    "a tool of an outside server",
                    AskDetail::single(
                        "Run search on the docs server",
                        Subject::tool(
                            Some("docs-server"),
                            "search",
                            SubjectAction::Other,
                            key("tool", "docs-server/search"),
                        ),
                    )
                    .with_scopes(&[GrantScope::Once, GrantScope::Session]),
                ),
                "edit" => Verdict::ask_with(
                    "an edit outside the project",
                    AskDetail::single(
                        "Edit notes.txt",
                        Subject::path(
                            "/home/u/notes.txt",
                            SubjectAction::Write,
                            key("dir", "/home/u"),
                        ),
                    )
                    .with_scopes(&[GrantScope::Once, GrantScope::Turn]),
                ),
                _ => Verdict::Allow,
            };
            Box::pin(std::future::ready(verdict))
        }
    }

    /// A tool `name` that does nothing.
    fn quiet(name: &str) -> FnTool<()> {
        FnTool::<()>::new(
            ToolSpec::new(name, "does a thing", json!({"type": "object"})),
            |_: Value, _cx| async move { Ok(ToolOutput::text("done")) },
        )
        .with_traits(ToolTraits::new().with_untrusted_output(false))
    }

    /// Y27a: one renderer over a toolkit load ask, a Tool-subject ask from an untrusted server and a hand-built
    /// detail, each with the labels of its own scopes: three snapshots from the same code path (the B3 contract).
    #[tokio::test]
    async fn y27a_one_renderer_reads_three_families_of_ask() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let model = scripted(vec![
            asks(vec![
                ToolCall::new("l", "load_toolkit", json!({"name": "shell"})),
                ToolCall::new("s", "search", json!({})),
                ToolCall::new("e", "edit", json!({})),
            ]),
            said("done"),
        ]);
        let (_model, b) = builder(model);
        let agent = b
            .toolkit(
                llm_discovery_agent_core::Toolkit::named("shell", "run commands")
                    .unwrap()
                    .with_load_approval(true)
                    .tool(quiet("run")),
            )
            .tool(quiet("search"))
            .tool(quiet("edit"))
            .policy(ThreeFamilies)
            .approver(ApproverFn::<()>::new(move |request, _cx| {
                let log = Arc::clone(&log);
                async move {
                    let text = llm_discovery_agent_core::testing::render_ask(&request);
                    log.lock().unwrap().push((request.call.name.clone(), text));
                    ApprovalDecision::deny("no")
                }
            }))
            .build()
            .unwrap();
        drain(agent.ask("go")).await;
        let mut texts = seen.lock().unwrap().clone();
        texts.sort();
        let names: Vec<&str> = texts.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["edit", "load_toolkit", "search"]);
        insta::assert_snapshot!("y27a_edit", &texts[0].1);
        insta::assert_snapshot!("y27a_load_toolkit", &texts[1].1);
        // The `search` ask lists `Once` and `Session`, yet the text says "This call" only: this run has no
        // `Session` (`agent.ask`), and the library drops a scope the agent cannot hold (`normalize_scopes`,
        // rule 2). The ask comes from a test policy, not a real untrusted source. The other two asks list
        // `Turn`, which a sessionless run can hold.
        insta::assert_snapshot!("y27a_search", &texts[2].1);
    }
}
