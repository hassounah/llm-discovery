//! Approval and grant rows (0008, TRD 7: Y, N06, A14a). AP2 fills the rows that run the whole loop: the library
//! floor, what an approval records, the live `Granted` check and the redacted events.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod common;

mod rows {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use llm_discovery_agent_core::mock::MockChatModel;
    use llm_discovery_agent_core::{
        Agent, AgentConfig, AgentEvent, ApprovalConfig, ApprovalDecision, ApproverFn, AskDetail,
        BoxFuture, ChatResponse, Decision, FnTool, Grant, GrantKey, GrantScope, GrantSink,
        GrantSinkError, RunContext, Session, SinkContext, SourceTrust, Subject, SubjectAction,
        SubjectKind, Tool, ToolCall, ToolOutput, ToolPolicy, ToolSet, ToolSource, ToolSpec,
        ToolTraits, TurnContext, TurnInput, Verdict, Warning,
    };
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
}
