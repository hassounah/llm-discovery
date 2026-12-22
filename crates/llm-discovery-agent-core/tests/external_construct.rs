//! External construction (T12, UM1): every public type that users build can be built from outside the
//! crate. `#[non_exhaustive]` types need a constructor; this file is the proof that each one has one. Later
//! steps add their own types (3.1, 3.2, 4.1, 4.2, 4.3).

use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

use llm_discovery_agent_core::mock::MockChatModel;
use llm_discovery_agent_core::{
    AdmissionError, AgentConfig, AgentError, AgentEvent, AgentRun, ApprovalConfig,
    ApprovalDecision, ApprovalRequest, Budget, BudgetShare, CancelReason, CatalogueEntry,
    CatalogueTrim, Checkpoint, ContentPart, Decision, DenyReason, DrainReport, FallbackPolicy,
    Fence, HookAction, HumanMessage, IdempotencyKey, InputMessage, LoadReport, MAX_SKILL_BYTES,
    Message, ModelPool, ModelRequirements, NewOriginTrust, NewRecord, Notices, OriginLimits, Phase,
    Priority, PromptSection, Provenance, Redactor, RefreshPolicy, RefreshScope, RetryPolicy,
    RunOverrides, SectionPriority, Seq, SessionId, SkillConfig, SkillName, SkillSet, SkillTrust,
    SlotOptions, SlotTier, SlotTrust, SourceTrust, StopHandle, Supervisor, SupervisorConfig,
    SupervisorStats, Timestamp, ToolExchange, ToolName, ToolProgress, ToolResult, ToolTraits,
    TurnId, TurnInput, UsageTotals, Verdict, View, ViewItem, Warning, WindowSource,
};
use llm_discovery_agent_core::{ToolCall, ToolError, ToolOutput, ToolSpec, Url};

#[test]
fn ids_and_input_types_construct() {
    assert!(
        SessionId::new("s-1").is_ok()
            && ToolName::new("tool_1").is_ok()
            && SkillName::new("skill-1").is_ok()
    );
    assert!(IdempotencyKey::new("key").is_ok());
    let _ = (
        TurnId::generate(),
        TurnId::from_string("t"),
        Seq(1),
        Timestamp::now(),
        Timestamp::from_millis(1),
    );
    let message = HumanMessage::new(vec![ContentPart::text("hi")]);
    let input = TurnInput::new(message.clone())
        .with_provenance(Provenance::scheduled("job"))
        .with_overrides(
            RunOverrides::new()
                .with_max_steps(NonZeroU32::new(2).unwrap())
                .with_history_turns(1)
                .with_persist_steps(true)
                .with_deadline(Duration::from_secs(1))
                .with_skills(vec![SkillName::new("a").unwrap()]),
        );
    assert!(matches!(input.message, InputMessage::New { .. }));
    let _ = (
        TurnInput::text("x"),
        TurnInput::retry(Seq(1)),
        TurnInput::from_untrusted(message, "hook"),
    );
    let _ = (StopHandle::new(), CancelReason::other("code", "why"));
}

#[test]
fn config_types_construct_and_tune() {
    let config =
        AgentConfig::new().with_budget(Budget::new().with_max_steps(NonZeroU32::new(3).unwrap()));
    let _ = (
        RetryPolicy::default(),
        ApprovalConfig::new(),
        SkillConfig::new(),
        Notices::default(),
    );
    let _ = (
        FallbackPolicy::new(),
        RefreshPolicy::new(),
        SupervisorConfig::new(),
        BudgetShare::new(),
    );
    // 4.1: the supervisor and its data are built from outside; a `TurnHandle` comes only from `start`
    let supervisor = Supervisor::new(SupervisorConfig::new().with_turn_timeout(None));
    assert_eq!(supervisor.stats(), SupervisorStats::default());
    assert_eq!(DrainReport::default().finished, 0);
    assert!(matches!(
        AdmissionError::NoSlot,
        AdmissionError::NoSlot | AdmissionError::SessionBusy | AdmissionError::Closed
    ));
    assert_eq!(config.budget.max_steps.get(), 3);
    assert_eq!(Priority::default(), Priority::Interactive);
    let _ = (
        RefreshScope::allowlist(vec![Url::parse("http://h:1/").unwrap()]),
        NewOriginTrust::Trust,
    );
}

#[test]
fn policy_tool_and_pool_types_construct() {
    let _ = (
        Verdict::ask("a"),
        Verdict::deny("d"),
        HookAction::stop("c", "m"),
        Checkpoint::BeforeStep,
    );
    let _ = (
        ApprovalDecision::approve_with(serde_json::json!({})),
        ApprovalDecision::deny("no"),
    );
    let spec = ToolSpec::new("t", "d", serde_json::json!({"type": "object"}));
    let call = ToolCall::new("1", "t", serde_json::json!({}));
    let request = ApprovalRequest::new(TurnId::generate(), call.clone(), spec, "why");
    assert!(!request.display_arguments().is_empty());
    let exchange = ToolExchange::new(
        call,
        Decision::Allowed,
        ToolResult::output(ToolOutput::text("ok")),
        Duration::from_millis(1),
    );
    let _ = (
        DenyReason::policy("p"),
        ToolError::failed("f"),
        ToolTraits::new().with_read_only(true),
        SourceTrust::default(),
    );
    let _ = exchange;
    let _ = (
        SlotOptions::new().with_window(8192),
        SlotTier::new("lan"),
        SlotTrust::default(),
    );
    let _ = (
        ModelRequirements::new(),
        OriginLimits::new().with_default(NonZeroUsize::new(2).unwrap()),
    );
    let _ = ModelPool::single(MockChatModel::new("m"));
}

#[test]
fn store_errors_are_built_by_a_third_party_store() {
    use llm_discovery_agent_core::{SkipReason, StoreError, StoreErrorKind};

    let id = SessionId::new("s-1").unwrap();
    let cases = [
        (
            StoreError::io("open", "/tmp/x", std::io::Error::other("denied")),
            StoreErrorKind::Io,
        ),
        (
            StoreError::corrupt("/tmp/x", 3, SkipReason::Checksum),
            StoreErrorKind::Corrupt,
        ),
        (StoreError::locked(id), StoreErrorKind::Locked),
        (StoreError::too_large(10, 5), StoreErrorKind::TooLarge),
        (
            StoreError::unsafe_path("/tmp/x", "a symlink"),
            StoreErrorKind::Unsafe,
        ),
        (StoreError::backend("down"), StoreErrorKind::Backend),
    ];
    for (error, kind) in cases {
        assert_eq!(error.kind(), kind);
        assert!(!error.to_string().is_empty());
    }
}

#[test]
fn event_outcome_and_record_types_construct() {
    let _ = (
        Phase::Summarizing,
        Warning::tool_calls_dropped(1),
        ToolProgress::note("n"),
        UsageTotals::default(),
    );
    let run = AgentRun::failed(
        TurnId::generate(),
        AgentError::from(llm_discovery_agent_core::ConfigError::new("o", "r")),
    );
    assert!(run.turn_id().as_str().len() > 1);
    let event: Option<AgentEvent> = None;
    assert!(event.is_none());
    let _ = (
        NewRecord::message(TurnId::generate(), Message::human("hi")),
        LoadReport::new(),
    );
    let _ = (
        Redactor::new(),
        Fence::new("note", "<note>{text}</note>").unwrap(),
    );
    let _ = (SkillSet::new(), SkillTrust::Trusted, MAX_SKILL_BYTES);
    let entry = CatalogueEntry::new(SkillName::new("s").unwrap(), "does s");
    let _ = (
        PromptSection::catalogue("skills", SectionPriority::High, vec![entry]),
        CatalogueTrim::default(),
    );
    let _ = (
        View::new(vec![ViewItem::new(
            Message::human("x"),
            llm_discovery_agent_core::Origin::Transient,
        )]),
        WindowSource::Served,
    );
}

#[tokio::test]
async fn sessions_and_the_memory_store_construct_and_destructure() {
    use llm_discovery_agent_core::{HistoryStore, MemoryStore, Opened, Session};
    use std::sync::Arc;

    let store: Arc<dyn HistoryStore> = Arc::new(MemoryStore::new());
    let opened = Session::open_or_create(store, SessionId::new("ext").unwrap())
        .await
        .unwrap();
    let Opened {
        session, report, ..
    } = opened;
    assert!(report.is_clean());
    assert_eq!(session.id().as_str(), "ext");
    assert!(Session::transient().state().await.records.is_empty());
}

#[cfg(feature = "file-store")]
#[tokio::test]
async fn the_file_store_and_its_settings_construct_from_outside() {
    use llm_discovery_agent_core::session::file::{Durability, FileStore, Recovery, Retention};
    use llm_discovery_agent_core::{HistoryStore, SessionId};

    let dir = tempfile::tempdir().unwrap();
    let store = FileStore::builder(dir.path().join("sessions"))
        .durability(Durability::Fsync)
        .recovery(Recovery::Tolerant)
        .retention(Retention::All)
        .redactor(std::sync::Arc::new(Redactor::new()))
        .build()
        .unwrap();
    let (state, report) = store.load(&SessionId::new("ext").unwrap()).await.unwrap();
    assert!(state.records.is_empty() && report.is_clean());
    assert!(store.list().await.unwrap().is_empty());
}

/// `fs_sandbox` (TRD 8.3): everything an app builds, built from outside the crate.
#[cfg(feature = "fs-sandbox")]
mod fs_sandbox_construct {
    use llm_discovery_agent_core::fs_sandbox::{
        Access, AllowedEntry, CanonicalDir, Expect, Sandbox, SandboxBuildError,
        SandboxBuildErrorKind, SandboxError, SandboxErrorKind, WriteOptions,
    };

    #[test]
    fn write_options_and_expect_construct() {
        let options = WriteOptions::new()
            .with_create_dirs(true)
            .with_expect(Expect::Absent);
        assert!(format!("{options:?}").contains("Absent"));
        let _ = WriteOptions::default().with_expect(Expect::Any);
    }

    #[test]
    fn a_dir_an_entry_and_a_sandbox_construct() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = CanonicalDir::new(tmp.path()).unwrap();
        let entry = AllowedEntry::new(dir.clone(), Access::ReadWrite);
        assert_eq!(entry.access(), Access::ReadWrite);
        let built = Sandbox::builder(dir.clone())
            .entry(entry)
            .protect(std::path::Path::new(dir.display()).join(".app"))
            .build()
            .unwrap();
        assert_eq!(built.entries().len(), 1);
        assert_eq!(built.anchor().display(), dir.display());
        let quick = Sandbox::for_dir(tmp.path(), Access::Read).unwrap();
        assert_eq!(quick.entries()[0].access(), Access::Read);
    }

    #[test]
    fn a_builder_without_a_protection_choice_does_not_build() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = CanonicalDir::new(tmp.path()).unwrap();
        let error = Sandbox::builder(dir).build().unwrap_err();
        assert_eq!(error.kind(), SandboxBuildErrorKind::ProtectionUnset);
    }

    /// A build error is for the developer: it names the path the app gave, and it is not a `SandboxError`.
    #[test]
    fn a_build_error_names_the_app_path_and_is_not_a_sandbox_error() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = CanonicalDir::new(tmp.path()).unwrap();
        let error = Sandbox::builder(dir)
            .protect("not/absolute/app-config")
            .build()
            .unwrap_err();
        assert_eq!(error.kind(), SandboxBuildErrorKind::NotAbsolute);
        assert!(
            error.to_string().contains("not/absolute/app-config"),
            "{error}"
        );
        let boxed: Box<dyn std::error::Error + Send + Sync> = Box::new(error);
        assert!(boxed.downcast_ref::<SandboxError>().is_none());
        assert!(boxed.downcast_ref::<SandboxBuildError>().is_some());
        let missing = CanonicalDir::new(tmp.path().join("gone")).unwrap_err();
        assert_eq!(missing.kind(), SandboxBuildErrorKind::Io);
        assert!(missing.to_string().contains("gone"), "{missing}");
    }

    /// A stamp only comes from an open file, so `Expect::Unchanged` is built from a real read.
    #[test]
    fn expect_unchanged_takes_the_stamp_of_an_open_file() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("a.txt"), b"one").unwrap();
        let sandbox = Sandbox::for_dir(tmp.path(), Access::ReadWrite).unwrap();
        let file = sandbox.open_file("a.txt").unwrap();
        let options = WriteOptions::new().with_expect(Expect::Unchanged(file.stamp()));
        sandbox.write_file("a.txt", b"two", &options).unwrap();
        // The stamp is now old: a second write with it is refused.
        let error = sandbox.write_file("a.txt", b"three", &options).unwrap_err();
        assert_eq!(error.kind(), SandboxErrorKind::Changed);
    }
}

/// An app builds the detail of an ask and a grant sink from outside the crate (the approvals pages' contract).
mod approvals_construct {
    use std::sync::Arc;

    use llm_discovery_agent_core::{
        AskDetail, BoxFuture, Grant, GrantKey, GrantScope, GrantSink, GrantSinkError, Severity,
        SinkContext, Subject, SubjectAction, SubjectKind,
    };

    /// A sink that keeps nothing and never fails.
    struct NullSink;

    impl GrantSink for NullSink {
        fn save<'a>(
            &'a self,
            _grant: &'a Grant,
            _cx: &'a SinkContext,
        ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
            Box::pin(std::future::ready(Ok(())))
        }
    }

    #[test]
    fn an_ask_detail_and_a_grant_sink_are_built_by_an_app() {
        let key = GrantKey::new("fs", "dir", "/srv/project").unwrap();
        let subject = Subject::path("/srv/project/notes.md", SubjectAction::Read, key.clone())
            .with_covers("/srv/project");
        let detail = AskDetail::single("read outside the allowed folders", subject)
            .with_scopes(&[GrantScope::Once, GrantScope::Session])
            .with_severity(Severity::Medium);
        assert_eq!(detail.scopes(), [GrantScope::Once, GrantScope::Session]);
        assert_eq!(detail.subjects().len(), 1);
        let seed = Grant::seed(
            key,
            SubjectAction::Read,
            GrantScope::Session,
            "/srv/project",
            SubjectKind::Path,
        );
        assert_eq!(seed.scope(), GrantScope::Session);
        let _sink: Arc<dyn GrantSink> = Arc::new(NullSink);
    }
}
