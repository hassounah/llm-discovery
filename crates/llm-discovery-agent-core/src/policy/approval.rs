//! Approval (TRD 4.9, D3, D65, D78, D79).

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use llm_discovery::sanitize_display;
use llm_discovery_client::{ToolCall, ToolSpec};
use serde::{Deserialize, Serialize};

use crate::agent::TurnContext;
use crate::config::ms_opt;
use crate::error::cap_multiline;
use crate::ids::{ApprovalId, BoxFuture, TurnId};

/// The longest `display_arguments` text, in bytes (D79).
const MAX_DISPLAY_ARGUMENTS: usize = 4096;

/// Options of the approval flow. Hand-written defaults (D91).
///
/// # Example
///
/// ```
/// use std::time::Duration;
/// use llm_discovery_agent_core::ApprovalConfig;
///
/// assert_eq!(ApprovalConfig::default().timeout, Some(Duration::from_secs(300)));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ApprovalConfig {
    /// How long an approver may take: 300 s (D65). `None` waits without a limit.
    #[serde(rename = "timeout_ms", with = "ms_opt")]
    pub timeout: Option<Duration>,
    /// Whether a tool's `requires_approval` hint is honoured: true (D78).
    pub trust_tool_hints: bool,
    /// What a repeat of a denied call does: `AutoDeny` (D79).
    pub repeat_denied: RepeatDenied,
    /// The most approval requests per turn: 10 (D79).
    pub max_approvals_per_turn: Option<u32>,
}

impl ApprovalConfig {
    /// The default options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the approval timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets whether tool hints are honoured.
    #[must_use]
    pub fn with_trust_tool_hints(mut self, yes: bool) -> Self {
        self.trust_tool_hints = yes;
        self
    }

    /// Sets what a repeat of a denied call does.
    #[must_use]
    pub fn with_repeat_denied(mut self, r: RepeatDenied) -> Self {
        self.repeat_denied = r;
        self
    }

    /// Sets the approval limit per turn.
    #[must_use]
    pub fn with_max_approvals_per_turn(mut self, n: Option<u32>) -> Self {
        self.max_approvals_per_turn = n;
        self
    }
}

impl Default for ApprovalConfig {
    fn default() -> Self {
        Self {
            timeout: Some(Duration::from_secs(300)),
            trust_tool_hints: true,
            repeat_denied: RepeatDenied::AutoDeny,
            max_approvals_per_turn: Some(10),
        }
    }
}

/// What happens when the model repeats a call the approver denied (D79).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepeatDenied {
    /// The repeat is denied without asking.
    #[default]
    AutoDeny,
    /// The approver is asked again.
    Ask,
}

/// How a call was admitted or refused. Stored in a `ToolExchange`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Decision {
    /// The policy allowed it.
    Allowed,
    /// The approver approved it.
    Approved,
    /// The approver approved it with other arguments.
    #[non_exhaustive]
    Rewritten {
        /// The arguments that ran.
        arguments: serde_json::Value,
    },
    /// The call was refused.
    #[non_exhaustive]
    Denied {
        /// Why.
        reason: DenyReason,
    },
}

impl Decision {
    /// A rewritten approval.
    #[must_use]
    pub fn rewritten(arguments: serde_json::Value) -> Self {
        Self::Rewritten { arguments }
    }

    /// A denial.
    #[must_use]
    pub fn denied(reason: DenyReason) -> Self {
        Self::Denied { reason }
    }
}

/// Why a call was refused.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DenyReason {
    /// The policy denied it.
    #[non_exhaustive]
    Policy {
        /// The policy's message.
        message: String,
    },
    /// The approver denied it.
    #[non_exhaustive]
    Approver {
        /// The approver's message.
        message: String,
    },
    /// The tool needs approval and the agent has no approver (D78).
    NoApprover,
    /// The approver did not answer in time (D65).
    ApprovalTimedOut,
    /// The tool is hidden or gated this turn.
    Hidden,
    /// The step had more calls than `max_tool_calls_per_step`.
    TooManyCalls,
    /// The call repeats one that was denied (D79).
    RepeatDenied,
    /// The turn used all its approvals (D79).
    ApprovalLimit,
    /// The approver failed or panicked (D90).
    ApproverFailed,
    /// The turn used all its sub-agent calls (D107).
    SubAgentLimit,
}

impl DenyReason {
    /// A policy denial; the message is sanitized and capped (D85).
    #[must_use]
    pub fn policy(message: &str) -> Self {
        Self::Policy {
            message: cap_multiline(message, 2048),
        }
    }

    /// An approver denial; the message is sanitized and capped (D85).
    #[must_use]
    pub fn approver(message: &str) -> Self {
        Self::Approver {
            message: cap_multiline(message, 2048),
        }
    }
}

/// A question for the approver. Never render `call.arguments` raw: use [`ApprovalRequest::display_arguments`]
/// (D79).
///
/// `Display` shows the sanitized tool name and the display arguments.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    /// The request.
    pub approval_id: ApprovalId,
    /// The turn.
    pub turn_id: TurnId,
    /// The call.
    pub call: ToolCall,
    /// The tool.
    pub spec: ToolSpec,
    /// Why approval is needed.
    pub reason: String,
}

impl ApprovalRequest {
    /// A request.
    #[must_use]
    pub fn new(turn_id: TurnId, call: ToolCall, spec: ToolSpec, reason: &str) -> Self {
        Self {
            approval_id: ApprovalId::generate(),
            turn_id,
            call,
            spec,
            reason: cap_multiline(reason, 2048),
        }
    }

    /// The arguments as pretty JSON, sanitized, at most 4 KiB.
    #[must_use]
    pub fn display_arguments(&self) -> String {
        let pretty = serde_json::to_string_pretty(&self.call.arguments)
            .unwrap_or_else(|_| "<unprintable>".to_owned());
        cap_multiline(&pretty, MAX_DISPLAY_ARGUMENTS)
    }
}

impl std::fmt::Display for ApprovalRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {}",
            sanitize_display(&self.call.name),
            self.display_arguments()
        )
    }
}

/// The approver's answer.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Run the call as the model asked.
    Approve,
    /// Run the call with these arguments; `check` runs again (D79).
    #[non_exhaustive]
    ApproveWith {
        /// The arguments to run with.
        arguments: serde_json::Value,
    },
    /// Refuse the call.
    #[non_exhaustive]
    Deny {
        /// Why.
        reason: String,
    },
}

impl ApprovalDecision {
    /// Approves.
    #[must_use]
    pub fn approve() -> Self {
        Self::Approve
    }

    /// Approves with other arguments.
    #[must_use]
    pub fn approve_with(arguments: serde_json::Value) -> Self {
        Self::ApproveWith { arguments }
    }

    /// Denies.
    #[must_use]
    pub fn deny(reason: impl Into<String>) -> Self {
        Self::Deny {
            reason: reason.into(),
        }
    }
}

/// Answers approval requests.
pub trait Approver<C = ()>: Send + Sync {
    /// The decision for `request`.
    fn decide<'a>(
        &'a self,
        request: ApprovalRequest,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, ApprovalDecision>;
}

impl<C, T: Approver<C> + ?Sized> Approver<C> for Arc<T> {
    fn decide<'a>(
        &'a self,
        request: ApprovalRequest,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, ApprovalDecision> {
        (**self).decide(request, cx)
    }
}

type ApproverClosure<C> =
    dyn Fn(ApprovalRequest, TurnContext<C>) -> BoxFuture<'static, ApprovalDecision> + Send + Sync;

/// A closure as an [`Approver`] (D99). `new` takes an async closure, `blocking` a sync one that runs on
/// `spawn_blocking`.
pub struct ApproverFn<C = ()> {
    f: Box<ApproverClosure<C>>,
}

impl<C: Send + Sync + 'static> ApproverFn<C> {
    /// An approver from an async closure.
    pub fn new<F, Fut>(f: F) -> Self
    where
        F: Fn(ApprovalRequest, TurnContext<C>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ApprovalDecision> + Send + 'static,
    {
        Self {
            f: Box::new(move |request, cx| Box::pin(f(request, cx))),
        }
    }

    /// An approver from a sync closure, run on `spawn_blocking`. A panic or a closed runtime denies the call.
    pub fn blocking<F>(f: F) -> Self
    where
        F: Fn(&ApprovalRequest, &C) -> ApprovalDecision + Send + Sync + 'static,
    {
        let f = Arc::new(f);
        Self {
            f: Box::new(move |request, cx| {
                let f = Arc::clone(&f);
                Box::pin(async move {
                    tokio::task::spawn_blocking(move || f(&request, cx.app()))
                        .await
                        .unwrap_or_else(|_| ApprovalDecision::deny("the approver failed"))
                })
            }),
        }
    }
}

impl<C: Send + Sync + 'static> Approver<C> for ApproverFn<C> {
    fn decide<'a>(
        &'a self,
        request: ApprovalRequest,
        cx: &'a TurnContext<C>,
    ) -> BoxFuture<'a, ApprovalDecision> {
        (self.f)(request, cx.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::turn_context;

    fn request(arguments: serde_json::Value) -> ApprovalRequest {
        ApprovalRequest::new(
            TurnId::generate(),
            ToolCall::new("1", "delete\u{1b}[31m", arguments),
            ToolSpec::new("delete", "d", serde_json::json!({"type": "object"})),
            "writes",
        )
    }

    #[test]
    fn defaults_are_the_documented_values() {
        let c = ApprovalConfig::default();
        assert_eq!(c.timeout, Some(Duration::from_secs(300)));
        assert!(c.trust_tool_hints);
        assert_eq!(c.repeat_denied, RepeatDenied::AutoDeny);
        assert_eq!(c.max_approvals_per_turn, Some(10));
        assert_eq!(serde_json::from_str::<ApprovalConfig>("{}").unwrap(), c);
        assert_eq!(serde_json::to_value(&c).unwrap()["timeout_ms"], 300_000);
        let none: ApprovalConfig = serde_json::from_str(r#"{"timeout_ms":null}"#).unwrap();
        assert_eq!(none.timeout, None);
        let tuned = ApprovalConfig::new()
            .with_timeout(None)
            .with_trust_tool_hints(false)
            .with_repeat_denied(RepeatDenied::Ask)
            .with_max_approvals_per_turn(None);
        assert_eq!(
            (tuned.timeout, tuned.trust_tool_hints, tuned.repeat_denied),
            (None, false, RepeatDenied::Ask)
        );
    }

    #[test]
    fn decisions_and_reasons_round_trip() {
        let decisions = [
            Decision::Allowed,
            Decision::Approved,
            Decision::rewritten(serde_json::json!({"a": 1})),
            Decision::denied(DenyReason::policy("no")),
            Decision::denied(DenyReason::approver("nope")),
            Decision::denied(DenyReason::NoApprover),
            Decision::denied(DenyReason::ApprovalTimedOut),
            Decision::denied(DenyReason::Hidden),
            Decision::denied(DenyReason::TooManyCalls),
            Decision::denied(DenyReason::RepeatDenied),
            Decision::denied(DenyReason::ApprovalLimit),
            Decision::denied(DenyReason::ApproverFailed),
            Decision::denied(DenyReason::SubAgentLimit),
        ];
        for decision in &decisions {
            let json = serde_json::to_string(decision).unwrap();
            assert_eq!(
                &serde_json::from_str::<Decision>(&json).unwrap(),
                decision,
                "{json}"
            );
        }
        insta::assert_json_snapshot!("decisions", decisions);
    }

    #[test]
    fn deny_reason_messages_are_sanitized_and_capped() {
        let DenyReason::Policy { message } =
            DenyReason::policy(&format!("a\u{1b}[31m{}", "x".repeat(5000)))
        else {
            unreachable!("a policy denial")
        };
        assert!(message.len() <= 2048 && !message.contains('\u{1b}'));
    }

    #[test]
    fn display_arguments_is_pretty_sanitized_and_capped() {
        let r = request(serde_json::json!({"path": "a\u{202e}b", "big": "y".repeat(10_000)}));
        let shown = r.display_arguments();
        assert!(shown.len() <= MAX_DISPLAY_ARGUMENTS && shown.ends_with('…'));
        assert!(!shown.contains('\u{202e}'));
        let small = request(serde_json::json!({"a": 1})).display_arguments();
        assert!(small.contains("\"a\": 1") && small.contains('\n'));
        let text = r.to_string();
        assert!(text.starts_with("delete") && !text.contains('\u{1b}'));
    }

    #[test]
    fn approval_decision_constructors_and_serde() {
        assert_eq!(ApprovalDecision::approve(), ApprovalDecision::Approve);
        let with = ApprovalDecision::approve_with(serde_json::json!({"x": 1}));
        let deny = ApprovalDecision::deny("no");
        for d in [ApprovalDecision::approve(), with, deny] {
            let json = serde_json::to_string(&d).unwrap();
            assert_eq!(serde_json::from_str::<ApprovalDecision>(&json).unwrap(), d);
        }
        let r = request(serde_json::json!({}));
        let json = serde_json::to_string(&r).unwrap();
        assert_eq!(serde_json::from_str::<ApprovalRequest>(&json).unwrap(), r);
    }

    #[tokio::test]
    async fn closure_approvers_decide_async_and_blocking() {
        let cx = turn_context(7_u32);
        let asynchronous = ApproverFn::<u32>::new(|_request, cx| async move {
            if *cx.app() == 7 {
                ApprovalDecision::approve()
            } else {
                ApprovalDecision::deny("odd")
            }
        });
        assert_eq!(
            asynchronous
                .decide(request(serde_json::json!({})), &cx)
                .await,
            ApprovalDecision::Approve
        );
        let blocking = ApproverFn::<u32>::blocking(|_request, app| {
            ApprovalDecision::deny(format!("app {app}"))
        });
        assert_eq!(
            blocking.decide(request(serde_json::json!({})), &cx).await,
            ApprovalDecision::deny("app 7")
        );
        let panicking = ApproverFn::<u32>::blocking(|_request, _app| panic!("boom"));
        assert_eq!(
            panicking.decide(request(serde_json::json!({})), &cx).await,
            ApprovalDecision::deny("the approver failed")
        );
        let shared: Arc<dyn Approver<u32>> = Arc::new(asynchronous);
        assert_eq!(
            shared.decide(request(serde_json::json!({})), &cx).await,
            ApprovalDecision::Approve
        );
    }
}
