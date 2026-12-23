//! The file tools of the chat pane (0009): one [`ToolsHub`] per process, the approver and the grant sink the
//! agent calls, and the book of open asks (TRD §3.2, §3.3, §3.6).
//!
//! Step 0 freezes the seams. Every body that is not final is a fail-closed stub marked `STUB(0009)`; A2
//! replaces them.
// STUB(0009): nothing calls the hub until A2 and A3, so the dead-code lint stays quiet until then.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use llm_discovery_agent::fs_sandbox::{CanonicalDir, Sandbox, SandboxBuildError};
use llm_discovery_agent::fs_tools::FsAccess;
use llm_discovery_agent::{
    ApprovalDecision, ApprovalRequest, Approver, BoxFuture, Grant, GrantSink, GrantSinkError,
    SinkContext, TurnContext,
};

use super::copy;

/// The one hub of a process: the live sandbox and the state of a `/dirs` apply.
pub struct ToolsHub {
    access: FsAccess,
    applying: Arc<AtomicBool>,
}

impl ToolsHub {
    /// Builds the hub for `cwd`, or `None` when tools are off for the whole process.
    #[must_use]
    pub fn build(_cwd: &Path) -> Option<Arc<ToolsHub>> {
        // STUB(0009): A2 builds the store, the anchor, the protection and the entries.
        None
    }

    /// The shared file-tools access.
    #[must_use]
    pub fn access(&self) -> &FsAccess {
        &self.access
    }

    /// Whether a `/dirs` apply is running. No turn starts while it is (D352).
    #[must_use]
    pub fn applying(&self) -> bool {
        self.applying.load(Ordering::Acquire)
    }

    /// Takes the right to run one apply, or `None` while another guard is held (PS-M1).
    #[must_use]
    pub fn begin_apply(&self) -> Option<ApplyGuard> {
        self.applying
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| ApplyGuard {
                flag: Arc::clone(&self.applying),
            })
    }
}

/// Holds the `applying` flag. Dropping it clears the flag, on every path (PB-H5).
#[derive(Debug)]
pub struct ApplyGuard {
    flag: Arc<AtomicBool>,
}

impl Drop for ApplyGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// The sandbox that `main.rs` validates the command line against and the hub is built from (PS-L4).
///
/// # Errors
///
/// The sandbox builder's.
pub fn validation_sandbox(
    anchor: CanonicalDir,
    _home: Option<PathBuf>,
    _config_dir: Option<PathBuf>,
    _cache_dir: Option<PathBuf>,
) -> Result<Sandbox, SandboxBuildError> {
    // STUB(0009): A2 adds the home and protects the config and cache dirs.
    Sandbox::builder(anchor).build()
}

/// Whether two folders are the same, or one is below the other, component by component. Related folders share
/// a tombstone (D355).
#[must_use]
pub fn related(_a: &Path, _b: &Path) -> bool {
    // STUB(0009): every in-flight save is refused until A2.
    true
}

/// The asks that are waiting for an answer, and the answers that came early (D323).
#[derive(Debug, Default)]
pub struct AskBook;

/// Answers every approval from the pane.
#[derive(Debug, Default)]
pub struct TuiApprover;

impl Approver for TuiApprover {
    fn decide<'a>(
        &'a self,
        _request: ApprovalRequest,
        _cx: &'a TurnContext<()>,
    ) -> BoxFuture<'a, ApprovalDecision> {
        // STUB(0009): A2 parks the ask and waits for the user's answer.
        Box::pin(async { ApprovalDecision::deny(copy::DENY_CLOSED) })
    }
}

/// Saves the Session and Always grants the user made (D325).
#[derive(Debug, Default)]
pub struct TuiSink;

impl GrantSink for TuiSink {
    fn save<'a>(
        &'a self,
        _grant: &'a Grant,
        _cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
        // STUB(0009): A2 checks, persists and adds the entry.
        Box::pin(async { Err(GrantSinkError::new("not saved")) })
    }

    fn revoke<'a>(
        &'a self,
        _grant: &'a Grant,
        _cx: &'a SinkContext,
    ) -> BoxFuture<'a, Result<(), GrantSinkError>> {
        Box::pin(async { Ok(()) })
    }
}
