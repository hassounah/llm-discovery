//! The scan pipeline: Hints, HostAlive, PortSweep, Identify, Enrich.
//!
//! Step 1.0 declares the stage interfaces. The driver, wiring and stage bodies land in plan steps
//! 2.3, 2.6, 3.3a and 3.4.

#![deny(clippy::indexing_slicing)]

pub(crate) mod alive;
pub(crate) mod caps;
pub(crate) mod driver;
pub(crate) mod enrich;
pub(crate) mod fetcher;
pub(crate) mod hints;
pub(crate) mod identify;
pub(crate) mod ledger;
pub(crate) mod limits;
pub(crate) mod probe;
pub(crate) mod rtt;
pub(crate) mod stage;
pub(crate) mod stages;
pub(crate) mod sweep;
#[cfg(test)]
pub(crate) mod test_rig;

use std::sync::{Mutex, PoisonError};

use crate::error::ScanError;
use crate::event::ScanSummary;

/// State shared between the driver and the `ScanStream`.
///
/// The driver records the final summary here, and the typed error when the scan failed before
/// `Started`, then drops every sender. The stream yields `Finished` from this state exactly once.
#[derive(Default)]
pub(crate) struct SummaryState {
    summary: Mutex<Option<ScanSummary>>,
    error: Mutex<Option<ScanError>>,
}

impl SummaryState {
    /// Records the final summary.
    pub(crate) fn set_summary(&self, summary: ScanSummary) {
        *self.summary.lock().unwrap_or_else(PoisonError::into_inner) = Some(summary);
    }

    /// Records the typed error of a scan that failed before `Started`.
    pub(crate) fn set_error(&self, error: ScanError) {
        *self.error.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
    }

    /// Takes the final summary, if recorded.
    pub(crate) fn take_summary(&self) -> Option<ScanSummary> {
        self.summary
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    /// Takes the typed error, if recorded.
    pub(crate) fn take_error(&self) -> Option<ScanError> {
        self.error
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::NoHostsReason;
    use crate::event::Permits;

    #[test]
    fn summary_and_error_are_taken_once() {
        let state = SummaryState::default();
        assert!(state.take_summary().is_none());
        state.set_summary(ScanSummary {
            scan_id: "s".into(),
            duration_ms: 0,
            hosts: 0,
            hosts_alive: None,
            ports_probed: 0,
            ports_open: 0,
            endpoints: 0,
            endpoints_auth_required: 0,
            endpoints_tls_failed: 0,
            models: 0,
            warnings: 0,
            internal_errors: 0,
            cancelled: false,
            deadline_exceeded: false,
            permits: Permits {
                connect: 1,
                http: 1,
            },
            error: None,
        });
        assert!(state.take_summary().is_some());
        assert!(state.take_summary().is_none());

        state.set_error(ScanError::NoHosts {
            reason: NoHostsReason::EmptyTargets,
        });
        assert_eq!(state.take_error().map(|e| e.code()), Some("no_hosts"));
        assert!(state.take_error().is_none());
    }
}
