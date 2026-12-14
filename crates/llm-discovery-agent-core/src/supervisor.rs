//! The supervisor (TRD 4.13). Step 2.1 declares the data; the supervisor itself is step 4.1.

use std::num::NonZeroUsize;
use std::time::Duration;

/// Options of the supervisor. Hand-written defaults (D91).
///
/// # Example
///
/// ```
/// use std::time::Duration;
/// use llm_discovery_agent_core::SupervisorConfig;
///
/// assert_eq!(SupervisorConfig::default().turn_timeout, Some(Duration::from_secs(600)));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SupervisorConfig {
    /// The most interactive turns at once; `None` is unlimited.
    pub max_interactive: Option<NonZeroUsize>,
    /// Background turns that run at once: 1.
    pub background_slots: NonZeroUsize,
    /// Slots kept free for interactive turns: 0.
    pub background_reserve: usize,
    /// How long one turn may run: 600 s.
    pub turn_timeout: Option<Duration>,
    /// How long a stopped turn gets before it is aborted and its recovery `TurnEnd` is written (D84): 60 s.
    pub grace: Duration,
    /// Events buffered per turn: 256. When full, the consumer is detached.
    pub event_buffer: usize,
}

impl SupervisorConfig {
    /// The default options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the interactive limit.
    #[must_use]
    pub fn with_max_interactive(mut self, n: Option<NonZeroUsize>) -> Self {
        self.max_interactive = n;
        self
    }

    /// Sets the background slots.
    #[must_use]
    pub fn with_background_slots(mut self, n: NonZeroUsize) -> Self {
        self.background_slots = n;
        self
    }

    /// Sets the background reserve.
    #[must_use]
    pub fn with_background_reserve(mut self, n: usize) -> Self {
        self.background_reserve = n;
        self
    }

    /// Sets the turn timeout.
    #[must_use]
    pub fn with_turn_timeout(mut self, d: Option<Duration>) -> Self {
        self.turn_timeout = d;
        self
    }

    /// Sets the grace period.
    #[must_use]
    pub fn with_grace(mut self, d: Duration) -> Self {
        self.grace = d;
        self
    }

    /// Sets the event buffer.
    #[must_use]
    pub fn with_event_buffer(mut self, n: usize) -> Self {
        self.event_buffer = n;
        self
    }
}

impl Default for SupervisorConfig {
    fn default() -> Self {
        Self {
            max_interactive: None,
            background_slots: NonZeroUsize::MIN,
            background_reserve: 0,
            turn_timeout: Some(Duration::from_secs(600)),
            grace: Duration::from_secs(60),
            event_buffer: 256,
        }
    }
}

/// Why the supervisor refused a turn.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AdmissionError {
    /// The session already has a turn running.
    #[error("the session already has a turn running; wait for it to finish or cancel it")]
    SessionBusy,
    /// No slot is free for this turn.
    #[error("no slot is free for this turn; try again later")]
    NoSlot,
    /// The supervisor is shutting down.
    #[error("the supervisor is shutting down; start the turn on a new supervisor")]
    Closed,
}

/// What `drain` found.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DrainReport {
    /// Turns that finished by themselves.
    pub finished: usize,
    /// Turns that were still running at the timeout and were aborted.
    pub aborted: usize,
}

/// A snapshot of the supervisor.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SupervisorStats {
    /// Interactive turns running.
    pub interactive: usize,
    /// Background turns running.
    pub background: usize,
    /// Background turns waiting for a slot.
    pub queued: usize,
    /// Consumers that were detached because they stalled.
    pub detached: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_the_documented_values() {
        let c = SupervisorConfig::default();
        assert!(c.max_interactive.is_none());
        assert_eq!(c.background_slots.get(), 1);
        assert_eq!(c.background_reserve, 0);
        assert_eq!(c.turn_timeout, Some(Duration::from_secs(600)));
        assert_eq!(c.grace, Duration::from_secs(60));
        assert_eq!(c.event_buffer, 256);
        let tuned = SupervisorConfig::new()
            .with_max_interactive(NonZeroUsize::new(2))
            .with_background_slots(NonZeroUsize::new(3).unwrap())
            .with_background_reserve(1)
            .with_turn_timeout(None)
            .with_grace(Duration::from_secs(1))
            .with_event_buffer(8);
        assert_eq!(
            (
                tuned.background_slots.get(),
                tuned.background_reserve,
                tuned.event_buffer
            ),
            (3, 1, 8)
        );
        assert!(tuned.turn_timeout.is_none() && tuned.max_interactive.is_some());
    }

    #[test]
    fn admission_messages_say_what_to_do() {
        insta::assert_snapshot!(
            "admission_errors",
            [
                AdmissionError::SessionBusy,
                AdmissionError::NoSlot,
                AdmissionError::Closed
            ]
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("\n")
        );
        assert_eq!(DrainReport::default().aborted, 0);
        assert_eq!(SupervisorStats::default().queued, 0);
    }
}
